# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public Layer-2 PTX compilation, cubin caching, target/stream resolution, tensor helpers, and PTX emitters.

Centralizes:
  - ``resolve_target``: unified CUDA SM target resolution (explicit -> ``SLEEK_TARGET`` -> live GPU -> fallback).
  - ``resolve_stream``: zero-``import torch`` stream normalization accepting ``sleek.cuda.Stream``, raw ``int``
    handles, objects with ``.cuda_stream``, and automatic foreign PyTorch current-stream inheritance.
  - ``dtype_name``, ``alloc_empty``, & ``alloc_like``: zero-``import torch`` canonical dtype resolution
    and framework-preserving CUDA allocation across ``sleek.Tensor`` and ``torch.Tensor``.
  - ``NativeKernel``: direct PTX/cubin Tier-1 kernel handle integrating with ``ParameterizedGraph`` and eager launch.
  - ``find_ptxas``, ``parse_ptxas_version``, ``parse_ptxas_verbose``, ``resolve_acf_provenance``.
  - ``compile_ptx_to_cubin``: thread-safe ``ptxas -v`` compiler with ``0 B`` local-memory stack enforcement,
    optional ``sleek-ptx`` fence linting, CompileIQ ACF SHA-256 provenance, and ``SLEEK_PTX_CUBIN_CACHE`` /
    ``SLEEK_PTX_OFFLINE=1`` support.
  - ``get_native_kernel``: thread-safe namespaced process cache for loaded ``NativeKernel`` instances.
  - Reusable PTX 8.8+ codegen snippets (``f32_hex``, ``ptx_header_lines``, ``pdl_tag``,
    ``emit_pdl_wait``, ``emit_pdl_launch``, ``ld_global_v4_op``, ``ld_global_v2_op``,
    ``emit_ld_elem``, ``emit_st_elem``, ``emit_warp_reduce_sum``, ``emit_cta_reduce_sum_128``,
    ``emit_cta_reduce_sum_256``, ``emit_sigmoid_f32``, ``emit_silu_f32``, ``emit_softplus_f32``,
    ``emit_bf16_v4_unpack``).
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from . import _cpu_budget, _dtype
from ._aot import dsl_ptx_for

if TYPE_CHECKING:
    from . import cuda

__all__ = [
    "CompilePtxSpec",
    "NativeKernel",
    "alloc_empty",
    "alloc_like",
    "compile_ptx_batch",
    "compile_ptx_to_cubin",
    "dsl_ptx_for",
    "dtype_name",
    "emit_bf16_v4_unpack",
    "emit_cta_reduce_sum_128",
    "emit_cta_reduce_sum_256",
    "emit_ld_elem",
    "emit_pdl_launch",
    "emit_pdl_wait",
    "emit_sigmoid_f32",
    "emit_silu_f32",
    "emit_softplus_f32",
    "emit_st_elem",
    "emit_warp_reduce_sum",
    "encode_tma_2d_f32",
    "encode_tma_2d_u8",
    "encode_tma_3d_u8",
    "f32_hex",
    "find_ptxas",
    "get_native_kernel",
    "is_sm10x_target",
    "ld_global_v2_op",
    "ld_global_v4_op",
    "parse_ptxas_verbose",
    "parse_ptxas_version",
    "pdl_tag",
    "ptx_header_lines",
    "ptx_version_for",
    "resolve_acf_provenance",
    "resolve_sm_count",
    "resolve_stream",
    "resolve_target",
    "supports_clc",
    "supports_f32x2",
    "supports_pdl",
    "supports_v8_256b",
]

_SM_RE = re.compile(r"sm_(\d+)(\d)[af]?")

_TARGET_DEFAULT_SMS: dict[str, int] = {
    "sm_100": 148,
    "sm_103": 160,
    "sm_107": 160,
    "sm_110": 128,
    "sm_120": 70,
    "sm_121": 48,
}

_CUBIN_MEM_CACHE: dict[tuple[Any, ...], tuple[bytes, dict[str, int]]] = {}
_CUBIN_LOCK = threading.RLock()
_CUBIN_KEY_LOCKS: dict[str, threading.Lock] = {}
_LIBCUDA_PROBE_LOCK = threading.RLock()
_LIBCUDA_PROBE_HANDLE: Any = None

_NATIVE_KERNEL_CACHE: dict[tuple[str, tuple[Any, ...]], "NativeKernel"] = {}
_NATIVE_KERNEL_LOCK = threading.RLock()


# ------------------------------------------------------------------------------ Dtype & Framework Allocation Helpers


def dtype_name(obj: Any) -> str:
    """Resolve canonical Sleek dtype name from a tensor, dtype object, or string without importing ``torch``."""
    raw = getattr(obj, "dtype", obj)
    if isinstance(raw, _dtype.dtype):
        return raw.name
    s = str(raw).strip()
    if s.startswith("torch."):
        s = s[6:]
    elif s.startswith("sleek."):
        s = s[6:]
    try:
        return _dtype.by_name(s).name
    except ValueError as exc:
        raise TypeError(f"sleek.ptx.dtype_name: unsupported dtype {raw!r}") from exc


def alloc_empty(shape: tuple[int, ...], dtype: Any, *, device: str = "cuda"):
    """Allocate a fresh ``sleek.Tensor`` on ``device`` without importing ``torch``."""
    from ._tensor import empty as _sleek_empty

    return _sleek_empty(shape, dtype=_dtype.by_name(dtype_name(dtype)), device=device)


def alloc_like(ref_tensor: Any, shape: tuple[int, ...], dtype: Any = None):
    """Allocate a CUDA tensor matching ``ref_tensor``'s framework (``sleek.Tensor`` or ``torch.Tensor``).

    Never imports ``torch`` when ``ref_tensor`` is a ``sleek.Tensor``. When ``ref_tensor`` is already
    a foreign CUDA ``torch.Tensor``, allocates on ``ref_tensor.device`` via ``sys.modules['torch']``.
    """
    dt_str = dtype_name(ref_tensor if dtype is None else dtype)
    from ._hosted_launch import _is_torch_tensor

    if _is_torch_tensor(ref_tensor) and getattr(ref_tensor, "is_cuda", False):
        torch = sys.modules["torch"]
        dt_obj = getattr(torch, dt_str, None)
        if dt_obj is None:
            raise TypeError(f"sleek.ptx.alloc_like: unsupported torch dtype {dt_str!r}")
        return torch.empty(shape, dtype=dt_obj, device=ref_tensor.device)
    from ._tensor import empty as _sleek_empty

    return _sleek_empty(shape, dtype=_dtype.by_name(dt_str), device="cuda")


# ------------------------------------------------------------------------------ Target & Stream Resolution


def resolve_target(
    target: str | None = None,
    *,
    fallback: str | None = "sm_100f",
    prefer_arch_specific: bool = False,
    sm10_family: bool = False,
    device_arch_fn: Callable[[], str | None] | None = None,
) -> str | None:
    """Resolve the effective CUDA SM target string.

    Resolution priority:
      1. Explicit non-empty ``target`` argument.
      2. ``SLEEK_TARGET`` environment variable (when non-empty).
      3. Active CUDA device compute capability via ``sleek.cuda.get_device_capability()``
         (or ``device_arch_fn()`` when supplied by ``sleek.hosted``).
      4. ``fallback`` when no CUDA device is active.

    Default mapping from ``(major, minor)``:
      - ``(10, 7)`` -> ``"sm_107a"`` if ``prefer_arch_specific`` else ``"sm_107f"``
      - ``(11, 0)`` -> ``"sm_110a"`` if ``prefer_arch_specific`` else ``"sm_110f"``
      - ``(10, 3)`` -> ``"sm_103a"`` if ``prefer_arch_specific`` else ``"sm_103f"`` (``"sm_100f"`` if ``sm10_family``)
      - ``(10, 0)`` -> ``"sm_100a"`` if ``prefer_arch_specific`` else ``"sm_100f"``
      - ``(12, minor)`` -> ``f"sm_12{minor}a"``
      - ``(major, minor)`` -> ``f"sm_{major}{minor}a"``
    """
    if target is not None:
        s = str(target).strip()
        if s:
            return s
    env_target = os.environ.get("SLEEK_TARGET", "").strip()
    if env_target:
        return env_target

    major: int
    minor: int
    if device_arch_fn is not None:
        dev_arch = device_arch_fn()
        if not dev_arch:
            return fallback
        m = _SM_RE.fullmatch(str(dev_arch).strip())
        if not m:
            return fallback
        major, minor = int(m.group(1)), int(m.group(2))
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            return fallback
        try:
            from . import cuda

            major, minor = cuda.get_device_capability()
        except Exception:
            return fallback

    if major == 10 and minor == 7:
        return "sm_107a" if prefer_arch_specific else "sm_107f"
    if major == 11 and minor == 0:
        return "sm_110a" if prefer_arch_specific else "sm_110f"
    if sm10_family and major == 10:
        return "sm_100f"
    if major == 10 and minor == 3:
        return "sm_103a" if prefer_arch_specific else "sm_103f"
    if major == 10 and minor == 0:
        return "sm_100a" if prefer_arch_specific else "sm_100f"
    if major == 10:
        return f"sm_10{minor}a" if prefer_arch_specific else "sm_100f"
    if major == 12:
        return f"sm_12{minor}a"
    return f"sm_{major}{minor}a"


def ptx_version_for(target: str | None) -> str:
    """Return the minimum PTX ISA version string for ``target`` (``"9.5"`` for ``sm_107*``/``sm_110*``, else ``"8.8"``)."""
    tgt = str(target or "").strip().lower()
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def is_sm10x_target(target: str | None) -> bool:
    """Return True for datacenter Blackwell/Rubin/Thor targets (``sm_100*``, ``sm_103*``, ``sm_107*``, ``sm_110*``)."""
    return bool(target) and str(target).strip().lower().startswith(("sm_100", "sm_103", "sm_107", "sm_110"))


def supports_v8_256b(target: str | None) -> bool:
    """Return True for datacenter targets with native 256-bit ``ld/st.global.v8`` (``sm_100/103/107/110``)."""
    return is_sm10x_target(target)


def supports_clc(target: str | None = None) -> bool:
    """Return True for datacenter targets with hardware Cluster Launch Control (``sm_100/103/107/110``)."""
    return is_sm10x_target(target)


def supports_pdl(target: str | None) -> bool:
    """Return True when ``target`` supports Hopper/Blackwell Programmatic Dependent Launch (``sm_90+``)."""
    if not target:
        return False
    m = _SM_RE.fullmatch(str(target).strip().lower())
    return bool(m is not None and int(m.group(1)) >= 9)


def supports_f32x2(target: str | None) -> bool:
    """Return True when ``target`` supports Blackwell dual-issue ``.f32x2`` arithmetic (``sm_100+``)."""
    if not target:
        return False
    m = _SM_RE.fullmatch(str(target).strip().lower())
    return bool(m is not None and int(m.group(1)) >= 10)


def _probe_live_device_cap_and_sms() -> tuple[int, int, int] | None:
    """Probe active device ``(major, minor, multi_processor_count)`` without creating a primary CUDA context."""
    global _LIBCUDA_PROBE_HANDLE
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return None
    try:
        from . import memory_plan

        plan = memory_plan.active()
        if plan is not None:
            dev = plan.device
            sms = getattr(dev, "multi_processor_count", None)
            maj = getattr(dev, "major", None)
            minor = getattr(dev, "minor", None)
            if sms and int(sms) > 0 and maj is not None and minor is not None:
                return int(maj), int(minor), int(sms)
    except Exception:
        pass
    try:
        from . import cuda

        if cuda.is_initialized():
            maj, minor = cuda.get_device_capability()
            sms = int(cuda.get_device_properties().multi_processor_count)
            if sms > 0:
                return int(maj), int(minor), sms
    except Exception:
        pass
    if os.environ.get("SLEEK_FAST_NORM_NO_CUDA_PROBE") == "1":
        return None
    try:
        with _LIBCUDA_PROBE_LOCK:
            if _LIBCUDA_PROBE_HANDLE is None:
                _LIBCUDA_PROBE_HANDLE = ctypes.CDLL("libcuda.so.1")
            libcuda = _LIBCUDA_PROBE_HANDLE
        if int(libcuda.cuInit(0)) != 0:
            return None
        n_dev = ctypes.c_int(0)
        if int(libcuda.cuDeviceGetCount(ctypes.byref(n_dev))) != 0 or n_dev.value <= 0:
            return None
        ord_raw = os.environ.get("SLEEK_CUDA_DEVICE", "0").strip()
        dev_ord = int(ord_raw) if ord_raw.isdigit() else 0
        if dev_ord < 0 or dev_ord >= n_dev.value:
            dev_ord = 0
        dev = ctypes.c_int(0)
        if int(libcuda.cuDeviceGet(ctypes.byref(dev), dev_ord)) != 0:
            return None
        sms = ctypes.c_int(0)
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT=16, COMPUTE_CAPABILITY_MAJOR=75, MINOR=76
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev)) != 0 or sms.value <= 0:
            return None
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev)) != 0:
            return None
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)) != 0:
            return None
        return int(maj.value), int(minor.value), int(sms.value)
    except Exception:
        return None


def resolve_sm_count(target: str | None = None, num_sms: int | None = None) -> int:
    """Resolve SM count from explicit ``num_sms``, live CUDA hardware (when matching ``target``), or offline table.

    Offline fallbacks: ``sm_100`` -> 148, ``sm_103`` -> 160 (live B300 SXM6 AC returns its actual
    hardware SM count via CUDA when active), ``sm_107`` -> 160, ``sm_110`` -> 128, ``sm_120`` -> 70,
    ``sm_121`` -> 48, fallback -> 70.
    """
    if num_sms is not None and int(num_sms) > 0:
        return int(num_sms)
    explicit_tgt = str(target).strip().lower() if target is not None else ""
    env_tgt = os.environ.get("SLEEK_TARGET", "").strip().lower() if not explicit_tgt else ""
    eff_tgt = explicit_tgt or env_tgt

    live = _probe_live_device_cap_and_sms()
    if live is not None:
        maj, minor, live_sms = live
        live_prefix = f"sm_{maj}{minor}"
        if not eff_tgt or eff_tgt.startswith(live_prefix):
            return live_sms

    if eff_tgt:
        for prefix, default_sms in _TARGET_DEFAULT_SMS.items():
            if eff_tgt.startswith(prefix):
                return default_sms
    return 70


def _is_cuda_device(dev: Any) -> bool:
    if dev is None:
        return False
    if isinstance(dev, int) and not isinstance(dev, bool):
        return True
    if isinstance(dev, str):
        return dev.startswith("cuda")
    return getattr(dev, "type", None) == "cuda"


def _torch_current_stream_handle(device: Any = None) -> int | None:
    """Return active PyTorch CUDA stream handle for ``device`` if ``torch`` is already loaded, else ``None``."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not cuda_mod.is_available():
        return None
    if device is not None and _is_cuda_device(device):
        return int(cuda_mod.current_stream(device).cuda_stream)
    return int(cuda_mod.current_stream().cuda_stream)


def resolve_stream(ref: Any = None, stream: Any = None) -> cuda.Stream | None:
    """Normalize a stream specification into a ``sleek.cuda.Stream`` (or ``None`` for ambient Sleek stream).

    Accepts:
      - ``None``: uses Sleek's ambient current stream (returns ``None``), except when ``ref`` is a
        PyTorch CUDA tensor, Sleek is not currently capturing a graph (``_capture.depth == 0``),
        and Sleek's current stream is the legacy default stream (handle ``0``), in which case it
        inherits PyTorch's active CUDA stream for ``ref.device`` without importing ``torch``.
      - ``sleek.cuda.Stream``: returned unchanged (including handle ``0`` from ``sleek.cuda.default_stream()``).
      - ``sleek._native.Stream``: wrapped as ``sleek.cuda.Stream``.
      - ``int`` (non-bool): returns ``cuda.Stream(handle=int(stream))`` unconditionally (including ``0``,
        so explicit ``stream=0`` is distinct from ``None`` = ambient Sleek stream).
      - Any object with ``.cuda_stream`` (e.g. ``torch.cuda.Stream`` or ``torch.cuda.default_stream()``):
        extracts ``int(stream.cuda_stream)`` and returns ``cuda.Stream(handle=int(h))`` unconditionally
        (including handle ``0``).
    """
    from . import _capture, _native, cuda
    from ._hosted_launch import _is_torch_tensor

    if stream is not None:
        if isinstance(stream, cuda.Stream):
            return stream
        if isinstance(stream, _native.Stream):
            return cuda.Stream(_native_stream=stream)
        if isinstance(stream, int) and not isinstance(stream, bool):
            return cuda.Stream(handle=int(stream))
        cs = getattr(stream, "cuda_stream", None)
        if cs is not None:
            return cuda.Stream(handle=int(cs))
        raise TypeError(f"Unsupported stream type: {type(stream).__name__}")

    if (
        ref is not None
        and _capture.depth == 0
        and int(_native.current_stream_handle()) == 0
        and _is_torch_tensor(ref)
    ):
        if getattr(ref, "is_cuda", True) is False:
            return None
        dev = getattr(ref, "device", None)
        h = _torch_current_stream_handle(dev if _is_cuda_device(dev) else None)
        if h:
            return cuda.Stream(handle=int(h))
    return None


# ------------------------------------------------------------------------------ Tier-1 NativeKernel


class NativeKernel:
    """Direct PTX/cubin CUDA kernel (Tier 1) that integrates natively with ``ParameterizedGraph``."""

    def __init__(self, image: str | bytes, name: str) -> None:
        from . import _native

        self._nk = _native.NativeKernel(image, str(name))
        self.name = str(name)

    @property
    def func(self) -> int:
        return int(self._nk.func)

    def param_layout(self) -> list[tuple[int, int]]:
        """Exact ``[(offset, size), ...]`` from ``cuFuncGetParamInfo``."""
        return [(int(o), int(s)) for o, s in self._nk.param_layout()]

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        *,
        smem: int = 0,
        stream: cuda.Stream | int | Any | None = None,
        pdl: bool = False,
        cluster: tuple[int, int, int] | None = None,
    ) -> None:
        """Launch eagerly on ``stream`` (``Stream``, ``int``, foreign stream, or current stream)."""
        eff_cluster: tuple[int, int, int] | None = None
        if cluster is not None:
            if len(cluster) != 3:
                raise ValueError(f"NativeKernel.launch: cluster must be a 3-tuple (cx, cy, cz), got {cluster!r}")
            eff_cluster = (int(cluster[0]), int(cluster[1]), int(cluster[2]))
        specs: list[tuple[str, Any]] = []
        keep: list[Any] = []
        first_ref: Any = None
        for a in args:
            if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
                k, v = a
                if hasattr(v, "data_ptr"):
                    if first_ref is None:
                        first_ref = v
                    keep.append(v)
                    specs.append((k, int(v.data_ptr())))
                else:
                    specs.append((k, v))
            elif hasattr(a, "data_ptr"):
                if first_ref is None:
                    first_ref = a
                keep.append(a)
                specs.append(("u64", int(a.data_ptr())))
            elif isinstance(a, bool):
                specs.append(("i32", int(a)))
            elif isinstance(a, int):
                specs.append(("i32", int(a)))
            elif isinstance(a, float):
                specs.append(("f32", float(a)))
            elif isinstance(a, (bytes, bytearray)):
                specs.append(("bytes", bytes(a)))
            else:
                raise TypeError(f"Unsupported NativeKernel argument type: {type(a).__name__}")
        from . import _capture

        if _capture.depth:
            _capture.keep(self, *keep)
        stream_ref = first_ref
        if stream is None and len(keep) > 1:
            from ._hosted_launch import _is_torch_tensor

            if not (_is_torch_tensor(stream_ref) and getattr(stream_ref, "is_cuda", True)):
                for t in keep[1:]:
                    if _is_torch_tensor(t) and getattr(t, "is_cuda", True):
                        stream_ref = t
                        break
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        raw_s = None if eff_stream is None else eff_stream._s
        self._nk.launch(
            (int(grid[0]), int(grid[1]), int(grid[2])),
            (int(block[0]), int(block[1]), int(block[2])),
            specs,
            int(smem),
            raw_s,
            bool(pdl),
            eff_cluster,
        )

    def __repr__(self) -> str:
        return repr(self._nk)


# ------------------------------------------------------------------------------ ptxas Discovery & Compilation


def find_ptxas() -> str:
    """Locate the ``ptxas`` executable on ``PATH`` or standard CUDA installation directories."""
    found = shutil.which("ptxas")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"):
        if os.path.exists(cand):
            return cand
    raise RuntimeError("ptxas not found on PATH; CUDA toolkit required to compile PTX kernels")


def parse_ptxas_version(ptxas_bin: str | os.PathLike | None = None) -> dict[str, Any]:
    """Query and parse ``ptxas --version`` into a structured version dictionary.

    Keys:
      - ``found`` (``bool``): whether the binary was found and returned cleanly.
      - ``path`` (``str | None``): resolved binary path.
      - ``release`` (``str``): CUDA release string, e.g. ``"13.5"`` (``""`` if unknown).
      - ``build`` (``str``): build identifier after ``V``, e.g. ``"13.5.123"`` (``""`` if unknown).
      - ``tuple`` (``tuple[int, ...] | None``): parsed numeric release tuple, e.g. ``(13, 5)``.
      - ``display`` (``str``): CLI display string, e.g. ``"13.5 (V13.5.123)"``, ``"not found"``, or ``"unknown"``.
      - ``short`` (``str``): compact signature string, e.g. ``"13.5/13.5.123"`` or ``"unknown"``.
      - ``raw`` (``str``): raw stripped output of ``--version``.
    """
    path: str | None
    if ptxas_bin is None:
        try:
            path = find_ptxas()
        except RuntimeError:
            path = None
    else:
        cand = str(ptxas_bin)
        path = cand if os.path.exists(cand) else shutil.which(cand)

    if not path:
        return {
            "found": False,
            "path": None,
            "release": "",
            "build": "",
            "tuple": None,
            "display": "not found",
            "short": "unknown",
            "raw": "",
        }
    try:
        raw = subprocess.check_output([path, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return {
            "found": False,
            "path": path,
            "release": "",
            "build": "",
            "tuple": None,
            "display": "unknown",
            "short": "unknown",
            "raw": "",
        }
    m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", raw)
    if m:
        rel, bld = m.group(1), m.group(2)
        ver_tuple: tuple[int, ...] | None = tuple(int(p) for p in rel.split(".") if p.isdigit()) or None
        return {
            "found": True,
            "path": path,
            "release": rel,
            "build": bld,
            "tuple": ver_tuple,
            "display": f"{rel} (V{bld})",
            "short": f"{rel}/{bld}",
            "raw": raw,
        }
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "unknown"
    return {
        "found": True,
        "path": path,
        "release": "",
        "build": "",
        "tuple": None,
        "display": tail,
        "short": tail,
        "raw": raw,
    }


def parse_ptxas_verbose(stderr: str) -> dict[str, int]:
    """Parse ``ptxas -v`` output into exact register, stack/spill, smem, and cmem byte counts."""
    regs = 0
    stack_bytes = 0
    spill_stores = 0
    spill_loads = 0
    smem_bytes = 0
    cmem_bytes = 0
    m_reg = re.search(r"Used\s+(\d+)\s+registers", stderr)
    if m_reg:
        regs = int(m_reg.group(1))
    m_stk = re.search(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        stderr,
    )
    if m_stk:
        stack_bytes = int(m_stk.group(1))
        spill_stores = int(m_stk.group(2))
        spill_loads = int(m_stk.group(3))
    m_smem = re.search(r"(\d+)\s+bytes\s+smem", stderr)
    if m_smem:
        smem_bytes = int(m_smem.group(1))
    for m_cmem in re.finditer(r"(\d+)\s+bytes\s+cmem\[\d+\]", stderr):
        cmem_bytes += int(m_cmem.group(1))
    return {
        "regs": regs,
        "stack_bytes": stack_bytes,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "smem_bytes": smem_bytes,
        "cmem_bytes": cmem_bytes,
    }


def resolve_acf_provenance(acf_path: str | os.PathLike | None = None) -> tuple[str | None, str]:
    """Resolve an optional CompileIQ Advanced Controls File (ACF) path and its SHA-256 provenance digest."""
    raw = str(acf_path).strip() if acf_path is not None else os.environ.get("SLEEK_PTXAS_ACF", "").strip()
    if not raw:
        return None, ""
    expanded = os.path.abspath(os.path.expanduser(raw))
    if not os.path.isfile(expanded):
        raise FileNotFoundError(f"CompileIQ ACF file not found: {expanded!r}")
    with open(expanded, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return expanded, digest


def _check_spill_guard(stats: dict[str, int], *, target: str, allow_spill: bool, cached: bool = False) -> None:
    if allow_spill:
        return
    stack = int(stats.get("stack_bytes", 0))
    spill_stores = int(stats.get("spill_stores", 0))
    spill_loads = int(stats.get("spill_loads", 0))
    if stack > 0 or spill_stores > 0 or spill_loads > 0:
        prefix = "Cached Sleek PTX kernel" if cached else "Sleek PTX kernel"
        raise RuntimeError(
            f"{prefix} spilled on {target}: stack={stack} B, "
            f"spill_stores={spill_stores} B, spill_loads={spill_loads} B"
        )


_PTX_CACHE_DISABLED_VALUES = frozenset({"", "0", "off", "none", "false", "no"})


def _resolve_ptx_cubin_cache_dir() -> tuple[str, bool]:
    """Return ``(cache_dir, explicit)``; defaults to ``<SLEEK_CACHE_DIR|SLEEK_HOME|~/.cache/sleek>/ptx_cubins``."""
    if "SLEEK_PTX_CUBIN_CACHE" in os.environ:
        raw = os.environ["SLEEK_PTX_CUBIN_CACHE"].strip()
        if raw.lower() in _PTX_CACHE_DISABLED_VALUES:
            return "", True
        return os.path.abspath(os.path.expanduser(raw)), True
    base = (
        os.environ.get("SLEEK_CACHE_DIR", "").strip()
        or os.environ.get("SLEEK_HOME", "").strip()
        or os.path.expanduser("~/.cache/sleek")
    )
    return os.path.join(os.path.abspath(os.path.expanduser(base)), "ptx_cubins"), False


def _get_inproc_key_lock(cache_key: str) -> threading.Lock:
    with _CUBIN_LOCK:
        lk = _CUBIN_KEY_LOCKS.get(cache_key)
        if lk is None:
            lk = threading.Lock()
            _CUBIN_KEY_LOCKS[cache_key] = lk
        return lk


@contextlib.contextmanager
def _ptx_cache_key_lock(cache_dir: str, cache_key: str, *, strict: bool = False):
    """Acquire cross-process ``flock`` (plus intra-process lock) on ``<cache_dir>/<cache_key>.lock``."""
    inproc = _get_inproc_key_lock(cache_key)
    with inproc:
        if not cache_dir or fcntl is None:
            yield
            return
        fh = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            lock_path = os.path.join(cache_dir, f"{cache_key}.lock")
            fh = open(lock_path, "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                fh = None
            if strict:
                raise
        try:
            yield
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass


def _try_read_cubin_cache(cache_dir: str, cache_key: str) -> tuple[bytes, dict[str, int]] | None:
    """Attempt unlocked atomic read of ``<cache_key>.json`` + ``<cache_key>.cubin`` (returns ``None`` on miss/race)."""
    c_meta = os.path.join(cache_dir, f"{cache_key}.json")
    c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
    if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
        return None
    try:
        with open(c_meta, encoding="utf-8") as mf:
            stats = {str(k): int(v) for k, v in json.load(mf).items()}
        with open(c_bin, "rb") as bf:
            cubin = bf.read()
        if not cubin:
            return None
        return cubin, stats
    except (OSError, ValueError, TypeError):
        return None


def compile_ptx_to_cubin(
    ptx_src: str,
    target: str,
    *,
    allow_spill: bool = False,
    acf_path: str | os.PathLike | None = None,
    lint: bool = False,
    extra_flags: tuple[str, ...] = (),
) -> tuple[bytes, dict[str, int]]:
    """Compile PTX to cubin via ``ptxas -v`` with ``0 B`` spill enforcement, caching, and ACF provenance.

    Honors:
      - Thread-safe in-memory cubin cache (when ``SLEEK_PTX_OFFLINE`` is unset).
      - Persistent on-disk cubin cache with per-key ``flock`` + atomic replace (defaults to
        ``<SLEEK_CACHE_DIR|SLEEK_HOME|~/.cache/sleek>/ptx_cubins`` when ``SLEEK_PTX_CUBIN_CACHE``
        is unset; set ``SLEEK_PTX_CUBIN_CACHE=off`` or ``""`` to disable).
      - ``SLEEK_PTX_OFFLINE=1`` to forbid live ``ptxas`` invocation on disk-cache misses.
      - Optional CompileIQ Advanced Controls Files via ``acf_path`` or ``SLEEK_PTXAS_ACF`` (folding
        the ACF SHA-256 into both in-memory and disk cache keys).
      - ``lint=True`` to run ``sleek_ptx.lint_text`` / ``verdict`` before returning.
    """
    if lint:
        import sleek_ptx

        reports = sleek_ptx.lint_text(ptx_src)
        verdict = sleek_ptx.verdict(reports)
        if verdict not in ("pass", "vacuous"):
            why = sleek_ptx.reasons(reports)
            raise RuntimeError(f"Sleek PTX kernel failed fence_lint ({verdict!r}): {why}")

    eff_flags = tuple(str(f) for f in extra_flags)
    eff_acf, acf_sha = resolve_acf_provenance(acf_path)
    cache_dir, explicit_cache = _resolve_ptx_cubin_cache_dir()
    offline = os.environ.get("SLEEK_PTX_OFFLINE") == "1"

    # Keep exact hash payload format when extra_flags is empty for backward compatibility with existing caches.
    parts: list[str] = [str(target)]
    if acf_sha:
        parts.append(acf_sha)
    if eff_flags:
        parts.append("\x1f".join(eff_flags))
    parts.append(ptx_src)
    cache_key = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:24]

    if offline:
        if cache_dir:
            disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
            if disk_hit is not None:
                cubin_disk, stats_disk = disk_hit
                _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
                return cubin_disk, stats_disk
        raise RuntimeError(
            f"SLEEK_PTX_OFFLINE=1: precompiled PTX cubin not found for target={target!r} "
            f"(key={cache_key if cache_dir else 'no-cache-dir'}, cache_dir={cache_dir!r})"
        )

    mem_key = (str(target), acf_sha, eff_flags, ptx_src)
    with _CUBIN_LOCK:
        hit = _CUBIN_MEM_CACHE.get(mem_key)
    if hit is not None:
        cubin_cached, stats_cached = hit
        _check_spill_guard(stats_cached, target=target, allow_spill=allow_spill, cached=True)
        if cache_dir:
            c_meta = os.path.join(cache_dir, f"{cache_key}.json")
            c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
            if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                with _ptx_cache_key_lock(cache_dir, cache_key, strict=explicit_cache):
                    if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                        _write_cubin_cache(cache_dir, cache_key, cubin_cached, stats_cached, strict=explicit_cache)
        return cubin_cached, dict(stats_cached)

    if cache_dir:
        disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
        if disk_hit is not None:
            cubin_disk, stats_disk = disk_hit
            _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
            with _CUBIN_LOCK:
                _CUBIN_MEM_CACHE[mem_key] = (cubin_disk, dict(stats_disk))
            return cubin_disk, stats_disk

    with _ptx_cache_key_lock(cache_dir, cache_key, strict=explicit_cache):
        with _CUBIN_LOCK:
            hit = _CUBIN_MEM_CACHE.get(mem_key)
        if hit is not None:
            cubin_cached, stats_cached = hit
            _check_spill_guard(stats_cached, target=target, allow_spill=allow_spill, cached=True)
            if cache_dir:
                c_meta = os.path.join(cache_dir, f"{cache_key}.json")
                c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
                if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                    _write_cubin_cache(cache_dir, cache_key, cubin_cached, stats_cached, strict=explicit_cache)
            return cubin_cached, dict(stats_cached)

        if cache_dir:
            disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
            if disk_hit is not None:
                cubin_disk, stats_disk = disk_hit
                _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
                with _CUBIN_LOCK:
                    _CUBIN_MEM_CACHE[mem_key] = (cubin_disk, dict(stats_disk))
                return cubin_disk, stats_disk

        ptxas = find_ptxas()
        with tempfile.TemporaryDirectory(prefix="sleek_ptx_") as td:
            ptx_path = os.path.join(td, "k.ptx")
            cubin_path = os.path.join(td, "k.cubin")
            with open(ptx_path, "w", encoding="utf-8") as f:
                f.write(ptx_src)
            cmd = [ptxas, "-v", "-O3", f"-arch={target}"]
            if eff_acf is not None:
                cmd.append(f"--apply-controls={eff_acf}")
            cmd.extend(eff_flags)
            cmd.extend([ptx_path, "-o", cubin_path])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ptxas failed for target {target!r}:\n{proc.stderr}\n{proc.stdout}")
            out_txt = proc.stderr + "\n" + proc.stdout
            stats = parse_ptxas_verbose(out_txt)
            _check_spill_guard(stats, target=target, allow_spill=allow_spill, cached=False)
            with open(cubin_path, "rb") as f:
                cubin = f.read()

        if cache_dir:
            _write_cubin_cache(cache_dir, cache_key, cubin, stats, strict=explicit_cache)
        with _CUBIN_LOCK:
            _CUBIN_MEM_CACHE[mem_key] = (cubin, dict(stats))
        return cubin, dict(stats)


def _write_cubin_cache(
    cache_dir: str,
    cache_key: str,
    cubin: bytes,
    stats: dict[str, int],
    *,
    strict: bool = True,
) -> None:
    tmp_b = ""
    tmp_m = ""
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f".tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_b = os.path.join(cache_dir, f"{cache_key}.cubin{tag}")
        tmp_m = os.path.join(cache_dir, f"{cache_key}.json{tag}")
        with open(tmp_b, "wb") as bf:
            bf.write(cubin)
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(stats, mf, sort_keys=True)
        # Publish cubin BEFORE metadata json so unlocked readers seeing json always see complete cubin.
        os.replace(tmp_b, os.path.join(cache_dir, f"{cache_key}.cubin"))
        tmp_b = ""
        os.replace(tmp_m, os.path.join(cache_dir, f"{cache_key}.json"))
        tmp_m = ""
    except OSError:
        for p in (tmp_b, tmp_m):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        if strict:
            raise


@dataclass(frozen=True)
class CompilePtxSpec:
    """Normalized compilation request accepted by ``compile_ptx_batch``."""

    ptx_src: str
    target: str
    allow_spill: bool = False
    acf_path: str | os.PathLike | None = None
    lint: bool = False
    extra_flags: tuple[str, ...] = ()


def _looks_like_arch(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return bool(_SM_RE.fullmatch(s) or s.startswith(("sm_", "compute_")))


def _normalize_ptx_spec(item: Any) -> CompilePtxSpec:
    if isinstance(item, CompilePtxSpec):
        return CompilePtxSpec(
            ptx_src=str(item.ptx_src),
            target=str(item.target),
            allow_spill=bool(item.allow_spill),
            acf_path=item.acf_path,
            lint=bool(item.lint),
            extra_flags=tuple(str(f) for f in item.extra_flags),
        )
    if isinstance(item, Mapping):
        ptx_src = item.get("ptx_src", item.get("ptx"))
        target = item.get("target", item.get("arch"))
        if ptx_src is None or target is None:
            raise ValueError(f"compile_ptx_batch dict spec requires 'ptx_src'/'ptx' and 'target'/'arch', got {list(item)}")
        return CompilePtxSpec(
            ptx_src=str(ptx_src),
            target=str(target),
            allow_spill=bool(item.get("allow_spill", False)),
            acf_path=item.get("acf_path"),
            lint=bool(item.get("lint", False)),
            extra_flags=tuple(str(f) for f in (item.get("extra_flags") or ())),
        )
    if isinstance(item, (tuple, list)):
        n = len(item)
        if n < 2:
            raise ValueError(f"compile_ptx_batch tuple spec requires at least 2 elements, got {n}")
        if n == 2:
            return CompilePtxSpec(ptx_src=str(item[0]), target=str(item[1]))
        if n == 3:
            a, b, c = item
            if isinstance(c, Mapping):
                return _normalize_ptx_spec({"ptx_src": a, "target": b, **c})
            if isinstance(c, bool):
                return CompilePtxSpec(ptx_src=str(a), target=str(b), allow_spill=c)
            if _looks_like_arch(c):
                # (ptx_src, entry, arch)
                return CompilePtxSpec(ptx_src=str(a), target=str(c))
            if _looks_like_arch(b):
                return CompilePtxSpec(ptx_src=str(a), target=str(b), allow_spill=bool(c))
            return CompilePtxSpec(ptx_src=str(a), target=str(c))
        # n >= 4
        if _looks_like_arch(item[2]):
            # (ptx_src, entry, arch, allow_spill_or_kwargs[, ...])
            ptx_src, _entry, arch = str(item[0]), item[1], str(item[2])
            if isinstance(item[3], Mapping):
                return _normalize_ptx_spec({"ptx_src": ptx_src, "target": arch, **item[3]})
            allow_spill = bool(item[3])
            lint = bool(item[4]) if n >= 5 and isinstance(item[4], bool) else False
            acf_path = item[4] if n >= 5 and not isinstance(item[4], bool) else (item[5] if n >= 6 and not isinstance(item[5], (tuple, list)) else None)
            extra_flags: tuple[str, ...] = ()
            if n >= 6 and isinstance(item[5], (tuple, list)):
                extra_flags = tuple(str(f) for f in item[5])
            elif n >= 7 and isinstance(item[6], (tuple, list)):
                extra_flags = tuple(str(f) for f in item[6])
            return CompilePtxSpec(
                ptx_src=ptx_src,
                target=arch,
                allow_spill=allow_spill,
                acf_path=acf_path,
                lint=lint,
                extra_flags=extra_flags,
            )
        # (ptx_src, target, allow_spill, acf_path[, lint[, extra_flags]])
        return CompilePtxSpec(
            ptx_src=str(item[0]),
            target=str(item[1]),
            allow_spill=bool(item[2]),
            acf_path=item[3],
            lint=bool(item[4]) if n >= 5 else False,
            extra_flags=tuple(str(f) for f in (item[5] or ())) if n >= 6 else (),
        )
    raise TypeError(f"compile_ptx_batch: unsupported spec type {type(item).__name__}")


def compile_ptx_batch(
    specs: Iterable[CompilePtxSpec | Mapping[str, Any] | tuple[Any, ...]],
    *,
    max_workers: int | None = None,
) -> list[tuple[bytes, dict[str, int]]]:
    """Compile multiple PTX specs in parallel across CPU threads with deduplication and order preservation.

    Each element of ``specs`` may be a ``CompilePtxSpec``, a mapping of ``compile_ptx_to_cubin``
    kwargs (accepting ``ptx_src``/``ptx`` and ``target``/``arch``), or a tuple such as
    ``(ptx_src, target)`` or ``(ptx_src, entry, arch[, ...])``.
    """
    norm_specs = [_normalize_ptx_spec(s) for s in specs]
    if not norm_specs:
        return []

    unique_specs: list[CompilePtxSpec] = []
    key_to_uidx: dict[tuple[Any, ...], int] = {}
    orig_to_uidx: list[int] = []
    for sp in norm_specs:
        acf_key = str(sp.acf_path) if sp.acf_path is not None else ""
        k = (sp.target, acf_key, sp.extra_flags, sp.ptx_src, sp.allow_spill, sp.lint)
        uidx = key_to_uidx.get(k)
        if uidx is None:
            uidx = len(unique_specs)
            key_to_uidx[k] = uidx
            unique_specs.append(sp)
        orig_to_uidx.append(uidx)

    def _run_one(sp: CompilePtxSpec) -> tuple[bytes, dict[str, int]]:
        return compile_ptx_to_cubin(
            sp.ptx_src,
            sp.target,
            allow_spill=sp.allow_spill,
            acf_path=sp.acf_path,
            lint=sp.lint,
            extra_flags=sp.extra_flags,
        )

    workers = _cpu_budget.max_workers(max_workers)
    if len(unique_specs) <= 1 or workers <= 1:
        unique_results = [_run_one(sp) for sp in unique_specs]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(unique_specs))) as pool:
            futs = [pool.submit(_run_one, sp) for sp in unique_specs]
            unique_results = [f.result() for f in futs]

    return [(unique_results[u][0], dict(unique_results[u][1])) for u in orig_to_uidx]


def get_native_kernel(
    namespace: str,
    key: tuple[Any, ...],
    kernel_name: str,
    cubin_or_fn: bytes | str | Callable[[], bytes | str],
) -> NativeKernel:
    """Thread-safe process cache for loaded ``NativeKernel`` objects keyed by ``(namespace, key)``.

    ``cubin_or_fn`` may be raw cubin ``bytes`` / PTX ``str``, or a zero-argument callable producing
    them lazily on a cache miss.
    """
    full_key = (str(namespace), tuple(key))
    nk = _NATIVE_KERNEL_CACHE.get(full_key)
    if nk is not None:
        return nk
    with _NATIVE_KERNEL_LOCK:
        nk = _NATIVE_KERNEL_CACHE.get(full_key)
        if nk is not None:
            return nk
        image = cubin_or_fn() if callable(cubin_or_fn) else cubin_or_fn
        nk = NativeKernel(image, kernel_name)
        _NATIVE_KERNEL_CACHE[full_key] = nk
        return nk


# ------------------------------------------------------------------------------ Shared PTX Emitter Helpers


def f32_hex(val: float) -> str:
    """Exact IEEE-754 single-precision hex literal for PTX (``0fXXXXXXXX``)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


_LOG2E_HEX = f32_hex(1.4426950408889634)
_LN2_HEX = f32_hex(0.6931471805599453)
_ONE_HEX = "0f3F800000"
_POS_20_HEX = "0f41A00000"
_POS_60_HEX = "0f42700000"
_NEG_60_HEX = "0fC2700000"


def ptx_header_lines(target: str) -> list[str]:
    """Return standard 64-bit PTX module header lines (``.version``, ``.target``, ``.address_size 64``, blank)."""
    tgt = str(target).strip()
    return [
        f".version {ptx_version_for(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
    ]


def pdl_tag(pdl: bool) -> str:
    """Return kernel symbol suffix ``""`` when PDL is enabled or ``"_nopdl"`` when disabled."""
    return "" if pdl else "_nopdl"


def emit_pdl_wait(pdl: bool, *, indent: str = "    ") -> list[str]:
    """Emit ``griddepcontrol.wait;`` when ``pdl`` is True, else an empty list."""
    return [f"{indent}griddepcontrol.wait;"] if pdl else []


def emit_pdl_launch(pdl: bool, *, indent: str = "    ") -> list[str]:
    """Emit ``griddepcontrol.launch_dependents;`` when ``pdl`` is True, else an empty list."""
    return [f"{indent}griddepcontrol.launch_dependents;"] if pdl else []


def ld_global_v4_op(target: str | None, *, nc: bool = False) -> str:
    """Return 128-bit global load opcode (with ``L2::256B`` prefetch on SM10x, optional ``.nc``)."""
    nc_mod = ".nc" if nc else ""
    l2_mod = ".L2::256B" if supports_v8_256b(target) else ""
    return f"ld.global{nc_mod}{l2_mod}.v4.b32"


def ld_global_v2_op(target: str | None, *, nc: bool = False) -> str:
    """Return 64-bit global load opcode (with ``L2::256B`` prefetch on SM10x, optional ``.nc``)."""
    nc_mod = ".nc" if nc else ""
    l2_mod = ".L2::256B" if supports_v8_256b(target) else ""
    return f"ld.global{nc_mod}{l2_mod}.v2.b32"


def emit_sigmoid_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``sigmoid(x) = 1 / (1 + exp(-clamp(x, -60, 60)))``."""
    return [
        f"{indent}max.f32 {tmp}, {x}, {_NEG_60_HEX};",
        f"{indent}min.f32 {tmp}, {tmp}, {_POS_60_HEX};",
        f"{indent}neg.f32 {tmp}, {tmp};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LOG2E_HEX};",
        f"{indent}ex2.approx.f32 {tmp}, {tmp};",
        f"{indent}add.f32 {tmp}, {tmp}, {_ONE_HEX};",
        f"{indent}rcp.rn.f32 {dst}, {tmp};",
    ]


def emit_silu_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``silu(x) = x * sigmoid(x)`` (``tmp`` must be distinct from ``x``)."""
    lines = emit_sigmoid_f32(tmp, x, tmp, indent=indent)
    lines.append(f"{indent}mul.f32 {dst}, {x}, {tmp};")
    return lines


def emit_softplus_f32(
    dst: str,
    x: str,
    tmp: str = "%f_t",
    p_hi: str = "%p_hi",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit numerically stable FP32 ``softplus(x) = x > 20 ? x : ln(1 + exp(max(x, -60)))``."""
    return [
        f"{indent}setp.gt.f32 {p_hi}, {x}, {_POS_20_HEX};",
        f"{indent}min.f32 {tmp}, {x}, {_POS_20_HEX};",
        f"{indent}max.f32 {tmp}, {tmp}, {_NEG_60_HEX};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LOG2E_HEX};",
        f"{indent}ex2.approx.f32 {tmp}, {tmp};",
        f"{indent}add.f32 {tmp}, {tmp}, {_ONE_HEX};",
        f"{indent}lg2.approx.f32 {tmp}, {tmp};",
        f"{indent}mul.f32 {tmp}, {tmp}, {_LN2_HEX};",
        f"{indent}selp.f32 {dst}, {x}, {tmp}, {p_hi};",
    ]


def emit_bf16_v4_unpack(
    r_prefix: str,
    f_prefix: str,
    f_off: int = 0,
    *,
    lo_reg: str = "%r_lo",
    hi_reg: str = "%r_hi",
    indent: str = "    ",
) -> list[str]:
    """Unpack 4 ``b32`` BF16x2 regs ``{r_prefix}0..3`` into 8 FP32 regs ``{f_prefix}{f_off..f_off+7}``."""
    out: list[str] = []
    for j in range(4):
        out.extend(
            [
                f"{indent}shl.b32 {lo_reg}, {r_prefix}{j}, 16;",
                f"{indent}and.b32 {hi_reg}, {r_prefix}{j}, 0xFFFF0000;",
                f"{indent}mov.b32 {f_prefix}{f_off + 2 * j}, {lo_reg};",
                f"{indent}mov.b32 {f_prefix}{f_off + 2 * j + 1}, {hi_reg};",
            ]
        )
    return out


def emit_ld_elem(
    dt: str,
    dst_f32: str,
    ptr_u64: str,
    h_reg: str = "%h0",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a global scalar load converting ``bfloat16``/``float16``/``float32`` to FP32 ``dst_f32``."""
    norm = str(dt).strip().lower()
    if norm in ("bfloat16", "bf16"):
        return [
            f"{indent}ld.global.u16 {h_reg}, [{ptr_u64}];",
            f"{indent}cvt.f32.bf16 {dst_f32}, {h_reg};",
        ]
    if norm in ("float16", "f16"):
        return [
            f"{indent}ld.global.u16 {h_reg}, [{ptr_u64}];",
            f"{indent}cvt.f32.f16 {dst_f32}, {h_reg};",
        ]
    if norm in ("float32", "f32"):
        return [f"{indent}ld.global.f32 {dst_f32}, [{ptr_u64}];"]
    raise ValueError(f"Unsupported PTX element dtype: {dt!r}")


def emit_st_elem(
    dt: str,
    src_f32: str,
    ptr_u64: str,
    h_reg: str = "%h0",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a global scalar store converting FP32 ``src_f32`` to ``bfloat16``/``float16``/``float32``."""
    norm = str(dt).strip().lower()
    if norm in ("bfloat16", "bf16"):
        return [
            f"{indent}cvt.rn.bf16.f32 {h_reg}, {src_f32};",
            f"{indent}st.global.u16 [{ptr_u64}], {h_reg};",
        ]
    if norm in ("float16", "f16"):
        return [
            f"{indent}cvt.rn.f16.f32 {h_reg}, {src_f32};",
            f"{indent}st.global.u16 [{ptr_u64}], {h_reg};",
        ]
    if norm in ("float32", "f32"):
        return [f"{indent}st.global.f32 [{ptr_u64}], {src_f32};"]
    raise ValueError(f"Unsupported PTX element dtype: {dt!r}")


def emit_warp_reduce_sum(
    val_reg: str,
    tmp_reg: str = "%sh",
    *,
    indent: str = "    ",
) -> list[str]:
    """Emit a 32-lane butterfly warp sum reduction into ``val_reg`` (all lanes hold the warp sum)."""
    lines: list[str] = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"{indent}shfl.sync.bfly.b32 {tmp_reg}, {val_reg}, {off}, 31, 0xffffffff;")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_reg};")
    return lines


def _emit_cta_reduce_sum(
    num_warps: int,
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str,
    warp_reg: str,
    tmp_f32: str,
    tmp_u64: str,
    ptr_u64: str,
    pred_reg: str,
    label: str,
    indent: str,
) -> list[str]:
    lines = emit_warp_reduce_sum(val_reg, tmp_f32, indent=indent)
    lines.extend(
        [
            f"{indent}setp.eq.u32 {pred_reg}, {lane_reg}, 0;",
            f"{indent}@!{pred_reg} bra {label};",
            f"{indent}mul.wide.u32 {tmp_u64}, {warp_reg}, 4;",
            f"{indent}mov.u64 {ptr_u64}, {smem_sym};",
            f"{indent}add.u64 {ptr_u64}, {ptr_u64}, {tmp_u64};",
            f"{indent}st.shared.f32 [{ptr_u64}], {val_reg};",
            f"{label}:",
            f"{indent}bar.sync 0;",
            f"{indent}ld.shared.f32 {val_reg}, [{smem_sym}+0];",
        ]
    )
    for w_i in range(1, num_warps):
        lines.append(f"{indent}ld.shared.f32 {tmp_f32}, [{smem_sym}+{w_i * 4}];")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_f32};")
    return lines


def emit_cta_reduce_sum_128(
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str = "%lane",
    warp_reg: str = "%warp",
    tmp_f32: str = "%sh",
    tmp_u64: str = "%tmp_rd0",
    ptr_u64: str = "%p_off",
    pred_reg: str = "%p_l0",
    label: str = "AFTER_CTA_RED128_ST",
    indent: str = "    ",
) -> list[str]:
    """Emit a bit-deterministic 128-thread (4-warp) CTA FP32 sum reduction using ``smem_sym[4]``.

    Every thread in the CTA exits with the identical sum in ``val_reg`` (accumulated in fixed
    warp order ``0..3``). Requires ``.shared .align 4 .f32 {smem_sym}[4];``.
    """
    return _emit_cta_reduce_sum(
        4,
        val_reg,
        smem_sym,
        lane_reg=lane_reg,
        warp_reg=warp_reg,
        tmp_f32=tmp_f32,
        tmp_u64=tmp_u64,
        ptr_u64=ptr_u64,
        pred_reg=pred_reg,
        label=label,
        indent=indent,
    )


def emit_cta_reduce_sum_256(
    val_reg: str,
    smem_sym: str,
    *,
    lane_reg: str = "%lane",
    warp_reg: str = "%warp",
    tmp_f32: str = "%sh",
    tmp_u64: str = "%tmp_rd0",
    ptr_u64: str = "%p_off",
    pred_reg: str = "%p_l0",
    label: str = "AFTER_CTA_RED_ST",
    indent: str = "    ",
) -> list[str]:
    """Emit a bit-deterministic 256-thread (8-warp) CTA FP32 sum reduction using ``smem_sym[8]``.

    Every thread in the CTA exits with the identical sum in ``val_reg`` (accumulated in fixed
    warp order ``0..7``). Requires ``.shared .align 4 .f32 {smem_sym}[8];``.
    """
    return _emit_cta_reduce_sum(
        8,
        val_reg,
        smem_sym,
        lane_reg=lane_reg,
        warp_reg=warp_reg,
        tmp_f32=tmp_f32,
        tmp_u64=tmp_u64,
        ptr_u64=ptr_u64,
        pred_reg=pred_reg,
        label=label,
        indent=indent,
    )


# ---------------------------------------------------------------------------
# Cached 128-byte CUDA CUtensorMap TMA descriptor encoders (zero torch/cuda-python)
# ---------------------------------------------------------------------------

# Official CUDA 13.5 CUtensorMap enums from /usr/local/cuda/include/cuda.h
_CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
_CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = 7
_CU_TENSOR_MAP_INTERLEAVE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_32B = 1
_CU_TENSOR_MAP_SWIZZLE_64B = 2
_CU_TENSOR_MAP_SWIZZLE_128B = 3
_CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0

_TMA_SWIZZLE_MAP: dict[str, tuple[int, int]] = {
    "none": (_CU_TENSOR_MAP_SWIZZLE_NONE, 256),
    "32b": (_CU_TENSOR_MAP_SWIZZLE_32B, 32),
    "64b": (_CU_TENSOR_MAP_SWIZZLE_64B, 64),
    "128b": (_CU_TENSOR_MAP_SWIZZLE_128B, 128),
}
_U8_COMPAT_DTYPES = ("uint8", "float8_e4m3fn", "float8_e5m2", "int8")

_LIBCUDA_TMAP_LOCK = threading.RLock()
_ENCODE_TILED_FN: Any = None
_TMAP_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_TMAP_CACHE_MAX = 512


def _tma_device_ordinal(t: Any) -> int:
    dev = getattr(t, "device", None)
    idx = getattr(dev, "index", None)
    if idx is not None:
        return int(idx)
    from . import cuda

    return int(cuda.current_device())


def _get_cu_tensor_map_encode_tiled() -> Any:
    global _ENCODE_TILED_FN
    if _ENCODE_TILED_FN is not None:
        return _ENCODE_TILED_FN
    with _LIBCUDA_TMAP_LOCK:
        if _ENCODE_TILED_FN is not None:
            return _ENCODE_TILED_FN
        libcuda = ctypes.CDLL("libcuda.so.1")
        fn = libcuda.cuTensorMapEncodeTiled
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
        _ENCODE_TILED_FN = fn
        return fn


def _parse_tma_swizzle(swizzle: str, inner_box_bytes: int, fn_name: str) -> int:
    key = str(swizzle).strip().lower()
    entry = _TMA_SWIZZLE_MAP.get(key)
    if entry is None:
        raise ValueError(f"{fn_name}: unsupported swizzle {swizzle!r} (expected one of {sorted(_TMA_SWIZZLE_MAP)})")
    code, max_inner = entry
    if inner_box_bytes > max_inner:
        raise ValueError(
            f"{fn_name}: inner box size {inner_box_bytes} B exceeds swizzle={key!r} span {max_inner} B"
        )
    return code


def _pin_tma_tensor(tensor: Any) -> None:
    """Pin the backing tensor of an encoded TMA descriptor while CUDA Graph capture is active."""
    from . import _capture

    if _capture.depth:
        _capture.keep(tensor)


def encode_tma_2d_f32(
    dst: Any,
    *,
    box_m: int = 8,
    box_n: int = 128,
    rows: int | None = None,
    cols: int | None = None,
) -> bytes:
    """Encode and cache a 128-byte 2-D ``CUtensorMap`` for FP32 tensor ``dst`` via ``cuTensorMapEncodeTiled``."""
    if not getattr(dst, "is_cuda", False):
        raise TypeError("encode_tma_2d_f32: dst must live on CUDA")
    if dtype_name(dst) != "float32":
        raise TypeError(f"encode_tma_2d_f32: dst must be float32, got {dtype_name(dst)}")
    if hasattr(dst, "is_contiguous") and not dst.is_contiguous():
        raise ValueError("encode_tma_2d_f32: dst must be contiguous")
    if rows is None or cols is None:
        if len(dst.shape) == 2:
            inferred_rows, inferred_cols = int(dst.shape[0]), int(dst.shape[1])
        elif len(dst.shape) == 1:
            inferred_rows, inferred_cols = 1, int(dst.shape[0])
        else:
            raise ValueError(f"encode_tma_2d_f32 expects 1-D or 2-D tensor, got {tuple(dst.shape)}")
        if rows is None:
            rows = inferred_rows
        if cols is None:
            cols = inferred_cols
    M, N = int(rows), int(cols)
    bm, bn = int(box_m), int(box_n)
    if M <= 0 or N <= 0 or (N % 4) != 0:
        raise ValueError(f"encode_tma_2d_f32 requires M >= 1 and N > 0 divisible by 4 (16B stride), got {(M, N)}")
    if bm <= 0 or bn <= 0 or bm > 256 or bn > 256 or (bn % 4) != 0:
        raise ValueError(f"encode_tma_2d_f32 invalid box dims: box_m={bm}, box_n={bn}")

    ptr = int(dst.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_2d_f32: dst data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(dst)
    key = (dev_ord, ptr, M, N, bm, bn)
    with _LIBCUDA_TMAP_LOCK:
        hit = _TMAP_CACHE.get(key)
        if hit is not None:
            _TMAP_CACHE.move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(dst)
        return hit

    fn = _get_cu_tensor_map_encode_tiled()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63  # CUtensorMap requires 64-byte alignment
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 2)(N, M)
    global_strides = (ctypes.c_uint64 * 1)(N * 4)
    box_dim = (ctypes.c_uint32 * 2)(bn, bm)
    elem_strides = (ctypes.c_uint32 * 2)(1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
            2,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            _CU_TENSOR_MAP_SWIZZLE_NONE,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled failed with CUresult={rc} for shape={(M, N)}, box={(bm, bn)}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _TMAP_CACHE[key] = desc
        if len(_TMAP_CACHE) > _TMAP_CACHE_MAX:
            _TMAP_CACHE.popitem(last=False)
    _pin_tma_tensor(dst)
    return desc


def encode_tma_2d_u8(
    tensor: Any,
    *,
    box_m: int,
    box_n: int,
    rows: int | None = None,
    cols: int | None = None,
    swizzle: str = "128b",
) -> bytes:
    """Encode and cache a 128-byte 2-D ``CUtensorMap`` for 1-byte FP8/uint8 tensors via ``cuTensorMapEncodeTiled``."""
    if not getattr(tensor, "is_cuda", False):
        raise TypeError("encode_tma_2d_u8: tensor must live on CUDA")
    dt = dtype_name(tensor)
    if dt not in _U8_COMPAT_DTYPES:
        raise TypeError(f"encode_tma_2d_u8: tensor must be 1-byte FP8/u8 ({_U8_COMPAT_DTYPES}), got {dt}")
    if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
        raise ValueError("encode_tma_2d_u8: tensor must be contiguous")
    if rows is None or cols is None:
        if len(tensor.shape) == 2:
            inferred_rows, inferred_cols = int(tensor.shape[0]), int(tensor.shape[1])
        elif len(tensor.shape) == 1:
            inferred_rows, inferred_cols = 1, int(tensor.shape[0])
        else:
            raise ValueError(f"encode_tma_2d_u8 expects 1-D or 2-D tensor, got {tuple(tensor.shape)}")
        if rows is None:
            rows = inferred_rows
        if cols is None:
            cols = inferred_cols
    M, N = int(rows), int(cols)
    bm, bn = int(box_m), int(box_n)
    if M <= 0 or N <= 0 or (N % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8 requires M >= 1 and N > 0 divisible by 16 (16B stride), got {(M, N)}")
    if bm <= 0 or bn <= 0 or bm > 256 or bn > 256 or (bn % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8 invalid box dims: box_m={bm}, box_n={bn}")
    swz_code = _parse_tma_swizzle(swizzle, bn, "encode_tma_2d_u8")

    ptr = int(tensor.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_2d_u8: tensor data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(tensor)
    key = ("2d_u8", dev_ord, ptr, M, N, bm, bn, swz_code)
    with _LIBCUDA_TMAP_LOCK:
        hit = _TMAP_CACHE.get(key)
        if hit is not None:
            _TMAP_CACHE.move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(tensor)
        return hit

    fn = _get_cu_tensor_map_encode_tiled()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 2)(N, M)
    global_strides = (ctypes.c_uint64 * 1)(N)
    box_dim = (ctypes.c_uint32 * 2)(bn, bm)
    elem_strides = (ctypes.c_uint32 * 2)(1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            swz_code,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled(2d_u8) failed with CUresult={rc} for shape={(M, N)}, "
            f"box={(bm, bn)}, swizzle={swizzle!r}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _TMAP_CACHE[key] = desc
        if len(_TMAP_CACHE) > _TMAP_CACHE_MAX:
            _TMAP_CACHE.popitem(last=False)
    _pin_tma_tensor(tensor)
    return desc


def encode_tma_3d_u8(
    tensor: Any,
    *,
    box_d0: int,
    box_d1: int,
    box_d2: int = 1,
    swizzle: str = "128b",
) -> bytes:
    """Encode and cache a 128-byte 3-D ``CUtensorMap`` for C-contiguous ``[D2, D1, D0]`` 1-byte FP8/uint8 tensors."""
    if not getattr(tensor, "is_cuda", False):
        raise TypeError("encode_tma_3d_u8: tensor must live on CUDA")
    dt = dtype_name(tensor)
    if dt not in _U8_COMPAT_DTYPES:
        raise TypeError(f"encode_tma_3d_u8: tensor must be 1-byte FP8/u8 ({_U8_COMPAT_DTYPES}), got {dt}")
    if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
        raise ValueError("encode_tma_3d_u8: tensor must be contiguous")
    if len(tensor.shape) != 3:
        raise ValueError(f"encode_tma_3d_u8 expects 3-D tensor [D2, D1, D0], got {tuple(tensor.shape)}")
    d2, d1, d0 = (int(v) for v in tensor.shape)
    bd0, bd1, bd2 = int(box_d0), int(box_d1), int(box_d2)
    if d2 <= 0 or d1 <= 0 or d0 <= 0 or (d0 % 16) != 0:
        raise ValueError(
            f"encode_tma_3d_u8 requires positive dims with d0 divisible by 16 (16B stride), got {(d2, d1, d0)}"
        )
    if bd0 <= 0 or bd1 <= 0 or bd2 <= 0 or bd0 > 256 or bd1 > 256 or bd2 > 256 or (bd0 % 16) != 0:
        raise ValueError(f"encode_tma_3d_u8 invalid box dims: box=({bd0}, {bd1}, {bd2})")
    swz_code = _parse_tma_swizzle(swizzle, bd0, "encode_tma_3d_u8")

    ptr = int(tensor.data_ptr())
    if (ptr % 16) != 0:
        raise ValueError(f"encode_tma_3d_u8: tensor data_ptr {ptr:#x} must be 16-byte aligned")

    dev_ord = _tma_device_ordinal(tensor)
    key = ("3d_u8", dev_ord, ptr, d2, d1, d0, bd0, bd1, bd2, swz_code)
    with _LIBCUDA_TMAP_LOCK:
        hit = _TMAP_CACHE.get(key)
        if hit is not None:
            _TMAP_CACHE.move_to_end(key)
    if hit is not None:
        _pin_tma_tensor(tensor)
        return hit

    fn = _get_cu_tensor_map_encode_tiled()
    raw = (ctypes.c_ubyte * 192)()
    base_addr = ctypes.addressof(raw)
    off = (-base_addr) & 63
    tmap_ptr = ctypes.c_void_p(base_addr + off)

    global_dim = (ctypes.c_uint64 * 3)(d0, d1, d2)
    global_strides = (ctypes.c_uint64 * 2)(d0, d0 * d1)
    box_dim = (ctypes.c_uint32 * 3)(bd0, bd1, bd2)
    elem_strides = (ctypes.c_uint32 * 3)(1, 1, 1)

    rc = int(
        fn(
            tmap_ptr,
            _CU_TENSOR_MAP_DATA_TYPE_UINT8,
            3,
            ctypes.c_void_p(ptr),
            global_dim,
            global_strides,
            box_dim,
            elem_strides,
            _CU_TENSOR_MAP_INTERLEAVE_NONE,
            swz_code,
            _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"cuTensorMapEncodeTiled(3d_u8) failed with CUresult={rc} for shape={(d2, d1, d0)}, "
            f"box=({bd0}, {bd1}, {bd2}), swizzle={swizzle!r}, ptr={ptr:#x}"
        )
    desc = bytes(raw[off : off + 128])
    with _LIBCUDA_TMAP_LOCK:
        _TMAP_CACHE[key] = desc
        if len(_TMAP_CACHE) > _TMAP_CACHE_MAX:
            _TMAP_CACHE.popitem(last=False)
    _pin_tma_tensor(tensor)
    return desc
