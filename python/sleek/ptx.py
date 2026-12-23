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
  - Reusable PTX 8.8+ codegen snippets (``f32_hex``, ``emit_ld_elem``, ``emit_st_elem``,
    ``emit_warp_reduce_sum``, ``emit_cta_reduce_sum_256``).
"""
from __future__ import annotations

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
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from . import _dtype

if TYPE_CHECKING:
    from . import cuda

__all__ = [
    "NativeKernel",
    "alloc_empty",
    "alloc_like",
    "compile_ptx_to_cubin",
    "dtype_name",
    "emit_cta_reduce_sum_256",
    "emit_ld_elem",
    "emit_st_elem",
    "emit_warp_reduce_sum",
    "encode_tma_2d_f32",
    "encode_tma_2d_u8",
    "encode_tma_3d_u8",
    "f32_hex",
    "find_ptxas",
    "get_native_kernel",
    "parse_ptxas_verbose",
    "parse_ptxas_version",
    "resolve_acf_provenance",
    "resolve_stream",
    "resolve_target",
]

_SM_RE = re.compile(r"sm_(\d+)(\d)[af]?")

_CUBIN_MEM_CACHE: dict[tuple[Any, ...], tuple[bytes, dict[str, int]]] = {}
_CUBIN_LOCK = threading.RLock()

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
    if hasattr(ref_tensor, "data_ptr") and not type(ref_tensor).__module__.startswith("sleek"):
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
    if device is not None:
        return int(cuda_mod.current_stream(device).cuda_stream)
    return int(cuda_mod.current_stream().cuda_stream)


def resolve_stream(ref: Any = None, stream: Any = None) -> cuda.Stream | None:
    """Normalize a stream specification into a ``sleek.cuda.Stream`` (or ``None`` for current stream).

    Accepts:
      - ``None``: if ``ref`` is a foreign CUDA tensor (e.g. ``torch.Tensor``) and Sleek is not currently
        capturing a graph, inherits PyTorch's active CUDA stream for ``ref.device`` without importing ``torch``.
      - ``sleek.cuda.Stream``: returned unchanged.
      - ``sleek._native.Stream``: wrapped as ``sleek.cuda.Stream``.
      - ``int`` (non-bool): returns ``None`` for ``0``, else ``cuda.Stream(handle=int(stream))``.
      - Any object with ``.cuda_stream`` (e.g. ``torch.cuda.Stream``): extracts ``int(stream.cuda_stream)``
        and wraps non-zero handles via ``cuda.Stream(handle=...)``.
    """
    from . import _capture, _native, cuda
    from ._hosted_launch import _is_foreign_cuda_tensor

    if stream is not None:
        if isinstance(stream, cuda.Stream):
            return stream
        if isinstance(stream, _native.Stream):
            return cuda.Stream(_native_stream=stream)
        if isinstance(stream, int) and not isinstance(stream, bool):
            h = int(stream)
            return None if h == 0 else cuda.Stream(handle=h)
        cs = getattr(stream, "cuda_stream", None)
        if cs is not None:
            h = int(cs)
            return None if h == 0 else cuda.Stream(handle=h)
        raise TypeError(f"Unsupported stream type: {type(stream).__name__}")

    if ref is not None and _capture.depth == 0 and _is_foreign_cuda_tensor(ref):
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

        if _capture.depth and keep:
            _capture.keep(*keep)
        eff_stream = resolve_stream(ref=first_ref, stream=stream)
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
      - ``SLEEK_PTX_CUBIN_CACHE`` (directory path) for offline precompiled cubin reuse without ``ptxas``.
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
    cache_dir = os.environ.get("SLEEK_PTX_CUBIN_CACHE", "").strip()
    offline = os.environ.get("SLEEK_PTX_OFFLINE") == "1"

    # Keep exact hash payload format when extra_flags is empty for backward compatibility with existing caches.
    parts: list[str] = [str(target)]
    if acf_sha:
        parts.append(acf_sha)
    if eff_flags:
        parts.append("\x1f".join(eff_flags))
    parts.append(ptx_src)
    cache_key = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:24]

    if cache_dir:
        c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
        c_meta = os.path.join(cache_dir, f"{cache_key}.json")
        if os.path.isfile(c_bin) and os.path.isfile(c_meta):
            with open(c_meta, encoding="utf-8") as mf:
                stats = {str(k): int(v) for k, v in json.load(mf).items()}
            _check_spill_guard(stats, target=target, allow_spill=allow_spill, cached=True)
            with open(c_bin, "rb") as bf:
                return bf.read(), stats

    if offline:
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
            _write_cubin_cache(cache_dir, cache_key, cubin_cached, stats_cached)
        return cubin_cached, dict(stats_cached)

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

    with _CUBIN_LOCK:
        _CUBIN_MEM_CACHE[mem_key] = (cubin, dict(stats))
    if cache_dir:
        _write_cubin_cache(cache_dir, cache_key, cubin, stats)
    return cubin, dict(stats)


def _write_cubin_cache(cache_dir: str, cache_key: str, cubin: bytes, stats: dict[str, int]) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"{os.getpid()}.{threading.get_ident()}"
    tmp_b = os.path.join(cache_dir, f"{cache_key}.cubin.tmp.{tag}")
    tmp_m = os.path.join(cache_dir, f"{cache_key}.json.tmp.{tag}")
    with open(tmp_b, "wb") as bf:
        bf.write(cubin)
    with open(tmp_m, "w", encoding="utf-8") as mf:
        json.dump(stats, mf, sort_keys=True)
    os.replace(tmp_b, os.path.join(cache_dir, f"{cache_key}.cubin"))
    os.replace(tmp_m, os.path.join(cache_dir, f"{cache_key}.json"))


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
    for w_i in range(1, 8):
        lines.append(f"{indent}ld.shared.f32 {tmp_f32}, [{smem_sym}+{w_i * 4}];")
        lines.append(f"{indent}add.f32 {val_reg}, {val_reg}, {tmp_f32};")
    return lines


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
    return desc
