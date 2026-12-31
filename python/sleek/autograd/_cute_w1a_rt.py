# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe-AOT runtime launcher and compilation helpers for Wave 1A autograd kernels.

All CuTe ``@cute.kernel`` / ``@cute.jit`` factories compile through
:func:`sleek._aot.compile_cute_factory_aot` and execute via
:func:`sleek._aot.load_aot_cobject` with zero-allocation thread-local C-ABI argument
packing, full ``CUDAGraph`` capture safety, explicit ``stream`` / ``with sleek.cuda.stream``
forwarding, and zero top-level ``cutlass`` or ``torch`` imports.
"""
from __future__ import annotations

import ctypes
import re
import threading
from pathlib import Path
from typing import Any, Callable

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, dsl_ptx_for, load_aot_cobject
from .._errors import CaptureError
from .._hosted_launch import _is_foreign_cuda_tensor, _is_torch_tensor
from .._tensor_checks import _allocation_stream, _record_foreign_stream
from ..ptx import compile_ptx_to_cubin, resolve_stream, resolve_target

_KERNEL_MOD_NAME = "sleek.autograd._cute_w1a_kernels"
_KERNEL_MOD_FILE = Path(__file__).resolve().with_name("_cute_w1a_kernels.py")

_ENTRY_RE = re.compile(r"(?m)^[^\n]*\.entry\s+([A-Za-z0-9_.$]+)\s*\(")

_PARAM_CTYPE: dict[str, type] = {
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def extract_ptx_entry_name(ptx: str, fallback: str) -> str:
    """Return the first PTX kernel entry symbol in ``ptx`` (falling back to ``fallback``)."""
    m = _ENTRY_RE.search(ptx)
    return m.group(1) if m is not None else fallback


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


def _unwrap_stream_handle(s: Any) -> int | None:
    if s is None:
        return None
    if isinstance(s, int) and not isinstance(s, bool):
        return int(s)
    cs = getattr(s, "cuda_stream", None)
    if cs is not None:
        return int(cs)
    h = getattr(s, "handle", None)
    if h is not None:
        return int(h)
    return int(s)


def _current_stream_or_zero(ref: Any = None, stream: Any = None) -> int:
    raw_s = resolve_stream(ref=ref, stream=stream)
    h = _unwrap_stream_handle(raw_s)
    if h is not None:
        return h
    return int(_native.current_stream_handle())


class _CuteAotKernel:
    """Zero-allocation TLS C-ABI launcher for a Layer-2 CuTe-AOT compiled kernel."""

    __slots__ = (
        "artifact",
        "name",
        "target",
        "pdl",
        "max_regs",
        "_cobj",
        "_entry",
        "_param_specs",
        "_n_user_args",
        "_n_total_args",
        "_tls",
        "_launch_adapter",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(
        self,
        artifact: AotArtifact,
        cobj: Any,
        *,
        pdl: bool = False,
        max_regs: int | None = None,
        launch_adapter: Callable[[_CuteAotKernel, tuple[int, ...], tuple[int, ...], list[Any], Any], None] | None = None,
    ) -> None:
        self.artifact = artifact
        self.name = artifact.name
        self.target = artifact.target
        self.pdl = bool(pdl)
        self.max_regs = max_regs
        self._cobj = cobj
        self._entry = cobj.entry
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj, artifact)
        specs = _parse_param_kinds(list(cobj.params))
        if not specs or specs[-1][0] != "cudaStream_t":
            raise RuntimeError(f"Expected trailing cudaStream_t param in {artifact.name}, got {cobj.params!r}")
        self._param_specs = specs
        self._n_user_args = len(specs) - 1
        # C interface expects [&arg0, ..., &stream, &ret]
        self._n_total_args = len(specs) + 1
        self._tls = threading.local()
        self._launch_adapter = launch_adapter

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

    def call(
        self,
        *args: Any,
        stream: Any = None,
        ref: Any = None,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Invoke the compiled AOT wrapper directly with zero heap allocations on pure-Sleek paths."""
        if len(args) != self._n_user_args:
            raise TypeError(
                f"{self.name}: expected {self._n_user_args} arguments before stream, got {len(args)}"
            )
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            if ref is not None:
                _capture.keep(ref)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)

        # Pick consistent stream reference across (ref, *keep_tensors), preferring torch tensors.
        # Keep pure-Sleek hot path free of foreign stream context-manager / recording overhead.
        foreign_ref: Any = None
        if ref is not None and _is_foreign_cuda_tensor(ref):
            foreign_ref = ref
        if foreign_ref is None or not _is_torch_tensor(foreign_ref):
            for t in keep_tensors:
                if t is not None and _is_foreign_cuda_tensor(t):
                    if foreign_ref is None or _is_torch_tensor(t):
                        foreign_ref = t
                        if _is_torch_tensor(t):
                            break

        if foreign_ref is None:
            st_handle = _current_stream_or_zero(ref=None, stream=stream)
            holders, ret, _arr, addr = self._get_tls_slot()
            for i, val in enumerate(args):
                holders[i].value = val
            holders[self._n_user_args].value = st_handle
            ret.value = 0
            self._entry(addr, self._n_total_args)
            if ret.value:
                raise RuntimeError(f"CuTe AOT kernel {self.name} launch failed with error {ret.value}")
            if _capture.depth > 0:
                _capture.record_kernel_launch(
                    self.name,
                    pdl_safe=getattr(self, "_pdl_safe", False),
                    reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                    stream_handle=st_handle,
                )
            return

        eff_stream = resolve_stream(ref=foreign_ref, stream=stream)
        h = _unwrap_stream_handle(eff_stream)
        st_handle = int(_native.current_stream_handle()) if h is None else h
        with _allocation_stream(foreign_ref, eff_stream) as foreign_ext:
            holders, ret, _arr, addr = self._get_tls_slot()
            for i, val in enumerate(args):
                holders[i].value = val
            holders[self._n_user_args].value = st_handle
            ret.value = 0
            self._entry(addr, self._n_total_args)
            if ret.value:
                raise RuntimeError(f"CuTe AOT kernel {self.name} launch failed with error {ret.value}")
            if _capture.depth > 0:
                _capture.record_kernel_launch(
                    self.name,
                    pdl_safe=getattr(self, "_pdl_safe", False),
                    reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                    stream_handle=st_handle,
                )
            if foreign_ext is not None:
                seen: set[int] = set()
                if ref is not None:
                    seen.add(id(ref))
                    _record_foreign_stream(ref, foreign_ext)
                for t in keep_tensors:
                    if t is not None:
                        tid = id(t)
                        if tid not in seen:
                            seen.add(tid)
                            _record_foreign_stream(t, foreign_ext)

    def launch(
        self,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: list[Any],
        *,
        stream: Any = None,
        pdl: bool = False,
        **kwargs: Any,
    ) -> None:
        """Compatibility `.launch(grid, block, args, stream=...)` shim for callers expecting NativeKernel."""
        del pdl, kwargs
        if self._launch_adapter is not None:
            self._launch_adapter(self, grid, block, args, stream)
            return
        vals: list[Any] = []
        keep: list[Any] = []
        ref: Any = None
        for a in args:
            if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
                v = a[1]
                if hasattr(v, "data_ptr"):
                    keep.append(v)
                    if ref is None:
                        ref = v
                    vals.append(int(v.data_ptr()))
                else:
                    vals.append(v)
            elif hasattr(a, "data_ptr"):
                keep.append(a)
                if ref is None:
                    ref = a
                vals.append(int(a.data_ptr()))
            else:
                vals.append(a)
        self.call(
            *vals,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            stream=stream,
            ref=ref,
            keep_tensors=tuple(keep),
        )


def compile_cute_w1a_artifact(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
) -> AotArtifact:
    """Compile (or hit disk cache for) a Wave 1A CuTe factory via Layer-2 AOT."""
    return compile_cute_factory_aot(
        _KERNEL_MOD_NAME,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        max_regs=max_regs,
        nofma=nofma,
        name=name,
        allow_spill=allow_spill,
        mod_file=_KERNEL_MOD_FILE,
        frontend_next=True,
    )


def generate_cute_w1a_ptx(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
) -> tuple[str, str]:
    """Return ``(entry_name, ptx_text)`` for a Wave 1A CuTe factory (CPU-only, disk-cached)."""
    art = compile_cute_w1a_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
        nofma=nofma,
    )
    ptx = dsl_ptx_for(art)
    kname = extract_ptx_entry_name(ptx, name)
    return kname, ptx


def compile_cute_w1a_cubin(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile a Wave 1A CuTe factory on CPU and return ``(entry_name, cubin, stats, ptx)``."""
    from sleek_ptx.sass_stats import extract_device_elfs

    art = compile_cute_w1a_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
        nofma=nofma,
    )
    ptx = dsl_ptx_for(art)
    kname = extract_ptx_entry_name(ptx, name)
    elfs = extract_device_elfs(art.so_path)
    if elfs and art.regs is not None and art.stack_bytes is not None:
        cubin = elfs[0]
        stack_b = int(art.stack_bytes)
        stats: dict[str, int] = {
            "regs": int(art.regs),
            "stack_bytes": stack_b,
            "spill_loads": 0 if stack_b == 0 else int((art.insn_counts or {}).get("LDL", 0)),
            "spill_stores": 0 if stack_b == 0 else int((art.insn_counts or {}).get("STL", 0)),
            "cmem_bytes": 0,
            "smem_bytes": 0,
        }
        return kname, cubin, stats, ptx

    extra = (f"--maxrregcount={int(max_regs)}",) if max_regs is not None else ()
    cubin, stats = compile_ptx_to_cubin(
        ptx,
        target=str(target),
        allow_spill=bool(allow_spill),
        lint=bool(lint),
        extra_flags=extra,
    )
    return kname, cubin, stats, ptx


def load_cute_w1a_kernel(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str | None,
    name: str,
    pdl: bool = False,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
    launch_adapter: Callable[[_CuteAotKernel, tuple[int, ...], tuple[int, ...], list[Any], Any], None] | None = None,
) -> _CuteAotKernel:
    """Compile/load a Wave 1A CuTe kernel into a ready-to-call ``_CuteAotKernel`` (CUDAGraph-guarded)."""
    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    eff_target = resolve_target(target)
    art = compile_cute_w1a_artifact(
        qualname,
        factory_kwargs=factory_kwargs,
        target=eff_target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
        nofma=nofma,
    )
    cobj = load_aot_cobject(art)
    return _CuteAotKernel(
        art,
        cobj,
        pdl=pdl,
        max_regs=max_regs,
        launch_adapter=launch_adapter,
    )


__all__ = [
    "_CuteAotKernel",
    "compile_cute_w1a_artifact",
    "compile_cute_w1a_cubin",
    "extract_ptx_entry_name",
    "generate_cute_w1a_ptx",
    "load_cute_w1a_kernel",
]
