# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe-AOT runtime launcher and compilation helpers for Wave 2A autograd kernels.

All CuTe ``@cute.kernel`` / ``@cute.jit`` factories in :mod:`._cute_misc` and
:mod:`._cute_norms` compile through :func:`sleek._aot.compile_cute_factory_aot` and
execute via :func:`sleek._aot.load_aot_cobject` with zero-allocation thread-local C-ABI
argument packing, full ``CUDAGraph`` capture safety, explicit ``stream`` /
``with sleek.cuda.stream`` forwarding, and zero top-level ``cutlass`` or ``torch`` imports.
"""
from __future__ import annotations

import ctypes
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, dsl_ptx_for, load_aot_cobject
from .._errors import CaptureError
from .._hosted_launch import _is_torch_tensor
from .._tensor_checks import _allocation_stream, _record_foreign_stream
from ..ptx import compile_ptx_to_cubin, resolve_stream, resolve_target

_MOD_MAP: dict[str, tuple[str, Path]] = {
    "misc": ("sleek.autograd._cute_misc", Path(__file__).resolve().with_name("_cute_misc.py")),
    "norms": ("sleek.autograd._cute_norms", Path(__file__).resolve().with_name("_cute_norms.py")),
}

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


def resolve_unified_stream(*tensors: Any, stream: Any = None) -> Any:
    """Resolve one unified stream across all live tensors (Scenario S5 safe, zero-torch)."""
    if stream is not None:
        return resolve_stream(ref=None, stream=stream)
    if sys.modules.get("torch") is None:
        return None
    fallback = None
    for t in tensors:
        if t is None:
            continue
        if fallback is None:
            fallback = t
        if _is_torch_tensor(t) and getattr(t, "is_cuda", True) is not False:
            return resolve_stream(ref=t, stream=None)
    return resolve_stream(ref=fallback, stream=None)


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
        "_grid_dims",
        "_launch_adapter",
        "_sleek_bx",
        "_sleek_mode",
        "_capture",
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
        grid_dims: int = 1,
        launch_adapter: Callable[[_CuteAotKernel, tuple[int, ...], tuple[int, ...], list[Any], Any], None] | None = None,
        attrs: dict[str, Any] | None = None,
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
        self._grid_dims = int(grid_dims)
        self._launch_adapter = launch_adapter
        self._sleek_bx = None
        self._sleek_mode = None
        self._capture = _capture
        if attrs:
            for k, v in attrs.items():
                setattr(self, k, v)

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
        if self._capture.depth > 0:
            self._capture.keep(self._cobj)
            if ref is not None:
                self._capture.keep(ref)
            for t in keep_tensors:
                if t is not None:
                    self._capture.keep(t)

        # Keep pure-Sleek hot path free of allocations and foreign stream recording overhead.
        foreign_ref: Any = None
        if sys.modules.get("torch") is not None:
            if ref is not None and _is_torch_tensor(ref) and getattr(ref, "is_cuda", True) is not False:
                foreign_ref = ref
            else:
                for t in keep_tensors:
                    if t is not None and _is_torch_tensor(t) and getattr(t, "is_cuda", True) is not False:
                        foreign_ref = t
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
            if self._capture.depth > 0:
                self._capture.record_kernel_launch(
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
            if self._capture.depth > 0:
                self._capture.record_kernel_launch(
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
        """Compatibility ``.launch(grid, block, args, stream=...)`` shim for callers expecting NativeKernel."""
        del pdl, kwargs
        if self._launch_adapter is not None:
            if self._capture.depth > 0:
                for a in args:
                    v = a[1] if (isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str)) else a
                    if callable(getattr(v, "data_ptr", None)):
                        self._capture.keep(v)
            self._launch_adapter(self, grid, block, args, stream)
            return
        ref: Any = None
        keep: list[Any] = []
        vals: list[Any] = []
        torch_loaded = sys.modules.get("torch") is not None
        for a in args:
            v = a[1] if (isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str)) else a
            dp = getattr(v, "data_ptr", None)
            if callable(dp):
                keep.append(v)
                if ref is None or (
                    torch_loaded
                    and _is_torch_tensor(v)
                    and getattr(v, "is_cuda", True) is not False
                    and not (_is_torch_tensor(ref) and getattr(ref, "is_cuda", True) is not False)
                ):
                    ref = v
                vals.append(int(dp()))
            else:
                vals.append(v)
        keep_t = tuple(keep)
        gd = self._grid_dims
        if gd == 0:
            self.call(*vals, stream=stream, ref=ref, keep_tensors=keep_t)
        elif gd == 1:
            self.call(*vals, int(grid[0]), stream=stream, ref=ref, keep_tensors=keep_t)
        elif gd == 2:
            self.call(*vals, int(grid[0]), int(grid[1]), stream=stream, ref=ref, keep_tensors=keep_t)
        elif gd == 3:
            self.call(*vals, int(grid[0]), int(grid[1]), int(grid[2]), stream=stream, ref=ref, keep_tensors=keep_t)
        else:
            self.call(
                *vals,
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
                int(block[0]),
                int(block[1]),
                stream=stream,
                ref=ref,
                keep_tensors=keep_t,
            )


def compile_cute_w2a_artifact(
    mod_key: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
) -> AotArtifact:
    """Compile (or hit disk cache for) a Wave 2A CuTe factory via Layer-2 AOT."""
    mod_name, mod_file = _MOD_MAP[mod_key]
    return compile_cute_factory_aot(
        mod_name,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        max_regs=max_regs,
        nofma=nofma,
        name=name,
        allow_spill=allow_spill,
        mod_file=mod_file,
        frontend_next=True,
    )


def _rename_ptx_entry(ptx: str, old_name: str, new_name: str) -> str:
    if (not new_name) or (new_name == old_name) or (old_name not in ptx):
        return ptx
    return ptx.replace(old_name, new_name)


def _inject_maxnreg(ptx: str, max_regs: int) -> str:
    if ".maxnreg" in ptx:
        return ptx
    return re.sub(r"(\.reqntid\s+[^\n]+\n)", rf"\1.maxnreg {int(max_regs)}\n", ptx, count=1)


def generate_cute_w2a_ptx(
    mod_key: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
    symbol_name: str | None = None,
) -> tuple[str, str]:
    """Return ``(entry_name, ptx_text)`` for a Wave 2A CuTe factory (CPU-only, disk-cached)."""
    art = compile_cute_w2a_artifact(
        mod_key,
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
    if symbol_name and symbol_name != kname:
        ptx = _rename_ptx_entry(ptx, kname, symbol_name)
        kname = symbol_name
    return kname, ptx


def compile_cute_w2a_cubin(
    mod_key: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
    symbol_name: str | None = None,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile a Wave 2A CuTe factory on CPU and return ``(entry_name, cubin, stats, ptx)``."""
    from sleek_ptx.sass_stats import extract_device_elfs

    art = compile_cute_w2a_artifact(
        mod_key,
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
    needs_recompile = False
    if symbol_name and symbol_name != kname:
        ptx = _rename_ptx_entry(ptx, kname, symbol_name)
        kname = symbol_name
        needs_recompile = True
    if max_regs is not None and art.regs is not None and int(art.regs) > int(max_regs):
        ptx = _inject_maxnreg(ptx, int(max_regs))
        needs_recompile = True

    if needs_recompile:
        extra = (f"--maxrregcount={int(max_regs)}",) if max_regs is not None else ()
        cubin, stats = compile_ptx_to_cubin(
            ptx,
            str(target),
            allow_spill=allow_spill,
            extra_flags=extra,
        )
        return kname, cubin, stats, ptx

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
        str(target),
        allow_spill=allow_spill,
        extra_flags=extra,
    )
    return kname, cubin, stats, ptx


def load_cute_w2a_kernel(
    mod_key: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str | None,
    name: str,
    pdl: bool = False,
    max_regs: int | None = None,
    allow_spill: bool = False,
    nofma: bool = False,
    grid_dims: int = 1,
    launch_adapter: Callable[[_CuteAotKernel, tuple[int, ...], tuple[int, ...], list[Any], Any], None] | None = None,
    attrs: dict[str, Any] | None = None,
) -> _CuteAotKernel:
    """Compile/load a Wave 2A CuTe kernel into a ready-to-call ``_CuteAotKernel`` (CUDAGraph-guarded)."""
    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    eff_target = resolve_target(target)
    art = compile_cute_w2a_artifact(
        mod_key,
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
        grid_dims=grid_dims,
        launch_adapter=launch_adapter,
        attrs=attrs,
    )


__all__ = [
    "_CuteAotKernel",
    "compile_cute_w2a_artifact",
    "compile_cute_w2a_cubin",
    "extract_ptx_entry_name",
    "generate_cute_w2a_ptx",
    "load_cute_w2a_kernel",
    "resolve_unified_stream",
]
