# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-friction AOT compilation and callable wrappers (``sleek.compile``).

Compiles any Sleek ``@kernel`` ``Program``, ``AttentionVariant``, ``ExternalKernel``, or catalog
program name once on CPU into the content-addressed ``.so`` cache, runs ``sleek-ptx`` fence lint
and ``0 B`` local-memory stack preflight, and returns a directly callable object accepting both
``sleek.Tensor`` and ``torch.Tensor`` (zero-copy, with zero ``import torch`` in core Sleek).
"""
from __future__ import annotations

import ctypes
import math
import re
import sys
import threading
from pathlib import Path
from typing import Any

from ._hosted_launch import (
    Launch,
    _CObject,
    _is_torch_tensor,
    _launch_mac,
    _stream_handle_or_none,
    _torch_current_stream_handle,
    check_arguments,
    extent_refusal,
    known_manifest,
)

_COMPILE_LOCK = threading.Lock()
_BWD_OBJS_CACHE: dict[str, dict[str, _CObject]] = {}
_GLIBC_TAG_RE = re.compile(r"^GLIBC_(\d+)\.(\d+)$")
_BM_TENSOR_ATTRS = ("kv_num_blocks", "kv_indices", "q_num_blocks", "q_indices", "q_sem_ranks", "doc_id")


def _block_mask_tensor_items(bm: Any) -> list[tuple[str, Any]]:
    if bm is None:
        return []
    out: list[tuple[str, Any]] = []
    for attr in _BM_TENSOR_ATTRS:
        val = getattr(bm, attr, None)
        if val is not None and hasattr(val, "data_ptr"):
            out.append((f"block_mask.{attr}", val))
    return out


def _preflight_report_from_artifact(
    art: Any,
    *,
    max_stack_bytes: int = 0,
    max_glibc: tuple[int, int] = (2, 39),
    verify_binary: bool = False,
    require_full_sass: bool = False,
):
    """Reconstruct ``InspectionReport`` from cached ``AotArtifact`` metadata without spawning binary tools.

    Falls back to live ``inspect_artifact`` whenever ``verify_binary=True`` or required metadata
    fields are missing/incomplete, preserving exact ``STACK == 0``, ``fence_lint``, ``pdl_lint``,
    and ``GLIBC <= max_glibc`` invariants.
    """
    from .dsl.inspect import InspectionReport, inspect_artifact

    if verify_binary or not hasattr(art, "so_path"):
        return inspect_artifact(art, max_stack_bytes=max_stack_bytes, max_glibc=max_glibc)

    so_p = Path(art.so_path)
    regs = getattr(art, "regs", None)
    stack_bytes = getattr(art, "stack_bytes", None)
    glibc_str = str(getattr(art, "max_glibc", "") or "")
    lint_info = getattr(art, "lint", None)
    sass_avail = bool(getattr(art, "sass_available", False))

    if (
        not so_p.is_file()
        or (not isinstance(regs, int))
        or isinstance(regs, bool)
        or regs < 0
        or (not isinstance(stack_bytes, int))
        or isinstance(stack_bytes, bool)
        or stack_bytes < 0
        or not glibc_str
        or (lint_info is None and so_p.with_suffix(".ptx").is_file())
        or (require_full_sass and not sass_avail)
    ):
        return inspect_artifact(art, max_stack_bytes=max_stack_bytes, max_glibc=max_glibc)

    glibc_ok = True
    errors: list[str] = []
    warnings: list[str] = []
    if glibc_str in ("none", "unknown"):
        glibc_ok = True
    else:
        m = _GLIBC_TAG_RE.fullmatch(glibc_str)
        if m is None:
            return inspect_artifact(art, max_stack_bytes=max_stack_bytes, max_glibc=max_glibc)
        ver = (int(m.group(1)), int(m.group(2)))
        if ver > max_glibc:
            glibc_ok = False
            errors.append(f"{so_p.name} requires {glibc_str} > GLIBC_{max_glibc[0]}.{max_glibc[1]}")

    stk_i = int(stack_bytes)
    if max_stack_bytes >= 0 and stk_i > max_stack_bytes:
        errors.append(
            f"local-memory stack spill detected: STACK={stk_i} B > limit {max_stack_bytes} B "
            "(reduces Blackwell throughput; inspect register pressure or pass --allow-spill)"
        )

    fl_verdict = "not_checked"
    fl_rel = 0
    fl_fenced = 0
    fl_async_free = False
    pdl_waits = 0
    pdl_launches = 0
    pdl_status = "inactive"
    if isinstance(lint_info, dict) and lint_info:
        fl_verdict = str(lint_info.get("lint", lint_info.get("kernel", "not_checked")))
        fl_rel = int(lint_info.get("releases", 0) or 0)
        fl_fenced = int(lint_info.get("fenced", 0) or 0)
        fl_async_free = bool(lint_info.get("async_free", False))
        pdl_waits = int(lint_info.get("pdl_wait_count", 0) or 0)
        pdl_launches = int(lint_info.get("pdl_launch_count", 0) or 0)
        pdl_status = str(lint_info.get("pdl_lint", "inactive") or "inactive")
        if pdl_status == "fail":
            errors.append(f"sleek-ptx pdl_lint FAILED (waits={pdl_waits}, launches={pdl_launches})")

    if fl_verdict == "fail":
        errors.append(
            f"sleek-ptx fence_lint FAILED ({fl_fenced}/{fl_rel} async releases fenced); "
            "fix missing fence.proxy.async / fence_view_async_tmem before launching GPU"
        )

    insn_counts = getattr(art, "insn_counts", None)
    tracked = {str(k): int(v) for k, v in insn_counts.items()} if isinstance(insn_counts, dict) else {}
    return InspectionReport(
        path=str(so_p),
        target=str(getattr(art, "target", "") or ""),
        sass_available=(sass_avail or bool(tracked) or regs is not None),
        device_elfs=int(getattr(art, "device_elfs", 0) or 0),
        regs=int(regs),
        stack_bytes=stk_i,
        total_instructions=int(getattr(art, "total_instructions", 0) or 0),
        tracked=tracked,
        ptx_norm=str(getattr(art, "ptx_norm", "") or ""),
        ptx_bag=str(getattr(art, "ptx_bag", "") or ""),
        fence_lint=fl_verdict,
        fence_releases=fl_rel,
        fence_fenced=fl_fenced,
        async_free=fl_async_free,
        pdl_wait_count=pdl_waits,
        pdl_launch_count=pdl_launches,
        pdl_lint=pdl_status,
        max_glibc=glibc_str,
        glibc_ok=glibc_ok,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


def _resolve_default_target(target: str | None) -> str:
    from .ptx import resolve_target

    eff = resolve_target(target, fallback="sm_100f")
    return str(eff or "sm_100f")


def _alloc_like(ref_tensor: Any, shape: tuple[int, ...], dtype_name: str):
    """Allocate a CUDA tensor matching ``ref_tensor``'s framework (``sleek.Tensor`` or ``torch.Tensor``)."""
    from . import _capture
    from ._errors import CaptureError
    from .ptx import alloc_like

    if _capture.depth > 0:
        raise CaptureError(
            "sleek.compile: cannot allocate output or scratch tensors during CUDA Graph capture; "
            "pre-allocate out=/lse=/scratch= outside sleek.cuda.graph(...)"
        )
    return alloc_like(ref_tensor, shape, dtype_name)


def _adapt_block_mask(
    bm: Any,
    q_block_size: int,
    kv_block_size: int,
    *,
    h_kv: int | None = None,
    stream: Any = None,
):
    """Adapt a host or CUDA ``BlockMask`` to kernel tile sizes without upward DSL-layer imports.

    For CUDA ``BlockMask`` views carrying a CUDA ``doc_id`` (from ``build_document_block_mask_gpu``),
    lazily allocates a per-tile ``GpuDocumentBlockMask`` workspace and rebuilds CSR buffers on GPU
    with zero host sync (and zero allocations on subsequent calls / inside ``CUDAGraph`` capture).
    """
    qb_t = int(q_block_size)
    kb_t = int(kv_block_size)
    h_kv_t = int(h_kv) if h_kv is not None else None
    if (
        qb_t == bm.q_block_size
        and kb_t == bm.kv_block_size
        and (h_kv_t is None or int(bm.block_state.shape[1]) in (1, h_kv_t))
    ):
        return bm

    if hasattr(bm.block_state, "is_cuda") and bm.block_state.is_cuda:
        from . import _capture
        from ._errors import CaptureError

        if (
            bm.doc_id is not None
            and hasattr(bm.doc_id, "is_cuda")
            and bm.doc_id.is_cuda
            and bm.q_len == bm.kv_len
        ):
            from .dsl.block_mask import allocate_document_block_mask_gpu, build_document_block_mask_gpu

            key = (qb_t, kb_t, h_kv_t)
            gpu_cache = getattr(bm, "_gpu_adapt_cache", None)
            if gpu_cache is None:
                gpu_cache = {}
                bm._gpu_adapt_cache = gpu_cache
            pair = gpu_cache.get(key)
            if pair is None:
                if _capture.depth > 0:
                    raise CaptureError(
                        "Cannot allocate an adapted GPU BlockMask workspace during CUDAGraph capture; "
                        f"warm up once before capture or pre-build with tile ({qb_t}, {kb_t})"
                    )
                ws = allocate_document_block_mask_gpu(
                    bm.batch_size,
                    bm.q_len,
                    q_block_size=qb_t,
                    kv_block_size=kb_t,
                    causal=bm.doc_causal,
                    window=bm.doc_window,
                    ref=bm.doc_id,
                    stream=stream,
                )
                bm_gpu = ws.to_block_mask(host=False)
                pair = (ws, bm_gpu)
                gpu_cache[key] = pair
            ws, bm_gpu = pair
            build_document_block_mask_gpu(
                bm.doc_id,
                workspace=ws,
                q_block_size=qb_t,
                kv_block_size=kb_t,
                causal=bm.doc_causal,
                window=bm.doc_window,
                stream=stream,
            )
            return bm_gpu

        if _capture.depth > 0:
            raise CaptureError(
                "Cannot host-adapt a CUDA BlockMask without CUDA doc_id during CUDAGraph capture; "
                f"pre-build with matching tile ({qb_t}, {kb_t}) or attach CUDA doc_id"
            )
        from .dsl._oracle.block_mask_gpu import _to_host_numpy
        from .dsl.block_mask import BlockMask

        bm_host = BlockMask(
            batch_size=bm.batch_size,
            num_heads=bm.num_heads,
            q_len=bm.q_len,
            kv_len=bm.kv_len,
            q_block_size=bm.q_block_size,
            kv_block_size=bm.kv_block_size,
            kv_num_blocks=_to_host_numpy(bm.kv_num_blocks),
            kv_indices=_to_host_numpy(bm.kv_indices),
            q_num_blocks=_to_host_numpy(bm.q_num_blocks),
            q_indices=_to_host_numpy(bm.q_indices),
            q_sem_ranks=_to_host_numpy(bm.q_sem_ranks),
            block_state=_to_host_numpy(bm.block_state),
            mask_mod=bm.mask_mod,
            doc_id=_to_host_numpy(bm.doc_id) if bm.doc_id is not None else None,
            doc_causal=bm.doc_causal,
            doc_window=bm.doc_window,
        )
        return bm_host.adapt(qb_t, kb_t, h_kv=h_kv_t)

    return bm.adapt(qb_t, kb_t, h_kv=h_kv_t)


def _to_device_like(ref_tensor: Any, np_arr: Any):
    """Move a host array or CPU tensor to CUDA matching ``ref_tensor``'s framework (zero ``import torch`` when unused)."""
    if hasattr(np_arr, "is_cuda") and np_arr.is_cuda:
        return np_arr
    from . import _capture
    from ._errors import CaptureError

    if _capture.depth > 0:
        raise CaptureError(
            "sleek.compile: cannot copy host arrays to CUDA during CUDA Graph capture; "
            "move auxiliary tensors to CUDA outside sleek.cuda.graph(...)"
        )
    ref_is_torch_cuda = _is_torch_tensor(ref_tensor) and bool(getattr(ref_tensor, "is_cuda", False))
    if _is_torch_tensor(np_arr):
        if ref_is_torch_cuda:
            return np_arr.to(device=ref_tensor.device, non_blocking=False).contiguous()
        import sleek

        t_cpu = np_arr.detach().contiguous()
        dt_name = str(getattr(t_cpu.dtype, "name", t_cpu.dtype)).removeprefix("torch.")
        torch_mod = sys.modules.get("torch")
        if dt_name == "bfloat16" and torch_mod is not None and hasattr(torch_mod, "uint16"):
            return sleek.from_numpy(t_cpu.view(torch_mod.uint16).numpy()).view(sleek.bfloat16).to("cuda")
        if dt_name in ("float8_e4m3fn", "float8_e5m2") and torch_mod is not None and hasattr(torch_mod, "uint8"):
            return sleek.from_numpy(t_cpu.view(torch_mod.uint8).numpy()).view(getattr(sleek, dt_name)).to("cuda")
        np_arr = t_cpu.numpy()
    elif type(np_arr).__module__.startswith("sleek") and hasattr(np_arr, "to"):
        s_cpu = np_arr.contiguous()
        if not ref_is_torch_cuda:
            return s_cpu.to("cuda")
        import sleek

        torch = sys.modules["torch"]
        dt_name = str(getattr(s_cpu.dtype, "name", s_cpu.dtype)).removeprefix("sleek.")
        if dt_name == "bfloat16" and hasattr(torch, "bfloat16"):
            return torch.from_numpy(s_cpu.view(sleek.uint16).numpy()).view(torch.bfloat16).to(
                device=ref_tensor.device, non_blocking=False
            )
        if dt_name in ("float8_e4m3fn", "float8_e5m2") and hasattr(torch, dt_name):
            return torch.from_numpy(s_cpu.view(sleek.uint8).numpy()).view(getattr(torch, dt_name)).to(
                device=ref_tensor.device, non_blocking=False
            )
        np_arr = s_cpu.numpy()
    import numpy as np

    arr = np.ascontiguousarray(np_arr)
    if ref_is_torch_cuda:
        torch = sys.modules["torch"]
        return torch.from_numpy(arr).to(device=ref_tensor.device, non_blocking=False)
    import sleek

    return sleek.from_numpy(arr).to("cuda")


def _call_raw_cobject(
    obj: _CObject,
    arg_values: list[Any],
    *,
    stream: int | Any | None,
    is_foreign: bool = False,
    name: str = "raw_cobject",
    pdl_safe: bool = False,
    pdl_reason: str = "raw_cobject/unverified",
) -> None:
    """Invoke a standalone exported CuTe DSL ``_CObject`` (such as an ``attn_bwd`` stage) with positional args."""
    del is_foreign  # stream precedence strictly uses _is_torch_tensor(...) to avoid misclassifying CuPy/other arrays
    from . import _capture, _native

    keep: list[Any] = []
    ptrs: list[int] = []
    params = obj.params
    # Header params end with `(stream, ret)` or `stream` — match positional args against non-stream params.
    if len(arg_values) > len(params):
        raise RuntimeError(f"sleek.compile: expected at most {len(params)} args, got {len(arg_values)}")

    live_tensors: list[Any] = []
    has_torch = False
    torch_dev: Any = None
    for p, val in zip(params, arg_values, strict=False):
        tname = p.split()[0]
        if "_Tensor_" in p:
            live_tensors.append(val)
            if not has_torch and _is_torch_tensor(val) and getattr(val, "is_cuda", False):
                has_torch = True
                torch_dev = getattr(val, "device", None)
            s = _build_tensor_struct(obj.structs[tname], val)
            keep.append(s)
            keep.append(val)
            ptrs.append(ctypes.addressof(s))
        elif "float" in tname:
            cv = ctypes.c_float(float(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        elif "int64" in tname:
            cv = ctypes.c_int64(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        elif "uint32" in tname:
            cv = ctypes.c_uint32(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))
        else:
            cv = ctypes.c_int32(int(val))
            keep.append(cv)
            ptrs.append(ctypes.addressof(cv))

    if _capture.depth > 0:
        _capture.keep(obj, *live_tensors)

    if stream is not None:
        st_handle = _stream_handle_or_none(stream)
    else:
        sleek_h = int(_native.current_stream_handle())
        if _capture.depth == 0 and sleek_h == 0 and has_torch:
            torch_h = _torch_current_stream_handle(torch_dev)
            st_handle = 0 if torch_h is None else int(torch_h)
        else:
            st_handle = sleek_h
    c_stream = ctypes.c_void_p(st_handle)
    c_ret = ctypes.c_int32(0)
    keep.extend([c_stream, c_ret])
    ptrs.extend([ctypes.addressof(c_stream), ctypes.addressof(c_ret)])
    arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
    keep.append(arr)
    obj.entry(ctypes.addressof(arr), len(ptrs))
    if c_ret.value:
        raise RuntimeError(f"sleek.compile: kernel stage launch failed with status {c_ret.value}")
    if _capture.depth > 0:
        _capture.record_kernel_launch(
            name,
            pdl_safe=pdl_safe,
            reason=pdl_reason,
            stream_handle=st_handle,
        )


_DEFAULT_CALL_RAW_COBJECT = _call_raw_cobject


def _build_tensor_struct(fields: list[tuple[str, str, int]], t: Any):
    from ._hosted_launch import _struct_type

    s = _struct_type(fields)()
    s.data = int(t.data_ptr())
    fnames = {f[1] for f in fields}
    shp = [int(x) for x in t.shape]
    st = [int(x) for x in t.stride()]
    if "dynamic_shapes" in fnames:
        for i in range(len(s.dynamic_shapes)):
            s.dynamic_shapes[i] = shp[i] if i < len(shp) else 1
    if "dynamic_strides" in fnames:
        # Compact stride_order=(ndim-1, ..., 0): innermost stride (1) is static; outer strides are dynamic.
        dyn = st[:-1] if len(st) > len(s.dynamic_strides) else st
        for i in range(len(s.dynamic_strides)):
            s.dynamic_strides[i] = dyn[i] if i < len(dyn) else 1
    return s


class CompiledKernel:
    """Directly callable CPU-AOT-compiled Sleek kernel (accepts ``sleek.Tensor`` or ``torch.Tensor``)."""

    def __init__(
        self,
        artifact: Any,
        *,
        program: Any = None,
        allow_spill: bool = False,
        tuned_source: str | None = None,
        tuned_pins: dict[str, Any] | None = None,
        preflight_report: Any = None,
    ) -> None:
        self.artifact = artifact
        self.program = program
        self.name = str(artifact.name)
        self.target = str(artifact.target)
        self.manifest = known_manifest(artifact.load_manifest())
        self._allow_spill = bool(allow_spill)
        self.tuned_source = tuned_source
        self.tuned_pins = dict(tuned_pins) if tuned_pins is not None else None
        self._preflight_report = preflight_report
        self._obj: _CObject | None = None
        self._obj_lock = threading.Lock()
        self._raster = any(a["name"] == "raster_m" for a in self.manifest.get("launch_arguments", ()))
        self._mac = any(a["name"] == "max_active_clusters" for a in self.manifest.get("launch_arguments", ()))
        self._mac_val: int | None = None

    def _ensure_loaded(self) -> _CObject:
        if self._obj is None:
            with self._obj_lock:
                if self._obj is None:
                    from . import _capture
                    from ._aot import load_aot_cobject
                    from ._errors import CaptureError

                    if _capture.depth > 0:
                        raise CaptureError(
                            f"sleek.compile: {self.name}: cannot load AOT .so during CUDA Graph capture; "
                            "warm up eagerly outside sleek.cuda.graph(...) first"
                        )
                    self._obj = load_aot_cobject(self.artifact)
                    if self._mac and self._mac_val is None:
                        self._mac_val = _launch_mac(self.manifest)
        return self._obj

    def load(self, stream: int | Any | None = None) -> CompiledKernel:
        """Eagerly load this kernel's AOT module onto the active GPU device (no-op on CPU-only hosts).

        Raises ``CaptureError`` if called during CUDA Graph capture; performs zero dummy launches
        and allocates zero scratch buffers.
        """
        from . import _native, cuda as _cuda_mod
        from ._errors import CaptureError

        if _cuda_mod.is_capturing():
            raise CaptureError(
                f"sleek.compile: {self.name}: cannot load AOT .so during CUDA Graph capture; "
                "call .load() or sleek.compile(..., preload=True) outside sleek.cuda.graph(...)"
            )
        if stream is not None:
            _stream_handle_or_none(stream)
        if _native.device_count() > 0:
            _native.init()
            self._ensure_loaded()
            if self._mac and self._mac_val is None:
                self._mac_val = _launch_mac(self.manifest)
        return self

    def inspect(self, *, verify_binary: bool = False):
        """Return CPU static ``InspectionReport`` (``REG``, ``STACK``, SASS mix, ``fence_lint``, GLIBC)."""
        max_stk = -1 if self._allow_spill else 0
        if (not verify_binary) and self._preflight_report is not None and getattr(self.artifact, "sass_available", False):
            return self._preflight_report
        rep = _preflight_report_from_artifact(
            self.artifact,
            max_stack_bytes=max_stk,
            verify_binary=verify_binary,
            require_full_sass=True,
        )
        if not verify_binary:
            self._preflight_report = rep
        return rep

    def refusal(self, **dims) -> str | None:
        """Return why ``dims`` would be refused by the manifest extent contract, or ``None``."""
        return extent_refusal(self.manifest, dims)

    def prepare(self, raster: str = "N", **tensors) -> Launch:
        """Validate every argument against the manifest and return a zero-overhead prepared ``Launch``."""
        self._ensure_loaded()
        _, plan = check_arguments(self.manifest, tensors)
        mac_v = (
            self._mac_val
            if self._mac_val is not None
            else (_launch_mac(self.manifest) if self._mac else None)
        )
        if self._mac and self._mac_val is None:
            self._mac_val = mac_v
        extra = ([mac_v] if self._mac else []) + ([1 if raster == "M" else 0] if self._raster else [])
        return Launch(self, plan, extra)

    def __call__(self, raster: str = "N", *, stream: int | Any | None = None, **tensors) -> None:
        self.prepare(raster, **tensors)(stream=stream)

    def __repr__(self) -> str:
        ts = f", tuned={self.tuned_source!r}" if self.tuned_source else ""
        return (
            f"CompiledKernel({self.name!r}, target={self.target!r}, "
            f"regs={self.artifact.regs}, stack={self.artifact.stack_bytes}B{ts})"
        )


class CompiledAttention:
    """Directly callable 4-D / 3-D Blackwell attention kernel with lazy 3-kernel backward (``sm_12x`` & ``sm_10x``)."""

    def __init__(
        self,
        variant: Any,
        *,
        target: str,
        fwd_kernel: CompiledKernel,
        plan: Any,
        allow_spill: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.variant = variant
        self.target = str(target)
        self.fwd_kernel = fwd_kernel
        self.plan = plan
        self.artifact = fwd_kernel.artifact
        self.name = str(fwd_kernel.name)
        self._allow_spill = bool(allow_spill)
        self._cache_dir = cache_dir
        self.tuned_source = fwd_kernel.tuned_source
        self.tuned_pins = fwd_kernel.tuned_pins
        self._bwd_cache: dict[tuple[bool, int | None, bool, bool], tuple[Any, dict[str, _CObject] | None]] = {}
        self._bwd_lock = threading.Lock()
        self._fast_tls = threading.local()
        self._fast_schema: list[tuple[str, str, Any, bool, bool]] | None = None

        # Resolve physical forward tile geometry for BlockMask adaptation
        br, bc, _ = plan["attn.tile_qkv"]
        is_tc = str(plan.get("mma_op", "")).startswith("tcgen05.")
        is_ring = bool(plan.get("tcgen05.attn_ring_pipeline", False))
        cta_group = int(plan.get("tcgen05.attn_cta_group", 1))
        if is_tc and is_ring:
            self.q_block_size = 512 if cta_group == 2 else 256
        elif is_tc:
            self.q_block_size = int(br)
        else:
            self.q_block_size = int(br)
        self.kv_block_size = int(bc)

    def inspect(self, *, verify_binary: bool = False):
        return self.fwd_kernel.inspect(verify_binary=verify_binary)

    def load(
        self,
        stream: int | Any | None = None,
        *,
        backward: bool = False,
        **bwd_kw: Any,
    ) -> CompiledAttention:
        """Eagerly load forward (and optionally backward) AOT modules onto the active GPU device.

        No-op on CPU-only hosts; raises ``CaptureError`` if called during CUDA Graph capture.
        """
        from . import _native, cuda as _cuda_mod
        from ._errors import CaptureError

        if _cuda_mod.is_capturing():
            raise CaptureError(
                f"sleek.compile: {self.name}: cannot load AOT .so during CUDA Graph capture; "
                "call .load() or sleek.compile(..., preload=True) outside sleek.cuda.graph(...)"
            )
        if stream is not None:
            _stream_handle_or_none(stream)
        self.fwd_kernel.load(stream=stream)
        if backward and _native.device_count() > 0:
            self._ensure_bwd(load_objects=True, **bwd_kw)
        return self

    def explain(self, *, block_mask: Any = None, nondet_dq: bool = False) -> str:
        """Render the full attention algebraic, schedule, sparsity, and static-preflight summary."""
        base = self.variant.explain(target=self.target, block_mask=block_mask, nondet_dq=nondet_dq)
        rep = self.inspect()
        tuned_s = (
            f"\n  autotune      : match={self.tuned_source}, pins={self.tuned_pins}"
            if self.tuned_source
            else ""
        )
        return (
            base
            + f"\n  compiled .so  : regs={rep.regs}, stack={rep.stack_bytes} B, "
            + f"fence_lint={rep.fence_lint}, target={self.target}"
            + tuned_s
        )

    def _prepare_block_mask_fwd(
        self,
        block_mask: Any,
        *,
        B: int,
        Hq: int,
        T: int,
        TKV: int,
        doc_id: Any,
        ref: Any,
        stream: Any = None,
    ):
        from .dsl.block_mask import BlockMask, create_block_mask, document_block_mask

        bm = block_mask
        if bm is None:
            from . import _capture
            from ._errors import CaptureError

            if _capture.depth > 0:
                raise CaptureError(
                    f"{self.name}: cannot construct BlockMask on host during CUDA Graph capture; "
                    "pre-build block_mask outside sleek.cuda.graph(...)"
                )
            if self.variant.doc_mask and doc_id is not None:
                doc_np = doc_id.cpu().numpy() if hasattr(doc_id, "cpu") else doc_id
                bm = document_block_mask(
                    doc_id=doc_np,
                    causal=self.variant.causal,
                    window=int(self.variant.window),
                    q_block_size=self.q_block_size,
                    kv_block_size=self.kv_block_size,
                )
            elif self.variant.mask_mod is not None:
                bm = create_block_mask(
                    self.variant.mask_mod,
                    B=B,
                    H=Hq,
                    Q_LEN=T,
                    KV_LEN=TKV,
                    q_block_size=self.q_block_size,
                    kv_block_size=self.kv_block_size,
                )
            else:
                raise ValueError(
                    f"{self.name}: variant has block_mask=True; pass block_mask=... (or doc_id=... / mask_mod=...)"
                )
        if not isinstance(bm, BlockMask):
            raise TypeError(f"Expected BlockMask, got {type(bm).__name__}")
        bm_adapted = _adapt_block_mask(bm, self.q_block_size, self.kv_block_size, stream=stream)
        bm_b, bm_h, n_qb = bm_adapted.kv_num_blocks.shape
        mkv = bm_adapted.kv_indices.shape[-1]
        bm_b_stride = bm_h if bm_b > 1 else 0
        bm_h_stride = 1 if bm_h > 1 else 0
        dev_key = (
            ("torch", str(ref.device))
            if (_is_torch_tensor(ref) and getattr(ref, "is_cuda", False))
            else ("sleek", 0)
        )
        dev_cache = getattr(bm_adapted, "_dev_fwd_cache", None)
        if dev_cache is None:
            dev_cache = {}
            bm_adapted._dev_fwd_cache = dev_cache
        hit = dev_cache.get(dev_key)
        if hit is not None:
            nb_d, idx_d = hit
        else:
            nb_flat = bm_adapted.kv_num_blocks.reshape(-1)
            idx_2d = bm_adapted.kv_indices.reshape(-1, mkv)
            nb_d = _to_device_like(ref, nb_flat)
            idx_d = _to_device_like(ref, idx_2d)
            dev_cache[dev_key] = (nb_d, idx_d)
        return (
            nb_d,
            idx_d,
            int(bm_b_stride),
            int(bm_h_stride),
            int(n_qb),
        )

    def _prepare_score_bias(self, score_bias: Any, *, B: int, Hq: int, T: int, TKV: int, ref: Any):
        from . import _capture
        from ._errors import CaptureError
        from .dsl._oracle.model_oracles import resolve_score_bias_strides

        if score_bias is None:
            raise ValueError(f"{self.name}: score_bias=True requires score_bias tensor")
        sb_shape = tuple(int(x) for x in score_bias.shape)
        sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride = resolve_score_bias_strides(sb_shape, B, Hq, T, TKV)
        if _is_torch_tensor(score_bias):
            torch = sys.modules["torch"]
            if not getattr(score_bias, "is_cuda", False):
                if _capture.depth > 0:
                    raise CaptureError(
                        f"{self.name}: cannot transfer CPU score_bias to CUDA during CUDA Graph capture; "
                        "move score_bias to CUDA outside sleek.cuda.graph(...)"
                    )
                if _is_torch_tensor(ref) and getattr(ref, "is_cuda", False):
                    sb_dev = score_bias.to(device=ref.device, dtype=torch.float32).contiguous().reshape((-1,))
                else:
                    sb_arr = score_bias.detach().to(dtype=torch.float32).contiguous().numpy().reshape(-1)
                    sb_dev = _to_device_like(ref, sb_arr)
            else:
                dt = getattr(score_bias, "dtype", None)
                dt_str = str(getattr(dt, "name", dt))
                need_cast = dt != torch.float32 and dt_str not in ("torch.float32", "float32")
                need_contig = (
                    hasattr(score_bias, "is_contiguous")
                    and callable(score_bias.is_contiguous)
                    and not score_bias.is_contiguous()
                )
                if (need_cast or need_contig) and _capture.depth > 0:
                    raise CaptureError(
                        f"{self.name}: score_bias must be a contiguous float32 CUDA tensor during CUDA Graph capture"
                    )
                sb = score_bias.to(dtype=torch.float32) if need_cast else score_bias
                if need_contig:
                    sb = sb.contiguous()
                sb_dev = sb.reshape((-1,))
        elif hasattr(score_bias, "is_cuda") and score_bias.is_cuda:
            dt_str = str(getattr(score_bias, "dtype", ""))
            if "float32" not in dt_str:
                raise TypeError(f"{self.name}: CUDA sleek.Tensor score_bias must be float32, got {dt_str}")
            sb_dev = score_bias.reshape((-1,))
        elif type(score_bias).__module__.startswith("sleek") and hasattr(score_bias, "to"):
            if _capture.depth > 0:
                raise CaptureError(
                    f"{self.name}: cannot transfer CPU score_bias to CUDA during CUDA Graph capture; "
                    "move score_bias to CUDA outside sleek.cuda.graph(...)"
                )
            dt_str = str(getattr(score_bias.dtype, "name", score_bias.dtype)).removeprefix("sleek.")
            if dt_str == "float32":
                sb_dev = _to_device_like(ref, score_bias).reshape((-1,))
            else:
                if dt_str == "bfloat16":
                    import sleek

                    from ._dtype import bf16_u16_to_f32

                    sb_arr = bf16_u16_to_f32(score_bias.contiguous().view(sleek.uint16).numpy()).reshape(-1)
                elif not getattr(score_bias.dtype, "native", True):
                    raise TypeError(
                        f"{self.name}: unsupported non-native CPU sleek.Tensor dtype {score_bias.dtype!r} for score_bias; "
                        "cast to float32 or bfloat16 first"
                    )
                else:
                    import numpy as np

                    sb_arr = np.ascontiguousarray(score_bias.contiguous().numpy(), dtype=np.float32).reshape(-1)
                sb_dev = _to_device_like(ref, sb_arr)
        else:
            import numpy as np

            sb_arr = np.ascontiguousarray(score_bias, dtype=np.float32).reshape(-1)
            sb_dev = _to_device_like(ref, sb_arr)
        return sb_dev, sb_b_div, sb_b_stride, sb_h_stride, sb_q_stride

    def _prepare_key_mask(self, key_mask: Any, *, B: int, TKV: int, ref: Any):
        from . import _capture
        from ._errors import CaptureError

        if key_mask is None:
            raise ValueError(f"{self.name}: key_mask=True requires key_mask tensor")
        km_shape = tuple(int(x) for x in key_mask.shape)
        if _is_torch_tensor(key_mask):
            torch = sys.modules["torch"]
            if len(km_shape) == 5 and km_shape[2] == 1 and km_shape[3] == 1 and km_shape[4] == TKV:
                b_in = km_shape[0] * km_shape[1]
            elif len(km_shape) == 4 and km_shape[1] == 1 and km_shape[2] == 1 and km_shape[3] == TKV:
                b_in = km_shape[0]
            elif len(km_shape) == 3 and km_shape[2] == TKV:
                b_in = km_shape[0] * km_shape[1]
            elif len(km_shape) == 2 and km_shape[1] == TKV:
                b_in = km_shape[0]
            elif len(km_shape) == 1 and km_shape[0] == TKV:
                b_in = 1
            else:
                raise ValueError(f"{self.name}: incompatible key_mask shape {km_shape} for B={B}, TKV={TKV}")
            if b_in not in (1, B):
                raise ValueError(f"{self.name}: key_mask batch product {b_in} incompatible with B={B}; shape={km_shape}")
            t = key_mask
            if not getattr(t, "is_cuda", False):
                if _capture.depth > 0:
                    raise CaptureError(
                        f"{self.name}: cannot transfer CPU key_mask to CUDA during CUDA Graph capture; "
                        "move key_mask to CUDA outside sleek.cuda.graph(...)"
                    )
                if _is_torch_tensor(ref) and getattr(ref, "is_cuda", False):
                    t = t.to(device=ref.device)
                else:
                    from .dsl._oracle.model_oracles import normalize_key_mask_2d

                    t_det = t.detach()
                    dt_det = getattr(t_det, "dtype", None)
                    dt_det_str = str(getattr(dt_det, "name", dt_det)).removeprefix("torch.")
                    if dt_det != torch.uint8 and dt_det != torch.bool and dt_det_str not in ("uint8", "bool"):
                        if hasattr(torch, "uint8"):
                            t_det = (t_det != 0).to(dtype=torch.uint8)
                    km_arr = normalize_key_mask_2d(t_det.contiguous().numpy(), B, TKV)
                    return _to_device_like(ref, km_arr)
            dt = getattr(t, "dtype", None)
            dt_str = str(getattr(dt, "name", dt))
            if dt == torch.bool or dt_str in ("torch.bool", "bool"):
                t = t.view(torch.uint8)
            elif dt != torch.uint8 and dt_str not in ("torch.uint8", "uint8"):
                if _capture.depth > 0:
                    raise CaptureError(
                        f"{self.name}: key_mask must have dtype uint8 or bool during CUDA Graph capture"
                    )
                t = (t != 0).to(dtype=torch.uint8)
            need_contig = hasattr(t, "is_contiguous") and callable(t.is_contiguous) and not t.is_contiguous()
            if need_contig:
                if _capture.depth > 0:
                    raise CaptureError(f"{self.name}: key_mask must be contiguous during CUDA Graph capture")
                t = t.contiguous()
            t2 = t.reshape((b_in, TKV))
            if b_in == B:
                return t2
            if _capture.depth > 0:
                raise CaptureError(
                    f"{self.name}: key_mask batch broadcast (b_in={b_in} != B={B}) allocates during CUDA Graph capture; "
                    f"pre-expand key_mask to ({B}, {TKV}) outside sleek.cuda.graph(...)"
                )
            return t2.expand((B, TKV)).contiguous()
        if hasattr(key_mask, "is_cuda") and key_mask.is_cuda:
            dt_str = str(getattr(key_mask, "dtype", ""))
            if "uint8" not in dt_str:
                raise TypeError(f"{self.name}: CUDA sleek.Tensor key_mask must be uint8, got {dt_str}")
            if len(km_shape) == 5 and km_shape[2] == 1 and km_shape[3] == 1 and km_shape[4] == TKV and (km_shape[0] * km_shape[1]) == B:
                return key_mask.reshape((B, TKV))
            if len(km_shape) == 4 and km_shape[1] == 1 and km_shape[2] == 1 and km_shape[3] == TKV and km_shape[0] == B:
                return key_mask.reshape((B, TKV))
            if len(km_shape) == 3 and km_shape[2] == TKV and (km_shape[0] * km_shape[1]) == B:
                return key_mask.reshape((B, TKV))
            if len(km_shape) == 2 and km_shape == (B, TKV):
                return key_mask
            if len(km_shape) == 1 and km_shape == (TKV,) and B == 1:
                return key_mask.reshape((1, TKV))
            raise ValueError(f"{self.name}: CUDA sleek.Tensor key_mask shape {km_shape} cannot zero-copy reshape to ({B}, {TKV})")
        if type(key_mask).__module__.startswith("sleek") and hasattr(key_mask, "to"):
            if _capture.depth > 0:
                raise CaptureError(
                    f"{self.name}: cannot transfer CPU key_mask to CUDA during CUDA Graph capture; "
                    "move key_mask to CUDA outside sleek.cuda.graph(...)"
                )
            from .dsl._oracle.model_oracles import normalize_key_mask_2d

            dt_str = str(getattr(key_mask.dtype, "name", key_mask.dtype)).removeprefix("sleek.")
            if dt_str == "bfloat16":
                import sleek

                from ._dtype import bf16_u16_to_f32

                km_np = bf16_u16_to_f32(key_mask.contiguous().view(sleek.uint16).numpy())
            elif not getattr(key_mask.dtype, "native", True):
                raise TypeError(
                    f"{self.name}: unsupported non-native CPU sleek.Tensor dtype {key_mask.dtype!r} for key_mask; "
                    "cast to uint8, bool, or float first"
                )
            else:
                km_np = key_mask.contiguous().numpy()
            km_arr = normalize_key_mask_2d(km_np, B, TKV)
            return _to_device_like(ref, km_arr)
        from .dsl._oracle.model_oracles import normalize_key_mask_2d

        km_arr = normalize_key_mask_2d(key_mask, B, TKV)
        return _to_device_like(ref, km_arr)

    def _fast_fwd_call(self, kwargs: dict[str, Any], *, stream: int | Any | None, is_foreign: bool = False) -> bool:
        """Zero-allocation thread-local eager launcher (30x lower Python dispatch overhead than full prepare())."""
        del is_foreign  # stream/capture checks strictly use _is_torch_tensor(...) across all tensor args
        from . import _capture, _native
        from ._hosted_launch import _struct_type

        if _capture.depth > 0:
            return False
        if getattr(self.fwd_kernel, "_mac", False) or getattr(self.fwd_kernel, "_raster", False):
            return False
        obj = self.fwd_kernel._ensure_loaded()
        schema = self._fast_schema
        if schema is None:
            _num_ct = {"float": ctypes.c_float, "int32_t": ctypes.c_int32, "uint32_t": ctypes.c_uint32, "int64_t": ctypes.c_int64}
            parsed: list[tuple[str, str, Any, bool, bool]] = []
            # Header params end with `(stream, ret)` -> match kwargs against all leading params
            n_kw = len(kwargs)
            if len(obj.params) < n_kw:
                return False
            for p in obj.params[:n_kw]:
                parts = p.split()
                tname, pname = parts[0], parts[-1].lstrip("*")
                if pname not in kwargs:
                    return False
                if "_Tensor_" in p:
                    fields = obj.structs[tname]
                    fnames = {f[1] for f in fields}
                    parsed.append((pname, "tensor", _struct_type(fields), "dynamic_shapes" in fnames, "dynamic_strides" in fnames))
                else:
                    ct = _num_ct.get(tname)
                    if ct is None:
                        return False
                    parsed.append((pname, "scalar", ct, False, False))
            self._fast_schema = parsed
            schema = parsed

        # Check all tensor inputs are contiguous CUDA tensors (fall back to full manifest checker otherwise)
        has_torch = False
        torch_dev: Any = None
        for pname, kind, _ct, _has_sh, _has_st in schema:
            if kind == "tensor":
                t = kwargs[pname]
                if not getattr(t, "is_cuda", False):
                    return False
                if hasattr(t, "is_contiguous") and callable(t.is_contiguous) and not t.is_contiguous():
                    return False
                if not has_torch and _is_torch_tensor(t) and getattr(t, "is_cuda", False):
                    has_torch = True
                    torch_dev = getattr(t, "device", None)

        if has_torch:
            _torch = sys.modules.get("torch")
            _cuda = getattr(_torch, "cuda", None) if _torch is not None else None
            if _cuda is not None and _cuda.is_available() and _cuda.is_current_stream_capturing():
                return False

        tls_state = getattr(self._fast_tls, "state", None)
        if tls_state is None:
            slots = []
            ptrs = []
            for _pname, kind, ct, has_sh, has_st in schema:
                buf = ct()
                slots.append((buf, kind, has_sh, has_st))
                ptrs.append(ctypes.addressof(buf))
            c_stream = ctypes.c_void_p(0)
            c_ret = ctypes.c_int32(0)
            ptrs.append(ctypes.addressof(c_stream))
            ptrs.append(ctypes.addressof(c_ret))
            arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            tls_state = (slots, c_stream, c_ret, arr, ctypes.addressof(arr), len(ptrs))
            self._fast_tls.state = tls_state

        slots, c_stream, c_ret, _arr, arr_addr, n_ptrs = tls_state
        for (pname, _k, _ct, _hs, _hst), (buf, kind, has_sh, has_st) in zip(schema, slots, strict=True):
            val = kwargs[pname]
            if kind == "scalar":
                buf.value = val
            else:
                buf.data = int(val.data_ptr())
                if has_sh:
                    shp = val.shape
                    ndim = len(shp)
                    ds = buf.dynamic_shapes
                    for i in range(len(ds)):
                        ds[i] = int(shp[i]) if i < ndim else 1
                if has_st:
                    st = val.stride()
                    dst = buf.dynamic_strides
                    # Contiguous row-major (leading_dim = ndim - 1): outer strides precede the unit innermost stride
                    if len(st) == 1 and len(dst) == 1:
                        dst[0] = int(val.shape[0])
                    elif len(st) == 2:
                        s0 = int(st[0])
                        dst[0] = s0
                        if len(dst) >= 2:
                            dst[1] = int(val.shape[0]) * int(val.shape[1])
                    else:
                        for i in range(len(dst)):
                            dst[i] = int(st[i]) if i < len(st) - 1 else 1
        if stream is not None:
            st_handle = _stream_handle_or_none(stream)
        else:
            sleek_h = int(_native.current_stream_handle())
            if _capture.depth == 0 and sleek_h == 0 and has_torch:
                torch_h = _torch_current_stream_handle(torch_dev)
                st_handle = 0 if torch_h is None else int(torch_h)
            else:
                st_handle = sleek_h
        c_stream.value = st_handle
        c_ret.value = 0
        obj.entry(arr_addr, n_ptrs)
        if c_ret.value:
            raise RuntimeError(f"sleek.compile: {self.name}: kernel launch failed with status {c_ret.value}")
        if _capture.depth > 0:
            pdl_safe, pdl_reason = _capture.pdl_verdict_for_cobject(obj)
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=pdl_safe,
                reason=pdl_reason,
                stream_handle=st_handle,
            )
        return True

    def __call__(
        self,
        q: Any,
        k: Any,
        v: Any,
        *,
        scale: float | None = None,
        window: int | None = None,
        q_offset: int = 0,
        block_mask: Any = None,
        doc_id: Any = None,
        key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        out: Any = None,
        lse: Any = None,
        return_lse: bool = False,
        stream: int | Any | None = None,
    ):
        """Run forward attention on 4-D ``(B, H, T, D)`` (batched) or 3-D ``(T, H, D)`` CUDA tensors."""
        from ._tensor_checks import _allocation_stream, _bump_version, _pick_stream_ref, _record_foreign_stream
        from .ptx import resolve_stream

        batched = bool(self.variant.batched)
        if batched:
            if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
                raise ValueError(
                    f"{self.name}: batched=True expects 4-D (B, H, T, D) tensors, got q={tuple(q.shape)}"
                )
            B, Hq, T, D = (int(x) for x in q.shape)
            Bk, Hkv, TKV, Dk = (int(x) for x in k.shape)
            if (Bk, Dk) != (B, D) or tuple(int(x) for x in v.shape) != (B, Hkv, TKV, D):
                raise ValueError(f"{self.name}: incompatible q/k/v shapes {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
        else:
            if q.dim() == 4:
                if int(q.shape[0]) != 1:
                    raise ValueError(
                        f"{self.name}: compiled with batched=False (3-D); pass B=1 or set AttentionVariant(..., batched=True)"
                    )
                # Accept (1, H, T, D) only if caller transposes or uses batched=True
                raise ValueError(
                    f"{self.name}: compiled with batched=False expecting 3-D (T, H, D); use AttentionVariant(..., batched=True) for 4-D (B, H, T, D)"
                )
            B = 1
            T, Hq, D = (int(x) for x in q.shape)
            TKV, Hkv, _ = (int(x) for x in k.shape)

        bm_items = _block_mask_tensor_items(block_mask)
        stream_ref = _pick_stream_ref([
            ("q", q),
            ("k", k),
            ("v", v),
            ("out", out),
            ("lse", lse),
            ("doc_id", doc_id),
            ("key_mask", key_mask),
            ("head_bias", head_bias),
            ("score_bias", score_bias),
            *bm_items,
        ])
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        qkv_dt = "float16" if self.variant.precision == "f16" else "bfloat16"

        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            if batched:
                o_t = out if out is not None else _alloc_like(stream_ref, (B, Hq, T, D), qkv_dt)
                lse_t = lse if lse is not None else _alloc_like(stream_ref, (B, Hq, T), "float32")
                q_view = q.reshape((B * Hq * T, D))
                k_view = k.reshape((B * Hkv * TKV, D))
                v_view = v.reshape((B * Hkv * TKV, D))
                o_view = o_t.reshape((B * Hq * T, D))
                lse_view = lse_t.reshape((B * Hq, T))
            else:
                o_t = out if out is not None else _alloc_like(stream_ref, (T, Hq, D), qkv_dt)
                lse_t = lse if lse is not None else _alloc_like(stream_ref, (T, Hq), "float32")
                q_view = q.reshape((T, Hq * D))
                k_view = k.reshape((TKV, Hkv * D))
                v_view = v.reshape((TKV, Hkv * D))
                o_view = o_t.reshape((T, Hq * D))
                lse_view = lse_t

            eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
            eff_win = int(self.variant.window if window is None else window)
            kwargs: dict[str, Any] = {
                "q": q_view,
                "k": k_view,
                "v": v_view,
                "o": o_view,
                "lse": lse_view,
                "t_len": int(T),
                "tkv": int(TKV),
                "h_q": int(Hq),
                "h_kv": int(Hkv),
                "q_offset": int(q_offset),
                "window": int(eff_win),
                "scale": float(eff_scale),
            }
            if batched:
                kwargs["batch_size"] = int(B)
            # Validate & prepare all non-launching auxiliary inputs BEFORE _prepare_block_mask_fwd
            # so any validation error or CaptureError aborts before GPU CSR-builder kernels launch.
            if self.variant.block_mask and block_mask is not None:
                from .dsl.block_mask import BlockMask

                if not isinstance(block_mask, BlockMask):
                    raise TypeError(f"Expected BlockMask, got {type(block_mask).__name__}")
            if self.variant.doc_mask:
                eff_doc = doc_id if doc_id is not None else getattr(block_mask, "doc_id", None)
                if eff_doc is None:
                    raise ValueError(f"{self.name}: doc_mask=True requires doc_id tensor (shape {(B, T)})")
                did = _to_device_like(stream_ref, eff_doc)
                kwargs["doc_id"] = did.reshape((B, T)) if did.dim() == 1 else did
            if self.variant.key_mask:
                kwargs["key_mask"] = self._prepare_key_mask(key_mask, B=B, TKV=TKV, ref=stream_ref)
            if self.variant.head_bias:
                if head_bias is None:
                    raise ValueError(f"{self.name}: head_bias=True requires head_bias tensor (shape {(Hq,)})")
                kwargs["head_bias"] = _to_device_like(stream_ref, head_bias).reshape((Hq,))
            if self.variant.score_bias:
                sb_dev, sb_div, sb_bs, sb_hs, sb_qs = self._prepare_score_bias(
                    score_bias, B=B, Hq=Hq, T=T, TKV=TKV, ref=stream_ref,
                )
                kwargs["score_bias"] = sb_dev
                kwargs["sb_b_div"] = sb_div
                kwargs["sb_b_stride"] = sb_bs
                kwargs["sb_h_stride"] = sb_hs
                kwargs["sb_q_stride"] = sb_qs
            if self.variant.block_mask:
                nb_d, idx_d, bm_bs, bm_hs, n_qb = self._prepare_block_mask_fwd(
                    block_mask, B=B, Hq=Hq, T=T, TKV=TKV, doc_id=doc_id, ref=stream_ref, stream=eff_stream
                )
                kwargs["kv_num_blocks"] = nb_d
                kwargs["kv_indices"] = idx_d
                kwargs["bm_b_stride"] = bm_bs
                kwargs["bm_h_stride"] = bm_hs
                kwargs["n_q_blocks"] = n_qb

            if not self._fast_fwd_call(
                kwargs,
                stream=eff_stream,
                is_foreign=(_is_torch_tensor(stream_ref) and bool(getattr(stream_ref, "is_cuda", False))),
            ):
                self.fwd_kernel(stream=eff_stream, **kwargs)
            _bump_version(o_t)
            _bump_version(lse_t)
            if foreign_ext is not None:
                seen_ids: set[int] = set()
                live_fwd: list[Any] = [
                    q, k, v, o_t, lse_t, doc_id, key_mask, head_bias, score_bias,
                    *(t for _, t in bm_items),
                ]
                for v_kw in kwargs.values():
                    if hasattr(v_kw, "data_ptr"):
                        live_fwd.append(v_kw)
                for t in live_fwd:
                    if t is not None and id(t) not in seen_ids:
                        seen_ids.add(id(t))
                        _record_foreign_stream(t, foreign_ext)
        return (o_t, lse_t) if return_lse else o_t

    def _ensure_bwd(
        self,
        *,
        nondet_dq: bool = False,
        cta_group: int | None = None,
        use_pdl: bool = False,
        persistent: bool | None = None,
        load_objects: bool = True,
    ):
        eff_pers = bool(persistent) if persistent is not None else False
        key = (bool(nondet_dq), cta_group, bool(use_pdl), eff_pers)
        got = self._bwd_cache.get(key)
        if got is not None and (not load_objects or got[1] is not None):
            return got
        with self._bwd_lock:
            got = self._bwd_cache.get(key)
            if got is not None and (not load_objects or got[1] is not None):
                return got
            from . import _capture
            from ._errors import CaptureError

            if _capture.depth > 0:
                raise CaptureError(
                    f"sleek.compile: {self.name} backward: cannot compile or load backward kernels during "
                    "CUDA Graph capture; warm up backward eagerly outside sleek.cuda.graph(...) first"
                )
            from .remote.attn_bwd import compile_attention_bwd_aot, preflight_attention_bwd

            bwd_art = got[0] if got is not None else compile_attention_bwd_aot(
                self.variant,
                target=self.target,
                cta_group=cta_group,
                nondet_dq=nondet_dq,
                use_pdl=bool(use_pdl),
                persistent=persistent,
                cache_dir=self._cache_dir,
            )
            pf = preflight_attention_bwd(bwd_art, allow_spill=self._allow_spill)
            if not pf.ok:
                raise RuntimeError(f"sleek.compile: backward preflight failed for {self.name}: {'; '.join(pf.errors)}")
            if not load_objects:
                self._bwd_cache[key] = (bwd_art, None)
                return bwd_art, None
            objs: dict[str, _CObject] = {}
            for st_name in ("preprocess", "main_bwd", "dq_postprocess"):
                st = bwd_art.stages[st_name]
                ck = f"{bwd_art.cache_key}:{st_name}"
                co = _BWD_OBJS_CACHE.get(ck)
                if co is None:
                    co = _CObject(Path(st["so_path"]), Path(st["header_path"]).read_text(encoding="utf-8"))
                    _BWD_OBJS_CACHE[ck] = co
                objs[st_name] = co
            self._bwd_cache[key] = (bwd_art, objs)
            return bwd_art, objs

    def backward(
        self,
        q: Any,
        k: Any,
        v: Any,
        o: Any,
        lse: Any,
        do: Any,
        *,
        scale: float | None = None,
        block_mask: Any = None,
        doc_id: Any = None,
        key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        d_score_bias: Any = None,
        return_d_score_bias: bool = False,
        nondet_dq: bool = False,
        cta_group: int | None = None,
        use_pdl: bool = False,
        persistent: bool | None = None,
        out: tuple[Any, Any, Any] | None = None,
        scratch: tuple[Any, Any, Any, Any] | None = None,
        stream: int | Any | None = None,
    ):
        """Run verified 3-kernel Blackwell backward on 4-D ``(B, H, T, D)`` tensors -> ``(dq, dk, dv)`` (or ``+ d_score_bias``).

        Pass pre-allocated ``out=(dq, dk, dv)`` and ``scratch=(lse_log2, delta, dq_accum, dq_sem)``
        for zero-allocation static-slab / CUDA-graph execution.
        """
        from . import _capture, cuda as _cuda_mod
        from ._tensor_checks import _allocation_stream, _bump_version, _pick_stream_ref, _record_foreign_stream
        from .ptx import resolve_stream

        if return_d_score_bias and not self.variant.score_bias_grad:
            raise ValueError(
                f"{self.name} backward: return_d_score_bias=True requires AttentionVariant(..., score_bias=True, score_bias_grad=True)"
            )
        bwd_art, objs = self._ensure_bwd(
            nondet_dq=nondet_dq,
            cta_group=cta_group,
            use_pdl=use_pdl,
            persistent=persistent,
        )
        B, Hq, T, D = (int(x) for x in q.shape)
        _, Hkv, TKV, _ = (int(x) for x in k.shape)
        if T != TKV:
            raise ValueError(f"{self.name} backward currently requires T == TKV, got T={T}, TKV={TKV}")
        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))

        bm_items = _block_mask_tensor_items(block_mask)
        ref_items: list[tuple[str, Any]] = [
            ("q", q),
            ("k", k),
            ("v", v),
            ("o", o),
            ("lse", lse),
            ("do", do),
            ("doc_id", doc_id),
            ("key_mask", key_mask),
            ("head_bias", head_bias),
            ("score_bias", score_bias),
            ("d_score_bias", d_score_bias),
            *bm_items,
        ]
        if out is not None:
            ref_items.extend((f"out[{i}]", t) for i, t in enumerate(out))
        if scratch is not None:
            ref_items.extend((f"scratch[{i}]", t) for i, t in enumerate(scratch))
        stream_ref = _pick_stream_ref(ref_items)
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)
        is_torch_ref = _is_torch_tensor(stream_ref) and bool(getattr(stream_ref, "is_cuda", False))

        bwd_q_blk = int(getattr(bwd_art, "q_block_size", 128))
        bwd_kv_blk = int(getattr(bwd_art, "kv_block_size", 256 if bwd_art.cta_group == 2 else 128))
        qb = (T + bwd_q_blk - 1) // bwd_q_blk
        # SM10x fragment-order preprocess/main_bwd/postprocess zero and index full q_block_size tiles
        # (qb * bwd_q_blk rows) of lse_log2, delta, and dq_accum; pad T up to qb * bwd_q_blk so arbitrary
        # non-tile-aligned sequence lengths never write or TMA-load past the end of the scratch buffers.
        t_pad = qb * bwd_q_blk
        qkv_dt = "float16" if getattr(self.variant, "precision", "bf16") == "f16" else "bfloat16"

        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            if scratch is not None:
                lse_log2, delta, dq_accum, dq_sem = scratch
                if int(lse_log2.shape[-1]) < t_pad or int(delta.shape[-1]) < t_pad or int(dq_accum.shape[-2]) < t_pad:
                    raise ValueError(
                        f"{self.name} backward: scratch buffers must cover t_pad={t_pad} (T={T}, q_block_size={bwd_q_blk}); "
                        f"got lse_log2={tuple(lse_log2.shape)}, delta={tuple(delta.shape)}, dq_accum={tuple(dq_accum.shape)}"
                    )
            else:
                lse_log2 = _alloc_like(stream_ref, (B, Hq, t_pad), "float32")
                delta = _alloc_like(stream_ref, (B, Hq, t_pad), "float32")
                dq_accum = _alloc_like(stream_ref, (B, Hq, t_pad, D), "float32")
                dq_sem = None
                if not nondet_dq:
                    sem_shape = (B, Hq, qb, 2) if bwd_art.cta_group == 2 else (B, Hq, qb)
                    dq_sem = _alloc_like(stream_ref, sem_shape, "int32")

            if out is not None:
                dq, dk, dv = out
            else:
                dq = _alloc_like(stream_ref, (B, Hq, T, D), qkv_dt)
                dk = _alloc_like(stream_ref, (B, Hkv, T, D), qkv_dt)
                dv = _alloc_like(stream_ref, (B, Hkv, T, D), qkv_dt)

            # Prepare ALL Stage-2/3 validations, allocations, and auxiliary buffers BEFORE launching Stage 1
            # so any validation error or CaptureError aborts cleanly without half-capturing Stage 1.
            n_kv_tiles = (T + bwd_kv_blk - 1) // bwd_kv_blk
            use_gqa_split = (
                str(self.target).startswith("sm_12")
                and Hq > Hkv
                and (Hq % Hkv) == 0
                and out is None
                and _capture.depth == 0
                and (n_kv_tiles * Hkv * B) < 160
            )
            dk_run = _alloc_like(stream_ref, (B, Hq, T, D), qkv_dt) if use_gqa_split else dk
            dv_run = _alloc_like(stream_ref, (B, Hq, T, D), qkv_dt) if use_gqa_split else dv
            nk_fold = None
            if use_gqa_split:
                from .autograd._fast_norms import get_gqa_fold_dkv_kernel

                nk_fold = get_gqa_fold_dkv_kernel(self.target, False)

            main_args: list[Any] = [q, k, v, do, lse_log2, delta, dq_accum, dk_run, dv_run]
            if not nondet_dq:
                main_args.append(dq_sem)
            # Validate block_mask presence/type and prepare all non-launching auxiliary inputs BEFORE
            # _adapt_block_mask so any validation error or CaptureError aborts before GPU CSR builders launch.
            bm_in: Any = None
            if self.variant.block_mask:
                from .dsl.block_mask import BlockMask, create_block_mask, document_block_mask

                bm_in = block_mask
                if bm_in is None:
                    if _capture.depth > 0:
                        from ._errors import CaptureError

                        raise CaptureError(
                            f"{self.name} backward: cannot construct BlockMask on host during CUDA Graph capture; "
                            "pre-build block_mask outside sleek.cuda.graph(...)"
                        )
                    if not (self.variant.doc_mask and doc_id is not None) and self.variant.mask_mod is None:
                        raise ValueError(f"{self.name} backward: block_mask=True requires block_mask=...")
                elif not isinstance(bm_in, BlockMask):
                    raise TypeError(f"Expected BlockMask, got {type(bm_in).__name__}")

            did_arg: Any = None
            if self.variant.doc_mask:
                eff_doc = doc_id if doc_id is not None else getattr(block_mask, "doc_id", None)
                if eff_doc is None:
                    raise ValueError(f"{self.name} backward: doc_mask=True requires doc_id")
                did = _to_device_like(stream_ref, eff_doc)
                did_arg = did.reshape((B, T)) if did.dim() == 1 else did
            km_arg: Any = None
            if self.variant.key_mask:
                km_arg = self._prepare_key_mask(key_mask, B=B, TKV=T, ref=stream_ref)
            hb_arg: Any = None
            if self.variant.head_bias:
                if head_bias is None:
                    raise ValueError(f"{self.name} backward: head_bias=True requires head_bias")
                hb_arg = _to_device_like(stream_ref, head_bias).reshape((Hq,))
            sb_dev: Any = None
            sb_scalars: list[int] = []
            dsb_out: Any = None
            if self.variant.score_bias:
                sb_dev, sb_div, sb_bs, sb_hs, sb_qs = self._prepare_score_bias(
                    score_bias, B=B, Hq=Hq, T=T, TKV=T, ref=stream_ref,
                )
                sb_scalars = [sb_div, sb_bs, sb_hs, sb_qs]
                if self.variant.score_bias_grad:
                    if d_score_bias is not None:
                        dsb_out = d_score_bias
                    else:
                        sb_orig_shape = tuple(int(x) for x in score_bias.shape)
                        dsb_out = _alloc_like(stream_ref, sb_orig_shape, "float32")

            bm_bwd: Any = None
            if self.variant.block_mask:
                bm = bm_in
                if bm is None:
                    if self.variant.doc_mask and doc_id is not None:
                        doc_np = doc_id.cpu().numpy() if hasattr(doc_id, "cpu") else doc_id
                        bm = document_block_mask(
                            doc_id=doc_np,
                            causal=self.variant.causal,
                            window=int(self.variant.window),
                            q_block_size=bwd_q_blk,
                            kv_block_size=bwd_kv_blk,
                        )
                    else:
                        bm = create_block_mask(
                            self.variant.mask_mod,
                            B=B,
                            H=Hq,
                            Q_LEN=T,
                            KV_LEN=T,
                            q_block_size=bwd_q_blk,
                            kv_block_size=bwd_kv_blk,
                        )
                bm_bwd = _adapt_block_mask(bm, bwd_q_blk, bwd_kv_blk, h_kv=Hkv, stream=eff_stream)
                bm_b, bm_h, n_kvb = bm_bwd.q_num_blocks.shape
                mqb = bm_bwd.q_indices.shape[-1]
                dev_key = ("torch", str(stream_ref.device), bool(nondet_dq)) if is_torch_ref else ("sleek", 0, bool(nondet_dq))
                dev_cache = getattr(bm_bwd, "_dev_bwd_cache", None)
                if dev_cache is None:
                    dev_cache = {}
                    bm_bwd._dev_bwd_cache = dev_cache
                hit = dev_cache.get(dev_key)
                if hit is not None:
                    q_nb_d, q_idx_d, q_sem_d = hit
                else:
                    q_nb_d = _to_device_like(stream_ref, bm_bwd.q_num_blocks.reshape(-1))
                    q_idx_d = _to_device_like(stream_ref, bm_bwd.q_indices.reshape(-1, mqb))
                    q_sem_d = None if nondet_dq else _to_device_like(stream_ref, bm_bwd.q_sem_ranks.reshape(-1, mqb))
                    dev_cache[dev_key] = (q_nb_d, q_idx_d, q_sem_d)
                main_args.extend([q_nb_d, q_idx_d])
                if not nondet_dq:
                    main_args.append(q_sem_d)
            if self.variant.doc_mask:
                main_args.append(did_arg)
            if self.variant.key_mask:
                main_args.append(km_arg)
            if self.variant.head_bias:
                main_args.append(hb_arg)
            if self.variant.score_bias:
                main_args.append(sb_dev)
                if self.variant.score_bias_grad:
                    main_args.append(dsb_out.reshape((-1,)))
            main_args.extend([B, T, Hq, Hkv, eff_scale])
            if self.variant.block_mask:
                bm_b, bm_h, n_kvb = bm_bwd.q_num_blocks.shape
                main_args.extend([bm_h if bm_b > 1 else 0, 1 if bm_h > 1 else 0, int(n_kvb)])
            if self.variant.score_bias:
                main_args.extend(sb_scalars)

            def _bwd_stage_pdl(stage_name: str) -> tuple[bool, str]:
                if not use_pdl:
                    return (False, "pdl=False")
                st_meta = (bwd_art.stages or {}).get(stage_name) or {}
                st_lint = st_meta.get("lint") if isinstance(st_meta, dict) else None
                cand = st_lint if isinstance(st_lint, dict) else (st_meta if isinstance(st_meta, dict) else None)
                return _capture.eval_pdl_lint_dict(cand, missing_reason="bwd_stage/no pdl_lint metadata")

            def _invoke_bwd_stage(stage_name: str, obj: _CObject, stage_args: list[Any]) -> None:
                if _call_raw_cobject is _DEFAULT_CALL_RAW_COBJECT:
                    st_ok, st_reason = _bwd_stage_pdl(stage_name)
                    _call_raw_cobject(
                        obj,
                        stage_args,
                        stream=eff_stream,
                        is_foreign=is_torch_ref,
                        name=f"{self.name}.{stage_name}",
                        pdl_safe=st_ok,
                        pdl_reason=st_reason,
                    )
                else:
                    _call_raw_cobject(obj, stage_args, stream=eff_stream, is_foreign=is_torch_ref)

            # Stage 1: preprocess (computes delta, lse_log2 = lse * log2(e), zeroes dq_accum [& dq_sem])
            # Header parameter order: (do, o, lse, delta, lse_log2, dq_accum[, dq_sem], B, T, Hq, Hkv)
            pre_args: list[Any] = [do, o, lse, delta, lse_log2, dq_accum]
            if not nondet_dq:
                pre_args.append(dq_sem)
            pre_args.extend([B, T, Hq, Hkv])
            _invoke_bwd_stage("preprocess", objs["preprocess"], pre_args)

            # Zero d_score_bias accumulator on the resolved stream right before Stage 2 main_bwd
            if dsb_out is not None:
                if not _is_torch_tensor(dsb_out) and eff_stream is not None:
                    with _cuda_mod.stream(eff_stream):
                        dsb_out.zero_()
                else:
                    dsb_out.zero_()

            # Stage 2: main 5-MMA Blackwell backward (sm_12x warp-MMA or sm_10x tcgen05)
            _invoke_bwd_stage("main_bwd", objs["main_bwd"], main_args)

            if nk_fold is not None:
                bhkv = B * Hkv
                td4 = (T * D) // 4
                nk_fold.launch(
                    ((td4 + 255) // 256, bhkv, 1),
                    (256, 1, 1),
                    [
                        ("u64", int(dk_run.data_ptr())),
                        ("u64", int(dv_run.data_ptr())),
                        ("u64", int(dk.data_ptr())),
                        ("u64", int(dv.data_ptr())),
                        ("u32", td4),
                        ("u32", Hq // Hkv),
                    ],
                    stream=eff_stream,
                )

            # Stage 3: dq_postprocess (FP32 dq_accum * sm_scale -> BF16 dq)
            post_args = [dq_accum, dq, B, T, Hq, eff_scale]
            _invoke_bwd_stage("dq_postprocess", objs["dq_postprocess"], post_args)

            _bump_version(dq)
            _bump_version(dk)
            _bump_version(dv)
            if dsb_out is not None:
                _bump_version(dsb_out)

            if foreign_ext is not None:
                seen_ids: set[int] = set()
                live_bwd: list[Any] = [
                    q, k, v, o, lse, do, dq, dk, dv, lse_log2, delta, dq_accum, dq_sem,
                    dk_run, dv_run, dsb_out, doc_id, key_mask, head_bias, score_bias, d_score_bias,
                    *(t for _, t in bm_items),
                    *(t for _, t in _block_mask_tensor_items(bm_bwd)),
                ]
                for item in main_args:
                    if hasattr(item, "data_ptr"):
                        live_bwd.append(item)
                for t in live_bwd:
                    if t is not None and id(t) not in seen_ids:
                        seen_ids.add(id(t))
                        _record_foreign_stream(t, foreign_ext)
        if return_d_score_bias:
            return dq, dk, dv, dsb_out
        return dq, dk, dv

    def __repr__(self) -> str:
        return (
            f"CompiledAttention({self.name!r}, target={self.target!r}, "
            f"batched={self.variant.batched}, block_mask={self.variant.block_mask}, "
            f"regs={self.artifact.regs}, stack={self.artifact.stack_bytes}B)"
        )


def compile(
    obj: Any,
    *,
    target: str | None = None,
    pins: dict[str, Any] | None = None,
    use_tuned: bool = False,
    tuned_dims: dict[str, int] | None = None,
    tune_cache_dir: str | Path | None = None,
    allow_spill: bool = False,
    fresh: bool = False,
    cache_dir: str | Path | None = None,
    catalog: str | Path | None = None,
    verify_binary: bool = False,
    preload: bool = False,
) -> CompiledKernel | CompiledAttention:
    """Compile a Sleek ``@kernel`` ``Program``, ``AttentionVariant``, ``ExternalKernel``, or catalog name on CPU.

    Returns a directly callable object backed by Sleek's content-addressed ``.so`` cache, enforcing
    ``sleek-ptx`` fence lint, ``0 B`` local-memory stack preflight (unless ``allow_spill=True``),
    and manifest contracts before every launch. Accepts both ``sleek.Tensor`` and ``torch.Tensor``.
    When ``use_tuned=True``, saved winning schedule pins from ``TuneCache`` are applied automatically
    before explicit ``pins`` overrides. Pass ``verify_binary=True`` to force live ``cuobjdump``/
    ``nvdisasm``/``objdump`` re-inspection even on AOT cache hits. Pass ``preload=True`` to call
    ``.load()`` on the returned handle so its cubin is device-loaded before any ``CUDAGraph`` capture.
    """
    from . import CaptureError, _capture
    from ._aot import compile_program_aot
    from .dsl.attention import AttentionVariant

    if _capture.depth > 0:
        raise CaptureError(
            "sleek.compile: cannot compile kernels during CUDA graph capture; "
            "compile and warm up kernels outside sleek.cuda.graph(...)"
        )

    eff_target = _resolve_default_target(target)
    eff_pins: dict[str, Any] | None = dict(pins) if pins else None
    tuned_source: str | None = None
    applied_tuned_pins: dict[str, Any] | None = None
    if use_tuned:
        from ._aot import resolve_program as _resolve_prog
        from .dsl._core.base import EmitError as _EmitError
        from .dsl._core.plan.core import make_plan as _mp
        from .dsl._verify.autotune_core import TuneCache

        if isinstance(obj, AttentionVariant):
            probe_prog = obj.program(target=eff_target)
        elif isinstance(obj, str):
            try:
                probe_prog, _ = _resolve_prog(obj, catalog=catalog, target=eff_target)
            except (KeyError, FileNotFoundError, ValueError, _EmitError):
                probe_prog = obj
        else:
            probe_prog = obj
        if hasattr(probe_prog, "graph"):
            _UNSET = object()
            old_t = getattr(probe_prog, "target", _UNSET)
            had_t = old_t is not _UNSET
            try:
                probe_prog.target = eff_target
                core_h = str(_mp(probe_prog)["program.core"])
            except (KeyError, ValueError, _EmitError):
                core_h = ""
            finally:
                if had_t:
                    probe_prog.target = old_t
                elif hasattr(probe_prog, "target"):
                    delattr(probe_prog, "target")
            if core_h:
                rec = TuneCache(tune_cache_dir).find_best(
                    core_hash=core_h,
                    target=eff_target,
                    dims=tuned_dims,
                    nearest=(tuned_dims is not None),
                )
                if rec and isinstance(rec.get("best_pins"), dict):
                    tuned_source = str(rec.get("_match_kind", "exact"))
                    applied_tuned_pins = dict(rec["best_pins"])
                    merged = dict(rec["best_pins"])
                    if eff_pins:
                        merged.update(eff_pins)
                    eff_pins = merged

    if isinstance(obj, AttentionVariant):
        prog = obj.program(target=eff_target)
        art = compile_program_aot(
            prog,
            target=eff_target,
            pins=eff_pins,
            fresh=fresh,
            cache_dir=cache_dir,
            catalog=catalog,
        )
        rep = _preflight_report_from_artifact(
            art,
            max_stack_bytes=(-1 if allow_spill else 0),
            verify_binary=verify_binary,
        )
        if not rep.preflight_ok:
            raise RuntimeError(f"sleek.compile: preflight failed for {art.name}: {'; '.join(rep.errors)}")
        from .dsl._core.plan.core import make_plan

        plan = make_plan(prog)
        fk = CompiledKernel(
            art,
            program=prog,
            allow_spill=allow_spill,
            tuned_source=tuned_source,
            tuned_pins=applied_tuned_pins,
            preflight_report=rep,
        )
        attn = CompiledAttention(
            obj,
            target=eff_target,
            fwd_kernel=fk,
            plan=plan,
            allow_spill=allow_spill,
            cache_dir=cache_dir,
        )
        if preload:
            attn.load()
        return attn

    art = compile_program_aot(
        obj,
        target=eff_target,
        pins=eff_pins,
        fresh=fresh,
        cache_dir=cache_dir,
        catalog=catalog,
        allow_spill=allow_spill,
    )
    rep = _preflight_report_from_artifact(
        art,
        max_stack_bytes=(-1 if allow_spill else 0),
        verify_binary=verify_binary,
    )
    if not rep.preflight_ok:
        raise RuntimeError(f"sleek.compile: preflight failed for {art.name}: {'; '.join(rep.errors)}")
    ck = CompiledKernel(
        art,
        program=(obj if not isinstance(obj, str) else None),
        allow_spill=allow_spill,
        tuned_source=tuned_source,
        tuned_pins=applied_tuned_pins,
        preflight_report=rep,
    )
    if preload:
        ck.load()
    return ck
