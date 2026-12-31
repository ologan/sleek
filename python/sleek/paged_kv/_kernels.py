# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT paged-KV compilation caches, precompilation, and runtime launchers."""
from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, load_aot_cobject, precompile_cute_factories
from .._hosted_launch import _stream_handle_or_none
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _is_exact_same_buffer,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ._allocator import _BLOCK_SHIFT

PAGED_KV_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
_SUPPORTED_KV_DTYPES: tuple[str, ...] = ("bfloat16", "float8_e4m3fn", "int8")
_KV_ELEM_BYTES: dict[str, int] = {"bfloat16": 2, "float8_e4m3fn": 1, "int8": 1}
_KV_DTYPE_TAG: dict[str, str] = {"bfloat16": "bf16", "float8_e4m3fn": "e4m3", "int8": "i8"}
_SCALE_KIND_TAG: dict[int, str] = {0: "ns", 1: "pthf32", 2: "pthe8m0", 3: "phf32"}
_CUTE_MOD = "sleek.paged_kv._cute_kernels"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute_kernels.py")
_MAX_SPLIT_KV = 32
_MAX_GRID_X = 0x7FFFFFFF
_MAX_GRID_YZ = 65535
_EXT_PRECOMPILE_COMBOS: tuple[tuple[str, str], ...] = (
    ("bfloat16", "bfloat16"),
    ("float8_e4m3fn", "float8_e4m3fn"),
    ("int8", "int8"),
    ("bfloat16", "float8_e4m3fn"),
    ("bfloat16", "int8"),
)
_EXT_EXTRA_ASYM_COMBOS: tuple[tuple[str, str], ...] = (
    ("float8_e4m3fn", "bfloat16"),
    ("int8", "bfloat16"),
)
_SCALE_MODE_TO_KIND: dict[str, int] = {
    "per_token_head": 1,
    "per_head": 3,
}

# Exact C-ABI parameter-type signatures for all 11 CuTe AOT factories.
_WRITE_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 5 + ("uint32_t",) * 2 + ("int32_t",) * 2 + ("cudaStream_t",)
_WRITE_Q_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 7 + ("uint32_t",) * 2 + ("int32_t",) * 2 + ("cudaStream_t",)
_ROPE_WRITE_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 9 + ("uint32_t",) * 4 + ("int32_t",) * 2 + ("cudaStream_t",)
_ROPE_WRITE_Q_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 11 + ("uint32_t",) * 4 + ("int32_t",) * 2 + ("cudaStream_t",)
_DECODE_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 7 + ("uint32_t",) * 7 + ("float",) * 3 + ("uint32_t",) + ("int32_t",) * 3 + ("cudaStream_t",)
_DECODE_EXT_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 9 + ("uint32_t",) * 9 + ("float",) * 3 + ("uint32_t",) + ("int32_t",) * 3 + ("cudaStream_t",)
_SPLIT_REDUCE_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 4 + ("uint32_t",) * 4 + ("int32_t",) * 3 + ("cudaStream_t",)
_WAD_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 12 + ("uint32_t",) * 10 + ("float",) * 3 + ("uint32_t",) + ("int32_t",) * 3 + ("cudaStream_t",)
_PREFILL_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 8 + ("uint32_t",) * 9 + ("float",) * 3 + ("uint32_t",) + ("int32_t",) * 3 + ("cudaStream_t",)
_PREFILL_EXT_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 10 + ("uint32_t",) * 10 + ("float",) * 3 + ("uint32_t",) + ("int32_t",) * 3 + ("cudaStream_t",)
_GATHER_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 7 + ("uint32_t",) * 7 + ("int32_t",) * 2 + ("cudaStream_t",)

_C_PARAM_MAP: dict[str, type] = {
    "uint64_t": ctypes.c_uint64,
    "int64_t": ctypes.c_int64,
    "uint32_t": ctypes.c_uint32,
    "int32_t": ctypes.c_int32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _param_type_tuple(params: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in params:
        toks = raw.strip().split()
        out.append(" ".join(toks[:-1]) if len(toks) > 1 else toks[0])
    return tuple(out)


def _check_ptr_align(name: str, t: Any, align: int, fn_name: str) -> None:
    if align <= 1 or t is None:
        return
    numel_fn = getattr(t, "numel", None)
    if callable(numel_fn) and int(numel_fn()) == 0:
        return
    ptr = int(t.data_ptr())
    if (ptr & (align - 1)) != 0:
        raise ValueError(f"{fn_name}: {name} pointer 0x{ptr:x} must be {align}-byte aligned")


def _check_grid_bounds(gx: int, gy: int, gz: int, fn_name: str) -> None:
    if gx < 0 or gx > _MAX_GRID_X:
        raise ValueError(f"{fn_name}: grid_x={gx} exceeds CUDA limit [0, {_MAX_GRID_X}]")
    if gy < 0 or gy > _MAX_GRID_YZ:
        raise ValueError(f"{fn_name}: grid_y={gy} exceeds CUDA limit [0, {_MAX_GRID_YZ}]")
    if gz < 0 or gz > _MAX_GRID_YZ:
        raise ValueError(f"{fn_name}: grid_z={gz} exceeds CUDA limit [0, {_MAX_GRID_YZ}]")


def _check_no_overlap(
    outputs: Sequence[tuple[str, Any]],
    inputs: Sequence[tuple[str, Any]],
    fn_name: str,
    *,
    allow_exact: Sequence[tuple[str, str]] = (),
) -> None:
    allow_set = {(a, b) for a, b in allow_exact} | {(b, a) for a, b in allow_exact}
    for i, (on1, o1) in enumerate(outputs):
        if o1 is None:
            continue
        for on2, o2 in outputs[i + 1 :]:
            if o2 is None:
                continue
            if _ranges_overlap(o1, o2):
                raise ValueError(f"{fn_name}: output buffers {on1!r} and {on2!r} must not overlap")
        for in_n, inp in inputs:
            if inp is None:
                continue
            if (on1, in_n) in allow_set and _is_exact_same_buffer(o1, inp):
                continue
            if _ranges_overlap(o1, inp):
                raise ValueError(f"{fn_name}: output buffer {on1!r} must not overlap input buffer {in_n!r}")


class _ScalarAotRunner:
    """Zero-allocation thread-local C-ABI launcher for Layer-2 CuTe AOT ``_CObject``s."""

    __slots__ = ("_cobj", "_entry", "_arg_types", "_n_user", "_n_total", "_name", "_tls", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._name = name
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)
        ctypes_list: list[type] = []
        for raw in cobj.params:
            toks = raw.strip().split()
            cty = " ".join(toks[:-1]) if len(toks) > 1 else toks[0]
            ct = _C_PARAM_MAP.get(cty)
            if ct is None:
                raise RuntimeError(f"{name}: unsupported AOT scalar param {raw!r}")
            ctypes_list.append(ct)
        if not ctypes_list or cobj.params[-1].strip().split()[0] != "cudaStream_t":
            raise RuntimeError(f"{name}: expected trailing cudaStream_t in {cobj.params!r}")
        self._arg_types = tuple(ctypes_list[:-1])
        self._n_user = len(self._arg_types)
        self._n_total = self._n_user + 2
        self._tls = threading.local()

    def _get_tls(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st
        slots = tuple(ct(0) for ct in self._arg_types)
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        ptrs = [ctypes.addressof(s) for s in slots]
        ptrs.append(ctypes.addressof(c_stream))
        ptrs.append(ctypes.addressof(c_ret))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = (slots, c_stream, c_ret, arr, ctypes.addressof(arr))
        self._tls.state = st
        return st

    def launch_scalar(self, stream: Any, keep_tensors: tuple[Any, ...], *values: Any) -> None:
        if len(values) != self._n_user:
            raise RuntimeError(f"{self._name}: expected {self._n_user} args, got {len(values)}")
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)
        slots, c_stream, c_ret, _arr, arr_addr = self._get_tls()
        for slot, val in zip(slots, values, strict=True):
            slot.value = val
        if stream is None:
            st_h = int(_native.current_stream_handle())
        else:
            h = _stream_handle_or_none(stream)
            st_h = int(_native.current_stream_handle()) if h is None else int(h)
        c_stream.value = st_h
        c_ret.value = 0
        self._entry(arr_addr, self._n_total)
        if c_ret.value:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed with cudaError {c_ret.value}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


class _WriteKernelCompat:
    """Zero-alloc compatibility wrapper for ``PagedKVCache.write_tokens`` calling ``_get_write_kernel``."""

    __slots__ = ("_runner",)

    def __init__(self, runner: _ScalarAotRunner) -> None:
        self._runner = runner

    def launch(self, *, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any], stream: Any = None) -> None:
        del block
        k, v, kc, vc, slots, hkv, max_slots = args
        self._runner.launch_scalar(
            stream,
            (k, v, kc, vc, slots),
            int(k.data_ptr()),
            int(v.data_ptr()),
            int(kc.data_ptr()),
            int(vc.data_ptr()),
            int(slots.data_ptr()),
            int(hkv),
            int(max_slots),
            int(grid[0]),
            int(grid[1]),
        )


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], _ScalarAotRunner] = {}
_SM_COUNT_CACHE: dict[int, int] = {}


def _verify_param_types(cobj: Any, expected_param_types: tuple[str, ...] | None, export_name: str) -> None:
    if expected_param_types is None:
        return
    got = _param_type_tuple(cobj.params)
    if got != expected_param_types:
        raise RuntimeError(
            f"CuTe AOT ABI mismatch for {export_name!r}: expected param types {expected_param_types!r}, got {got!r}"
        )


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
    *,
    expected_param_types: tuple[str, ...] | None = None,
) -> _ScalarAotRunner:
    dev_id = int(_native.primary_device_ordinal())
    dev_key = (dev_id, *key)
    r = _RUNNER_CACHE.get(dev_key)
    if r is not None:
        _verify_param_types(r._cobj, expected_param_types, export_name)
        return r
    if _capture.depth > 0:
        from .._errors import CaptureError

        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(dev_key)
        if r is not None:
            _verify_param_types(r._cobj, expected_param_types, export_name)
            return r
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph() first."
            )
        art = compile_cute_factory_aot(
            _CUTE_MOD,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            allow_spill=False,
            mod_file=_CUTE_FILE,
        )
        obj = load_aot_cobject(art)
        _verify_param_types(obj, expected_param_types, export_name)
        r = _ScalarAotRunner(obj, export_name)
        _RUNNER_CACHE[dev_key] = r
        return r


def _kv_combo_tag(k_dtype: str, v_dtype: str, k_sk: int, v_sk: int) -> str:
    if k_dtype == "bfloat16" and v_dtype == "bfloat16":
        return "bf16"
    kt = _KV_DTYPE_TAG[k_dtype]
    vt = _KV_DTYPE_TAG[v_dtype]
    if k_sk == v_sk:
        sk_s = _SCALE_KIND_TAG[k_sk]
    else:
        sk_s = f"{_SCALE_KIND_TAG[k_sk]}_{_SCALE_KIND_TAG[v_sk]}"
    return f"{kt}_{vt}_{sk_s}"


def _get_decode_kernel(
    target: str,
    head_dim: int,
    block_size: int = 16,
    has_softcap: bool = False,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    del block_size, has_softcap
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    return _get_runner(
        ("decode", target, int(head_dim), use_pdl, use_l2),
        "make_paged_kv_decode_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_paged_kv_decode_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_DECODE_EXPECTED_PARAMS,
    )


def _get_write_kernel(
    target: str,
    head_dim: int,
    block_size: int = 16,
    *,
    pdl: bool = True,
) -> _WriteKernelCompat:
    del block_size
    use_pdl = bool(pdl) and supports_pdl(target)
    runner = _get_runner(
        ("write", target, int(head_dim), use_pdl),
        "make_paged_kv_write_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl},
        f"sleek_paged_kv_write_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_WRITE_EXPECTED_PARAMS,
    )
    return _WriteKernelCompat(runner)


def _get_write_quant_kernel(
    target: str,
    head_dim: int,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    return _get_runner(
        ("write_q", target, int(head_dim), k_dtype, v_dtype, k_sk, v_sk, use_pdl),
        "make_paged_kv_write_quant_kernel",
        {
            "head_dim": int(head_dim),
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "pdl": use_pdl,
        },
        f"sleek_paged_kv_write_q_{ctag}_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_WRITE_Q_EXPECTED_PARAMS,
    )


def _get_rope_write_kernel(
    target: str,
    head_dim: int,
    block_size: int = 16,
    interleaved: bool = False,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    del block_size
    use_pdl = bool(pdl) and supports_pdl(target)
    iv = bool(interleaved)
    iv_tag = "iv" if iv else "ni"
    return _get_runner(
        ("rope_write", target, int(head_dim), iv, use_pdl),
        "make_rope_and_write_paged_kv_kernel",
        {"head_dim": int(head_dim), "interleaved": iv, "pdl": use_pdl},
        f"sleek_rope_write_paged_kv_bf16_d{int(head_dim)}_{iv_tag}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_ROPE_WRITE_EXPECTED_PARAMS,
    )


def _get_rope_write_quant_kernel(
    target: str,
    head_dim: int,
    interleaved: bool,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    iv = bool(interleaved)
    iv_tag = "iv" if iv else "ni"
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    return _get_runner(
        ("rope_write_q", target, int(head_dim), iv, k_dtype, v_dtype, k_sk, v_sk, use_pdl),
        "make_rope_and_write_paged_kv_quant_kernel",
        {
            "head_dim": int(head_dim),
            "interleaved": iv,
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "pdl": use_pdl,
        },
        f"sleek_rope_write_q_paged_kv_{ctag}_d{int(head_dim)}_{iv_tag}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_ROPE_WRITE_Q_EXPECTED_PARAMS,
    )


def _get_prefill_kernel(
    target: str,
    head_dim: int,
    block_size: int = 16,
    has_softcap: bool = False,
    packed: bool = True,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    del block_size, has_softcap, packed
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    return _get_runner(
        ("prefill", target, int(head_dim), use_pdl, use_l2),
        "make_paged_kv_prefill_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_paged_kv_prefill_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_PREFILL_EXPECTED_PARAMS,
    )


def _get_prefill_ext_kernel(
    target: str,
    head_dim: int,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    return _get_runner(
        ("prefill_ext", target, int(head_dim), k_dtype, v_dtype, k_sk, v_sk, use_pdl, use_l2),
        "make_paged_kv_prefill_ext_kernel",
        {
            "head_dim": int(head_dim),
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "pdl": use_pdl,
            "l2_256b": use_l2,
        },
        f"sleek_paged_kv_prefill_ext_{ctag}_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_PREFILL_EXT_EXPECTED_PARAMS,
    )


def _get_decode_ext_kernel(
    target: str,
    head_dim: int,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    split_kv: bool,
    multi_q: bool,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    sp = bool(split_kv)
    mq = bool(multi_q)
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    mode = ("sp" if sp else "s1") + ("_mq" if mq else "")
    return _get_runner(
        ("decode_ext", target, int(head_dim), k_dtype, v_dtype, k_sk, v_sk, sp, mq, use_pdl, use_l2),
        "make_paged_kv_decode_ext_kernel",
        {
            "head_dim": int(head_dim),
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "split_kv": sp,
            "multi_q": mq,
            "pdl": use_pdl,
            "l2_256b": use_l2,
        },
        f"sleek_paged_kv_decode_ext_{ctag}_{mode}_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_DECODE_EXT_EXPECTED_PARAMS,
    )


def _get_split_reduce_kernel(target: str, head_dim: int, *, pdl: bool = True) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_runner(
        ("split_reduce", target, int(head_dim), use_pdl),
        "make_paged_kv_decode_split_reduce_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl},
        f"sleek_paged_kv_decode_split_reduce_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_SPLIT_REDUCE_EXPECTED_PARAMS,
    )


def _get_write_and_decode_kernel(
    target: str,
    head_dim: int,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    split_kv: bool,
    multi_q: bool,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    sp = bool(split_kv)
    mq = bool(multi_q)
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    mode = ("sp" if sp else "s1") + ("_mq" if mq else "")
    return _get_runner(
        ("wad", target, int(head_dim), k_dtype, v_dtype, k_sk, v_sk, sp, mq, use_pdl, use_l2),
        "make_write_and_decode_paged_kv_kernel",
        {
            "head_dim": int(head_dim),
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "split_kv": sp,
            "multi_q": mq,
            "pdl": use_pdl,
            "l2_256b": use_l2,
        },
        f"sleek_write_and_decode_paged_kv_{ctag}_{mode}_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_WAD_EXPECTED_PARAMS,
    )


def _get_gather_kernel(
    target: str,
    head_dim: int,
    k_dtype: str,
    v_dtype: str,
    k_sk: int,
    v_sk: int,
    *,
    pdl: bool = True,
) -> _ScalarAotRunner:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    ctag = _kv_combo_tag(k_dtype, v_dtype, k_sk, v_sk)
    return _get_runner(
        ("gather", target, int(head_dim), k_dtype, v_dtype, k_sk, v_sk, use_pdl, use_l2),
        "make_gather_paged_kv_kernel",
        {
            "head_dim": int(head_dim),
            "k_dtype": k_dtype,
            "v_dtype": v_dtype,
            "k_scale_kind": int(k_sk),
            "v_scale_kind": int(v_sk),
            "pdl": use_pdl,
            "l2_256b": use_l2,
        },
        f"sleek_gather_paged_kv_{ctag}_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
        expected_param_types=_GATHER_EXPECTED_PARAMS,
    )


def list_paged_kv_aot_specs(
    target: str,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for the 10 core BF16 ``sleek.paged_kv`` kernels on ``target``."""
    eff_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    tag = _pdl_tag(eff_pdl)
    specs: list[dict[str, Any]] = []
    for raw_d in head_dims:
        hd = int(raw_d)
        if hd not in (64, 128):
            raise ValueError(f"list_paged_kv_aot_specs: head_dim must be 64 or 128, got {hd}")
        entries = (
            ("make_paged_kv_write_kernel", {"head_dim": hd, "pdl": eff_pdl}, f"sleek_paged_kv_write_bf16_d{hd}{tag}"),
            (
                "make_rope_and_write_paged_kv_kernel",
                {"head_dim": hd, "interleaved": False, "pdl": eff_pdl},
                f"sleek_rope_write_paged_kv_bf16_d{hd}_ni{tag}",
            ),
            (
                "make_rope_and_write_paged_kv_kernel",
                {"head_dim": hd, "interleaved": True, "pdl": eff_pdl},
                f"sleek_rope_write_paged_kv_bf16_d{hd}_iv{tag}",
            ),
            (
                "make_paged_kv_decode_kernel",
                {"head_dim": hd, "pdl": eff_pdl, "l2_256b": use_l2},
                f"sleek_paged_kv_decode_bf16_d{hd}{tag}",
            ),
            (
                "make_paged_kv_prefill_kernel",
                {"head_dim": hd, "pdl": eff_pdl, "l2_256b": use_l2},
                f"sleek_paged_kv_prefill_bf16_d{hd}{tag}",
            ),
        )
        for qualname, fkwargs, name in entries:
            spec: dict[str, Any] = {
                "mod_name": _CUTE_MOD,
                "qualname": qualname,
                "factory_kwargs": fkwargs,
                "target": str(target),
                "name": name,
                "allow_spill": False,
                "mod_file": _CUTE_FILE,
            }
            if cache_dir is not None:
                spec["cache_dir"] = cache_dir
            specs.append(spec)
    return specs


def list_paged_kv_extended_aot_specs(
    target: str,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    scale_modes: Sequence[str] = ("per_token_head",),
    include_all_asym: bool = False,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return AOT specs for quantized/asymmetric, rope_write_q, split-KV, fused write+decode, BTHD prefill, and gather."""
    if isinstance(scale_modes, (str, bytes)):
        raise ValueError(
            f"list_paged_kv_extended_aot_specs: scale_modes must be a sequence of mode names, got {scale_modes!r}"
        )
    scale_kinds: list[int] = []
    for sm in scale_modes:
        sk = _SCALE_MODE_TO_KIND.get(sm)
        if sk is None:
            raise ValueError(
                f"list_paged_kv_extended_aot_specs: unknown scale_mode {sm!r}; "
                f"expected one of {tuple(_SCALE_MODE_TO_KIND)}"
            )
        scale_kinds.append(sk)
    if not scale_kinds:
        raise ValueError("list_paged_kv_extended_aot_specs: scale_modes must not be empty")
    combos = list(_EXT_PRECOMPILE_COMBOS)
    if include_all_asym:
        combos.extend(_EXT_EXTRA_ASYM_COMBOS)
    eff_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    tag = _pdl_tag(eff_pdl)
    specs: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    def _add(qualname: str, fkwargs: dict[str, Any], name: str) -> None:
        if name in seen_names:
            return
        seen_names.add(name)
        sp: dict[str, Any] = {
            "mod_name": _CUTE_MOD,
            "qualname": qualname,
            "factory_kwargs": fkwargs,
            "target": str(target),
            "name": name,
            "allow_spill": False,
            "mod_file": _CUTE_FILE,
        }
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)

    for raw_d in head_dims:
        hd = int(raw_d)
        if hd not in (64, 128):
            raise ValueError(f"list_paged_kv_extended_aot_specs: head_dim must be 64 or 128, got {hd}")
        _add(
            "make_paged_kv_decode_split_reduce_kernel",
            {"head_dim": hd, "pdl": eff_pdl},
            f"sleek_paged_kv_decode_split_reduce_d{hd}{tag}",
        )
        for k_dt, v_dt in combos:
            for sk_q in scale_kinds:
                k_sk = 0 if k_dt == "bfloat16" else sk_q
                v_sk = 0 if v_dt == "bfloat16" else sk_q
                ctag = _kv_combo_tag(k_dt, v_dt, k_sk, v_sk)
                base_kw = {
                    "head_dim": hd,
                    "k_dtype": k_dt,
                    "v_dtype": v_dt,
                    "k_scale_kind": k_sk,
                    "v_scale_kind": v_sk,
                }
                if k_dt != "bfloat16" or v_dt != "bfloat16":
                    _add(
                        "make_paged_kv_write_quant_kernel",
                        {**base_kw, "pdl": eff_pdl},
                        f"sleek_paged_kv_write_q_{ctag}_d{hd}{tag}",
                    )
                    for iv in (False, True):
                        iv_tag = "iv" if iv else "ni"
                        _add(
                            "make_rope_and_write_paged_kv_quant_kernel",
                            {**base_kw, "interleaved": iv, "pdl": eff_pdl},
                            f"sleek_rope_write_q_paged_kv_{ctag}_d{hd}_{iv_tag}{tag}",
                        )
                for sp in (False, True):
                    for mq in (False, True):
                        mode = ("sp" if sp else "s1") + ("_mq" if mq else "")
                        _add(
                            "make_paged_kv_decode_ext_kernel",
                            {**base_kw, "split_kv": sp, "multi_q": mq, "pdl": eff_pdl, "l2_256b": use_l2},
                            f"sleek_paged_kv_decode_ext_{ctag}_{mode}_d{hd}{tag}",
                        )
                for sp in (False, True):
                    for mq in (False, True):
                        mode = ("sp" if sp else "s1") + ("_mq" if mq else "")
                        _add(
                            "make_write_and_decode_paged_kv_kernel",
                            {**base_kw, "split_kv": sp, "multi_q": mq, "pdl": eff_pdl, "l2_256b": use_l2},
                            f"sleek_write_and_decode_paged_kv_{ctag}_{mode}_d{hd}{tag}",
                        )
                _add(
                    "make_paged_kv_prefill_ext_kernel",
                    {**base_kw, "pdl": eff_pdl, "l2_256b": use_l2},
                    f"sleek_paged_kv_prefill_ext_{ctag}_d{hd}{tag}",
                )
                _add(
                    "make_gather_paged_kv_kernel",
                    {**base_kw, "pdl": eff_pdl, "l2_256b": use_l2},
                    f"sleek_gather_paged_kv_{ctag}_d{hd}{tag}",
                )
    return specs


def precompile_paged_kv_kernels(
    target: str | None = None,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) the 10 core BF16 CuTe DSL Paged-KV kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_paged_kv_aot_specs(eff_target, head_dims=head_dims, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)


def precompile_paged_kv_extended_kernels(
    target: str | None = None,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) extended CuTe DSL Paged-KV kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_paged_kv_extended_aot_specs(eff_target, head_dims=head_dims, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)


def paged_kv_decode_scratch_shapes(
    B: int,
    Hq: int,
    Tq: int,
    head_dim: int,
    n_splits: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(part_o_shape, part_ml_shape)`` (both FP32) for Split-KV paged decode."""
    for nm, v, lo in (("B", B, 0), ("Hq", Hq, 1), ("Tq", Tq, 1), ("n_splits", n_splits, 1)):
        if not _is_non_bool_int(v) or int(v) < lo:
            raise ValueError(f"paged_kv_decode_scratch_shapes: {nm} must be an int >= {lo}, got {v!r}")
    if int(n_splits) > _MAX_GRID_YZ:
        raise ValueError(f"paged_kv_decode_scratch_shapes: n_splits={n_splits} exceeds CUDA limit {_MAX_GRID_YZ}")
    if not _is_non_bool_int(head_dim) or int(head_dim) not in (64, 128):
        raise ValueError(f"paged_kv_decode_scratch_shapes: head_dim must be 64 or 128, got {head_dim!r}")
    return (
        (int(B), int(Hq), int(Tq), int(n_splits), int(head_dim)),
        (int(B), int(Hq), int(Tq), int(n_splits), 2),
    )


def resolve_paged_kv_splits(
    B: int,
    Hq: int,
    max_kv_len: int,
    sms: int | None = None,
    *,
    Hkv: int | None = None,
    block_size: int = 16,
    max_tokens_per_split: int | None = None,
) -> int:
    """Choose a balanced block-aligned Split-KV count ``1 <= n_splits <= 32`` for paged decode.

    When ``Hkv is None``, preserves the legacy ``B * Hq`` heuristic identically.
    When ``Hkv is not None``, computes the GQA-grouped CTA count ``B * Hkv * ceil(grp / 8)``
    targeting ``16 * sms`` CTAs plus a silicon-calibrated per-split token ceiling (``512`` default,
    ``2 * block_size`` minimum per split) to keep high-occupancy ``<= 64``-reg GQA splits
    saturated across SMs without under-splitting long contexts.
    """
    for nm, v, lo in (("B", B, 0), ("Hq", Hq, 0), ("max_kv_len", max_kv_len, 0)):
        if not _is_non_bool_int(v) or int(v) < lo:
            raise ValueError(f"resolve_paged_kv_splits: {nm} must be an int >= {lo}, got {v!r}")
    if not _is_non_bool_int(block_size) or int(block_size) < 1:
        raise ValueError(f"resolve_paged_kv_splits: block_size must be an int >= 1, got {block_size!r}")
    if max_tokens_per_split is not None:
        if not _is_non_bool_int(max_tokens_per_split) or int(max_tokens_per_split) < 1:
            raise ValueError(
                f"resolve_paged_kv_splits: max_tokens_per_split must be an int >= 1, got {max_tokens_per_split!r}"
            )
    if Hkv is not None:
        if not _is_non_bool_int(Hkv) or int(Hkv) < 1:
            raise ValueError(f"resolve_paged_kv_splits: Hkv must be an int >= 1, got {Hkv!r}")
        if int(Hq) > 0 and (int(Hq) % int(Hkv)) != 0:
            raise ValueError(f"resolve_paged_kv_splits: Hq={Hq} must be divisible by Hkv={Hkv}")

    min_len = 64 if Hkv is None else (2 * int(block_size))
    if B == 0 or Hq == 0 or max_kv_len < min_len:
        return 1
    if sms is not None:
        if not _is_non_bool_int(sms) or int(sms) < 1:
            raise ValueError(f"resolve_paged_kv_splits: sms must be an int >= 1, got {sms!r}")
        eff_sms = int(sms)
    else:
        try:
            dev_id = int(_native.primary_device_ordinal())
        except Exception:
            dev_id = 0
        cached = _SM_COUNT_CACHE.get(dev_id)
        if cached is not None:
            eff_sms = cached
        elif _capture.depth == 0:
            try:
                if int(_native.device_count()) > 0:
                    eff_sms = int(_native.device_attribute(16))
                    with _RUNNER_LOCK:
                        _SM_COUNT_CACHE[dev_id] = eff_sms
                else:
                    eff_sms = 48
            except Exception:
                eff_sms = 48
        else:
            eff_sms = 48
    if Hkv is None:
        base_ctas = int(B) * int(Hq)
        if base_ctas >= 2 * eff_sms:
            return 1
        max_by_len = max(1, int(max_kv_len) // 64)
        want = (2 * eff_sms + base_ctas - 1) // base_ctas
        return max(1, min(want, max_by_len, _MAX_SPLIT_KV))

    grp = int(Hq) // int(Hkv)
    g_tiles = (grp + 7) // 8
    base_ctas = int(B) * int(Hkv) * g_tiles
    target_ctas = 16 * eff_sms
    sm_splits = 1 if base_ctas >= target_ctas else (target_ctas + base_ctas - 1) // base_ctas
    eff_max_tok = 512 if max_tokens_per_split is None else int(max_tokens_per_split)
    straggler_splits = (
        (int(max_kv_len) + eff_max_tok - 1) // eff_max_tok
        if int(max_kv_len) >= eff_max_tok
        else 1
    )
    want = max(sm_splits, straggler_splits)
    max_by_len = max(1, int(max_kv_len) // (2 * int(block_size)))
    return max(1, min(want, max_by_len, _MAX_SPLIT_KV))


def _dtype_str(t: Any) -> str:
    return dtype_name(t)


def _alloc_like(ref: Any, shape: tuple[int, ...], *, fp32: bool = False):
    return alloc_like(ref, shape, dtype=("float32" if fp32 else "bfloat16"))


def _check_cuda_tensor(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = _dtype_str(t)
    if got_dt != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def _check_cuda_tensor_any(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = _dtype_str(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must be one of {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


def _resolve_scale_side(
    name: str,
    dt: str,
    scale_t: Any,
    num_blocks: int,
    block_size: int,
    hkv: int,
    fn_name: str,
    *,
    require_writable_pth: bool = False,
) -> int:
    if dt == "bfloat16":
        if scale_t is not None:
            raise ValueError(f"{fn_name}: {name}_scale must be None when {name}_cache is bfloat16")
        return 0
    if scale_t is None:
        raise ValueError(f"{fn_name}: {name}_scale is required when {name}_cache is {dt}")
    sc_dt = _check_cuda_tensor_any(f"{name}_scale", scale_t, ("float32", "float8_e8m0fnu"), fn_name)
    sh = tuple(int(x) for x in scale_t.shape)
    if sh == (num_blocks, block_size, hkv):
        if sc_dt == "float32":
            _check_ptr_align(f"{name}_scale", scale_t, 4, fn_name)
            sk = 1
        else:
            sk = 2
        if require_writable_pth:
            _check_writable(f"{name}_scale", scale_t, fn_name)
        return sk
    if sh == (hkv,):
        if sc_dt != "float32":
            raise TypeError(
                f"{fn_name}: static per_head {name}_scale must be float32, got {sc_dt}"
            )
        _check_ptr_align(f"{name}_scale", scale_t, 4, fn_name)
        return 3
    raise ValueError(
        f"{fn_name}: {name}_scale shape {sh} must be ({num_blocks}, {block_size}, {hkv}) "
        f"(per_token_head) or ({hkv},) (per_head)"
    )


def _resolve_kv_dtypes_and_scales(
    k_cache: Any,
    v_cache: Any,
    k_scale: Any,
    v_scale: Any,
    fn_name: str,
    *,
    require_writable_pth: bool = False,
) -> tuple[int, int, int, int, str, str, int, int]:
    if len(k_cache.shape) != 4 or tuple(int(x) for x in k_cache.shape) != tuple(int(x) for x in v_cache.shape):
        raise ValueError(
            f"{fn_name} expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, D = (int(x) for x in k_cache.shape)
    if D not in (64, 128):
        raise ValueError(f"{fn_name}: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"{fn_name}: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0:
        raise ValueError(f"{fn_name}: num_kv_heads must be > 0, got {Hkv}")

    k_dt = _check_cuda_tensor_any("k_cache", k_cache, _SUPPORTED_KV_DTYPES, fn_name)
    v_dt = _check_cuda_tensor_any("v_cache", v_cache, _SUPPORTED_KV_DTYPES, fn_name)
    k_align = (4 if k_dt == "bfloat16" else 2) if D == 64 else (8 if k_dt == "bfloat16" else 4)
    v_align = (4 if v_dt == "bfloat16" else 2) if D == 64 else (8 if v_dt == "bfloat16" else 4)
    _check_ptr_align("k_cache", k_cache, k_align, fn_name)
    _check_ptr_align("v_cache", v_cache, v_align, fn_name)
    k_sk = _resolve_scale_side("k", k_dt, k_scale, num_blocks, block_size, Hkv, fn_name, require_writable_pth=require_writable_pth)
    v_sk = _resolve_scale_side("v", v_dt, v_scale, num_blocks, block_size, Hkv, fn_name, require_writable_pth=require_writable_pth)
    return num_blocks, block_size, Hkv, D, k_dt, v_dt, k_sk, v_sk


def _bf16_vec_align(head_dim: int) -> int:
    return 8 if int(head_dim) == 128 else 4


def _record_all_foreign(tensors: Sequence[Any], foreign_ext: Any) -> None:
    if foreign_ext is None:
        return
    for t in tensors:
        if t is not None:
            _record_foreign_stream(t, foreign_ext)


def _validate_or_alloc_split_scratch(
    stream_ref: Any,
    B: int,
    Hq: int,
    Tq: int,
    D: int,
    n_splits: int,
    part_o: Any,
    part_ml: Any,
    fn_name: str,
) -> tuple[Any, Any]:
    po_shape, pm_shape = paged_kv_decode_scratch_shapes(B, Hq, Tq, D, n_splits)
    if part_o is None or part_ml is None:
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                f"{fn_name}: pre-allocate 'part_o' {po_shape} and 'part_ml' {pm_shape} before CUDA Graph capture "
                f"when n_splits={n_splits} > 1"
            )
        if part_o is None:
            part_o = _alloc_like(stream_ref, po_shape, fp32=True)
        if part_ml is None:
            part_ml = _alloc_like(stream_ref, pm_shape, fp32=True)
    if tuple(int(x) for x in part_o.shape) != po_shape:
        raise ValueError(f"{fn_name}: part_o shape {tuple(part_o.shape)} != expected {po_shape}")
    if tuple(int(x) for x in part_ml.shape) != pm_shape:
        raise ValueError(f"{fn_name}: part_ml shape {tuple(part_ml.shape)} != expected {pm_shape}")
    _check_cuda_tensor("part_o", part_o, "float32", fn_name)
    _check_cuda_tensor("part_ml", part_ml, "float32", fn_name)
    _check_ptr_align("part_o", part_o, 16 if D == 128 else 8, fn_name)
    _check_ptr_align("part_ml", part_ml, 8, fn_name)
    _check_writable("part_o", part_o, fn_name)
    _check_writable("part_ml", part_ml, fn_name)
    return part_o, part_ml


def _validate_q_for_decode(q: Any, q_layout: str, fn_name: str) -> tuple[int, int, int, int, tuple[int, ...], tuple[int, ...]]:
    if q_layout not in ("bhsd", "bthd"):
        raise ValueError(f"{fn_name}: q_layout must be 'bhsd' or 'bthd', got {q_layout!r}")
    q_ndim = len(q.shape)
    if q_ndim == 4:
        if q_layout == "bhsd":
            B, Hq, Tq, D = (int(x) for x in q.shape)
            out_shape = (B, Hq, Tq, D)
            lse_shape = (B, Hq, Tq)
        else:
            B, Tq, Hq, D = (int(x) for x in q.shape)
            out_shape = (B, Tq, Hq, D)
            lse_shape = (B, Tq, Hq)
    elif q_ndim == 3:
        if q_layout == "bhsd":
            B, Hq, D = (int(x) for x in q.shape)
            Tq = 1
            out_shape = (B, Hq, D)
            lse_shape = (B, Hq)
        else:
            Tq, Hq, D = (int(x) for x in q.shape)
            B = 1
            out_shape = (Tq, Hq, D)
            lse_shape = (Tq, Hq)
    else:
        raise ValueError(
            f"{fn_name} expects 4-D or 3-D q matching q_layout={q_layout!r}, got shape {tuple(q.shape)}"
        )
    return B, Hq, Tq, D, out_shape, lse_shape


def rope_and_write_paged_kv(
    q: Any,
    k: Any,
    v: Any,
    cos_sin: Any,
    positions: Any,
    k_cache: Any,
    v_cache: Any,
    slot_mapping: Any,
    *,
    k_scale: Any = None,
    v_scale: Any = None,
    interleaved: bool = False,
    q_out: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Fused CuTe DSL zero-spill RoPE(Q, K) + Paged-KV cache scatter (BF16/FP8/INT8/asymmetric)."""
    fn = "rope_and_write_paged_kv"
    num_blocks, block_size, Hkv, D, k_dt, v_dt, k_sk, v_sk = _resolve_kv_dtypes_and_scales(
        k_cache, v_cache, k_scale, v_scale, fn, require_writable_pth=True
    )

    if len(q.shape) == 3:
        N, Hq, Dq = (int(x) for x in q.shape)
        if Dq != D:
            raise ValueError(f"{fn}: q head_dim {Dq} != cache head_dim {D}")
    elif len(q.shape) == 2:
        N, q_dim = (int(x) for x in q.shape)
        if q_dim % D != 0:
            raise ValueError(f"{fn}: q width {q_dim} not divisible by head_dim {D}")
        Hq = q_dim // D
    else:
        raise ValueError(f"{fn}: q must be 2-D or 3-D, got {tuple(q.shape)}")

    if Hq <= 0 or Hkv <= 0:
        raise ValueError(f"{fn}: Hq={Hq} and Hkv={Hkv} must be > 0")

    for nm, t in (("k", k), ("v", v)):
        if len(t.shape) == 3:
            if tuple(int(x) for x in t.shape) != (N, Hkv, D):
                raise ValueError(f"{fn}: {nm} shape {tuple(t.shape)} != ({N}, {Hkv}, {D})")
        elif len(t.shape) == 2:
            if tuple(int(x) for x in t.shape) != (N, Hkv * D):
                raise ValueError(f"{fn}: {nm} shape {tuple(t.shape)} != ({N}, {Hkv * D})")
        else:
            raise ValueError(f"{fn}: {nm} must be 2-D or 3-D, got {tuple(t.shape)}")

    if len(cos_sin.shape) != 2 or int(cos_sin.shape[1]) != D:
        raise ValueError(f"{fn}: cos_sin must have shape (max_seq, {D}), got {tuple(cos_sin.shape)}")
    max_pos = int(cos_sin.shape[0])
    if len(positions.shape) != 1 or int(positions.shape[0]) != N:
        raise ValueError(f"{fn}: positions must have shape ({N},), got {tuple(positions.shape)}")
    if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != N:
        raise ValueError(f"{fn}: slot_mapping must have shape ({N},), got {tuple(slot_mapping.shape)}")

    dst_q = q if q_out is None else q_out
    if tuple(dst_q.shape) != tuple(q.shape):
        raise ValueError(f"{fn}: q_out shape {tuple(dst_q.shape)} != q shape {tuple(q.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("q_out", dst_q, "bfloat16"),
        ("k", k, "bfloat16"),
        ("v", v, "bfloat16"),
        ("cos_sin", cos_sin, "float32"),
        ("positions", positions, "int32"),
        ("slot_mapping", slot_mapping, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, fn)
    q_al = _bf16_vec_align(D)
    for name, t in (("q", q), ("q_out", dst_q), ("k", k), ("v", v), ("cos_sin", cos_sin)):
        _check_ptr_align(name, t, q_al, fn)
    _check_ptr_align("positions", positions, 4, fn)
    _check_ptr_align("slot_mapping", slot_mapping, 4, fn)
    _check_writable("q_out", dst_q, fn)
    _check_writable("k_cache", k_cache, fn)
    _check_writable("v_cache", v_cache, fn)
    dev_items = (
        ("q", q),
        ("q_out", dst_q),
        ("k", k),
        ("v", v),
        ("cos_sin", cos_sin),
        ("positions", positions),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
        ("slot_mapping", slot_mapping),
    )
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    outputs: list[tuple[str, Any]] = [("q_out", dst_q), ("k_cache", k_cache), ("v_cache", v_cache)]
    inputs: list[tuple[str, Any]] = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("cos_sin", cos_sin),
        ("positions", positions),
        ("slot_mapping", slot_mapping),
    ]
    if k_sk in (1, 2):
        outputs.append(("k_scale", k_scale))
    elif k_sk == 3:
        inputs.append(("k_scale", k_scale))
    if v_sk in (1, 2):
        outputs.append(("v_scale", v_scale))
    elif v_sk == 3:
        inputs.append(("v_scale", v_scale))
    _check_no_overlap(outputs, inputs, fn, allow_exact=(("q_out", "q"),))

    if N == 0:
        return dst_q

    gy = (Hq + Hkv + 3) // 4
    _check_grid_bounds(N, gy, 1, fn)

    eff_target = str(resolve_target(target))
    eff_pdl = bool(pdl) and supports_pdl(eff_target)
    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    keep = (q, k, v, cos_sin, positions, dst_q, k_cache, v_cache, k_scale, v_scale, slot_mapping)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if k_dt == "bfloat16" and v_dt == "bfloat16":
            runner = _get_rope_write_kernel(eff_target, D, interleaved=bool(interleaved), pdl=eff_pdl)
            runner.launch_scalar(
                eff_stream,
                keep,
                int(q.data_ptr()),
                int(k.data_ptr()),
                int(v.data_ptr()),
                int(cos_sin.data_ptr()),
                int(positions.data_ptr()),
                int(dst_q.data_ptr()),
                int(k_cache.data_ptr()),
                int(v_cache.data_ptr()),
                int(slot_mapping.data_ptr()),
                int(Hq),
                int(Hkv),
                int(max_pos),
                int(num_blocks * block_size),
                int(N),
                int(gy),
            )
        else:
            runner = _get_rope_write_quant_kernel(
                eff_target, D, bool(interleaved), k_dt, v_dt, k_sk, v_sk, pdl=eff_pdl
            )
            runner.launch_scalar(
                eff_stream,
                keep,
                int(q.data_ptr()),
                int(k.data_ptr()),
                int(v.data_ptr()),
                int(cos_sin.data_ptr()),
                int(positions.data_ptr()),
                int(dst_q.data_ptr()),
                int(k_cache.data_ptr()),
                int(v_cache.data_ptr()),
                int(k_scale.data_ptr()) if k_scale is not None else 0,
                int(v_scale.data_ptr()) if v_scale is not None else 0,
                int(slot_mapping.data_ptr()),
                int(Hq),
                int(Hkv),
                int(max_pos),
                int(num_blocks * block_size),
                int(N),
                int(gy),
            )
        _bump_version(dst_q)
        _bump_version(k_cache)
        _bump_version(v_cache)
        if k_sk in (1, 2):
            _bump_version(k_scale)
        if v_sk in (1, 2):
            _bump_version(v_scale)
        _record_all_foreign(keep, foreign_ext)
    return dst_q


def paged_kv_prefill(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    page_table: Any,
    q_lens: Any,
    kv_lens: Any,
    *,
    k_scale: Any = None,
    v_scale: Any = None,
    scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    q_layout: str = "bhsd",
    out: Any = None,
    return_lse: bool = False,
    lse: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """CuTe DSL zero-spill chunked causal Paged-KV prefill attention (BF16/FP8/INT8/asymmetric, ``bhsd``/``bthd``)."""
    fn = "paged_kv_prefill"
    if q_layout not in ("bhsd", "bthd"):
        raise ValueError(f"{fn}: q_layout must be 'bhsd' or 'bthd', got {q_layout!r}")
    num_blocks, block_size, Hkv, Dk, k_dt, v_dt, k_sk, v_sk = _resolve_kv_dtypes_and_scales(
        k_cache, v_cache, k_scale, v_scale, fn
    )
    if len(page_table.shape) != 2:
        raise ValueError(f"{fn}: page_table must be 2-D (B, max_blocks), got {tuple(page_table.shape)}")
    B, max_blocks = (int(x) for x in page_table.shape)
    if len(q_lens.shape) != 1 or int(q_lens.shape[0]) != B:
        raise ValueError(f"{fn}: q_lens must have shape (B={B},), got {tuple(q_lens.shape)}")
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"{fn}: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    q_ndim = len(q.shape)
    if q_ndim == 3:
        packed = True
        total_q, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (total_q, Hq, D)
        lse_shape = (total_q, Hq)
        grid = (total_q, Hq, 1)
        q_is_bthd = 0
    elif q_ndim == 4:
        packed = False
        if q_layout == "bhsd":
            Bq, Hq, Tq, D = (int(x) for x in q.shape)
            out_shape = (B, Hq, Tq, D)
            lse_shape = (B, Hq, Tq)
            q_is_bthd = 0
        else:
            Bq, Tq, Hq, D = (int(x) for x in q.shape)
            out_shape = (B, Tq, Hq, D)
            lse_shape = (B, Tq, Hq)
            q_is_bthd = 1
        if Bq != B:
            raise ValueError(f"{fn}: q batch {Bq} != page_table batch {B}")
        grid = (B, Hq, Tq)
    else:
        raise ValueError(
            f"{fn} expects 3-D (total_q, Hq, D) or 4-D q matching q_layout={q_layout!r}, got {tuple(q.shape)}"
        )

    if D != Dk:
        raise ValueError(f"{fn}: head_dim mismatch q={D} vs k_cache={Dk}")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"{fn}: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0 or sc > 3.4028234e38:
        raise ValueError(f"{fn}: softcap must be finite and >= 0.0, got {softcap!r}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("q_lens", q_lens, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, fn)
    q_al = _bf16_vec_align(D)
    _check_ptr_align("q", q, q_al, fn)
    _check_ptr_align("page_table", page_table, 4, fn)
    _check_ptr_align("q_lens", q_lens, 4, fn)
    _check_ptr_align("kv_lens", kv_lens, 4, fn)

    dev_items = (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
        ("page_table", page_table),
        ("q_lens", q_lens),
        ("kv_lens", kv_lens),
        ("out", out),
        ("lse", lse),
    )
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            out = _alloc_like(stream_ref, out_shape, fp32=False)
        else:
            if tuple(int(x) for x in out.shape) != out_shape:
                raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
            _check_cuda_tensor("out", out, "bfloat16", fn)
        _check_ptr_align("out", out, q_al, fn)
        _check_writable("out", out, fn)

        lse_tensor: Any = None
        if return_lse:
            if lse is None:
                if _capture.depth > 0:
                    from .._errors import CaptureError

                    raise CaptureError(
                        f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                    )
                lse = _alloc_like(stream_ref, lse_shape, fp32=True)
            else:
                if tuple(int(x) for x in lse.shape) != lse_shape:
                    raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
                _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse
        elif lse is not None:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse

        _check_no_overlap(
            (("out", out), ("lse", lse_tensor)),
            (
                ("q", q),
                ("k_cache", k_cache),
                ("v_cache", v_cache),
                ("k_scale", k_scale),
                ("v_scale", v_scale),
                ("page_table", page_table),
                ("q_lens", q_lens),
                ("kv_lens", kv_lens),
            ),
            fn,
        )

        if grid[0] == 0 or grid[2] == 0:
            _record_all_foreign((q, out, lse_tensor), foreign_ext)
            return (out, lse) if return_lse else out

        _check_grid_bounds(int(grid[0]), int(grid[1]), int(grid[2]), fn)

        eff_target = str(resolve_target(target))
        eff_pdl = bool(pdl) and supports_pdl(eff_target)
        inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        bshift = _BLOCK_SHIFT[block_size]
        bmask = block_size - 1
        keep = (q, k_cache, v_cache, k_scale, v_scale, page_table, q_lens, kv_lens, out, lse_tensor)

        if k_dt == "bfloat16" and v_dt == "bfloat16" and (packed or q_is_bthd == 0):
            runner = _get_prefill_kernel(eff_target, D, pdl=eff_pdl)
            runner.launch_scalar(
                eff_stream,
                keep,
                int(q.data_ptr()),
                int(k_cache.data_ptr()),
                int(v_cache.data_ptr()),
                int(page_table.data_ptr()),
                int(q_lens.data_ptr()),
                int(kv_lens.data_ptr()),
                int(out.data_ptr()),
                int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
                int(B),
                int(Hq),
                int(Hkv),
                int(Tq),
                int(max_blocks),
                int(bshift),
                int(bmask),
                1 if packed else 0,
                1 if causal else 0,
                float(eff_scale),
                float(sc),
                float(inv_sc),
                int(num_blocks),
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
            )
        else:
            runner = _get_prefill_ext_kernel(eff_target, D, k_dt, v_dt, k_sk, v_sk, pdl=eff_pdl)
            runner.launch_scalar(
                eff_stream,
                keep,
                int(q.data_ptr()),
                int(k_cache.data_ptr()),
                int(v_cache.data_ptr()),
                int(k_scale.data_ptr()) if k_scale is not None else 0,
                int(v_scale.data_ptr()) if v_scale is not None else 0,
                int(page_table.data_ptr()),
                int(q_lens.data_ptr()),
                int(kv_lens.data_ptr()),
                int(out.data_ptr()),
                int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
                int(B),
                int(Hq),
                int(Hkv),
                int(Tq),
                int(max_blocks),
                int(bshift),
                int(bmask),
                1 if packed else 0,
                1 if causal else 0,
                int(q_is_bthd),
                float(eff_scale),
                float(sc),
                float(inv_sc),
                int(num_blocks),
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
            )
        _bump_version(out)
        if lse_tensor is not None:
            _bump_version(lse_tensor)
        _record_all_foreign(keep, foreign_ext)
    return (out, lse) if return_lse else out


def paged_kv_decode(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    k_scale: Any = None,
    v_scale: Any = None,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    n_splits: int = 1,
    part_o: Any = None,
    part_ml: Any = None,
    q_layout: str = "bhsd",
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Run Blackwell zero-spill Paged-KV GQA Decode (BF16/FP8/INT8/asymmetric, Split-KV, shared-KV ``Tq``, ``bhsd``/``bthd``)."""
    fn = "paged_kv_decode"
    if not _is_non_bool_int(n_splits) or int(n_splits) < 1:
        raise ValueError(f"{fn}: n_splits must be an int >= 1, got {n_splits!r}")
    eff_ns = int(n_splits)
    if eff_ns > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: n_splits={eff_ns} exceeds CUDA limit {_MAX_GRID_YZ}")

    B, Hq, Tq, D, out_shape, lse_shape = _validate_q_for_decode(q, q_layout, fn)
    num_blocks, block_size, Hkv, Dk, k_dt, v_dt, k_sk, v_sk = _resolve_kv_dtypes_and_scales(
        k_cache, v_cache, k_scale, v_scale, fn
    )
    if D != Dk:
        raise ValueError(f"{fn}: head_dim mismatch q={D} vs k_cache={Dk}")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"{fn}: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0 or sc > 3.4028234e38:
        raise ValueError(f"{fn}: softcap must be finite and >= 0.0, got {softcap!r}")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(f"{fn}: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}")
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"{fn}: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, fn)
    q_al = _bf16_vec_align(D)
    _check_ptr_align("q", q, q_al, fn)
    _check_ptr_align("page_table", page_table, 4, fn)
    _check_ptr_align("kv_lens", kv_lens, 4, fn)

    dev_items = (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
        ("page_table", page_table),
        ("kv_lens", kv_lens),
        ("part_o", part_o),
        ("part_ml", part_ml),
        ("out", out),
        ("lse", lse),
    )
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            out = _alloc_like(stream_ref, out_shape, fp32=False)
        else:
            if tuple(int(x) for x in out.shape) != out_shape:
                raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
            _check_cuda_tensor("out", out, "bfloat16", fn)
        _check_ptr_align("out", out, q_al, fn)
        _check_writable("out", out, fn)

        lse_tensor: Any = None
        if return_lse:
            if lse is None:
                if _capture.depth > 0:
                    from .._errors import CaptureError

                    raise CaptureError(
                        f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                    )
                lse = _alloc_like(stream_ref, lse_shape, fp32=True)
            else:
                if tuple(int(x) for x in lse.shape) != lse_shape:
                    raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
                _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse
        elif lse is not None:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse

        dec_inputs = (
            ("q", q),
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("k_scale", k_scale),
            ("v_scale", v_scale),
            ("page_table", page_table),
            ("kv_lens", kv_lens),
        )
        if eff_ns == 1:
            _check_no_overlap((("out", out), ("lse", lse_tensor)), dec_inputs, fn)

        if B == 0 or Tq == 0:
            _record_all_foreign((q, out, lse_tensor), foreign_ext)
            return (out, lse) if return_lse else out

        use_mq = 2 <= Tq <= 8
        use_core_bf16 = eff_ns == 1 and k_dt == "bfloat16" and v_dt == "bfloat16" and Tq == 1
        grp = Hq // Hkv
        if use_core_bf16:
            grid_y = Hq
        elif use_mq:
            grid_y = Hkv * ((grp * Tq + 7) // 8)
        else:
            grid_y = Hkv * ((grp + 7) // 8)
        grid_z = (eff_ns if use_mq else (Tq * eff_ns)) if eff_ns > 1 else (1 if use_mq else Tq)
        _check_grid_bounds(B, grid_y, grid_z, fn)
        if eff_ns > 1:
            _check_grid_bounds(B, Hq, Tq, fn)

        eff_target = str(resolve_target(target))
        eff_pdl = bool(pdl) and supports_pdl(eff_target)
        inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        bshift = _BLOCK_SHIFT[block_size]
        bmask = block_size - 1
        q_is_bthd = 1 if q_layout == "bthd" else 0

        if eff_ns == 1:
            keep = (q, k_cache, v_cache, k_scale, v_scale, page_table, kv_lens, out, lse_tensor)
            if use_core_bf16:
                runner = _get_decode_kernel(eff_target, D, pdl=eff_pdl)
                runner.launch_scalar(
                    eff_stream,
                    keep,
                    int(q.data_ptr()),
                    int(k_cache.data_ptr()),
                    int(v_cache.data_ptr()),
                    int(page_table.data_ptr()),
                    int(kv_lens.data_ptr()),
                    int(out.data_ptr()),
                    int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
                    int(Hq),
                    int(Hkv),
                    int(Tq),
                    int(max_blocks),
                    int(bshift),
                    int(bmask),
                    1 if causal else 0,
                    float(eff_scale),
                    float(sc),
                    float(inv_sc),
                    int(num_blocks),
                    int(B),
                    int(Hq),
                    int(Tq),
                )
            else:
                runner = _get_decode_ext_kernel(
                    eff_target, D, k_dt, v_dt, k_sk, v_sk, split_kv=False, multi_q=use_mq, pdl=eff_pdl
                )
                runner.launch_scalar(
                    eff_stream,
                    keep,
                    int(q.data_ptr()),
                    int(k_cache.data_ptr()),
                    int(v_cache.data_ptr()),
                    int(k_scale.data_ptr()) if k_scale is not None else 0,
                    int(v_scale.data_ptr()) if v_scale is not None else 0,
                    int(page_table.data_ptr()),
                    int(kv_lens.data_ptr()),
                    int(out.data_ptr()),
                    int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
                    int(Hq),
                    int(Hkv),
                    int(Tq),
                    int(max_blocks),
                    int(bshift),
                    int(bmask),
                    1 if causal else 0,
                    int(q_is_bthd),
                    1,
                    float(eff_scale),
                    float(sc),
                    float(inv_sc),
                    int(num_blocks),
                    int(B),
                    int(grid_y),
                    int(grid_z),
                )
            _bump_version(out)
            if lse_tensor is not None:
                _bump_version(lse_tensor)
            _record_all_foreign(keep, foreign_ext)
            return (out, lse) if return_lse else out

        # Split-KV: resolve BOTH runners before Stage-1 launch (CaptureError-safe!)
        r_s1 = _get_decode_ext_kernel(
            eff_target, D, k_dt, v_dt, k_sk, v_sk, split_kv=True, multi_q=use_mq, pdl=eff_pdl
        )
        r_s2 = _get_split_reduce_kernel(eff_target, D, pdl=eff_pdl)
        part_o, part_ml = _validate_or_alloc_split_scratch(
            stream_ref, B, Hq, Tq, D, eff_ns, part_o, part_ml, fn
        )
        _check_no_overlap(
            (("out", out), ("lse", lse_tensor), ("part_o", part_o), ("part_ml", part_ml)),
            dec_inputs,
            fn,
        )
        keep_all = (
            q,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            page_table,
            kv_lens,
            part_o,
            part_ml,
            out,
            lse_tensor,
        )
        r_s1.launch_scalar(
            eff_stream,
            keep_all,
            int(q.data_ptr()),
            int(k_cache.data_ptr()),
            int(v_cache.data_ptr()),
            int(k_scale.data_ptr()) if k_scale is not None else 0,
            int(v_scale.data_ptr()) if v_scale is not None else 0,
            int(page_table.data_ptr()),
            int(kv_lens.data_ptr()),
            int(part_o.data_ptr()),
            int(part_ml.data_ptr()),
            int(Hq),
            int(Hkv),
            int(Tq),
            int(max_blocks),
            int(bshift),
            int(bmask),
            1 if causal else 0,
            int(q_is_bthd),
            int(eff_ns),
            float(eff_scale),
            float(sc),
            float(inv_sc),
            int(num_blocks),
            int(B),
            int(grid_y),
            int(grid_z),
        )
        r_s2.launch_scalar(
            eff_stream,
            (part_o, part_ml, out, lse_tensor),
            int(part_o.data_ptr()),
            int(part_ml.data_ptr()),
            int(out.data_ptr()),
            int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
            int(Hq),
            int(Tq),
            int(eff_ns),
            int(q_is_bthd),
            int(B),
            int(Hq),
            int(Tq),
        )
        _bump_version(part_o)
        _bump_version(part_ml)
        _bump_version(out)
        if lse_tensor is not None:
            _bump_version(lse_tensor)
        _record_all_foreign(keep_all, foreign_ext)
    return (out, lse) if return_lse else out


def _validate_knew_layout(k_new: Any, v_new: Any, B: int, Tq: int, Hkv: int, D: int, q_layout: str, fn: str) -> int:
    if tuple(int(x) for x in k_new.shape) != tuple(int(x) for x in v_new.shape):
        raise ValueError(f"{fn}: k_new shape {tuple(k_new.shape)} != v_new shape {tuple(v_new.shape)}")
    sh = tuple(int(x) for x in k_new.shape)
    if q_layout == "bhsd":
        if sh == (B, Hkv, Tq, D):
            return 0
        if sh == (B, Tq, Hkv, D):
            return 1
    else:
        if sh == (B, Tq, Hkv, D):
            return 1
        if sh == (B, Hkv, Tq, D):
            return 0
    if Tq == 1 and sh == (B, Hkv, D):
        return 1
    if B == 1 and sh == (Tq, Hkv, D):
        return 1
    raise ValueError(
        f"{fn}: k_new/v_new shape {sh} must be ({B}, {Tq}, {Hkv}, {D}), ({B}, {Hkv}, {Tq}, {D}), "
        f"or matching 3-D when B==1 or Tq==1"
    )


def write_and_decode_paged_kv(
    q: Any,
    k_new: Any,
    v_new: Any,
    k_cache: Any,
    v_cache: Any,
    slot_mapping: Any,
    page_table: Any,
    kv_lens: Any,
    *,
    k_scale: Any = None,
    v_scale: Any = None,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    n_splits: int = 1,
    part_o: Any = None,
    part_ml: Any = None,
    q_layout: str = "bhsd",
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Fused NoPE paged-KV write + decode (``Tq in 1..8``, ``slot_mapping=None`` GPU derivation, race-free Split-KV)."""
    fn = "write_and_decode_paged_kv"
    if not _is_non_bool_int(n_splits) or int(n_splits) < 1:
        raise ValueError(f"{fn}: n_splits must be an int >= 1, got {n_splits!r}")
    eff_ns = int(n_splits)
    if eff_ns > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: n_splits={eff_ns} exceeds CUDA limit {_MAX_GRID_YZ}")

    B, Hq, Tq, D, out_shape, lse_shape = _validate_q_for_decode(q, q_layout, fn)
    if Tq > 8:
        raise ValueError(f"{fn}: Tq={Tq} exceeds supported fused window Tq in 1..8")
    num_blocks, block_size, Hkv, Dk, k_dt, v_dt, k_sk, v_sk = _resolve_kv_dtypes_and_scales(
        k_cache, v_cache, k_scale, v_scale, fn, require_writable_pth=True
    )
    if D != Dk:
        raise ValueError(f"{fn}: head_dim mismatch q={D} vs k_cache={Dk}")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"{fn}: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0 or sc > 3.4028234e38:
        raise ValueError(f"{fn}: softcap must be finite and >= 0.0, got {softcap!r}")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(f"{fn}: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}")
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"{fn}: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    k_is_bthd = _validate_knew_layout(k_new, v_new, B, Tq, Hkv, D, q_layout, fn)
    if slot_mapping is not None:
        sm_sh = tuple(int(x) for x in slot_mapping.shape)
        if sm_sh not in ((B * Tq,), (B, Tq)):
            raise ValueError(f"{fn}: slot_mapping shape {sm_sh} must be ({B * Tq},) or ({B}, {Tq})")
        _check_cuda_tensor("slot_mapping", slot_mapping, "int32", fn)
        _check_ptr_align("slot_mapping", slot_mapping, 4, fn)

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_new", k_new, "bfloat16"),
        ("v_new", v_new, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, fn)
    q_al = _bf16_vec_align(D)
    for name, t in (("q", q), ("k_new", k_new), ("v_new", v_new)):
        _check_ptr_align(name, t, q_al, fn)
    _check_ptr_align("page_table", page_table, 4, fn)
    _check_ptr_align("kv_lens", kv_lens, 4, fn)
    _check_writable("k_cache", k_cache, fn)
    _check_writable("v_cache", v_cache, fn)

    dev_items = (
        ("q", q),
        ("k_new", k_new),
        ("v_new", v_new),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
        ("slot_mapping", slot_mapping),
        ("page_table", page_table),
        ("kv_lens", kv_lens),
        ("part_o", part_o),
        ("part_ml", part_ml),
        ("out", out),
        ("lse", lse),
    )
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            out = _alloc_like(stream_ref, out_shape, fp32=False)
        else:
            if tuple(int(x) for x in out.shape) != out_shape:
                raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
            _check_cuda_tensor("out", out, "bfloat16", fn)
        _check_ptr_align("out", out, q_al, fn)
        _check_writable("out", out, fn)

        lse_tensor: Any = None
        if return_lse:
            if lse is None:
                if _capture.depth > 0:
                    from .._errors import CaptureError

                    raise CaptureError(
                        f"{fn}: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                    )
                lse = _alloc_like(stream_ref, lse_shape, fp32=True)
            else:
                if tuple(int(x) for x in lse.shape) != lse_shape:
                    raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
                _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse
        elif lse is not None:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"{fn}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", fn)
            _check_ptr_align("lse", lse, 4, fn)
            _check_writable("lse", lse, fn)
            lse_tensor = lse

        cache_outs: list[tuple[str, Any]] = [("k_cache", k_cache), ("v_cache", v_cache)]
        non_cache_ins: list[tuple[str, Any]] = [
            ("q", q),
            ("k_new", k_new),
            ("v_new", v_new),
            ("slot_mapping", slot_mapping),
            ("page_table", page_table),
            ("kv_lens", kv_lens),
        ]
        if k_sk in (1, 2):
            cache_outs.append(("k_scale", k_scale))
        elif k_sk == 3:
            non_cache_ins.append(("k_scale", k_scale))
        if v_sk in (1, 2):
            cache_outs.append(("v_scale", v_scale))
        elif v_sk == 3:
            non_cache_ins.append(("v_scale", v_scale))
        if eff_ns == 1:
            _check_no_overlap(
                [("out", out), ("lse", lse_tensor), *cache_outs],
                non_cache_ins,
                fn,
            )

        if B == 0 or Tq == 0:
            _record_all_foreign((q, out, lse_tensor), foreign_ext)
            return (out, lse) if return_lse else out

        use_mq = Tq >= 2
        grp = Hq // Hkv
        grid_y = Hkv * (((grp * Tq + 7) // 8) if use_mq else ((grp + 7) // 8))
        _check_grid_bounds(B, grid_y, eff_ns, fn)
        if eff_ns > 1:
            _check_grid_bounds(B, Hq, Tq, fn)

        eff_target = str(resolve_target(target))
        eff_pdl = bool(pdl) and supports_pdl(eff_target)
        inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
        eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        bshift = _BLOCK_SHIFT[block_size]
        bmask = block_size - 1
        q_is_bthd = 1 if q_layout == "bthd" else 0

        if eff_ns == 1:
            runner = _get_write_and_decode_kernel(
                eff_target, D, k_dt, v_dt, k_sk, v_sk, split_kv=False, multi_q=use_mq, pdl=eff_pdl
            )
            keep = (
                q,
                k_new,
                v_new,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                slot_mapping,
                page_table,
                kv_lens,
                out,
                lse_tensor,
            )
            runner.launch_scalar(
                eff_stream,
                keep,
                int(q.data_ptr()),
                int(k_new.data_ptr()),
                int(v_new.data_ptr()),
                int(k_cache.data_ptr()),
                int(v_cache.data_ptr()),
                int(k_scale.data_ptr()) if k_scale is not None else 0,
                int(v_scale.data_ptr()) if v_scale is not None else 0,
                int(slot_mapping.data_ptr()) if slot_mapping is not None else 0,
                int(page_table.data_ptr()),
                int(kv_lens.data_ptr()),
                int(out.data_ptr()),
                int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
                int(Hq),
                int(Hkv),
                int(Tq),
                int(max_blocks),
                int(bshift),
                int(bmask),
                1 if causal else 0,
                int(q_is_bthd),
                int(k_is_bthd),
                1,
                float(eff_scale),
                float(sc),
                float(inv_sc),
                int(num_blocks),
                int(B),
                int(grid_y),
                1,
            )
            _bump_version(k_cache)
            _bump_version(v_cache)
            if k_sk in (1, 2):
                _bump_version(k_scale)
            if v_sk in (1, 2):
                _bump_version(v_scale)
            _bump_version(out)
            if lse_tensor is not None:
                _bump_version(lse_tensor)
            _record_all_foreign(keep, foreign_ext)
            return (out, lse) if return_lse else out

        # Split-KV: resolve BOTH runners before Stage-1 launch (CaptureError-safe!)
        r_s1 = _get_write_and_decode_kernel(
            eff_target, D, k_dt, v_dt, k_sk, v_sk, split_kv=True, multi_q=use_mq, pdl=eff_pdl
        )
        r_s2 = _get_split_reduce_kernel(eff_target, D, pdl=eff_pdl)
        part_o, part_ml = _validate_or_alloc_split_scratch(
            stream_ref, B, Hq, Tq, D, eff_ns, part_o, part_ml, fn
        )
        _check_no_overlap(
            [("out", out), ("lse", lse_tensor), ("part_o", part_o), ("part_ml", part_ml), *cache_outs],
            non_cache_ins,
            fn,
        )
        keep_all = (
            q,
            k_new,
            v_new,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            slot_mapping,
            page_table,
            kv_lens,
            part_o,
            part_ml,
            out,
            lse_tensor,
        )
        r_s1.launch_scalar(
            eff_stream,
            keep_all,
            int(q.data_ptr()),
            int(k_new.data_ptr()),
            int(v_new.data_ptr()),
            int(k_cache.data_ptr()),
            int(v_cache.data_ptr()),
            int(k_scale.data_ptr()) if k_scale is not None else 0,
            int(v_scale.data_ptr()) if v_scale is not None else 0,
            int(slot_mapping.data_ptr()) if slot_mapping is not None else 0,
            int(page_table.data_ptr()),
            int(kv_lens.data_ptr()),
            int(part_o.data_ptr()),
            int(part_ml.data_ptr()),
            int(Hq),
            int(Hkv),
            int(Tq),
            int(max_blocks),
            int(bshift),
            int(bmask),
            1 if causal else 0,
            int(q_is_bthd),
            int(k_is_bthd),
            int(eff_ns),
            float(eff_scale),
            float(sc),
            float(inv_sc),
            int(num_blocks),
            int(B),
            int(grid_y),
            int(eff_ns),
        )
        r_s2.launch_scalar(
            eff_stream,
            (part_o, part_ml, out, lse_tensor),
            int(part_o.data_ptr()),
            int(part_ml.data_ptr()),
            int(out.data_ptr()),
            int(lse_tensor.data_ptr()) if lse_tensor is not None else 0,
            int(Hq),
            int(Tq),
            int(eff_ns),
            int(q_is_bthd),
            int(B),
            int(Hq),
            int(Tq),
        )
        _bump_version(k_cache)
        _bump_version(v_cache)
        if k_sk in (1, 2):
            _bump_version(k_scale)
        if v_sk in (1, 2):
            _bump_version(v_scale)
        _bump_version(part_o)
        _bump_version(part_ml)
        _bump_version(out)
        if lse_tensor is not None:
            _bump_version(lse_tensor)
        _record_all_foreign(keep_all, foreign_ext)
    return (out, lse) if return_lse else out


def gather_paged_kv(
    k_cache: Any,
    v_cache: Any,
    page_table: Any,
    out_k: Any,
    out_v: Any,
    *,
    k_scale: Any = None,
    v_scale: Any = None,
    num_tokens: int,
    seq_idx: int = 0,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Dequant-gather paged BF16/FP8/INT8/asymmetric blocks ``[0:num_tokens]`` into contiguous BF16 ``out_k, out_v``."""
    fn = "gather_paged_kv"
    if not _is_non_bool_int(num_tokens) or int(num_tokens) < 0:
        raise ValueError(f"{fn}: num_tokens must be an int >= 0, got {num_tokens!r}")
    if not _is_non_bool_int(seq_idx) or int(seq_idx) < 0:
        raise ValueError(f"{fn}: seq_idx must be an int >= 0, got {seq_idx!r}")
    n_tok = int(num_tokens)
    s_idx = int(seq_idx)

    num_blocks, block_size, Hkv, D, k_dt, v_dt, k_sk, v_sk = _resolve_kv_dtypes_and_scales(
        k_cache, v_cache, k_scale, v_scale, fn
    )
    if len(page_table.shape) != 2:
        raise ValueError(f"{fn}: page_table must be 2-D (B, max_blocks), got {tuple(page_table.shape)}")
    B, max_blocks = (int(x) for x in page_table.shape)
    if s_idx >= B:
        raise IndexError(f"{fn}: seq_idx={s_idx} out of range for page_table batch {B}")
    if n_tok > max_blocks * block_size:
        raise ValueError(f"{fn}: num_tokens={n_tok} exceeds page_table capacity {max_blocks * block_size}")
    _check_cuda_tensor("page_table", page_table, "int32", fn)
    _check_ptr_align("page_table", page_table, 4, fn)

    kv_dim = Hkv * D
    q_al = _bf16_vec_align(D)
    for nm, buf in (("out_k", out_k), ("out_v", out_v)):
        _check_cuda_tensor(nm, buf, "bfloat16", fn)
        _check_ptr_align(nm, buf, q_al, fn)
        _check_writable(nm, buf, fn)
        sh = tuple(int(x) for x in buf.shape)
        if len(sh) == 2:
            if sh[1] != kv_dim:
                raise ValueError(f"{fn}: {nm} width {sh[1]} != Hkv*D ({kv_dim})")
            t_cap = sh[0]
        elif len(sh) == 3:
            if sh[1:] != (Hkv, D):
                raise ValueError(f"{fn}: {nm} shape {sh} != (T, {Hkv}, {D})")
            t_cap = sh[0]
        else:
            raise ValueError(f"{fn}: {nm} must be 2-D (T, Hkv*D) or 3-D (T, Hkv, D), got {sh}")
        if t_cap < n_tok:
            raise ValueError(f"{fn}: {nm} capacity {t_cap} < num_tokens {n_tok}")

    dev_items = (
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
        ("page_table", page_table),
        ("out_k", out_k),
        ("out_v", out_v),
    )
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_no_overlap(
        (("out_k", out_k), ("out_v", out_v)),
        (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("k_scale", k_scale),
            ("v_scale", v_scale),
            ("page_table", page_table),
        ),
        fn,
    )
    if n_tok == 0:
        return out_k, out_v

    gx = (n_tok + 3) // 4
    _check_grid_bounds(gx, Hkv, 1, fn)

    eff_target = str(resolve_target(target))
    eff_pdl = bool(pdl) and supports_pdl(eff_target)
    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    keep = (k_cache, v_cache, k_scale, v_scale, page_table, out_k, out_v)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        runner = _get_gather_kernel(eff_target, D, k_dt, v_dt, k_sk, v_sk, pdl=eff_pdl)
        runner.launch_scalar(
            eff_stream,
            keep,
            int(k_cache.data_ptr()),
            int(v_cache.data_ptr()),
            int(k_scale.data_ptr()) if k_scale is not None else 0,
            int(v_scale.data_ptr()) if v_scale is not None else 0,
            int(page_table.data_ptr()),
            int(out_k.data_ptr()),
            int(out_v.data_ptr()),
            int(Hkv),
            int(s_idx),
            int(n_tok),
            int(max_blocks),
            int(bshift),
            int(bmask),
            int(num_blocks),
            int(gx),
            int(Hkv),
        )
        _bump_version(out_k)
        _bump_version(out_v)
        _record_all_foreign(keep, foreign_ext)
    return out_k, out_v
