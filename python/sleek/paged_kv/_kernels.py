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
_CUTE_MOD = "sleek.paged_kv._cute_kernels"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute_kernels.py")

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


class _ScalarAotRunner:
    """Zero-allocation thread-local C-ABI launcher for Layer-2 CuTe AOT ``_CObject``s."""

    __slots__ = ("_cobj", "_entry", "_arg_types", "_n_user", "_n_total", "_name", "_tls")

    def __init__(self, cobj: Any, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._name = name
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


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
) -> _ScalarAotRunner:
    r = _RUNNER_CACHE.get(key)
    if r is not None:
        return r
    if _capture.depth > 0:
        from .._errors import CaptureError

        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(key)
        if r is not None:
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
        r = _ScalarAotRunner(obj, export_name)
        _RUNNER_CACHE[key] = r
        return r


def _get_decode_kernel(target: str, head_dim: int, block_size: int = 16, has_softcap: bool = False) -> _ScalarAotRunner:
    del block_size, has_softcap
    use_pdl = supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    return _get_runner(
        ("decode", target, int(head_dim), use_pdl, use_l2),
        "make_paged_kv_decode_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_paged_kv_decode_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
    )


def _get_write_kernel(target: str, head_dim: int, block_size: int = 16) -> _WriteKernelCompat:
    del block_size
    use_pdl = supports_pdl(target)
    runner = _get_runner(
        ("write", target, int(head_dim), use_pdl),
        "make_paged_kv_write_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl},
        f"sleek_paged_kv_write_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
    )
    return _WriteKernelCompat(runner)


def _get_rope_write_kernel(
    target: str, head_dim: int, block_size: int = 16, interleaved: bool = False
) -> _ScalarAotRunner:
    del block_size
    use_pdl = supports_pdl(target)
    iv = bool(interleaved)
    iv_tag = "iv" if iv else "ni"
    return _get_runner(
        ("rope_write", target, int(head_dim), iv, use_pdl),
        "make_rope_and_write_paged_kv_kernel",
        {"head_dim": int(head_dim), "interleaved": iv, "pdl": use_pdl},
        f"sleek_rope_write_paged_kv_bf16_d{int(head_dim)}_{iv_tag}{_pdl_tag(use_pdl)}",
        target,
    )


def _get_prefill_kernel(
    target: str, head_dim: int, block_size: int = 16, has_softcap: bool = False, packed: bool = True
) -> _ScalarAotRunner:
    del block_size, has_softcap, packed
    use_pdl = supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    return _get_runner(
        ("prefill", target, int(head_dim), use_pdl, use_l2),
        "make_paged_kv_prefill_kernel",
        {"head_dim": int(head_dim), "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_paged_kv_prefill_bf16_d{int(head_dim)}{_pdl_tag(use_pdl)}",
        target,
    )


def list_paged_kv_aot_specs(
    target: str,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for all consolidated ``sleek.paged_kv`` kernels on ``target``."""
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


def precompile_paged_kv_kernels(
    target: str | None = None,
    *,
    head_dims: Sequence[int] = (64, 128),
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) consolidated CuTe DSL Paged-KV kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_paged_kv_aot_specs(eff_target, head_dims=head_dims, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)


def _dtype_str(t: Any) -> str:
    return dtype_name(t)


def _alloc_like(q: Any, shape: tuple[int, ...], *, fp32: bool = False):
    return alloc_like(q, shape, dtype=("float32" if fp32 else None))


def _check_cuda_tensor(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = _dtype_str(t)
    if got_dt != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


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
    interleaved: bool = False,
    q_out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Fused CuTe DSL zero-spill RoPE(Q, K) + Paged-KV cache scatter in a single kernel launch.

    Rotates ``q`` (in-place when ``q_out is None``, or into ``q_out``) and ``k`` using ``cos_sin[positions]``
    and writes rotated ``k`` and raw ``v`` directly into ``k_cache``/``v_cache`` at ``slot_mapping``.
    Accepts 3-D ``(N, Hq, D)`` / ``(N, Hkv, D)`` or 2-D ``(N, Hq*D)`` / ``(N, Hkv*D)`` tensors.
    Negative or out-of-range ``slot_mapping[i]`` skips KV writes safely; negative or out-of-range
    ``positions[i]`` skips token ``i``. Zero allocations — 100% ``CUDAGraph``-safe.
    """
    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"rope_and_write_paged_kv expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, D = (int(x) for x in k_cache.shape)
    if D not in (64, 128):
        raise ValueError(f"rope_and_write_paged_kv: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"rope_and_write_paged_kv: block_size={block_size} not supported (expected 16, 32, or 64)")

    if len(q.shape) == 3:
        N, Hq, Dq = (int(x) for x in q.shape)
        if Dq != D:
            raise ValueError(f"rope_and_write_paged_kv: q head_dim {Dq} != cache head_dim {D}")
    elif len(q.shape) == 2:
        N, q_dim = (int(x) for x in q.shape)
        if q_dim % D != 0:
            raise ValueError(f"rope_and_write_paged_kv: q width {q_dim} not divisible by head_dim {D}")
        Hq = q_dim // D
    else:
        raise ValueError(f"rope_and_write_paged_kv: q must be 2-D or 3-D, got {tuple(q.shape)}")

    if Hq <= 0 or Hkv <= 0:
        raise ValueError(f"rope_and_write_paged_kv: Hq={Hq} and Hkv={Hkv} must be > 0")

    for nm, t in (("k", k), ("v", v)):
        if len(t.shape) == 3:
            if tuple(int(x) for x in t.shape) != (N, Hkv, D):
                raise ValueError(f"rope_and_write_paged_kv: {nm} shape {tuple(t.shape)} != ({N}, {Hkv}, {D})")
        elif len(t.shape) == 2:
            if tuple(int(x) for x in t.shape) != (N, Hkv * D):
                raise ValueError(f"rope_and_write_paged_kv: {nm} shape {tuple(t.shape)} != ({N}, {Hkv * D})")
        else:
            raise ValueError(f"rope_and_write_paged_kv: {nm} must be 2-D or 3-D, got {tuple(t.shape)}")

    if len(cos_sin.shape) != 2 or int(cos_sin.shape[1]) != D:
        raise ValueError(f"rope_and_write_paged_kv: cos_sin must have shape (max_seq, {D}), got {tuple(cos_sin.shape)}")
    max_pos = int(cos_sin.shape[0])
    if len(positions.shape) != 1 or int(positions.shape[0]) != N:
        raise ValueError(f"rope_and_write_paged_kv: positions must have shape ({N},), got {tuple(positions.shape)}")
    if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != N:
        raise ValueError(f"rope_and_write_paged_kv: slot_mapping must have shape ({N},), got {tuple(slot_mapping.shape)}")

    dst_q = q if q_out is None else q_out
    if tuple(dst_q.shape) != tuple(q.shape):
        raise ValueError(f"rope_and_write_paged_kv: q_out shape {tuple(dst_q.shape)} != q shape {tuple(q.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("q_out", dst_q, "bfloat16"),
        ("k", k, "bfloat16"),
        ("v", v, "bfloat16"),
        ("cos_sin", cos_sin, "float32"),
        ("positions", positions, "int32"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("slot_mapping", slot_mapping, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "rope_and_write_paged_kv")

    if N == 0:
        return dst_q

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=q, stream=stream)
    runner = _get_rope_write_kernel(eff_target, D, interleaved=bool(interleaved))
    runner.launch_scalar(
        eff_stream,
        (q, k, v, cos_sin, positions, dst_q, k_cache, v_cache, slot_mapping),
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
        int((Hq + Hkv + 3) // 4),
    )
    return dst_q


def paged_kv_prefill(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    page_table: Any,
    q_lens: Any,
    kv_lens: Any,
    *,
    scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    out: Any = None,
    return_lse: bool = False,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """CuTe DSL zero-spill chunked causal Paged-KV prefill attention (supports prefix hits ``kv_len > q_len``).

    Accepts:
      - Packed varlen 3-D ``q: (total_q, Hq, D)`` with ``sum(q_lens) <= total_q`` (trailing rows zeroed), OR
      - Padded 4-D ``q: (B, Hq, Tq_max, D)`` with per-sequence ``q_lens[b] <= Tq_max``.
    Each sequence ``b`` has ``kv_lens[b]`` tokens stored in ``k_cache``/``v_cache`` via ``page_table[b, :]``;
    its current query chunk occupies positions ``kv_lens[b] - q_lens[b] .. kv_lens[b] - 1``.
    Zero allocations when ``out`` (and ``lse`` if ``return_lse=True``) are pre-allocated — CUDAGraph-safe.
    """
    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"paged_kv_prefill expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, Dk = (int(x) for x in k_cache.shape)
    if len(page_table.shape) != 2:
        raise ValueError(f"paged_kv_prefill: page_table must be 2-D (B, max_blocks), got {tuple(page_table.shape)}")
    B, max_blocks = (int(x) for x in page_table.shape)
    if len(q_lens.shape) != 1 or int(q_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_prefill: q_lens must have shape (B={B},), got {tuple(q_lens.shape)}")
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_prefill: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    q_ndim = len(q.shape)
    if q_ndim == 3:
        packed = True
        total_q, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (total_q, Hq, D)
        lse_shape = (total_q, Hq)
        grid = (total_q, Hq, 1)
    elif q_ndim == 4:
        packed = False
        Bq, Hq, Tq, D = (int(x) for x in q.shape)
        if Bq != B:
            raise ValueError(f"paged_kv_prefill: q batch {Bq} != page_table batch {B}")
        out_shape = (B, Hq, Tq, D)
        lse_shape = (B, Hq, Tq)
        grid = (B, Hq, Tq)
    else:
        raise ValueError(
            f"paged_kv_prefill expects 3-D (total_q, Hq, D) or 4-D (B, Hq, Tq_max, D) q, got {tuple(q.shape)}"
        )

    if D != Dk:
        raise ValueError(f"paged_kv_prefill: head_dim mismatch q={D} vs k_cache={Dk}")
    if D not in (64, 128):
        raise ValueError(f"paged_kv_prefill: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_prefill: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"paged_kv_prefill: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"paged_kv_prefill: softcap must be finite and >= 0.0, got {softcap!r}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("q_lens", q_lens, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "paged_kv_prefill")

    if out is None:
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                "paged_kv_prefill: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
            )
        out = _alloc_like(q, out_shape, fp32=False)
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"paged_kv_prefill: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "paged_kv_prefill")

    lse_tensor: Any = None
    if return_lse:
        if lse is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    "paged_kv_prefill: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            lse = _alloc_like(q, lse_shape, fp32=True)
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"paged_kv_prefill: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "paged_kv_prefill")
        lse_tensor = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"paged_kv_prefill: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "paged_kv_prefill")
        lse_tensor = lse

    if grid[0] == 0 or grid[2] == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    eff_stream = resolve_stream(ref=q, stream=stream)
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1

    runner = _get_prefill_kernel(eff_target, D)
    runner.launch_scalar(
        eff_stream,
        (q, k_cache, v_cache, page_table, q_lens, kv_lens, out, lse_tensor),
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
    return (out, lse) if return_lse else out


def paged_kv_decode(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run Blackwell zero-spill Paged-KV GQA Decode on 4-D ``(B, Hq, Tq, D)`` or 3-D ``(B, Hq, D)`` queries.

    ``k_cache`` and ``v_cache`` have paged shape ``(num_blocks, block_size, Hkv, D)`` (BF16).
    ``page_table`` has shape ``(B, max_blocks)`` (int32) and ``kv_lens`` has shape ``(B,)`` (int32).
    Zero allocations when ``out`` (and ``lse`` if ``return_lse=True``) are pre-allocated — safe inside
    ``CUDAGraph`` even as ``kv_lens`` and ``page_table`` mutate in-place on GPU across decode steps.
    """
    q_ndim = len(q.shape)
    if q_ndim == 4:
        B, Hq, Tq, D = (int(x) for x in q.shape)
        out_shape = (B, Hq, Tq, D)
        lse_shape = (B, Hq, Tq)
    elif q_ndim == 3:
        B, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (B, Hq, D)
        lse_shape = (B, Hq)
    else:
        raise ValueError(
            f"paged_kv_decode expects q with shape (B, Hq, Tq, D) or (B, Hq, D), got {tuple(q.shape)}"
        )

    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"paged_kv_decode expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, Dk = (int(x) for x in k_cache.shape)
    if D != Dk:
        raise ValueError(f"paged_kv_decode: head_dim mismatch q={D} vs k_cache={Dk}")
    if D not in (64, 128):
        raise ValueError(f"paged_kv_decode: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_decode: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"paged_kv_decode: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"paged_kv_decode: softcap must be finite and >= 0.0, got {softcap!r}")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(
            f"paged_kv_decode: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}"
        )
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_decode: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "paged_kv_decode")

    if out is None:
        if _capture.depth > 0:
            from .._errors import CaptureError

            raise CaptureError(
                "paged_kv_decode: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
            )
        out = _alloc_like(q, out_shape, fp32=False)
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"paged_kv_decode: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "paged_kv_decode")

    lse_tensor: Any = None
    if return_lse:
        if lse is None:
            if _capture.depth > 0:
                from .._errors import CaptureError

                raise CaptureError(
                    "paged_kv_decode: pre-allocate 'out' (and 'lse' if return_lse=True) before CUDA Graph capture"
                )
            lse = _alloc_like(q, lse_shape, fp32=True)
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"paged_kv_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "paged_kv_decode")
        lse_tensor = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"paged_kv_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "paged_kv_decode")
        lse_tensor = lse

    if B == 0 or Tq == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    eff_stream = resolve_stream(ref=q, stream=stream)
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1

    runner = _get_decode_kernel(eff_target, D)
    runner.launch_scalar(
        eff_stream,
        (q, k_cache, v_cache, page_table, kv_lens, out, lse_tensor),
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
    return (out, lse) if return_lse else out
