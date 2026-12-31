# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe DSL AOT shims for zero-sync, zero-atomic, zero-spill MoE autograd kernels.

All 14 MoE kernels are authored in ``sleek.autograd._cute_moe`` as CuTe DSL 4.9 ``@cute.kernel`` /
``@cute.jit`` factories and compiled/loaded through ``sleek._aot.compile_cute_factory_aot``,
``sleek._aot.load_aot_cobject``, and ``sleek._aot.dsl_ptx_for``.

This module preserves the Wave-1 compatibility entry points imported by ``sleek.autograd._kernels``
and ``sleek.autograd._lower.moe`` with ZERO raw PTX strings and ZERO top-level ``cutlass`` imports.
"""
from __future__ import annotations

import ctypes
import math
import numbers
import threading
import types
from typing import Any

from ... import _capture, _native
from ..._aot import compile_cute_factory_aot, dsl_ptx_for, load_aot_cobject
from ..._errors import CaptureError
from ...ptx import compile_ptx_to_cubin, resolve_stream, resolve_target, supports_pdl
from ._common import _PTX_LRU_CACHES, cached_cubin, load_native_kernel

_CUTE_MOE_MOD = "sleek.autograd._cute_moe"
_MOE_FLOAT_DTYPES = ("float32", "bfloat16", "float16")
_MOE_ROUTINGS = ("softmax", "sigmoid")
_MAX_EXPERTS = 512
_MAX_TOP_K = 16
_MAX_B_HIST = 128

_CACHE_LOCK = threading.Lock()
_PTX_MEM_CACHE: dict[tuple[Any, ...], tuple[str, str]] = {}
_UPDATE_BIAS_COBJ_CACHE: dict[tuple[str, bool], Any] = {}


class _LockedDictCacheHandle:
    __slots__ = ("_d", "_lock")

    def __init__(self, d: dict[Any, Any], lock: threading.Lock) -> None:
        self._d = d
        self._lock = lock

    def cache_info(self) -> Any:
        with self._lock:
            sz = len(self._d)
        return types.SimpleNamespace(currsize=sz)

    def cache_clear(self) -> None:
        with self._lock:
            self._d.clear()


_PTX_LRU_CACHES.append(_LockedDictCacheHandle(_PTX_MEM_CACHE, _CACHE_LOCK))
_PTX_LRU_CACHES.append(_LockedDictCacheHandle(_UPDATE_BIAS_COBJ_CACHE, _CACHE_LOCK))


def moe_b_hist(tk: int) -> int:
    """Return block histogram grid count ``B_HIST = min(max(1, (TK + 511) // 512), 128)``."""
    return min(max(1, (int(tk) + 511) // 512), _MAX_B_HIST)


def moe_vec_elems(d: int, dt_a: str, dt_b: str | None = None) -> int:
    """Select vectorized element width ``1``, ``4``, or ``8`` for MoE row kernels."""
    di = int(d)
    dts = (dt_a,) if dt_b is None else (dt_a, dt_b)
    if (di % 8) == 0 and all(dt in ("bfloat16", "float16") for dt in dts):
        return 8
    if (di % 4) == 0:
        return 4
    return 1


def moe_block_x(work_items: int) -> int:
    """Select warp-aligned CTA width in ``{32, 64, 128, 256}`` for row-parallel kernels."""
    w = int(work_items)
    if w <= 32:
        return 32
    if w <= 64:
        return 64
    if w <= 128:
        return 128
    return 256


def _check_moe_dt(dt: str, name: str, op: str) -> str:
    if dt not in _MOE_FLOAT_DTYPES:
        raise TypeError(f"{op}: unsupported {name} dtype {dt!r} (expected one of {_MOE_FLOAT_DTYPES})")
    return dt


def _check_routing(routing: str, op: str) -> str:
    if routing not in _MOE_ROUTINGS:
        raise ValueError(f"{op}: unsupported routing {routing!r} (expected 'softmax' or 'sigmoid')")
    return routing


def _extract_entry_name(ptx_text: str) -> str:
    """Extract the exported PTX kernel symbol name from compiled CuTe DSL PTX."""
    for line in ptx_text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == ".visible" and parts[1] == ".entry":
            return parts[2].split("(", 1)[0]
    raise RuntimeError("CuTe DSL AOT artifact PTX contains no exported kernel symbol")


def _aot_moe_artifact(
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    export_name: str,
    allow_spill: bool = False,
):
    return compile_cute_factory_aot(
        _CUTE_MOE_MOD,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        name=export_name,
        allow_spill=bool(allow_spill),
    )


def _aot_moe_ptx(
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    export_name: str,
    allow_spill: bool = False,
) -> tuple[str, str]:
    key = (qualname, tuple(sorted(factory_kwargs.items())), str(target), export_name, bool(allow_spill))
    with _CACHE_LOCK:
        cached = _PTX_MEM_CACHE.get(key)
    if cached is not None:
        return cached
    art = _aot_moe_artifact(
        qualname,
        factory_kwargs,
        target=target,
        export_name=export_name,
        allow_spill=bool(allow_spill),
    )
    ptx_text = dsl_ptx_for(art)
    kname = _extract_entry_name(ptx_text)
    res = (kname, ptx_text)
    with _CACHE_LOCK:
        return _PTX_MEM_CACHE.setdefault(key, res)


def _compile_moe_cubin(
    gen_fn: Any,
    target: str,
    /,
    *,
    allow_spill: bool = False,
    lint: bool = True,
    **kwargs: Any,
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = gen_fn(target=target, allow_spill=bool(allow_spill), **kwargs)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=bool(allow_spill), lint=lint)
    return kname, cubin, stats, ptx


# ---------------------------------------------------------------------------
# 1. moe_router_topk forward & backward
# ---------------------------------------------------------------------------


def moe_router_topk_fwd_ptx(
    target: str,
    *,
    in_dtype: str,
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_router_topk`` forward."""
    _check_moe_dt(in_dtype, "logits", "moe_router_topk_fwd")
    _check_routing(routing, "moe_router_topk_fwd")
    use_pdl = bool(pdl) and supports_pdl(target)
    norm_tag = "norm" if norm_topk_prob else "raw"
    pdl_tag = "_pdl" if use_pdl else ""
    ename = f"sleek_moe_router_topk_fwd_{in_dtype}_{routing}_{norm_tag}{pdl_tag}"
    return _aot_moe_ptx(
        "make_moe_router_topk_fwd",
        {
            "in_dtype": in_dtype,
            "routing": routing,
            "norm_topk_prob": bool(norm_topk_prob),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
    )


def moe_router_topk_bwd_ptx(
    target: str,
    *,
    logits_dtype: str,
    dlogits_dtype: str,
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_router_topk`` backward."""
    _check_moe_dt(logits_dtype, "logits", "moe_router_topk_bwd")
    _check_moe_dt(dlogits_dtype, "d_logits", "moe_router_topk_bwd")
    _check_routing(routing, "moe_router_topk_bwd")
    use_pdl = bool(pdl) and supports_pdl(target)
    norm_tag = "norm" if norm_topk_prob else "raw"
    pdl_tag = "_pdl" if use_pdl else ""
    ename = f"sleek_moe_router_topk_bwd_{logits_dtype}_{dlogits_dtype}_{routing}_{norm_tag}{pdl_tag}"
    return _aot_moe_ptx(
        "make_moe_router_topk_bwd",
        {
            "logits_dtype": logits_dtype,
            "dlogits_dtype": dlogits_dtype,
            "routing": routing,
            "norm_topk_prob": bool(norm_topk_prob),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
    )


# ---------------------------------------------------------------------------
# 2. 4-pass 100% bitwise-deterministic zero-atomic moe_permute & bwd
# ---------------------------------------------------------------------------


def moe_block_hist_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_block_hist``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_block_hist",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_block_hist{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_hist_reduce_counts_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_hist_reduce_counts``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_hist_reduce_counts",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_hist_reduce_counts{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_scan_offsets_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_scan_offsets``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_scan_offsets",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_scan_offsets{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_scatter_perm_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_scatter_perm``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_scatter_perm",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_scatter_perm{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_gather_ptx(
    target: str,
    *,
    dtype: str,
    vec128: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_gather``."""
    _check_moe_dt(dtype, "x", "moe_gather")
    use_pdl = bool(pdl) and supports_pdl(target)
    vtag = "v128" if vec128 else "s1"
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_gather",
        {"dtype": dtype, "vec128": bool(vec128), "pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_gather_{dtype}_{vtag}{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_permute_bwd_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_permute_bwd``."""
    _check_moe_dt(in_dtype, "in", "moe_permute_bwd")
    _check_moe_dt(out_dtype, "out", "moe_permute_bwd")
    if vec_elems not in (1, 4, 8):
        raise ValueError(f"moe_permute_bwd: vec_elems must be 1, 4, or 8, got {vec_elems}")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_token_combine",
        {
            "weighted": False,
            "in_dtype": in_dtype,
            "out_dtype": out_dtype,
            "vec_elems": int(vec_elems),
            "pdl": use_pdl,
        },
        target=target,
        export_name=f"sleek_moe_permute_bwd_{in_dtype}_{out_dtype}_v{vec_elems}{pdl_tag}",
        allow_spill=allow_spill,
    )


# ---------------------------------------------------------------------------
# 3. moe_unpermute forward & backward (d_y_perm and d_w)
# ---------------------------------------------------------------------------


def moe_unpermute_fwd_ptx(
    target: str,
    *,
    in_dtype: str,
    out_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_unpermute_fwd``."""
    _check_moe_dt(in_dtype, "in", "moe_unpermute_fwd")
    _check_moe_dt(out_dtype, "out", "moe_unpermute_fwd")
    if vec_elems not in (1, 4, 8):
        raise ValueError(f"moe_unpermute_fwd: vec_elems must be 1, 4, or 8, got {vec_elems}")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_token_combine",
        {
            "weighted": True,
            "in_dtype": in_dtype,
            "out_dtype": out_dtype,
            "vec_elems": int(vec_elems),
            "pdl": use_pdl,
        },
        target=target,
        export_name=f"sleek_moe_unpermute_fwd_{in_dtype}_{out_dtype}_v{vec_elems}{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_unpermute_bwd_dy_ptx(
    target: str,
    *,
    dout_dtype: str,
    dyp_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_unpermute_bwd_dy``."""
    _check_moe_dt(dout_dtype, "d_out", "moe_unpermute_bwd_dy")
    _check_moe_dt(dyp_dtype, "d_y_perm", "moe_unpermute_bwd_dy")
    if vec_elems not in (1, 4, 8):
        raise ValueError(f"moe_unpermute_bwd_dy: vec_elems must be 1, 4, or 8, got {vec_elems}")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_unpermute_bwd_dy",
        {
            "dout_dtype": dout_dtype,
            "dyp_dtype": dyp_dtype,
            "vec_elems": int(vec_elems),
            "pdl": use_pdl,
        },
        target=target,
        export_name=f"sleek_moe_unpermute_bwd_dy_{dout_dtype}_{dyp_dtype}_v{vec_elems}{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_unpermute_bwd_dw_ptx(
    target: str,
    *,
    dout_dtype: str,
    y_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_unpermute_bwd_dw``."""
    _check_moe_dt(dout_dtype, "d_out", "moe_unpermute_bwd_dw")
    _check_moe_dt(y_dtype, "y_perm", "moe_unpermute_bwd_dw")
    if vec_elems not in (1, 4):
        raise ValueError(f"moe_unpermute_bwd_dw: vec_elems must be 1 or 4, got {vec_elems}")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_unpermute_bwd_dw",
        {
            "dout_dtype": dout_dtype,
            "y_dtype": y_dtype,
            "vec_elems": int(vec_elems),
            "pdl": use_pdl,
        },
        target=target,
        export_name=f"sleek_moe_unpermute_bwd_dw_{dout_dtype}_{y_dtype}_v{vec_elems}{pdl_tag}",
        allow_spill=allow_spill,
    )


# ---------------------------------------------------------------------------
# 4. moe_load_balance_loss forward (row_dot + reduce) & backward
# ---------------------------------------------------------------------------


def moe_lb_row_dot_ptx(
    target: str,
    *,
    in_dtype: str,
    routing: str = "softmax",
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_lb_row_dot``."""
    _check_moe_dt(in_dtype, "logits", "moe_lb_row_dot")
    _check_routing(routing, "moe_lb_row_dot")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_lb_row_dot",
        {"in_dtype": in_dtype, "routing": routing, "pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_lb_row_dot_{in_dtype}_{routing}{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_lb_reduce_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_lb_reduce``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_lb_reduce",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_lb_reduce{pdl_tag}",
        allow_spill=allow_spill,
    )


def moe_lb_bwd_ptx(
    target: str,
    *,
    logits_dtype: str,
    dlogits_dtype: str,
    routing: str = "softmax",
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_lb_bwd``."""
    _check_moe_dt(logits_dtype, "logits", "moe_lb_bwd")
    _check_moe_dt(dlogits_dtype, "d_logits", "moe_lb_bwd")
    _check_routing(routing, "moe_lb_bwd")
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_lb_bwd",
        {
            "logits_dtype": logits_dtype,
            "dlogits_dtype": dlogits_dtype,
            "routing": routing,
            "pdl": use_pdl,
        },
        target=target,
        export_name=f"sleek_moe_lb_bwd_{logits_dtype}_{dlogits_dtype}_{routing}{pdl_tag}",
        allow_spill=allow_spill,
    )


# ---------------------------------------------------------------------------
# 5. DeepSeek-V3 aux-loss-free score_bias update
# ---------------------------------------------------------------------------


def moe_update_bias_ptx(target: str, *, pdl: bool = True, allow_spill: bool = False) -> tuple[str, str]:
    """Return CuTe DSL compiled ``(entry_name, ptx)`` for ``moe_update_bias``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    pdl_tag = "_pdl" if use_pdl else ""
    return _aot_moe_ptx(
        "make_moe_update_bias",
        {"pdl": use_pdl},
        target=target,
        export_name=f"sleek_moe_update_bias{pdl_tag}",
        allow_spill=allow_spill,
    )


# ---------------------------------------------------------------------------
# Cached cubin compilation & Layer-2 AOT C-Object launch
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=128)
def compile_moe_router_topk_fwd_cubin(
    target: str,
    in_dtype: str,
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_router_topk_fwd_ptx,
        target,
        allow_spill=allow_spill,
        in_dtype=in_dtype,
        routing=routing,
        norm_topk_prob=norm_topk_prob,
        pdl=pdl,
    )


@cached_cubin(maxsize=128)
def compile_moe_router_topk_bwd_cubin(
    target: str,
    logits_dtype: str,
    dlogits_dtype: str,
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_router_topk_bwd_ptx,
        target,
        allow_spill=allow_spill,
        logits_dtype=logits_dtype,
        dlogits_dtype=dlogits_dtype,
        routing=routing,
        norm_topk_prob=norm_topk_prob,
        pdl=pdl,
    )


@cached_cubin(maxsize=32)
def compile_moe_block_hist_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_block_hist_ptx, target, allow_spill=allow_spill, pdl=pdl)


@cached_cubin(maxsize=32)
def compile_moe_hist_reduce_counts_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_hist_reduce_counts_ptx, target, allow_spill=allow_spill, pdl=pdl)


@cached_cubin(maxsize=32)
def compile_moe_scan_offsets_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_scan_offsets_ptx, target, allow_spill=allow_spill, pdl=pdl)


@cached_cubin(maxsize=32)
def compile_moe_scatter_perm_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_scatter_perm_ptx, target, allow_spill=allow_spill, pdl=pdl)


@cached_cubin(maxsize=64)
def compile_moe_gather_cubin(
    target: str,
    dtype: str,
    vec128: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_gather_ptx, target, allow_spill=allow_spill, dtype=dtype, vec128=vec128, pdl=pdl)


@cached_cubin(maxsize=128)
def compile_moe_permute_bwd_cubin(
    target: str,
    in_dtype: str,
    out_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_permute_bwd_ptx,
        target,
        allow_spill=allow_spill,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
        vec_elems=vec_elems,
        pdl=pdl,
    )


@cached_cubin(maxsize=128)
def compile_moe_unpermute_fwd_cubin(
    target: str,
    in_dtype: str,
    out_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_unpermute_fwd_ptx,
        target,
        allow_spill=allow_spill,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
        vec_elems=vec_elems,
        pdl=pdl,
    )


@cached_cubin(maxsize=128)
def compile_moe_unpermute_bwd_dy_cubin(
    target: str,
    dout_dtype: str,
    dyp_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_unpermute_bwd_dy_ptx,
        target,
        allow_spill=allow_spill,
        dout_dtype=dout_dtype,
        dyp_dtype=dyp_dtype,
        vec_elems=vec_elems,
        pdl=pdl,
    )


@cached_cubin(maxsize=128)
def compile_moe_unpermute_bwd_dw_cubin(
    target: str,
    dout_dtype: str,
    y_dtype: str,
    vec_elems: int = 1,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_unpermute_bwd_dw_ptx,
        target,
        allow_spill=allow_spill,
        dout_dtype=dout_dtype,
        y_dtype=y_dtype,
        vec_elems=vec_elems,
        pdl=pdl,
    )


@cached_cubin(maxsize=64)
def compile_moe_lb_row_dot_cubin(
    target: str,
    in_dtype: str,
    routing: str = "softmax",
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_lb_row_dot_ptx,
        target,
        allow_spill=allow_spill,
        in_dtype=in_dtype,
        routing=routing,
        pdl=pdl,
    )


@cached_cubin(maxsize=32)
def compile_moe_lb_reduce_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_lb_reduce_ptx, target, allow_spill=allow_spill, pdl=pdl)


@cached_cubin(maxsize=128)
def compile_moe_lb_bwd_cubin(
    target: str,
    logits_dtype: str,
    dlogits_dtype: str,
    routing: str = "softmax",
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(
        moe_lb_bwd_ptx,
        target,
        allow_spill=allow_spill,
        logits_dtype=logits_dtype,
        dlogits_dtype=dlogits_dtype,
        routing=routing,
        pdl=pdl,
    )


@cached_cubin(maxsize=32)
def compile_moe_update_bias_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    return _compile_moe_cubin(moe_update_bias_ptx, target, allow_spill=allow_spill, pdl=pdl)


def get_moe_update_bias_kernel(
    target: str | None = None,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> Any:
    """Compile (cached) and return the loaded ``NativeKernel`` for ``moe_update_bias_``."""
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    return load_native_kernel(
        ("moe_update_bias", use_pdl, tgt),
        compile_moe_update_bias_cubin,
        tgt,
        use_pdl,
        allow_spill,
        namespace="autograd_moe",
    )


def launch_moe_update_bias(
    score_bias: Any,
    offsets: Any,
    *,
    num_experts: int,
    gamma: float = 1e-3,
    stream: Any = None,
    target: str | None = None,
    pdl: bool = True,
    nk: Any = None,
) -> None:
    """Launch ``moe_update_bias_`` on CUDA via Layer-2 AOT ``_CObject`` (zero host sync, CUDAGraph capture-safe)."""
    fn = "launch_moe_update_bias"
    if isinstance(num_experts, bool) or not isinstance(num_experts, numbers.Integral):
        raise TypeError(f"{fn}: num_experts must be an int, got {type(num_experts).__name__}")
    e_cnt = int(num_experts)
    max_e = 0x7FFFFFFF - 256
    if e_cnt < 1 or e_cnt > max_e:
        raise ValueError(f"{fn}: num_experts={e_cnt} must be in [1, {max_e}]")

    from ..._tensor_checks import (
        _allocation_stream,
        _bump_version,
        _check_writable,
        _pick_stream_ref,
        _record_foreign_stream,
    )

    _check_writable("score_bias", score_bias, fn)
    sb_numel_fn = getattr(score_bias, "numel", None)
    sb_numel = int(sb_numel_fn()) if callable(sb_numel_fn) else int(math.prod(int(d) for d in score_bias.shape))
    if sb_numel < e_cnt:
        raise ValueError(f"{fn}: score_bias numel ({sb_numel}) < num_experts ({e_cnt})")
    off_numel_fn = getattr(offsets, "numel", None)
    off_numel = int(off_numel_fn()) if callable(off_numel_fn) else int(math.prod(int(d) for d in offsets.shape))
    if off_numel < e_cnt + 1:
        raise ValueError(f"{fn}: offsets numel ({off_numel}) < num_experts + 1 ({e_cnt + 1})")

    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    stream_ref = _pick_stream_ref([("score_bias", score_bias), ("offsets", offsets)])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is not None:
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            nk.launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[score_bias, offsets, ("i32", e_cnt), ("f32", float(gamma))],
                stream=eff_stream,
                pdl=use_pdl,
            )
            _bump_version(score_bias)
            if foreign_ext is not None:
                _record_foreign_stream(score_bias, foreign_ext)
                _record_foreign_stream(offsets, foreign_ext)
        return

    ckey = (tgt, use_pdl)
    with _CACHE_LOCK:
        cobj = _UPDATE_BIAS_COBJ_CACHE.get(ckey)
    if cobj is None:
        if _capture.depth > 0:
            raise CaptureError(
                "moe_update_bias_: kernel was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph(...) first."
            )
        pdl_tag = "_pdl" if use_pdl else ""
        art = _aot_moe_artifact(
            "make_moe_update_bias",
            {"pdl": use_pdl},
            target=tgt,
            export_name=f"sleek_moe_update_bias{pdl_tag}",
        )
        loaded = load_aot_cobject(art)
        with _CACHE_LOCK:
            cobj = _UPDATE_BIAS_COBJ_CACHE.setdefault(ckey, loaded)
    if _capture.depth:
        _capture.keep(cobj, score_bias, offsets)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if eff_stream is None:
            st_handle = int(_native.current_stream_handle())
        else:
            cs = getattr(eff_stream, "cuda_stream", None)
            st_handle = int(cs) if cs is not None else int(eff_stream.handle)

        c_bias = ctypes.c_uint64(int(score_bias.data_ptr()))
        c_off = ctypes.c_uint64(int(offsets.data_ptr()))
        c_e = ctypes.c_int32(int(num_experts))
        c_gamma = ctypes.c_float(float(gamma))
        c_stream = ctypes.c_void_p(st_handle)
        c_ret = ctypes.c_int32(0)
        args_arr = (ctypes.c_void_p * 6)(
            ctypes.addressof(c_bias),
            ctypes.addressof(c_off),
            ctypes.addressof(c_e),
            ctypes.addressof(c_gamma),
            ctypes.addressof(c_stream),
            ctypes.addressof(c_ret),
        )
        cobj.entry(ctypes.addressof(args_arr), 6)
        if c_ret.value:
            raise RuntimeError(f"moe_update_bias_: Layer-2 AOT launch failed with cudaError {c_ret.value}")
        if _capture.depth > 0:
            pdl_safe, pdl_reason = _capture.pdl_verdict_for_cobject(cobj)
            _capture.record_kernel_launch(
                "moe_update_bias_",
                pdl_safe=pdl_safe,
                reason=pdl_reason,
                stream_handle=st_handle,
            )
        _bump_version(score_bias)
        if foreign_ext is not None:
            _record_foreign_stream(score_bias, foreign_ext)
            _record_foreign_stream(offsets, foreign_ext)


__all__ = [
    "_MAX_B_HIST",
    "_MAX_EXPERTS",
    "_MAX_TOP_K",
    "_MOE_FLOAT_DTYPES",
    "_MOE_ROUTINGS",
    "compile_moe_block_hist_cubin",
    "compile_moe_gather_cubin",
    "compile_moe_hist_reduce_counts_cubin",
    "compile_moe_lb_bwd_cubin",
    "compile_moe_lb_reduce_cubin",
    "compile_moe_lb_row_dot_cubin",
    "compile_moe_permute_bwd_cubin",
    "compile_moe_router_topk_bwd_cubin",
    "compile_moe_router_topk_fwd_cubin",
    "compile_moe_scan_offsets_cubin",
    "compile_moe_scatter_perm_cubin",
    "compile_moe_unpermute_bwd_dw_cubin",
    "compile_moe_unpermute_bwd_dy_cubin",
    "compile_moe_unpermute_fwd_cubin",
    "compile_moe_update_bias_cubin",
    "get_moe_update_bias_kernel",
    "launch_moe_update_bias",
    "moe_b_hist",
    "moe_block_hist_ptx",
    "moe_block_x",
    "moe_gather_ptx",
    "moe_hist_reduce_counts_ptx",
    "moe_lb_bwd_ptx",
    "moe_lb_reduce_ptx",
    "moe_lb_row_dot_ptx",
    "moe_permute_bwd_ptx",
    "moe_router_topk_bwd_ptx",
    "moe_router_topk_fwd_ptx",
    "moe_scan_offsets_ptx",
    "moe_scatter_perm_ptx",
    "moe_unpermute_bwd_dw_ptx",
    "moe_unpermute_bwd_dy_ptx",
    "moe_unpermute_fwd_ptx",
    "moe_update_bias_ptx",
    "moe_vec_elems",
]
