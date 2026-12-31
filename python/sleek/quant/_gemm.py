# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe AOT Tier-2 Pipelined W4A16/W8A16 Tensor-Core GEMM & Deterministic Split-K Engine."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .. import _capture
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_sm_count,
    resolve_stream,
    resolve_target,
    supports_l2_256b_hint,
    supports_pdl,
)
from ._common import (
    _MAX_GRID_X,
    _MAX_U32,
    _MODELOPT_BIAS_DTYPES,
    _MODELOPT_X_DTYPES,
    _check_ptr_align,
    _normalize_modelopt_epilogue,
    _quant_pdl_tag,
)
from ._cute_ops import QuantAotLauncher, get_quant_runner, resolve_stream_handle, tensor_ptr_u64

_VALID_KINDS = ("nvfp4_modelopt", "mxfp8")
_VALID_TILE_MS = (16, 32, 64)
_VALID_TILE_NS = (32, 64)
_MAX_SPLIT_K = 16
_MAX_GRID_YZ = 65535

_CUTE_GEMM_MOD = "sleek.quant._cute_gemm"
_CUTE_GEMM_FILE = Path(__file__).resolve().with_name("_cute_gemm.py")

_SM_COUNT_CACHE_LOCK = threading.Lock()
_SM_COUNT_CACHE: dict[tuple[int, str], int] = {}
_OFFLINE_TARGET_SMS: dict[str, int] = {
    "sm_100": 148,
    "sm_103": 148,
    "sm_107": 148,
    "sm_110": 48,
    "sm_120": 70,
    "sm_121": 48,
}


def _offline_sm_count_for(target: str) -> int:
    t = target.strip().lower()
    for prefix, sms in _OFFLINE_TARGET_SMS.items():
        if t.startswith(prefix):
            return sms
    return 70


def _resolve_sm_count_capture_safe(target: str | None, sm_count: int | None = None, *, fn_name: str = "quant") -> int:
    """Resolve SM count without ever probing the CUDA driver during CUDA Graph capture."""
    if sm_count is not None:
        if isinstance(sm_count, bool) or not isinstance(sm_count, int):
            raise TypeError(f"{fn_name}: sm_count must be an int >= 1, got {type(sm_count).__name__}")
        if sm_count <= 0:
            raise ValueError(f"{fn_name}: sm_count must be >= 1, got {sm_count}")
        return int(sm_count)
    if target is not None:
        tgt = str(target).strip().lower()
    elif _capture.depth > 0:
        tgt = ""
    else:
        tgt = str(resolve_target(None)).strip().lower()
    dev_ord = _active_device_ordinal()
    cache_key = (dev_ord, tgt)
    with _SM_COUNT_CACHE_LOCK:
        cached = _SM_COUNT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        return _offline_sm_count_for(tgt) if tgt else 70
    sms = int(resolve_sm_count(tgt or None))
    with _SM_COUNT_CACHE_LOCK:
        _SM_COUNT_CACHE[cache_key] = sms
    return sms


def _validate_kind(kind: str, fn_name: str) -> str:
    k = str(kind).strip().lower()
    if k not in _VALID_KINDS:
        raise ValueError(f"{fn_name}: kind must be in {_VALID_KINDS}, got {kind!r}")
    return k


def _validate_tile_m(tile_m: int, fn_name: str) -> int:
    if isinstance(tile_m, bool) or not isinstance(tile_m, int):
        raise TypeError(f"{fn_name}: tile_m must be an int in {_VALID_TILE_MS}, got {tile_m!r}")
    if tile_m not in _VALID_TILE_MS:
        raise ValueError(f"{fn_name}: tile_m must be in {_VALID_TILE_MS}, got {tile_m!r}")
    return tile_m


def _validate_tile_n(tile_n: int, tile_m: int, fn_name: str) -> int:
    if isinstance(tile_n, bool) or not isinstance(tile_n, int):
        raise TypeError(f"{fn_name}: tile_n must be an int in {_VALID_TILE_NS}, got {tile_n!r}")
    if tile_n not in _VALID_TILE_NS:
        raise ValueError(f"{fn_name}: tile_n must be in {_VALID_TILE_NS}, got {tile_n!r}")
    if tile_n == 32 and tile_m not in (16, 32):
        raise ValueError(f"{fn_name}: tile_n=32 requires tile_m in (16, 32), got tile_m={tile_m}")
    return tile_n


def _gemm_export_name(
    kind: str,
    x_dt: str,
    b_dt: str,
    epi: str,
    tile_m: int,
    split_k: bool,
    pdl: bool,
    *,
    tile_n: int = 64,
) -> str:
    tn_tag = "" if tile_n == 64 else f"_n{tile_n}"
    if split_k:
        return f"sleek_{kind}_gemm_{x_dt}_m{tile_m}{tn_tag}_sk{_quant_pdl_tag(pdl)}"
    epi_tag = "" if epi == "none" else f"_e{epi}"
    tm_tag = "" if (tile_m == 64 and tile_n == 64) else f"_m{tile_m}"
    return f"sleek_{kind}_gemm_{x_dt}_b{b_dt}{epi_tag}{tm_tag}{tn_tag}{_quant_pdl_tag(pdl)}"


def _reduce_export_name(
    kind: str,
    x_dt: str,
    b_dt: str,
    epi: str,
    pdl: bool,
) -> str:
    epi_tag = "" if epi == "none" else f"_e{epi}"
    return f"sleek_{kind}_splitk_reduce_{x_dt}_b{b_dt}{epi_tag}{_quant_pdl_tag(pdl)}"


def _get_quant_gemm_runner(
    kind: str,
    target: str,
    x_dt: str,
    bias_dt: str,
    pdl: bool,
    *,
    epilogue: str = "none",
    tile_m: int = 64,
    tile_n: int = 64,
    split_k: bool = False,
) -> QuantAotLauncher:
    eff_kind = _validate_kind(kind, "_get_quant_gemm_runner")
    tm = _validate_tile_m(tile_m, "_get_quant_gemm_runner")
    tn = _validate_tile_n(tile_n, tm, "_get_quant_gemm_runner")
    eff_x = dtype_name(x_dt)
    if eff_x not in _MODELOPT_X_DTYPES:
        raise ValueError(f"_get_quant_gemm_runner: x_dtype must be in {_MODELOPT_X_DTYPES}, got {x_dt!r}")
    is_sk = bool(split_k)
    eff_b = "none" if (is_sk or bias_dt in (None, "none")) else dtype_name(bias_dt)
    if eff_b not in _MODELOPT_BIAS_DTYPES:
        raise ValueError(f"_get_quant_gemm_runner: bias_dtype must be in {_MODELOPT_BIAS_DTYPES}, got {bias_dt!r}")
    eff_e = "none" if is_sk else _normalize_modelopt_epilogue(epilogue, "_get_quant_gemm_runner")
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_l2_256b_hint(eff_target)
    ename = _gemm_export_name(eff_kind, eff_x, eff_b, eff_e, tm, is_sk, use_pdl, tile_n=tn)
    cache_key: tuple[Any, ...] = (f"{eff_kind}_gemm_v2", eff_target, eff_x, eff_b, use_pdl, eff_e, tm, is_sk)
    if tn != 64:
        cache_key = (*cache_key, tn)
    fk: dict[str, Any] = dict(
        kind=eff_kind,
        x_dtype=eff_x,
        bias_dtype=eff_b,
        pdl=use_pdl,
        epilogue=eff_e,
        tile_m=tm,
        split_k=is_sk,
        l2_256b=use_l2,
    )
    if tn != 64:
        fk["tile_n"] = tn
    return get_quant_runner(
        cache_key,
        _CUTE_GEMM_MOD,
        "make_quant_gemm_kernel",
        fk,
        target=eff_target,
        export_name=ename,
        mod_file=_CUTE_GEMM_FILE,
    )


def _get_nvfp4_modelopt_gemm_runner(
    target: str,
    x_dt: str,
    bias_dt: str,
    pdl: bool,
    *,
    epilogue: str = "none",
    tile_m: int = 64,
    tile_n: int = 64,
    split_k: bool = False,
) -> QuantAotLauncher:
    return _get_quant_gemm_runner(
        "nvfp4_modelopt", target, x_dt, bias_dt, pdl, epilogue=epilogue, tile_m=tile_m, tile_n=tile_n, split_k=split_k
    )


def _get_mxfp8_gemm_runner(
    target: str,
    x_dt: str,
    bias_dt: str,
    pdl: bool,
    *,
    epilogue: str = "none",
    tile_m: int = 64,
    tile_n: int = 64,
    split_k: bool = False,
) -> QuantAotLauncher:
    return _get_quant_gemm_runner(
        "mxfp8", target, x_dt, bias_dt, pdl, epilogue=epilogue, tile_m=tile_m, tile_n=tile_n, split_k=split_k
    )


def _get_quant_splitk_reduce_runner(
    target: str,
    kind: str,
    x_dt: str,
    bias_dt: str,
    *,
    epilogue: str = "none",
    pdl: bool = True,
) -> QuantAotLauncher:
    eff_kind = _validate_kind(kind, "_get_quant_splitk_reduce_runner")
    eff_x = dtype_name(x_dt)
    if eff_x not in _MODELOPT_X_DTYPES:
        raise ValueError(f"_get_quant_splitk_reduce_runner: x_dtype must be in {_MODELOPT_X_DTYPES}, got {x_dt!r}")
    eff_b = "none" if bias_dt in (None, "none") else dtype_name(bias_dt)
    if eff_b not in _MODELOPT_BIAS_DTYPES:
        raise ValueError(
            f"_get_quant_splitk_reduce_runner: bias_dtype must be in {_MODELOPT_BIAS_DTYPES}, got {bias_dt!r}"
        )
    eff_e = _normalize_modelopt_epilogue(epilogue, "_get_quant_splitk_reduce_runner")
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    ename = _reduce_export_name(eff_kind, eff_x, eff_b, eff_e, use_pdl)
    return get_quant_runner(
        ("quant_splitk_reduce", eff_kind, eff_target, eff_x, eff_b, eff_e, use_pdl),
        _CUTE_GEMM_MOD,
        "make_quant_splitk_reduce_kernel",
        dict(
            kind=eff_kind,
            x_dtype=eff_x,
            bias_dtype=eff_b,
            epilogue=eff_e,
            pdl=use_pdl,
        ),
        target=eff_target,
        export_name=ename,
        mod_file=_CUTE_GEMM_FILE,
    )


def choose_quant_gemm_tile_n(
    M: int,
    N: int,
    K: int,
    *,
    kind: str = "nvfp4_modelopt",
    x_dt: str = "bfloat16",
    bias_dt: str = "none",
    epilogue: str = "none",
    is_split_k: bool = False,
) -> int:
    """Select ``tile_n in (32, 64)`` for Blackwell W4A16/W8A16 decode GEMM (silicon-verified).

    Routes narrow-N (``N <= 512, M <= 64``), small-K (``K <= 512, M <= 16``), small-M NVFP4
    medium-N decode (``M <= 16, N <= 4096, K >= 1024``), and direct large-N MXFP8 decode
    (``12 <= M <= 32, N >= 65536, K >= 1024, not is_split_k``) onto the high-occupancy
    ``BN=32`` tiler (``8 CTAs/SM`` at ``m16``, ``6 CTAs/SM`` at ``m32``) whenever the spec is
    in the offline AOT bundle (BF16 Split-K or direct ``bias='none'`` with
    ``epilogue in ('none', 'relu2')``). Other wide-N / larger-M regimes stay on ``BN=64`` to
    minimize L2 activation read traffic.
    """
    for nm, val in (("M", M), ("N", N), ("K", K)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"choose_quant_gemm_tile_n: {nm} must be an int >= 1, got {type(val).__name__}")
        if val < 1:
            raise ValueError(f"choose_quant_gemm_tile_n: {nm} must be >= 1, got {val}")
    m, n, k = int(M), int(N), int(K)
    if x_dt != "bfloat16":
        return 64
    if not is_split_k and not (bias_dt == "none" and epilogue in ("none", "relu2")):
        return 64
    if n <= 512 and m <= 64:
        return 32
    if k <= 512 and m <= 16:
        return 32
    if str(kind).strip().lower() == "nvfp4_modelopt" and m <= 16 and n <= 4096 and k >= 1024:
        return 32
    if not is_split_k and str(kind).strip().lower() == "mxfp8" and 12 <= m <= 32 and n >= 65536 and k >= 1024:
        return 32
    return 64


def choose_quant_gemm_config(
    M: int,
    N: int,
    K: int,
    *,
    target: str,
    sm_count: int | None = None,
    max_split_k: int | None = None,
    tile_n: int = 64,
) -> tuple[int, int]:
    """Select ``(tile_m, split_k)`` for Blackwell W4A16/W8A16 GEMM saturating all SMs.

    Chooses ``tile_m = 16`` (``M <= 16``), ``32`` (``M <= 32`` or ``tile_n == 32``), or ``64``
    (``M > 32`` with ``tile_n == 64``), and enables deterministic Split-K (``2..16``, ``<= K // 192``)
    whenever ``K % 64 == 0`` and ``base_ctas = ceil(N / tile_n) * ceil(M / tile_m)`` under-fills SMs.
    """
    m, n, k = int(M), int(N), int(K)
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"choose_quant_gemm_config: M, N, K must be >= 1, got {(m, n, k)}")
    if isinstance(tile_n, bool) or not isinstance(tile_n, int) or tile_n not in _VALID_TILE_NS:
        raise ValueError(f"choose_quant_gemm_config: tile_n must be in {_VALID_TILE_NS}, got {tile_n!r}")

    tile_m = 16 if m <= 16 else (32 if (m <= 32 or tile_n == 32) else 64)
    if (k % 64) != 0:
        return tile_m, 1

    sms = _resolve_sm_count_capture_safe(target, sm_count, fn_name="choose_quant_gemm_config")
    n_tiles = (n + tile_n - 1) // tile_n
    m_tiles = (m + tile_m - 1) // tile_m
    base_ctas = n_tiles * m_tiles
    sat_ctas = ((4 * sms) if tile_m == 16 else (3 * sms)) if tile_n == 32 else (2 * sms)
    if base_ctas >= sat_ctas:
        return tile_m, 1

    # When base_ctas * (k // 256) still under-fills the GPU (< 1 CTA/SM), allow 3 K-tiles/split (k // 192).
    min_k_per_split = 192 if (base_ctas * min(_MAX_SPLIT_K, k // 256) < sms) else 256
    upper = min(_MAX_SPLIT_K, k // min_k_per_split)
    if max_split_k is not None:
        msk = int(max_split_k)
        if msk <= 0:
            raise ValueError(f"choose_quant_gemm_config: max_split_k must be >= 1, got {max_split_k!r}")
        upper = min(upper, msk)
    if upper <= 1:
        return tile_m, 1

    if tile_n == 32:
        target_ctas = (5 * sms) if tile_m == 16 else (4 * sms)
        min_sat = (4 * sms) if tile_m == 16 else (3 * sms)
    else:
        target_ctas = (3 * sms) if tile_m in (16, 32) else ((5 * sms) // 2)
        min_sat = (5 * sms) // 2 if tile_m in (16, 32) else (2 * sms)
    raw_want = (target_ctas + base_ctas - 1) // base_ctas
    want = max(1, min(raw_want, upper))

    pow2_lo = 1 << (want.bit_length() - 1)
    if pow2_lo > 1 and pow2_lo < want and pow2_lo * base_ctas >= min_sat:
        want = pow2_lo
    return tile_m, int(want)


def launch_quant_gemm(
    kind: str,
    *,
    x: Any,
    w: Any,
    sc: Any,
    s2_ptr: Any,
    s2_val: float,
    out: Any,
    M: int,
    N: int,
    K: int,
    x_dt: str,
    bias: Any,
    bias_dt: str,
    epi: str,
    epi_arg: Any,
    eff_target: str,
    eff_stream: Any,
    use_pdl: bool,
    workspace: Any = None,
    split_k: int | str = "auto",
) -> None:
    """Dispatch Tier-2 CuTe AOT pipelined W4A16/W8A16 GEMM (+ deterministic Split-K when ``sk > 1``).

    Strictly ``CUDAGraph``-safe with zero module-level mutable workspace caches.
    """
    eff_kind = _validate_kind(kind, "launch_quant_gemm")
    fn = f"{eff_kind}_gemm"
    m, n, k = int(M), int(N), int(K)
    if m > _MAX_U32 or n > _MAX_U32 or k > _MAX_U32:
        raise ValueError(f"{fn}: M, N, K must fit in uint32, got M={m}, N={n}, K={k}")
    _check_ptr_align("x", x, 16, fn)
    _check_ptr_align("weight", w, 16, fn)
    if eff_kind == "nvfp4_modelopt":
        _check_ptr_align("weight_scale", sc, 2, fn)
    if getattr(s2_ptr, "is_cuda", False):
        _check_ptr_align("weight_scale_2_f32", s2_ptr, 4, fn)
    if bias is not None:
        _check_ptr_align("bias", bias, 4 if bias_dt == "float32" else 2, fn)
    if getattr(epi_arg, "is_cuda", False):
        _check_ptr_align("epilogue_vec", epi_arg, 4 if x_dt == "float32" else 2, fn)
    _check_ptr_align("out", out, 4 if x_dt == "float32" else 2, fn)

    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        is_auto = True
        req_sk = 1
    elif isinstance(split_k, bool) or not isinstance(split_k, int):
        raise TypeError(f"{fn}: split_k must be 'auto' or an integer >= 1, got {type(split_k).__name__}")
    else:
        req_sk = int(split_k)
        if req_sk < 1 or req_sk > _MAX_GRID_YZ:
            raise ValueError(f"{fn}: split_k must be in 1..{_MAX_GRID_YZ}, got {req_sk}")
        is_auto = False

    if workspace is not None:
        _check_cuda_tensor("workspace", workspace, ("float32",), fn)
        _check_ptr_align("workspace", workspace, 4, fn)
        _check_writable("workspace", workspace, fn)
        other_items: list[tuple[str, Any]] = [
            ("x", x),
            ("weight", w),
            ("weight_scale", sc),
            ("out", out),
        ]
        if getattr(s2_ptr, "is_cuda", False):
            other_items.append(("weight_scale_2_f32", s2_ptr))
        if bias is not None:
            other_items.append(("bias", bias))
        if getattr(epi_arg, "is_cuda", False):
            other_items.append(("epilogue_vec", epi_arg))
        _check_same_cuda_device([*other_items, ("workspace", workspace)], fn)
        for nm, buf in other_items:
            if _ranges_overlap(workspace, buf):
                raise ValueError(f"{fn}: workspace must not alias or overlap {nm}")

    # Probe BN=32 eligibility conservatively first; finalize tile_n once final split_k is known
    # so offline AOT never misses on non-precompiled direct (bias/epilogue) BN=32 combinations.
    cand_is_sk = (not is_auto and req_sk > 1) or (is_auto and (k % 64) == 0 and (workspace is not None or _capture.depth == 0))
    tile_n = choose_quant_gemm_tile_n(
        m, n, k, kind=eff_kind, x_dt=x_dt, bias_dt=bias_dt, epilogue=epi, is_split_k=cand_is_sk
    )
    if tile_n == 32:
        tile_m, auto_sk = choose_quant_gemm_config(m, n, k, target=eff_target, tile_n=32)
    else:
        tile_m, auto_sk = choose_quant_gemm_config(m, n, k, target=eff_target)
    mn = m * n

    all_live: list[tuple[str, Any]] = [
        ("x", x),
        ("weight", w),
        ("weight_scale", sc),
        ("out", out),
    ]
    opt_cuda: list[Any] = []
    if hasattr(s2_ptr, "data_ptr") and getattr(s2_ptr, "is_cuda", False):
        all_live.append(("weight_scale_2_f32", s2_ptr))
        opt_cuda.append(s2_ptr)
    if bias is not None and hasattr(bias, "data_ptr"):
        all_live.append(("bias", bias))
        opt_cuda.append(bias)
    if hasattr(epi_arg, "data_ptr") and getattr(epi_arg, "is_cuda", False):
        all_live.append(("epilogue_vec", epi_arg))
        opt_cuda.append(epi_arg)
    if workspace is not None and hasattr(workspace, "data_ptr"):
        all_live.append(("workspace", workspace))

    stream_ref = _pick_stream_ref(all_live)
    resolved_stream = resolve_stream(ref=stream_ref, stream=eff_stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=resolved_stream)

    partials_buf: Any = None
    if is_auto:
        sk = 1 if (k % 64) != 0 else auto_sk
        if sk > 1 and mn >= (1 << 32):
            sk = 1
        if sk > 1:
            if workspace is not None:
                cap_sk = int(workspace.numel()) // mn
                if cap_sk < 2:
                    sk = 1
                else:
                    sk = min(sk, cap_sk)
                    partials_buf = workspace
            elif _capture.depth == 0:
                alloc_ref = _pick_stream_ref([("x", x), ("out", out)])
                with _allocation_stream(alloc_ref, resolved_stream) as foreign_ext:
                    partials_buf = alloc_like(alloc_ref, (sk, m, n), dtype="float32")
                    _record_foreign_stream(partials_buf, foreign_ext)
            else:
                sk = 1
    else:
        sk = req_sk
        if sk > 1:
            if (k % 64) != 0 or k < sk * 64:
                raise ValueError(
                    f"{fn}: explicit split_k={sk} requires K % 64 == 0 and K >= {sk * 64}, got K={k}"
                )
            if mn >= (1 << 32):
                raise ValueError(f"{fn}: Split-K reduction requires M * N < 2^32, got {mn}")
            need_elems = sk * mn
            if workspace is not None:
                if int(workspace.numel()) < need_elems:
                    raise ValueError(
                        f"{fn}: workspace has {int(workspace.numel())} float32 elements, "
                        f"but split_k={sk} for M={m}, N={n} requires at least {need_elems}"
                    )
                partials_buf = workspace
            else:
                if _capture.depth > 0:
                    raise CaptureError(
                        f"{fn}: explicit split_k={sk} requires a pre-allocated float32 'workspace' "
                        f"of at least {need_elems} elements during CUDA Graph capture"
                    )
                alloc_ref = _pick_stream_ref([("x", x), ("out", out)])
                with _allocation_stream(alloc_ref, resolved_stream) as foreign_ext:
                    partials_buf = alloc_like(alloc_ref, (sk, m, n), dtype="float32")
                    _record_foreign_stream(partials_buf, foreign_ext)

    # Finalize tile_n against resolved sk (handles both non-precompiled direct BN=32 downgrades
    # and non-monotonic large-N MXFP8 BN=32 upgrades once sk == 1 is settled, keeping eager,
    # capture-without-workspace, and capture-with-workspace dispatch 100% identical).
    final_tile_n = choose_quant_gemm_tile_n(
        m, n, k, kind=eff_kind, x_dt=x_dt, bias_dt=bias_dt, epilogue=epi, is_split_k=(sk > 1)
    )
    if final_tile_n != tile_n:
        tile_n = final_tile_n
        tile_m = 16 if m <= 16 else (32 if (m <= 32 or tile_n == 32) else 64)

    grid_x = (n + tile_n - 1) // tile_n
    grid_y = (m + tile_m - 1) // tile_m
    if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
            f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_YZ})"
        )

    eff_pdl = bool(use_pdl) and supports_pdl(eff_target)
    s2_u64 = tensor_ptr_u64(s2_ptr)
    bias_u64 = tensor_ptr_u64(bias)
    epi_u64 = tensor_ptr_u64(epi_arg)

    if sk == 1:
        runner = _get_quant_gemm_runner(
            eff_kind, eff_target, x_dt, bias_dt, eff_pdl, epilogue=epi, tile_m=tile_m, tile_n=tile_n, split_k=False
        )
        keep_single = (x, w, sc, out, *opt_cuda)
        if _capture.depth > 0:
            _capture.keep(*keep_single)
        runner.launch(
            st_handle,
            tensor_ptr_u64(x),
            tensor_ptr_u64(w),
            tensor_ptr_u64(sc),
            s2_u64,
            float(s2_val),
            tensor_ptr_u64(out),
            bias_u64,
            epi_u64,
            m,
            n,
            k,
            1,
            grid_x,
            grid_y,
            1,
            keep_tensors=keep_single,
        )
        return

    assert partials_buf is not None
    runner_sk = _get_quant_gemm_runner(
        eff_kind, eff_target, x_dt, "none", eff_pdl, epilogue="none", tile_m=tile_m, tile_n=tile_n, split_k=True
    )
    runner_red = _get_quant_splitk_reduce_runner(
        eff_target, eff_kind, x_dt, bias_dt, epilogue=epi, pdl=eff_pdl
    )
    keep_sk = (x, w, sc, partials_buf)
    keep_red = (partials_buf, out, *opt_cuda)
    if _capture.depth > 0:
        _capture.keep(*keep_sk, out, *opt_cuda)
    x_u64 = tensor_ptr_u64(x)
    w_u64 = tensor_ptr_u64(w)
    sc_u64 = tensor_ptr_u64(sc)
    p_u64 = tensor_ptr_u64(partials_buf)
    out_u64 = tensor_ptr_u64(out)
    red_units = (m * (n // 2)) if (n % 2 == 0) else mn
    red_grid_x = (red_units + 127) // 128

    runner_sk.launch(
        st_handle,
        x_u64,
        w_u64,
        sc_u64,
        0,
        1.0,
        p_u64,
        0,
        0,
        m,
        n,
        k,
        sk,
        grid_x,
        grid_y,
        sk,
        keep_tensors=keep_sk,
    )
    runner_red.launch(
        st_handle,
        p_u64,
        s2_u64,
        float(s2_val),
        out_u64,
        bias_u64,
        epi_u64,
        m,
        n,
        sk,
        red_grid_x,
        keep_tensors=keep_red,
    )
    _bump_version(partials_buf)


def list_quant_gemm_aot_specs(
    target: str,
    *,
    pdl: bool | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return CuTe AOT factory spec dicts for all Tier-2 W4A16/W8A16 GEMM + Split-K offline precompilation."""
    eff_target = str(resolve_target(target))
    eff_pdl = (True if pdl is None else bool(pdl)) and supports_pdl(eff_target)
    use_l2 = supports_l2_256b_hint(eff_target)
    specs: list[dict[str, Any]] = []

    def _add(qualname: str, fk: dict[str, Any], name: str) -> None:
        s: dict[str, Any] = {
            "mod_name": _CUTE_GEMM_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": eff_target,
            "name": name,
            "allow_spill": False,
            "mod_file": str(_CUTE_GEMM_FILE),
        }
        if cache_dir is not None:
            s["cache_dir"] = str(cache_dir)
        specs.append(s)

    for kind in _VALID_KINDS:
        for tm in _VALID_TILE_MS:
            for b_dt in ("none", "bfloat16"):
                for epi in ("none", "relu2", "row_mul", "res_add"):
                    _add(
                        "make_quant_gemm_kernel",
                        dict(
                            kind=kind,
                            x_dtype="bfloat16",
                            bias_dtype=b_dt,
                            pdl=eff_pdl,
                            epilogue=epi,
                            tile_m=tm,
                            split_k=False,
                            l2_256b=use_l2,
                        ),
                        _gemm_export_name(kind, "bfloat16", b_dt, epi, tm, False, eff_pdl),
                    )
            _add(
                "make_quant_gemm_kernel",
                dict(
                    kind=kind,
                    x_dtype="bfloat16",
                    bias_dtype="none",
                    pdl=eff_pdl,
                    epilogue="none",
                    tile_m=tm,
                    split_k=True,
                    l2_256b=use_l2,
                ),
                _gemm_export_name(kind, "bfloat16", "none", "none", tm, True, eff_pdl),
            )
        # Targeted BN=32 decode tiler specs (tile_m in {16, 32}; direct none/relu2 + Split-K)
        for tm in (16, 32):
            for epi in ("none", "relu2"):
                _add(
                    "make_quant_gemm_kernel",
                    dict(
                        kind=kind,
                        x_dtype="bfloat16",
                        bias_dtype="none",
                        pdl=eff_pdl,
                        epilogue=epi,
                        tile_m=tm,
                        tile_n=32,
                        split_k=False,
                        l2_256b=use_l2,
                    ),
                    _gemm_export_name(kind, "bfloat16", "none", epi, tm, False, eff_pdl, tile_n=32),
                )
            _add(
                "make_quant_gemm_kernel",
                dict(
                    kind=kind,
                    x_dtype="bfloat16",
                    bias_dtype="none",
                    pdl=eff_pdl,
                    epilogue="none",
                    tile_m=tm,
                    tile_n=32,
                    split_k=True,
                    l2_256b=use_l2,
                ),
                _gemm_export_name(kind, "bfloat16", "none", "none", tm, True, eff_pdl, tile_n=32),
            )
        for b_dt in ("none", "bfloat16"):
            for epi in ("none", "relu2", "row_mul", "res_add"):
                _add(
                    "make_quant_splitk_reduce_kernel",
                    dict(
                        kind=kind,
                        x_dtype="bfloat16",
                        bias_dtype=b_dt,
                        epilogue=epi,
                        pdl=eff_pdl,
                    ),
                    _reduce_export_name(kind, "bfloat16", b_dt, epi, eff_pdl),
                )
    specs.extend(list_multi_linear_gemm_aot_specs(eff_target, pdl=eff_pdl, cache_dir=cache_dir))
    return specs


# ---------------------------------------------------------------------------
# Descriptor-Driven Mixed-Format Multi-Linear Tensor-Core GEMM + Split-K
# ---------------------------------------------------------------------------


def _active_device_ordinal() -> int:
    from .. import _native

    if hasattr(_native, "primary_device_ordinal"):
        return int(_native.primary_device_ordinal())
    return 0


def _multi_linear_gemm_export_name(tile_m: int, split_k: bool, pdl: bool, *, tile_n: int = 64) -> str:
    tn_tag = "" if tile_n == 64 else f"_n{tile_n}"
    sk_tag = "_sk" if split_k else ""
    return f"sleek_multi_linear_gemm_m{tile_m}{tn_tag}{sk_tag}{_quant_pdl_tag(pdl)}"


def _multi_linear_splitk_reduce_export_name(pdl: bool, *, rows_per_cta: int = 64) -> str:
    tn_tag = "" if rows_per_cta == 64 else f"_n{rows_per_cta}"
    return f"sleek_multi_linear_splitk_reduce{tn_tag}{_quant_pdl_tag(pdl)}"


def multi_linear_gemm_scratch_shape(
    total_ctas: int,
    M: int,
    split_k: int,
    *,
    rows_per_cta: int = 64,
) -> tuple[int, int, int]:
    """Return FP32 scratch shape ``(split_k, M, total_ctas * rows_per_cta)`` for :func:`multi_linear_gemm` Split-K."""
    fn = "multi_linear_gemm_scratch_shape"
    for nm, val in (("total_ctas", total_ctas), ("M", M), ("split_k", split_k)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{fn}: {nm} must be an int >= 1, got {type(val).__name__} ({val!r})")
        if val < 1:
            raise ValueError(f"{fn}: {nm} must be >= 1, got {val}")
    if isinstance(rows_per_cta, bool) or not isinstance(rows_per_cta, int):
        raise TypeError(f"{fn}: rows_per_cta must be an int in (32, 64), got {type(rows_per_cta).__name__}")
    if rows_per_cta not in _VALID_TILE_NS:
        raise ValueError(f"{fn}: rows_per_cta must be in {_VALID_TILE_NS}, got {rows_per_cta}")
    return (int(split_k), int(M), int(total_ctas) * int(rows_per_cta))


def choose_multi_linear_split_k(
    total_ctas: int,
    M: int,
    K: int,
    *,
    target: str | None = None,
    sm_count: int | None = None,
    scratch_numel: int | None = None,
    rows_per_cta: int = 64,
) -> int:
    """Capture-safe Split-K selector for :func:`multi_linear_gemm` (supports ``sk=3`` for ``attn_qkv``).

    Never probes the CUDA driver when ``sleek._capture.depth > 0`` (uses cached SM count or
    the offline architecture table). Supports both ``rows_per_cta=64`` (4 CTAs/SM = 280/wave on
    70-SM RTX 5070 Ti) and ``rows_per_cta=32`` (8/6 CTAs/SM).
    """
    fn = "choose_multi_linear_split_k"
    for nm, val in (("total_ctas", total_ctas), ("M", M), ("K", K)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{fn}: {nm} must be an int, got {type(val).__name__}")
    if isinstance(rows_per_cta, bool) or not isinstance(rows_per_cta, int):
        raise TypeError(f"{fn}: rows_per_cta must be an int in (32, 64), got {type(rows_per_cta).__name__}")
    if rows_per_cta not in _VALID_TILE_NS:
        raise ValueError(f"{fn}: rows_per_cta must be in {_VALID_TILE_NS}, got {rows_per_cta}")
    if scratch_numel is not None:
        if isinstance(scratch_numel, bool) or not isinstance(scratch_numel, int):
            raise TypeError(f"{fn}: scratch_numel must be an int >= 0, got {type(scratch_numel).__name__}")
        if scratch_numel < 0:
            raise ValueError(f"{fn}: scratch_numel must be >= 0, got {scratch_numel}")

    t_ctas, m, k, rpc = int(total_ctas), int(M), int(K), int(rows_per_cta)
    if t_ctas <= 0 or m <= 0 or k <= 0 or (k % 64) != 0:
        return 1
    per_split = m * t_ctas * rpc
    if per_split >= (1 << 32):
        return 1

    tile_m = 16 if m <= 16 else (32 if (m <= 32 or rpc == 32) else 64)
    m_tiles = (m + tile_m - 1) // tile_m
    base_ctas = t_ctas * m_tiles
    sms = _resolve_sm_count_capture_safe(target, sm_count, fn_name=fn)

    sat_ctas = (
        ((4 * sms) if tile_m == 16 else (3 * sms))
        if rpc == 32
        else ((4 * sms) if tile_m == 32 else (3 * sms))
    )
    if base_ctas >= sat_ctas:
        return 1

    min_k_per_split = 192 if (base_ctas * min(_MAX_SPLIT_K, k // 256) < sms) else 256
    upper = min(_MAX_SPLIT_K, k // min_k_per_split)
    if scratch_numel is not None:
        upper = min(upper, int(scratch_numel) // per_split)
    if upper <= 1:
        return 1

    if rpc == 32:
        wave_ctas = (7 * sms) if tile_m == 16 else (4 * sms)
        min_wave_fill = (4 * sms) if tile_m == 16 else (3 * sms)
    else:
        wave_ctas = (7 * sms) if tile_m == 32 else ((4 * sms) if tile_m == 16 else (3 * sms))
        min_wave_fill = (4 * sms) if tile_m == 32 else ((3 * sms) if tile_m == 16 else (2 * sms))

    fit = wave_ctas // base_ctas
    if fit >= 2 and fit * base_ctas >= min_wave_fill:
        want = fit
    else:
        want = (min_wave_fill + base_ctas - 1) // base_ctas
    want = max(1, min(want, upper))
    # Avoid awkward non-divisible splits > 4 when an exact K-block divisor fits inside 1 wave.
    k_blocks = k // 64
    if want > 4 and (k_blocks % want) != 0:
        for cand in (want - 1, want + 1):
            if 2 <= cand <= upper and (k_blocks % cand) == 0 and cand * base_ctas <= wave_ctas:
                want = cand
                break
    return int(want)


def _get_multi_linear_gemm_runner(
    target: str,
    tile_m: int,
    *,
    tile_n: int = 64,
    split_k: bool = False,
    pdl: bool = True,
) -> QuantAotLauncher:
    tm = _validate_tile_m(tile_m, "_get_multi_linear_gemm_runner")
    tn = _validate_tile_n(tile_n, tm, "_get_multi_linear_gemm_runner")
    is_sk = bool(split_k)
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_l2_256b_hint(eff_target)
    ename = _multi_linear_gemm_export_name(tm, is_sk, use_pdl, tile_n=tn)
    dev_ord = _active_device_ordinal()
    cache_key: tuple[Any, ...] = ("multi_linear_gemm", dev_ord, eff_target, tm, is_sk, use_pdl, use_l2)
    fk: dict[str, Any] = dict(tile_m=tm, split_k=is_sk, pdl=use_pdl, l2_256b=use_l2)
    if tn != 64:
        cache_key = (*cache_key, tn)
        fk["tile_n"] = tn
    return get_quant_runner(
        cache_key,
        _CUTE_GEMM_MOD,
        "make_multi_linear_gemm_kernel",
        fk,
        target=eff_target,
        export_name=ename,
        mod_file=_CUTE_GEMM_FILE,
    )


def _get_multi_linear_splitk_reduce_runner(
    target: str,
    *,
    rows_per_cta: int = 64,
    pdl: bool = True,
) -> QuantAotLauncher:
    if isinstance(rows_per_cta, bool) or not isinstance(rows_per_cta, int) or rows_per_cta not in _VALID_TILE_NS:
        raise ValueError(f"_get_multi_linear_splitk_reduce_runner: rows_per_cta must be in {_VALID_TILE_NS}, got {rows_per_cta!r}")
    rpc = int(rows_per_cta)
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    ename = _multi_linear_splitk_reduce_export_name(use_pdl, rows_per_cta=rpc)
    dev_ord = _active_device_ordinal()
    cache_key: tuple[Any, ...] = ("multi_linear_splitk_reduce", dev_ord, eff_target, use_pdl)
    fk: dict[str, Any] = dict(pdl=use_pdl)
    if rpc != 64:
        cache_key = (*cache_key, rpc)
        fk["rows_per_cta"] = rpc
    return get_quant_runner(
        cache_key,
        _CUTE_GEMM_MOD,
        "make_multi_linear_splitk_reduce_kernel",
        fk,
        target=eff_target,
        export_name=ename,
        mod_file=_CUTE_GEMM_FILE,
    )


def list_multi_linear_gemm_aot_specs(
    target: str,
    *,
    pdl: bool | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return CuTe AOT factory spec dicts for :func:`multi_linear_gemm` + Split-K reducers (12 specs: BN=64 + BN=32)."""
    eff_target = str(resolve_target(target))
    eff_pdl = (True if pdl is None else bool(pdl)) and supports_pdl(eff_target)
    use_l2 = supports_l2_256b_hint(eff_target)
    specs: list[dict[str, Any]] = []

    def _add(qualname: str, fk: dict[str, Any], name: str) -> None:
        s: dict[str, Any] = {
            "mod_name": _CUTE_GEMM_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": eff_target,
            "name": name,
            "allow_spill": False,
            "mod_file": str(_CUTE_GEMM_FILE),
        }
        if cache_dir is not None:
            s["cache_dir"] = str(cache_dir)
        specs.append(s)

    for tm in _VALID_TILE_MS:
        for is_sk in (False, True):
            _add(
                "make_multi_linear_gemm_kernel",
                dict(tile_m=tm, split_k=is_sk, pdl=eff_pdl, l2_256b=use_l2),
                _multi_linear_gemm_export_name(tm, is_sk, eff_pdl),
            )
    _add(
        "make_multi_linear_splitk_reduce_kernel",
        dict(pdl=eff_pdl),
        _multi_linear_splitk_reduce_export_name(eff_pdl),
    )
    # Targeted BN=32 decode tiler specs (+5 specs: m16/m32 direct+sk + reducer)
    for tm in (16, 32):
        for is_sk in (False, True):
            _add(
                "make_multi_linear_gemm_kernel",
                dict(tile_m=tm, tile_n=32, split_k=is_sk, pdl=eff_pdl, l2_256b=use_l2),
                _multi_linear_gemm_export_name(tm, is_sk, eff_pdl, tile_n=32),
            )
    _add(
        "make_multi_linear_splitk_reduce_kernel",
        dict(pdl=eff_pdl, rows_per_cta=32),
        _multi_linear_splitk_reduce_export_name(eff_pdl, rows_per_cta=32),
    )
    return specs


def launch_multi_linear_gemm(
    x: Any,
    desc_gpu: Any,
    total_ctas: int,
    n_segs: int,
    *,
    M: int | None = None,
    split_k: int | str = 1,
    rows_per_cta: int = 64,
    scratch: Any = None,
    keep_tensors: tuple[Any, ...] | list[Any] = (),
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch descriptor-driven mixed-format multi-linear TC GEMM (+ optional Split-K reduction)."""
    fn = "multi_linear_gemm"
    if len(x.shape) != 2:
        raise ValueError(f"{fn}: expected 2-D x[M, K], got {tuple(x.shape)}")
    for nm, t, allowed in (("x", x, ("bfloat16",)), ("desc_gpu", desc_gpu, ("uint64", "int64"))):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        dt = dtype_name(t)
        if dt not in allowed:
            raise TypeError(f"{fn}: {nm} must have dtype in {allowed}, got {dt!r}")
    Mx, K = int(x.shape[0]), int(x.shape[1])
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"{fn}: requires K > 0 and K % 32 == 0, got K={K}")
    if M is None:
        m_eff = Mx
    elif isinstance(M, bool) or not isinstance(M, int):
        raise TypeError(f"{fn}: M must be an int in 0..{Mx}, got {type(M).__name__}")
    else:
        m_eff = int(M)
    if m_eff < 0 or m_eff > Mx:
        raise ValueError(f"{fn}: M={m_eff} out of range [0, {Mx}]")
    if isinstance(total_ctas, bool) or not isinstance(total_ctas, int):
        raise TypeError(f"{fn}: total_ctas must be an int, got {type(total_ctas).__name__}")
    if isinstance(n_segs, bool) or not isinstance(n_segs, int):
        raise TypeError(f"{fn}: n_segs must be an int, got {type(n_segs).__name__}")
    if isinstance(rows_per_cta, bool) or not isinstance(rows_per_cta, int):
        raise TypeError(f"{fn}: rows_per_cta must be an int in (32, 64), got {type(rows_per_cta).__name__}")
    if rows_per_cta not in _VALID_TILE_NS:
        raise ValueError(f"{fn}: rows_per_cta must be in {_VALID_TILE_NS}, got {rows_per_cta}")
    rpc = int(rows_per_cta)
    t_ctas = int(total_ctas)
    ns = int(n_segs)
    if ns > 0 and int(desc_gpu.numel()) < ns * 8:
        raise ValueError(f"{fn}: desc_gpu numel {int(desc_gpu.numel())} < required {ns * 8} for n_segs={ns}")
    if m_eff > 0:
        _check_ptr_align("x", x, 16, fn)
    if ns > 0:
        _check_ptr_align("desc_gpu", desc_gpu, 8, fn)

    is_auto_sk = False
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn}: split_k must be 'auto' or an int in 1..{_MAX_GRID_YZ}, got {split_k!r}")
        is_auto_sk = True
        sk = 1
    elif isinstance(split_k, bool) or not isinstance(split_k, int):
        raise TypeError(f"{fn}: split_k must be 'auto' or an int in 1..{_MAX_GRID_YZ}, got {type(split_k).__name__}")
    else:
        sk = int(split_k)
        if sk < 1 or sk > _MAX_GRID_YZ:
            raise ValueError(f"{fn}: split_k must be in 1..{_MAX_GRID_YZ}, got {sk}")
        if sk > 1 and ((K % 64) != 0 or K < sk * 64):
            raise ValueError(f"{fn}: explicit split_k={sk} requires K % 64 == 0 and K >= {sk * 64}, got K={K}")

    extra_keep = tuple(t for t in keep_tensors if t is not None)
    dev_items: list[tuple[str, Any]] = [("x", x), ("desc_gpu", desc_gpu)]
    if scratch is not None:
        _check_cuda_tensor("scratch", scratch, ("float32",), fn)
        _check_ptr_align("scratch", scratch, 4, fn)
        _check_writable("scratch", scratch, fn)
        dev_items.append(("scratch", scratch))
    for i, kt in enumerate(extra_keep):
        if getattr(kt, "is_cuda", False):
            dev_items.append((f"keep_tensors[{i}]", kt))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if m_eff == 0 or t_ctas <= 0 or ns <= 0:
        return
    if m_eff > _MAX_U32 or K > _MAX_U32 or ns > _MAX_U32 or t_ctas > _MAX_U32:
        raise ValueError(
            f"{fn}: M, K, n_segs, total_ctas must fit in uint32, "
            f"got M={m_eff}, K={K}, n_segs={ns}, total_ctas={t_ctas}"
        )

    eff_target = str(resolve_target(target))
    if is_auto_sk:
        if scratch is None and _capture.depth > 0:
            sk = 1
        else:
            sk = choose_multi_linear_split_k(
                t_ctas,
                m_eff,
                K,
                target=eff_target,
                scratch_numel=(int(scratch.numel()) if scratch is not None else None),
                rows_per_cta=rpc,
            )

    tile_m = 16 if m_eff <= 16 else (32 if (m_eff <= 32 or rpc == 32) else 64)
    grid_x = t_ctas
    grid_y = (m_eff + tile_m - 1) // tile_m
    if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
            f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_YZ})"
        )
    red_rows_per_cta = 8 if rpc == 32 else 4
    if sk > 1:
        red_grid_y = (m_eff + red_rows_per_cta - 1) // red_rows_per_cta
        if red_grid_y > _MAX_GRID_YZ:
            raise ValueError(
                f"{fn}: reducer launch grid ({grid_x}, {red_grid_y}) exceeds CUDA limits "
                f"(grid_y <= {_MAX_GRID_YZ})"
            )

    stream_ref = _pick_stream_ref(dev_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if sk == 1:
        runner = _get_multi_linear_gemm_runner(eff_target, tile_m, tile_n=rpc, split_k=False, pdl=use_pdl)
        keep_all = (*extra_keep, desc_gpu, x)
        if _capture.depth > 0:
            _capture.keep(*keep_all)
        with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
            for t in keep_all:
                _record_foreign_stream(t, foreign_ext)
        runner.launch(
            st_handle,
            tensor_ptr_u64(x),
            tensor_ptr_u64(desc_gpu),
            0,
            m_eff,
            K,
            ns,
            t_ctas,
            1,
            grid_x,
            grid_y,
            1,
            keep_tensors=keep_all,
        )
        return

    need_shape = multi_linear_gemm_scratch_shape(t_ctas, m_eff, sk, rows_per_cta=rpc)
    need_elems = need_shape[0] * need_shape[1] * need_shape[2]
    scratch_buf = scratch
    if scratch_buf is not None:
        if int(scratch_buf.numel()) < need_elems:
            raise ValueError(
                f"{fn}: scratch has {int(scratch_buf.numel())} float32 elements, "
                f"but split_k={sk}, M={m_eff}, total_ctas={t_ctas} requires at least {need_elems}"
            )
        for nm, buf in (("x", x), ("desc_gpu", desc_gpu)):
            if _ranges_overlap(scratch_buf, buf):
                raise ValueError(f"{fn}: scratch must not alias or overlap {nm}")
        for i, kt in enumerate(extra_keep):
            if kt is not scratch_buf and getattr(kt, "is_cuda", False) and _ranges_overlap(scratch_buf, kt):
                raise ValueError(f"{fn}: scratch must not alias or overlap keep_tensors[{i}]")
    elif _capture.depth > 0:
        raise CaptureError(
            f"{fn}: explicit split_k={sk} requires a pre-allocated float32 'scratch' "
            f"of shape {need_shape} ({need_elems} elements) during CUDA Graph capture"
        )

    # Resolve BOTH Stage-1 and Stage-2 runners BEFORE Stage-1 launch!
    runner_sk = _get_multi_linear_gemm_runner(eff_target, tile_m, tile_n=rpc, split_k=True, pdl=use_pdl)
    runner_red = _get_multi_linear_splitk_reduce_runner(eff_target, rows_per_cta=rpc, pdl=use_pdl)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if scratch_buf is None:
            scratch_buf = alloc_like(stream_ref, need_shape, dtype="float32")
            _record_foreign_stream(scratch_buf, foreign_ext)
        keep_all = (*extra_keep, desc_gpu, x)
        for t in keep_all:
            _record_foreign_stream(t, foreign_ext)
        if scratch is not None:
            _record_foreign_stream(scratch_buf, foreign_ext)

    keep_with_scratch = (*keep_all, scratch_buf)
    if _capture.depth > 0:
        _capture.keep(*keep_with_scratch)

    scratch_u64 = tensor_ptr_u64(scratch_buf)
    desc_u64 = tensor_ptr_u64(desc_gpu)
    red_grid_y = (m_eff + red_rows_per_cta - 1) // red_rows_per_cta
    runner_sk.launch(
        st_handle,
        tensor_ptr_u64(x),
        desc_u64,
        scratch_u64,
        m_eff,
        K,
        ns,
        t_ctas,
        sk,
        grid_x,
        grid_y,
        sk,
        keep_tensors=keep_with_scratch,
    )
    runner_red.launch(
        st_handle,
        scratch_u64,
        desc_u64,
        m_eff,
        t_ctas,
        ns,
        sk,
        grid_x,
        red_grid_y,
        keep_tensors=keep_with_scratch,
    )
    _bump_version(scratch_buf)
