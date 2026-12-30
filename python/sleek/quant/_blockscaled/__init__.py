# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 block-scaled quantization container, factories, validators, and unified runtime dispatch.

Strict Layer-2 DAG: imports only Layer 0..2 modules, with zero top-level ``cutlass``, ``cuda``,
``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

import dataclasses
import importlib
import math
import operator
import sys
import threading
from pathlib import Path
from typing import Any

from ... import _capture, _native
from ..._aot import (
    CuteAotLauncher,
    compile_cute_factory_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
)
from ..._errors import CaptureError
from ..._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ...dsl._core.base import dt
from ...dsl._core.blockscaled import BlockScaled, QuantPolicy
from ...ptx import alloc_like, dtype_name, resolve_stream, resolve_target, supports_pdl
from ._mx_dispatch import (
    build_mx8_program,
    clear_mx8_launcher_cache,
    get_mx8_launcher,
    list_mx8_quant_configs,
    quantize_mx8_col,
    quantize_mx8_dual,
    quantize_mx8_row,
)
from ._tensor import BlockScaledTensor
from ._validation import (
    cutlass_128x4_scale_bytes,
    validate_fp8_1x128_quant,
    validate_fp8_128x128_quant,
    validate_mx8_col_quant,
    validate_mx8_dual_quant,
    validate_mx8_row_quant,
    validate_nvfp4_amax,
    validate_nvfp4_col_quant,
    validate_nvfp4_dual_amax,
    validate_nvfp4_layout,
    validate_nvfp4_per_row_quant,
    validate_nvfp4_row_quant,
    validate_nvfp4_weight_2d_quant,
    validate_splitk_reduce_scaled,
)

_FP8_BLOCK_MOD = "sleek.quant._blockscaled._fp8_block_cute"
_FP8_BLOCK_FILE = Path(__file__).resolve().with_name("_fp8_block_cute.py")
_NVFP4_MOD = "sleek.quant._blockscaled._nvfp4_cute"
_NVFP4_FILE = Path(__file__).resolve().with_name("_nvfp4_cute.py")

_FP8_RUNNER_LOCK = threading.Lock()
_FP8_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}

_NVFP4_RUNNER_LOCK = threading.Lock()
_NVFP4_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}

_DEFAULT_FP8_EPS = 1e-12
_NVFP4_DEFAULT_SIGN_MASK = 0x5A3C
_NVFP4_CODE_DTYPES = ("float4_e2m1fn_x2", "uint8")
_NVFP4_SCALE_DTYPES = ("float8_e4m3fn", "uint8")
_NVFP4_PER_ROW_EXPECTED_PARAMS: tuple[str, ...] = ("uint64_t",) * 4 + ("uint32_t",) * 2 + ("int32_t", "cudaStream_t")


def _param_type_tuple(params: Any) -> tuple[str, ...]:
    out: list[str] = []
    for raw in params:
        toks = str(raw).strip().split()
        out.append(" ".join(toks[:-1]) if len(toks) > 1 else toks[0])
    return tuple(out)


def _verify_param_types(cobj: Any, expected_param_types: tuple[str, ...], export_name: str) -> None:
    got = _param_type_tuple(cobj.params)
    if got != expected_param_types:
        raise RuntimeError(
            f"CuTe AOT ABI mismatch for {export_name!r}: expected param types {expected_param_types!r}, got {got!r}"
        )


# ---------------------------------------------------------------------------
# 1. Layer-2 DeepSeek FP8 Blockwise (1x128 & 128x128) Runtime Runners
# ---------------------------------------------------------------------------


def get_fp8_1x128_runner(
    target: str,
    in_dtype: str,
    *,
    cache_dir: str | Path | None = None,
    cache: dict[Any, Any] | None = None,
    lock: Any | None = None,
    compile_fn: Any | None = None,
    load_fn: Any | None = None,
) -> CuteAotLauncher:
    """Return a cached :class:`CuteAotLauncher` for ``make_quantize_fp8_1x128_kernel``."""
    norm = dtype_name(in_dtype)
    eff_target = str(target)
    ckey: tuple[Any, ...] = (
        ("q1x128", eff_target, norm)
        if cache_dir is None
        else ("q1x128", eff_target, norm, str(Path(cache_dir).expanduser().resolve()))
    )
    return get_cached_aot_launcher(
        ckey,
        _FP8_BLOCK_MOD,
        "make_quantize_fp8_1x128_kernel",
        {"in_dtype": norm},
        target=eff_target,
        export_name=f"sleek_quant_fp8_1x128_{norm}",
        allow_spill=False,
        mod_file=_FP8_BLOCK_FILE,
        cache_dir=cache_dir,
        cache=_FP8_RUNNER_CACHE if cache is None else cache,
        lock=_FP8_RUNNER_LOCK if lock is None else lock,
        compile_fn=compile_cute_factory_aot if compile_fn is None else compile_fn,
        load_fn=load_aot_cobject if load_fn is None else load_fn,
    )


def get_fp8_128x128_runner(
    target: str,
    in_dtype: str,
    *,
    cache_dir: str | Path | None = None,
    cache: dict[Any, Any] | None = None,
    lock: Any | None = None,
    compile_fn: Any | None = None,
    load_fn: Any | None = None,
) -> CuteAotLauncher:
    """Return a cached :class:`CuteAotLauncher` for ``make_quantize_fp8_128x128_kernel``."""
    norm = dtype_name(in_dtype)
    eff_target = str(target)
    ckey: tuple[Any, ...] = (
        ("q128x128", eff_target, norm)
        if cache_dir is None
        else ("q128x128", eff_target, norm, str(Path(cache_dir).expanduser().resolve()))
    )
    return get_cached_aot_launcher(
        ckey,
        _FP8_BLOCK_MOD,
        "make_quantize_fp8_128x128_kernel",
        {"in_dtype": norm},
        target=eff_target,
        export_name=f"sleek_quant_fp8_128x128_{norm}",
        allow_spill=False,
        mod_file=_FP8_BLOCK_FILE,
        cache_dir=cache_dir,
        cache=_FP8_RUNNER_CACHE if cache is None else cache,
        lock=_FP8_RUNNER_LOCK if lock is None else lock,
        compile_fn=compile_cute_factory_aot if compile_fn is None else compile_fn,
        load_fn=load_aot_cobject if load_fn is None else load_fn,
    )


def quantize_fp8_1x128(
    x: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_FP8_EPS,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
    _alloc_fn: Any | None = None,
    _runner_cache: dict[Any, Any] | None = None,
    _runner_lock: Any | None = None,
    _compile_fn: Any | None = None,
    _load_fn: Any | None = None,
):
    """Quantize 2-D activation ``x: [M, K]`` (BF16/FP32) to row-wise ``1x128`` FP8 E4M3FN + FP32 scales."""
    M, K, k_blocks, in_dt, eff_eps = validate_fp8_1x128_quant(
        x,
        out_fp8,
        out_scale,
        eps=eps,
        capturing=(_capture.depth > 0),
    )
    live_items = [("x", x), ("out_fp8", out_fp8), ("out_scale", out_scale)]
    _check_primary_if_device(live_items, "quantize_fp8_1x128")
    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    runner = get_fp8_1x128_runner(
        eff_target,
        in_dt,
        cache_dir=cache_dir,
        cache=_runner_cache,
        lock=_runner_lock,
        compile_fn=_compile_fn,
        load_fn=_load_fn,
    )
    alloc = alloc_like if _alloc_fn is None else _alloc_fn
    if out_fp8 is None or out_scale is None:
        with _allocation_stream(x, eff_stream) as foreign_ext:
            if out_fp8 is None:
                out_fp8 = alloc(x, (M, K), dtype="float8_e4m3fn")
                _record_foreign_stream(out_fp8, foreign_ext)
            if out_scale is None:
                out_scale = alloc(x, (M, k_blocks), dtype="float32")
                _record_foreign_stream(out_scale, foreign_ext)

    runner.call(
        int(x.data_ptr()),
        int(out_fp8.data_ptr()),
        int(out_scale.data_ptr()),
        int(M),
        int(K),
        int(k_blocks),
        eff_eps,
        int((M + 3) // 4),
        int(k_blocks),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(x, out_fp8, out_scale),
    )
    _bump_version(out_fp8)
    _bump_version(out_scale)
    return out_fp8, out_scale


def quantize_fp8_128x128(
    w: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_FP8_EPS,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
    _alloc_fn: Any | None = None,
    _runner_cache: dict[Any, Any] | None = None,
    _runner_lock: Any | None = None,
    _compile_fn: Any | None = None,
    _load_fn: Any | None = None,
):
    """Quantize weight ``w: [N, K]`` or ``[E, N, K]`` (BF16/FP32) to ``128x128`` FP8 E4M3FN + FP32 scales."""
    _E, _N, K, n_blocks_total, k_blocks, scale_shape, in_dt, eff_eps = validate_fp8_128x128_quant(
        w,
        out_fp8,
        out_scale,
        eps=eps,
        capturing=(_capture.depth > 0),
    )
    live_items = [("w", w), ("out_fp8", out_fp8), ("out_scale", out_scale)]
    _check_primary_if_device(live_items, "quantize_fp8_128x128")
    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    runner = get_fp8_128x128_runner(
        eff_target,
        in_dt,
        cache_dir=cache_dir,
        cache=_runner_cache,
        lock=_runner_lock,
        compile_fn=_compile_fn,
        load_fn=_load_fn,
    )
    alloc = alloc_like if _alloc_fn is None else _alloc_fn
    if out_fp8 is None or out_scale is None:
        w_shape = tuple(int(v) for v in w.shape)
        with _allocation_stream(w, eff_stream) as foreign_ext:
            if out_fp8 is None:
                out_fp8 = alloc(w, w_shape, dtype="float8_e4m3fn")
                _record_foreign_stream(out_fp8, foreign_ext)
            if out_scale is None:
                out_scale = alloc(w, scale_shape, dtype="float32")
                _record_foreign_stream(out_scale, foreign_ext)

    runner.call(
        int(w.data_ptr()),
        int(out_fp8.data_ptr()),
        int(out_scale.data_ptr()),
        int(K),
        int(k_blocks),
        eff_eps,
        int(k_blocks),
        int(n_blocks_total),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(w, out_fp8, out_scale),
    )
    _bump_version(out_fp8)
    _bump_version(out_scale)
    return out_fp8, out_scale


# ---------------------------------------------------------------------------
# 2. Layer-2 NVFP4 (Amax, Dual-Amax, Row/Col 1x16, 2D Weight 16x16) Launchers
# ---------------------------------------------------------------------------


def _get_nvfp4_runner(
    cache_key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    export_name: str,
    pdl: bool,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> CuteAotLauncher:
    eff_key = (
        cache_key
        if cache_dir is None
        else (*cache_key, str(Path(cache_dir).expanduser().resolve()))
    )
    return get_cached_aot_launcher(
        eff_key,
        _NVFP4_MOD,
        qualname,
        factory_kwargs,
        target=str(target),
        export_name=export_name,
        allow_spill=bool(allow_spill),
        mod_file=_NVFP4_FILE,
        pdl=bool(pdl),
        cache_dir=cache_dir,
        cache=_NVFP4_RUNNER_CACHE,
        lock=_NVFP4_RUNNER_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def get_nvfp4_amax_kernels(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[CuteAotLauncher, CuteAotLauncher]:
    """Return cached ``(part_launcher, finalize_launcher)`` for 2-stage deterministic NVFP4 amax."""
    from ._nvfp4_cute import nvfp4_amax_finalize_spec, nvfp4_amax_part_spec

    tgt = str(resolve_target(target))
    kw_p, name_p = nvfp4_amax_part_spec(tgt, in_dtype=in_dtype, rht_mode=rht_mode, pdl=pdl)
    kw_f, name_f = nvfp4_amax_finalize_spec(tgt, pdl=pdl)
    sp = bool(allow_spill)
    k_part = _get_nvfp4_runner(
        (
            "nvfp4_amax_part",
            tgt,
            kw_p["in_dtype"],
            kw_p["rht_mode"],
            kw_p["pdl"],
            kw_p["write_sbuf_if_single_cta"],
            sp,
        ),
        "make_nvfp4_amax_part",
        kw_p,
        target=tgt,
        export_name=name_p,
        pdl=kw_p["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )
    k_fin = _get_nvfp4_runner(
        ("nvfp4_amax_fin", tgt, kw_f["pdl"], sp),
        "make_nvfp4_amax_finalize",
        kw_f,
        target=tgt,
        export_name=name_f,
        pdl=kw_f["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )
    return k_part, k_fin


def get_nvfp4_amax_dual_kernels(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    with_colsum: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[CuteAotLauncher, CuteAotLauncher]:
    """Return cached ``(dual_part_launcher, dual_finalize_launcher)`` for fused NVFP4 dual amax."""
    from ._nvfp4_cute import nvfp4_amax_dual_finalize_spec, nvfp4_amax_dual_part_spec

    tgt = str(resolve_target(target))
    kw_p, name_p = nvfp4_amax_dual_part_spec(tgt, in_dtype=in_dtype, with_colsum=with_colsum, pdl=pdl)
    kw_f, name_f = nvfp4_amax_dual_finalize_spec(tgt, pdl=pdl)
    sp = bool(allow_spill)
    k_part = _get_nvfp4_runner(
        ("nvfp4_amax_dual_part", tgt, kw_p["in_dtype"], kw_p["with_colsum"], kw_p["pdl"], sp),
        "make_nvfp4_amax_dual_part",
        kw_p,
        target=tgt,
        export_name=name_p,
        pdl=kw_p["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )
    k_fin = _get_nvfp4_runner(
        ("nvfp4_amax_dual_fin", tgt, kw_f["pdl"], sp),
        "make_nvfp4_amax_dual_finalize",
        kw_f,
        target=tgt,
        export_name=name_f,
        pdl=kw_f["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )
    return k_part, k_fin


def get_nvfp4_quant_row_kernel(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> CuteAotLauncher:
    """Return cached :class:`CuteAotLauncher` for row-wise 1x16 NVFP4 quantization."""
    from ._nvfp4_cute import nvfp4_quant_row_spec

    tgt = str(resolve_target(target))
    kw, name = nvfp4_quant_row_spec(tgt, in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl)
    sp = bool(allow_spill)
    return _get_nvfp4_runner(
        ("nvfp4_qrow", tgt, kw["in_dtype"], kw["use_rht"], kw["use_sr"], kw["hw_sr"], kw["pdl"], sp),
        "make_nvfp4_quant_row_1x16",
        kw,
        target=tgt,
        export_name=name,
        pdl=kw["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )


def get_nvfp4_quant_row_per_row_kernel(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> CuteAotLauncher:
    """Return cached :class:`CuteAotLauncher` for fused single-pass per-row 1x16 NVFP4 quantization."""
    from ._nvfp4_cute import nvfp4_quant_row_per_row_spec

    tgt = str(resolve_target(target))
    kw, name = nvfp4_quant_row_per_row_spec(tgt, in_dtype=in_dtype, pdl=pdl)
    sp = bool(allow_spill)
    dev_id = int(_native.primary_device_ordinal())
    runner = _get_nvfp4_runner(
        ("nvfp4_qrow_perrow", dev_id, tgt, kw["in_dtype"], kw["use_f32x2"], kw["pdl"], kw["use_l2"], sp),
        "make_nvfp4_quant_row_1x16_per_row",
        kw,
        target=tgt,
        export_name=name,
        pdl=kw["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )
    _verify_param_types(runner._cobj, _NVFP4_PER_ROW_EXPECTED_PARAMS, name)
    return runner


def get_nvfp4_quant_col_kernel(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> CuteAotLauncher:
    """Return cached :class:`CuteAotLauncher` for column-wise 1x16 NVFP4 transpose-quantization."""
    from ._nvfp4_cute import nvfp4_quant_col_spec

    tgt = str(resolve_target(target))
    kw, name = nvfp4_quant_col_spec(tgt, in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl)
    sp = bool(allow_spill)
    return _get_nvfp4_runner(
        ("nvfp4_qcol", tgt, kw["in_dtype"], kw["use_rht"], kw["use_sr"], kw["hw_sr"], kw["pdl"], sp),
        "make_nvfp4_quant_col_1x16",
        kw,
        target=tgt,
        export_name=name,
        pdl=kw["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )


def get_nvfp4_quant_weight_2d_kernel(
    target: str | None,
    *,
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
) -> CuteAotLauncher:
    """Return cached :class:`CuteAotLauncher` for 2D 16x16 NVFP4 weight quantization."""
    from ._nvfp4_cute import nvfp4_quant_weight_2d_spec

    tgt = str(resolve_target(target))
    kw, name = nvfp4_quant_weight_2d_spec(tgt, in_dtype=in_dtype, emit_row=emit_row, emit_col=emit_col, pdl=pdl)
    sp = bool(allow_spill)
    return _get_nvfp4_runner(
        ("nvfp4_qw2d", tgt, kw["in_dtype"], kw["emit_row"], kw["emit_col"], kw["pdl"], sp),
        "make_nvfp4_quant_weight_2d_16x16",
        kw,
        target=tgt,
        export_name=name,
        pdl=kw["pdl"],
        allow_spill=sp,
        cache_dir=cache_dir,
    )


def _supports_single_cta_amax(nk_part: Any) -> bool:
    """Return True iff ``nk_part`` is a canonical Layer-2 ``nvfp4_amax_part`` with single-CTA sbuf write."""
    return (
        isinstance(nk_part, CuteAotLauncher)
        and isinstance(nk_part.name, str)
        and nk_part.name.startswith("sleek_nvfp4_amax_part_s1_")
    )


def launch_nvfp4_amax(
    x: Any,
    part_buf: Any,
    s_buf: Any,
    *,
    rows: int,
    cols: int,
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    sign_mask: int = _NVFP4_DEFAULT_SIGN_MASK,
    nk_part: Any | None = None,
    nk_fin: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch deterministic per-tensor amax -> ``s_buf[2] = [s_tensor, inv_s_tensor]``.

    Uses a single-CTA fused 1-launch fast path (eliminating ``nvfp4_amax_finalize`` and
    ``part_buf`` traffic) on small tensors where :func:`nvfp4_amax_use_single_cta` is True,
    and falls back to 2-stage ``part + finalize`` on larger tensors with 0-bit exact parity.
    """
    from ._nvfp4_cute import nvfp4_amax_grid_x, nvfp4_amax_use_single_cta

    r, c, numel, mode = validate_nvfp4_amax(
        x,
        part_buf,
        s_buf,
        rows=rows,
        cols=cols,
        rht_mode=rht_mode,
        in_dtype=in_dtype,
        capturing=(_capture.depth > 0),
    )
    if s_buf is None:
        raise ValueError("launch_nvfp4_amax: 'part_buf' and 's_buf' must not be None")
    eff_dt = dtype_name(x) if (numel > 0 and x is not None and hasattr(x, "dtype")) else str(in_dtype).strip().lower()
    aligned_32b = (int(x.data_ptr()) & 31) == 0 if (numel > 0 and x is not None) else True
    want_single_cta = numel > 0 and nvfp4_amax_use_single_cta(
        numel,
        rht_mode=mode,
        rows=r,
        cols=c,
        in_dtype=eff_dt,
        aligned_32b=aligned_32b,
    )
    _check_primary_if_device(
        [("x", x if numel > 0 else None), ("part_buf", part_buf), ("s_buf", s_buf)],
        "launch_nvfp4_amax",
    )
    if not want_single_cta and part_buf is None:
        raise ValueError("launch_nvfp4_amax: 'part_buf' and 's_buf' must not be None")
    if nk_part is None:
        nk_part, fetched_fin = get_nvfp4_amax_kernels(target, in_dtype=in_dtype, rht_mode=mode, pdl=pdl)
        if nk_fin is None:
            nk_fin = fetched_fin
    use_single_cta = want_single_cta and _supports_single_cta_amax(nk_part)
    if not use_single_cta:
        if part_buf is None:
            raise ValueError("launch_nvfp4_amax: 'part_buf' and 's_buf' must not be None")
        if nk_fin is None:
            _, nk_fin = get_nvfp4_amax_kernels(target, in_dtype=in_dtype, rht_mode=mode, pdl=pdl)

    live_items = [
        ("x", x if numel > 0 else None),
        ("part_buf", None if use_single_cta else part_buf),
        ("s_buf", s_buf),
    ]
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    sbuf_ptr = int(s_buf.data_ptr())
    if numel == 0:
        part_ptr = int(part_buf.data_ptr())
        nk_fin.call(part_ptr, sbuf_ptr, 0, stream=eff_stream, ref=stream_ref, keep_tensors=(part_buf, s_buf))
        _bump_version(s_buf)
        return
    x_ptr = int(x.data_ptr())
    if use_single_cta:
        if mode == "none":
            nk_part.call(
                x_ptr, sbuf_ptr, numel, 1, stream=eff_stream, ref=stream_ref, keep_tensors=(x, s_buf)
            )
        elif mode == "row":
            nk_part.call(
                x_ptr,
                sbuf_ptr,
                numel // 16,
                int(sign_mask) & 0xFFFF,
                1,
                stream=eff_stream,
                ref=stream_ref,
                keep_tensors=(x, s_buf),
            )
        else:
            nk_part.call(
                x_ptr,
                sbuf_ptr,
                r,
                c,
                int(sign_mask) & 0xFFFF,
                1,
                stream=eff_stream,
                ref=stream_ref,
                keep_tensors=(x, s_buf),
            )
        _bump_version(s_buf)
        return

    gx = nvfp4_amax_grid_x(numel, rht_mode=mode, rows=r, cols=c)
    if _supports_single_cta_amax(nk_part) and gx < 2:
        raise RuntimeError(f"launch_nvfp4_amax: internal invariant violated (2-stage gx={gx} < 2)")
    part_ptr = int(part_buf.data_ptr())
    if mode == "none":
        nk_part.call(
            x_ptr, part_ptr, numel, gx, stream=eff_stream, ref=stream_ref, keep_tensors=(x, part_buf)
        )
    elif mode == "row":
        nk_part.call(
            x_ptr,
            part_ptr,
            numel // 16,
            int(sign_mask) & 0xFFFF,
            gx,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, part_buf),
        )
    else:
        nk_part.call(
            x_ptr,
            part_ptr,
            r,
            c,
            int(sign_mask) & 0xFFFF,
            gx,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, part_buf),
        )
    nk_fin.call(part_ptr, sbuf_ptr, gx, stream=eff_stream, ref=stream_ref, keep_tensors=(part_buf, s_buf))
    _bump_version(part_buf)
    _bump_version(s_buf)


def launch_nvfp4_amax_dual(
    x: Any,
    part_none: Any,
    part_col: Any,
    sbuf_none: Any,
    sbuf_col: Any,
    *,
    rows: int,
    cols: int,
    in_dtype: str = "bfloat16",
    colsum_part: Any | None = None,
    sign_mask: int = _NVFP4_DEFAULT_SIGN_MASK,
    gx_m: int | None = None,
    nk_part: Any | None = None,
    nk_fin: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused 1-read dual amax (raw + col-H16-RHT) + optional zero-atomic ``colsum_part``."""
    from ._nvfp4_cute import nvfp4_amax_dual_grid

    r, c, numel, gy_k = validate_nvfp4_dual_amax(
        x,
        part_none,
        part_col,
        sbuf_none,
        sbuf_col,
        rows=rows,
        cols=cols,
        colsum_part=colsum_part,
        gx_m=gx_m,
        in_dtype=in_dtype,
        capturing=(_capture.depth > 0),
    )
    if part_none is None or part_col is None or sbuf_none is None or sbuf_col is None:
        raise ValueError(
            "launch_nvfp4_amax_dual: 'part_none', 'part_col', 'sbuf_none', and 'sbuf_col' must not be None"
        )
    live_items = [
        ("x", x if numel > 0 else None),
        ("part_none", part_none),
        ("part_col", part_col),
        ("sbuf_none", sbuf_none),
        ("sbuf_col", sbuf_col),
        ("colsum_part", colsum_part),
    ]
    _check_primary_if_device(live_items, "launch_nvfp4_amax_dual")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    with_cs = colsum_part is not None
    if nk_part is None or nk_fin is None:
        nk_part, nk_fin = get_nvfp4_amax_dual_kernels(target, in_dtype=in_dtype, with_colsum=with_cs, pdl=pdl)
    pn_ptr = int(part_none.data_ptr())
    pc_ptr = int(part_col.data_ptr())
    sn_ptr = int(sbuf_none.data_ptr())
    sc_ptr = int(sbuf_col.data_ptr())
    if numel == 0:
        nk_fin.call(
            pn_ptr,
            pc_ptr,
            sn_ptr,
            sc_ptr,
            0,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(part_none, part_col, sbuf_none, sbuf_col),
        )
        _bump_version(sbuf_none)
        _bump_version(sbuf_col)
        return
    def_gxm, _ = nvfp4_amax_dual_grid(r, c)
    eff_gxm = def_gxm if gx_m is None else int(gx_m)
    x_ptr = int(x.data_ptr())
    sm = int(sign_mask) & 0xFFFF
    if with_cs:
        nk_part.call(
            x_ptr,
            pn_ptr,
            pc_ptr,
            int(colsum_part.data_ptr()),
            r,
            c,
            sm,
            eff_gxm,
            gy_k,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, part_none, part_col, colsum_part),
        )
    else:
        nk_part.call(
            x_ptr,
            pn_ptr,
            pc_ptr,
            r,
            c,
            sm,
            eff_gxm,
            gy_k,
            stream=eff_stream,
            ref=stream_ref,
            keep_tensors=(x, part_none, part_col),
        )
    nk_fin.call(
        pn_ptr,
        pc_ptr,
        sn_ptr,
        sc_ptr,
        eff_gxm * gy_k,
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(part_none, part_col, sbuf_none, sbuf_col),
    )
    _bump_version(part_none)
    _bump_version(part_col)
    _bump_version(sbuf_none)
    _bump_version(sbuf_col)
    if colsum_part is not None:
        _bump_version(colsum_part)


def launch_nvfp4_quant_row_1x16(
    x: Any,
    q_out: Any,
    sf_out: Any,
    s_buf: Any,
    *,
    m: int,
    k: int,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    sign_mask: int = _NVFP4_DEFAULT_SIGN_MASK,
    seed: int = 0,
    seed_tensor: Any | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch row-wise 1x16 NVFP4 quantizer (128x64 CTA, 128-bit LDG, 32B code STG, 512B scale STG)."""
    mi, ki, m_tiles, gy = validate_nvfp4_row_quant(
        x,
        q_out,
        sf_out,
        s_buf,
        m=m,
        k=k,
        in_dtype=in_dtype,
        seed_tensor=seed_tensor,
        capturing=(_capture.depth > 0),
    )
    if q_out is None or sf_out is None or s_buf is None:
        raise ValueError("launch_nvfp4_quant_row_1x16: 'q_out', 'sf_out', and 's_buf' must not be None")
    live_items = [("x", x), ("q_out", q_out), ("sf_out", sf_out), ("s_buf", s_buf), ("seed_tensor", seed_tensor)]
    _check_primary_if_device(live_items, "launch_nvfp4_quant_row_1x16")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is None:
        nk = get_nvfp4_quant_row_kernel(
            target, in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
        )
    seed_ptr = int(seed_tensor.data_ptr()) if seed_tensor is not None else 0
    nk.call(
        int(x.data_ptr()),
        int(q_out.data_ptr()),
        int(sf_out.data_ptr()),
        int(s_buf.data_ptr()),
        mi,
        ki,
        int(sign_mask) & 0xFFFF,
        int(seed) & 0xFFFFFFFF,
        seed_ptr,
        m_tiles,
        gy,
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(x, q_out, sf_out, s_buf, seed_tensor),
    )
    _bump_version(q_out)
    _bump_version(sf_out)


def launch_nvfp4_quant_row_1x16_per_row(
    x: Any,
    q_out: Any,
    sf_out: Any,
    sa_out: Any,
    *,
    m: int,
    k: int,
    in_dtype: str = "bfloat16",
    sf_layout: str = "cutlass_128x4",
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> None:
    """Launch fused single-pass per-row 1x16 NVFP4 quantizer (1 CTA = 1 row, padding-CTA scale zeroing)."""
    mi, ki, m_pad = validate_nvfp4_per_row_quant(
        x,
        q_out,
        sf_out,
        sa_out,
        m=m,
        k=k,
        in_dtype=in_dtype,
        sf_layout=sf_layout,
        capturing=(_capture.depth > 0),
    )
    if q_out is None or sf_out is None or sa_out is None:
        raise ValueError("launch_nvfp4_quant_row_1x16_per_row: 'q_out', 'sf_out', and 'sa_out' must not be None")
    live_items = [("x", x), ("q_out", q_out), ("sf_out", sf_out), ("sa_out", sa_out)]
    _check_primary_if_device(live_items, "launch_nvfp4_quant_row_1x16_per_row")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is None:
        nk = get_nvfp4_quant_row_per_row_kernel(target, in_dtype=in_dtype, pdl=pdl, cache_dir=cache_dir)
    elif hasattr(nk, "_cobj") and hasattr(nk._cobj, "params"):
        _verify_param_types(nk._cobj, _NVFP4_PER_ROW_EXPECTED_PARAMS, str(getattr(nk, "name", "per_row_quant")))
    nk.call(
        int(x.data_ptr()),
        int(q_out.data_ptr()),
        int(sf_out.data_ptr()),
        int(sa_out.data_ptr()),
        mi,
        ki,
        m_pad,
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(x, q_out, sf_out, sa_out),
    )
    _bump_version(q_out)
    _bump_version(sf_out)
    _bump_version(sa_out)


def launch_nvfp4_quant_col_1x16(
    x: Any,
    qt_out: Any,
    sft_out: Any,
    s_buf: Any,
    *,
    m: int,
    k: int,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    sign_mask: int = _NVFP4_DEFAULT_SIGN_MASK,
    seed: int = 0,
    seed_tensor: Any | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch 64x64 XOR-swizzled SMEM transpose-quantizer ``[M, K] -> (qt_out[K, M//2], sft_out)``."""
    mi, ki, gx, gy = validate_nvfp4_col_quant(
        x,
        qt_out,
        sft_out,
        s_buf,
        m=m,
        k=k,
        in_dtype=in_dtype,
        seed_tensor=seed_tensor,
        capturing=(_capture.depth > 0),
    )
    if qt_out is None or sft_out is None or s_buf is None:
        raise ValueError("launch_nvfp4_quant_col_1x16: 'qt_out', 'sft_out', and 's_buf' must not be None")
    live_items = [("x", x), ("qt_out", qt_out), ("sft_out", sft_out), ("s_buf", s_buf), ("seed_tensor", seed_tensor)]
    _check_primary_if_device(live_items, "launch_nvfp4_quant_col_1x16")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is None:
        nk = get_nvfp4_quant_col_kernel(
            target, in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
        )
    seed_ptr = int(seed_tensor.data_ptr()) if seed_tensor is not None else 0
    nk.call(
        int(x.data_ptr()),
        int(qt_out.data_ptr()),
        int(sft_out.data_ptr()),
        int(s_buf.data_ptr()),
        mi,
        ki,
        int(sign_mask) & 0xFFFF,
        int(seed) & 0xFFFFFFFF,
        seed_ptr,
        gx,
        gy,
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(x, qt_out, sft_out, s_buf, seed_tensor),
    )
    _bump_version(qt_out)
    _bump_version(sft_out)


def launch_nvfp4_quant_weight_2d_16x16(
    w: Any,
    w_q: Any | None,
    w_sf: Any | None,
    w_qt: Any | None,
    w_sft: Any | None,
    s_buf: Any,
    *,
    n: int,
    k: int,
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch 64x64 single-pass 2D 16x16 weight quantizer writing ``(w_q, w_sf)`` and/or ``(w_qt, w_sft)``."""
    er, ec = bool(emit_row), bool(emit_col)
    ni, ki, gx, gy = validate_nvfp4_weight_2d_quant(
        w,
        w_q,
        w_sf,
        w_qt,
        w_sft,
        s_buf,
        n=n,
        k=k,
        emit_row=er,
        emit_col=ec,
        in_dtype=in_dtype,
        capturing=(_capture.depth > 0),
    )
    if s_buf is None:
        raise ValueError("launch_nvfp4_quant_weight_2d_16x16: 's_buf' must not be None")
    if er and (w_q is None or w_sf is None):
        raise ValueError("launch_nvfp4_quant_weight_2d_16x16: 'w_q' and 'w_sf' must not be None when emit_row=True")
    if ec and (w_qt is None or w_sft is None):
        raise ValueError("launch_nvfp4_quant_weight_2d_16x16: 'w_qt' and 'w_sft' must not be None when emit_col=True")
    live_items = [
        ("w", w),
        ("w_q", w_q if er else None),
        ("w_sf", w_sf if er else None),
        ("w_qt", w_qt if ec else None),
        ("w_sft", w_sft if ec else None),
        ("s_buf", s_buf),
    ]
    _check_primary_if_device(live_items, "launch_nvfp4_quant_weight_2d_16x16")
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if nk is None:
        nk = get_nvfp4_quant_weight_2d_kernel(target, in_dtype=in_dtype, emit_row=er, emit_col=ec, pdl=pdl)
    nk.call(
        int(w.data_ptr()),
        int(w_q.data_ptr()) if (er and w_q is not None) else 0,
        int(w_sf.data_ptr()) if (er and w_sf is not None) else 0,
        int(w_qt.data_ptr()) if (ec and w_qt is not None) else 0,
        int(w_sft.data_ptr()) if (ec and w_sft is not None) else 0,
        int(s_buf.data_ptr()),
        ni,
        ki,
        gx,
        gy,
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=(w, w_q, w_sf, w_qt, w_sft, s_buf),
    )
    if er:
        _bump_version(w_q)
        _bump_version(w_sf)
    if ec:
        _bump_version(w_qt)
        _bump_version(w_sft)


# ---------------------------------------------------------------------------
# 3. Unified Guarded Entry Point: quantize_blockscaled(...)
# ---------------------------------------------------------------------------


def _strict_axis(axis: Any, ndim: int, fn_name: str) -> tuple[int, bool]:
    if isinstance(axis, bool) or type(axis).__name__ in ("bool", "bool_"):
        raise TypeError(f"{fn_name}: axis must be an int (not bool), got {type(axis).__name__} ({axis!r})")
    try:
        ax = operator.index(axis)
    except TypeError as exc:
        raise TypeError(f"{fn_name}: axis must be an int, got {type(axis).__name__}") from exc
    if ax < -ndim or ax >= ndim:
        raise ValueError(f"{fn_name}: axis={ax} out of bounds for rank-{ndim} tensor")
    norm = ax % ndim
    if norm not in (ndim - 1, ndim - 2):
        raise ValueError(
            f"{fn_name}: axis must resolve to ndim - 1 (K-major) or ndim - 2 (MN-major), "
            f"got axis={ax} (normalized {norm}) for rank-{ndim} tensor"
        )
    return ax, (norm == ndim - 1)


def _alloc_nvfp4_code_dtype(ref_tensor: Any) -> str:
    from ..._hosted_launch import _is_torch_tensor

    if _is_torch_tensor(ref_tensor):
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "float4_e2m1fn_x2"):
            return "float4_e2m1fn_x2"
        return "uint8"
    return "float4_e2m1fn_x2"


def _validate_nvfp4_f32_buf(
    name: str,
    buf: Any,
    *,
    min_numel: int,
    align: int,
    require_1d: bool = False,
    fn_name: str,
) -> int:
    if not hasattr(buf, "data_ptr"):
        raise TypeError(f"{fn_name}: {name} must be a CUDA tensor, got {type(buf).__name__}")
    if not getattr(buf, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(buf)
    if got_dt != "float32":
        raise TypeError(f"{fn_name}: {name} must have dtype 'float32', got {got_dt!r}")
    if hasattr(buf, "is_contiguous") and not buf.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    _check_writable(name, buf, fn_name)
    if require_1d:
        if not hasattr(buf, "shape") or len(buf.shape) != 1:
            raise ValueError(
                f"{fn_name}: {name} must be a 1-D contiguous float32 CUDA tensor, got shape {getattr(buf, 'shape', None)!r}"
            )
    if callable(getattr(buf, "numel", None)):
        n_el = int(buf.numel())
    elif hasattr(buf, "shape"):
        n_el = math.prod(int(d) for d in buf.shape) if len(buf.shape) > 0 else 1
    else:
        raise TypeError(f"{fn_name}: {name} must provide .numel() or .shape")
    if n_el < min_numel:
        raise ValueError(f"{fn_name}: {name} must have >= {min_numel} float32 elements, got {n_el}")
    if (int(buf.data_ptr()) % align) != 0:
        raise ValueError(f"{fn_name}: {name} pointer must be {align}-byte aligned")
    return n_el


def _validate_nvfp4_out_scale_pair(
    ts: Any,
    inv: Any,
    *,
    arg_name: str,
    fn_name: str,
) -> tuple[Any, Any]:
    if ts is None or inv is None:
        raise ValueError(
            f"{fn_name}: pre-allocated {arg_name} must provide non-None contiguous float32 CUDA "
            "tensor_scale and inv_tensor_scale for 2-level NVFP4"
        )
    _validate_nvfp4_f32_buf(f"{arg_name}.tensor_scale", ts, min_numel=1, align=8, fn_name=fn_name)
    _validate_nvfp4_f32_buf(f"{arg_name}.inv_tensor_scale", inv, min_numel=1, align=4, fn_name=fn_name)
    if int(inv.data_ptr()) != int(ts.data_ptr()) + 4:
        raise ValueError(
            f"{fn_name}: {arg_name}.inv_tensor_scale must immediately follow {arg_name}.tensor_scale "
            "(ptr + 4 bytes) as a contiguous 2-float32 s_buf pair"
        )
    return ts, inv


def _check_nvfp4_out_bst(
    out: Any,
    *,
    fmt: BlockScaled,
    expected_logical: tuple[int, int],
    expected_code_shape: tuple[int, int],
    expected_sf_bytes: int,
    expect_k_major: bool,
    arg_name: str,
    fn_name: str,
) -> tuple[Any, Any, Any, Any]:
    if not isinstance(out, BlockScaledTensor):
        raise TypeError(f"{fn_name}: {arg_name} must be a BlockScaledTensor or None, got {type(out).__name__}")
    ofmt = out.format
    if (
        ofmt.elem != fmt.elem
        or ofmt.scale != fmt.scale
        or ofmt.block_shape != fmt.block_shape
        or ofmt.layout != fmt.layout
        or ofmt.rule != fmt.rule
        or ofmt.rounding != fmt.rounding
        or ofmt.tensor_scale != fmt.tensor_scale
    ):
        raise ValueError(
            f"{fn_name}: {arg_name}.format ({ofmt.name}, rule={ofmt.rule!r}, rounding={ofmt.rounding!r}) "
            f"does not match requested NVFP4 format ({fmt.name}, rule={fmt.rule!r}, rounding={fmt.rounding!r})"
        )
    if out.logical_shape != expected_logical:
        raise ValueError(f"{fn_name}: {arg_name}.logical_shape {out.logical_shape} != expected {expected_logical}")
    if out.is_k_major != expect_k_major:
        raise ValueError(f"{fn_name}: {arg_name}.is_k_major={out.is_k_major} != expected {expect_k_major}")
    if tuple(int(d) for d in out.codes.shape) != expected_code_shape:
        raise ValueError(
            f"{fn_name}: {arg_name}.codes shape {tuple(out.codes.shape)} != expected {expected_code_shape}"
        )
    c_dt = dtype_name(out.codes)
    if c_dt not in _NVFP4_CODE_DTYPES:
        raise TypeError(f"{fn_name}: {arg_name}.codes must have dtype in {_NVFP4_CODE_DTYPES}, got {c_dt!r}")
    s_dt = dtype_name(out.scales)
    if s_dt not in _NVFP4_SCALE_DTYPES:
        raise TypeError(f"{fn_name}: {arg_name}.scales must have dtype in {_NVFP4_SCALE_DTYPES}, got {s_dt!r}")
    sf_numel = (
        int(out.scales.numel())
        if callable(getattr(out.scales, "numel", None))
        else (math.prod(int(d) for d in out.scales.shape) if hasattr(out.scales, "shape") else 0)
    )
    if sf_numel != expected_sf_bytes:
        raise ValueError(
            f"{fn_name}: {arg_name}.scales numel {sf_numel} != expected {expected_sf_bytes}"
        )
    ts_v, inv_v = _validate_nvfp4_out_scale_pair(
        out.tensor_scale, out.inv_tensor_scale, arg_name=arg_name, fn_name=fn_name
    )
    return out.codes, out.scales, ts_v, inv_v


def _check_primary_if_device(items: list[tuple[str, Any]], fn_name: str) -> None:
    with_dev = [(nm, t) for nm, t in items if t is not None and getattr(t, "device", None) is not None]
    if with_dev:
        dev_idx = _check_same_cuda_device(with_dev, fn_name)
        _check_primary_cuda_device(dev_idx, fn_name)


def _parse_and_validate_nvfp4_workspace(
    workspace: Any,
    ts_hint: Any | None,
    inv_hint: Any | None,
    *,
    fn_name: str,
) -> tuple[Any | None, Any | None, Any | None, Any | None]:
    """Validate user-supplied ``workspace`` and ``out`` scale hints BEFORE any kernel fetch or allocation."""
    part_buf: Any = None
    s_buf: Any = None
    ts_out: Any = ts_hint
    inv_out: Any = inv_hint

    if isinstance(workspace, dict):
        part_buf = workspace.get("part_buf")
        ws_sbuf = workspace.get("s_buf")
        if part_buf is not None:
            _validate_nvfp4_f32_buf("workspace['part_buf']", part_buf, min_numel=256, align=4, fn_name=fn_name)
        if ws_sbuf is not None:
            _validate_nvfp4_f32_buf(
                "workspace['s_buf']", ws_sbuf, min_numel=2, align=8, require_1d=True, fn_name=fn_name
            )
        if ts_hint is not None:
            if ws_sbuf is not None and int(ws_sbuf.data_ptr()) != int(ts_hint.data_ptr()):
                raise ValueError(f"{fn_name}: workspace['s_buf'] pointer must match out.tensor_scale pointer")
            s_buf = ws_sbuf if ws_sbuf is not None else ts_hint
        elif ws_sbuf is not None:
            s_buf = ws_sbuf
            ts_out = s_buf[:1]
            inv_out = s_buf[1:2]
    elif workspace is not None:
        ws_numel = _validate_nvfp4_f32_buf(
            "workspace", workspace, min_numel=256, align=4, require_1d=True, fn_name=fn_name
        )
        part_buf = workspace[:256] if ws_numel > 256 else workspace
        if ts_hint is not None:
            s_buf = ts_hint
        elif ws_numel >= 258:
            s_buf = workspace[256:258]
            _validate_nvfp4_f32_buf("workspace[256:258]", s_buf, min_numel=2, align=8, fn_name=fn_name)
            ts_out = s_buf[:1]
            inv_out = s_buf[1:2]
    elif ts_hint is not None:
        s_buf = ts_hint

    return part_buf, s_buf, ts_out, inv_out


def _check_nvfp4_buffer_overlaps(
    *,
    x: Any,
    seed_tensor: Any | None,
    code_scale_outs: list[tuple[str, Any]],
    part_buf: Any | None,
    s_buf: Any | None,
    ts_out: Any | None,
    inv_out: Any | None,
    fn_name: str,
) -> None:
    """Enforce device parity, primary CUDA device, and strict non-overlap across all NVFP4 buffers."""
    all_live: list[tuple[str, Any]] = [
        ("x", x),
        *code_scale_outs,
        ("part_buf", part_buf),
        ("s_buf", s_buf),
        ("tensor_scale", ts_out),
        ("inv_tensor_scale", inv_out),
        ("seed_tensor", seed_tensor),
    ]
    _check_primary_if_device(all_live, fn_name)

    scale_outs = [("tensor_scale", ts_out), ("inv_tensor_scale", inv_out)]
    if part_buf is not None:
        for nm, buf in [("x", x), ("seed_tensor", seed_tensor), *code_scale_outs, ("s_buf", s_buf), *scale_outs]:
            if buf is not None and _ranges_overlap(part_buf, buf):
                raise ValueError(f"{fn_name}: workspace part_buf must not alias or overlap {nm}")

    for s_nm, s_obj in scale_outs:
        if s_obj is None:
            continue
        for nm, buf in [("x", x), ("seed_tensor", seed_tensor), *code_scale_outs]:
            if buf is not None and _ranges_overlap(s_obj, buf):
                raise ValueError(f"{fn_name}: {s_nm} must not alias or overlap {nm}")


def _allocate_missing_nvfp4_workspace_and_sbuf(
    x: Any,
    part_buf: Any | None,
    s_buf: Any | None,
    ts_out: Any | None,
    inv_out: Any | None,
    *,
    eff_stream: Any,
    fn_name: str,
    need_part_buf: bool = True,
) -> tuple[Any | None, Any, Any, Any]:
    """Allocate missing ``part_buf`` / ``s_buf`` on ``eff_stream`` (failing loud during CUDA Graph capture)."""
    alloc_part = bool(need_part_buf) and part_buf is None
    if alloc_part or s_buf is None:
        if _capture.depth > 0:
            missing = "'workspace'" if alloc_part else "'s_buf' / 'out.tensor_scale'"
            raise CaptureError(
                f"{fn_name}: {missing} must be pre-allocated during CUDA Graph capture for NVFP4"
            )
        with _allocation_stream(x, eff_stream) as foreign_ext:
            if alloc_part:
                part_buf = alloc_like(x, (256,), dtype="float32")
                _record_foreign_stream(part_buf, foreign_ext)
            if s_buf is None:
                s_buf = alloc_like(x, (2,), dtype="float32")
                _record_foreign_stream(s_buf, foreign_ext)
                ts_out = s_buf[:1]
                inv_out = s_buf[1:2]
    assert (part_buf is not None or not need_part_buf) and s_buf is not None and ts_out is not None and inv_out is not None
    return part_buf, s_buf, ts_out, inv_out


def _check_nvfp4_out_per_row_bst(
    out: Any,
    *,
    fmt: BlockScaled,
    expected_logical: tuple[int, int],
    expected_code_shape: tuple[int, int],
    expected_sf_bytes: int,
    fn_name: str,
) -> tuple[Any, Any, Any]:
    if not isinstance(out, BlockScaledTensor):
        raise TypeError(f"{fn_name}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
    ofmt = out.format
    if (
        ofmt.elem != fmt.elem
        or ofmt.scale != fmt.scale
        or ofmt.block_shape != fmt.block_shape
        or ofmt.layout != fmt.layout
        or ofmt.rule != fmt.rule
        or ofmt.rounding != fmt.rounding
        or ofmt.tensor_scale != fmt.tensor_scale
    ):
        raise ValueError(
            f"{fn_name}: out.format ({ofmt.name}, rule={ofmt.rule!r}, rounding={ofmt.rounding!r}) "
            f"does not match requested NVFP4 format ({fmt.name}, rule={fmt.rule!r}, rounding={fmt.rounding!r})"
        )
    if out.logical_shape != expected_logical:
        raise ValueError(f"{fn_name}: out.logical_shape {out.logical_shape} != expected {expected_logical}")
    if not out.is_k_major:
        raise ValueError(f"{fn_name}: out.is_k_major must be True for scale_granularity='per_row'")
    if tuple(int(d) for d in out.codes.shape) != expected_code_shape:
        raise ValueError(
            f"{fn_name}: out.codes shape {tuple(out.codes.shape)} != expected {expected_code_shape}"
        )
    c_dt = dtype_name(out.codes)
    if c_dt not in _NVFP4_CODE_DTYPES:
        raise TypeError(f"{fn_name}: out.codes must have dtype in {_NVFP4_CODE_DTYPES}, got {c_dt!r}")
    s_dt = dtype_name(out.scales)
    if s_dt not in _NVFP4_SCALE_DTYPES:
        raise TypeError(f"{fn_name}: out.scales must have dtype in {_NVFP4_SCALE_DTYPES}, got {s_dt!r}")
    sf_numel = (
        int(out.scales.numel())
        if callable(getattr(out.scales, "numel", None))
        else (math.prod(int(d) for d in out.scales.shape) if hasattr(out.scales, "shape") else 0)
    )
    if sf_numel != expected_sf_bytes:
        raise ValueError(f"{fn_name}: out.scales numel {sf_numel} != expected {expected_sf_bytes}")
    if out.inv_tensor_scale is not None:
        raise ValueError(
            f"{fn_name}: out.inv_tensor_scale must be None for scale_granularity='per_row'"
        )
    if out.tensor_scale is None:
        raise ValueError(
            f"{fn_name}: pre-allocated out must provide non-None contiguous float32 CUDA "
            "tensor_scale of shape (M,) or (M, 1) for scale_granularity='per_row'"
        )
    M = expected_logical[0]
    _validate_nvfp4_f32_buf("out.tensor_scale", out.tensor_scale, min_numel=M, align=4, fn_name=fn_name)
    if hasattr(out.tensor_scale, "shape"):
        ts_shape = tuple(int(d) for d in out.tensor_scale.shape)
        if ts_shape not in ((M,), (M, 1)):
            raise ValueError(
                f"{fn_name}: out.tensor_scale shape {ts_shape} must be {(M,)} or {(M, 1)} "
                "for scale_granularity='per_row'"
            )
    return out.codes, out.scales, out.tensor_scale


def _quantize_nvfp4_unified(
    x: Any,
    fmt: BlockScaled,
    pol: QuantPolicy,
    *,
    is_k_major: bool,
    dual: bool,
    scale_granularity: str = "per_tensor",
    out: Any,
    workspace: Any,
    seed: int,
    seed_tensor: Any,
    sign_mask: int,
    pdl: bool,
    target: str | None,
    stream: Any,
    cache_dir: str | Path | None = None,
) -> BlockScaledTensor | tuple[BlockScaledTensor, BlockScaledTensor]:
    from ._nvfp4_cute import nvfp4_amax_use_single_cta, nvfp4_scale_buffer_bytes

    fn = "quantize_blockscaled"
    validate_nvfp4_layout(fmt.layout, fn_name=fn)
    if fmt.rounding != "rn_satfinite":
        raise NotImplementedError(f"{fn}: NVFP4 format rounding {fmt.rounding!r} is not supported")
    if fmt.tensor_scale is not None:
        raise NotImplementedError(
            f"{fn}: GPU quantization for format {fmt.name!r} with tensor_scale={fmt.tensor_scale} is not implemented"
        )

    # Standalone NVFP4 GPU kernels implement CuTe 4.9 / ModelOpt round-to-nearest-even ('nv_rne').
    # Fail loud on 'nv_ceil' (NVFP4 default rule or explicit scale_rule='nv_ceil').
    fmt_rule_norm = "nv_ceil" if fmt.rule == "nv" else fmt.rule
    if fmt_rule_norm not in ("nv_ceil", "nv_rne"):
        raise ValueError(f"{fn}: unsupported NVFP4 format rule {fmt.rule!r}")
    if pol.scale_rule is not None and pol.scale_rule not in ("nv_ceil", "nv_rne"):
        raise ValueError(
            f"{fn}: QuantPolicy.scale_rule={pol.scale_rule!r} is incompatible with NVFP4 format {fmt.name!r}"
        )
    eff_rule = pol.scale_rule if pol.scale_rule is not None else fmt_rule_norm
    if eff_rule != "nv_rne":
        raise NotImplementedError(
            f"{fn}: standalone NVFP4 quantization implements 'nv_rne' (CuTe 4.9 / ModelOpt "
            "round-to-nearest-even UE4M3 scales); pass format=NVFP4_RNE (or "
            "QuantPolicy(scale_rule='nv_rne')) — ceiling-scale 'nv_ceil' is only supported in "
            "@sleek.dsl.kernel GEMM epilogues."
        )
    eff_fmt = dataclasses.replace(fmt, rule="nv_rne") if fmt.rule != "nv_rne" else fmt

    if pol.eps is not None and pol.eps != 0.0:
        raise ValueError(f"{fn}: NVFP4 requires QuantPolicy.eps to be None or 0.0, got {pol.eps!r}")
    if pol.two_level is False:
        raise NotImplementedError(
            f"{fn}: single-level NVFP4 (two_level=False) GPU quantization is not implemented"
        )

    qbs = pol.quant_block_shape
    if scale_granularity == "per_row":
        if not is_k_major:
            raise NotImplementedError(
                f"{fn}: scale_granularity='per_row' for NVFP4 requires K-major axis=-1"
            )
        if dual:
            raise NotImplementedError(
                f"{fn}: scale_granularity='per_row' for NVFP4 does not support dual=True"
            )
        if qbs not in (None, (1, 16)):
            raise NotImplementedError(
                f"{fn}: scale_granularity='per_row' for NVFP4 requires quant_block_shape in (None, (1, 16)), "
                f"got {qbs}"
            )
        if pol.transform is not None:
            raise NotImplementedError(
                f"{fn}: scale_granularity='per_row' for NVFP4 does not support transform={pol.transform!r}"
            )
        if pol.rounding != "rn_satfinite":
            raise NotImplementedError(
                f"{fn}: scale_granularity='per_row' for NVFP4 does not support rounding={pol.rounding!r}"
            )
        if len(x.shape) != 2:
            raise ValueError(f"{fn}: NVFP4 quantization expects 2-D tensor, got {tuple(x.shape)}")
        M, K = int(x.shape[0]), int(x.shape[1])
        if not getattr(x, "is_cuda", False):
            raise TypeError(f"{fn}: x must live on CUDA")
        in_dt = dtype_name(x)
        if in_dt not in ("bfloat16", "float16", "float32"):
            raise TypeError(
                f"{fn}: NVFP4 expects input dtype in ('bfloat16', 'float16', 'float32'), got {in_dt!r}"
            )
        eff_target = str(resolve_target(target))
        use_pdl = bool(pdl) and supports_pdl(eff_target)

        q_out = sf_out = sa_out = None
        if out is not None:
            if not isinstance(out, BlockScaledTensor):
                raise TypeError(f"{fn}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
            if M >= 1 and K >= 16 and (K % 16) == 0:
                q_out, sf_out, sa_out = _check_nvfp4_out_per_row_bst(
                    out,
                    fmt=eff_fmt,
                    expected_logical=(M, K),
                    expected_code_shape=(M, K // 2),
                    expected_sf_bytes=nvfp4_scale_buffer_bytes(M, K),
                    fn_name=fn,
                )

        validate_nvfp4_per_row_quant(
            x,
            q_out,
            sf_out,
            sa_out,
            m=M,
            k=K,
            in_dtype=in_dt,
            sf_layout=eff_fmt.layout,
            capturing=(_capture.depth > 0),
        )
        live_items = [("x", x), ("q_out", q_out), ("sf_out", sf_out), ("sa_out", sa_out)]
        _check_primary_if_device(live_items, fn)
        stream_ref = _pick_stream_ref(live_items)
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)

        nk_q = get_nvfp4_quant_row_per_row_kernel(
            eff_target, in_dtype=in_dt, pdl=use_pdl, cache_dir=cache_dir
        )
        if out is None:
            if _capture.depth > 0:
                raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
            code_dt = _alloc_nvfp4_code_dtype(x)
            sf_bytes = nvfp4_scale_buffer_bytes(M, K)
            with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
                q_out = alloc_like(stream_ref, (M, K // 2), dtype=code_dt)
                sf_out = alloc_like(stream_ref, (sf_bytes,), dtype="uint8")
                sa_out = alloc_like(stream_ref, (M,), dtype="float32")
                _record_foreign_stream(q_out, foreign_ext)
                _record_foreign_stream(sf_out, foreign_ext)
                _record_foreign_stream(sa_out, foreign_ext)
            out = BlockScaledTensor(
                codes=q_out,
                scales=sf_out,
                format=eff_fmt,
                logical_shape=(M, K),
                block_axis=-1,
                tensor_scale=sa_out,
                inv_tensor_scale=None,
            )

        if _capture.depth > 0:
            _capture.keep(x, q_out, sf_out, sa_out)
        launch_nvfp4_quant_row_1x16_per_row(
            x,
            q_out,
            sf_out,
            sa_out,
            m=M,
            k=K,
            in_dtype=in_dt,
            sf_layout=eff_fmt.layout,
            nk=nk_q,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
            cache_dir=cache_dir,
        )
        return out

    if qbs is not None and qbs not in ((1, 16), (16, 16)):
        raise NotImplementedError(
            f"{fn}: NVFP4 quant_block_shape={qbs} is not implemented; expected None, (1, 16), or (16, 16)"
        )
    is_weight_2d = qbs == (16, 16)

    if is_weight_2d:
        if pol.rounding != "rn_satfinite":
            raise NotImplementedError(
                f"{fn}: NVFP4 2D (16, 16) weight quantization does not support rounding={pol.rounding!r}"
            )
        if pol.transform is not None:
            raise NotImplementedError(
                f"{fn}: NVFP4 2D (16, 16) weight quantization does not support transform={pol.transform!r}"
            )
    else:
        if dual:
            raise NotImplementedError(
                f"{fn}: dual=True for NVFP4 requires QuantPolicy(quant_block_shape=(16, 16))"
            )

    if len(x.shape) != 2:
        raise ValueError(f"{fn}: NVFP4 quantization expects 2-D tensor, got {tuple(x.shape)}")
    M, K = int(x.shape[0]), int(x.shape[1])
    if not getattr(x, "is_cuda", False):
        raise TypeError(f"{fn}: x must live on CUDA")
    in_dt = dtype_name(x)
    if in_dt not in ("bfloat16", "float16", "float32"):
        raise TypeError(f"{fn}: NVFP4 expects input dtype in ('bfloat16', 'float16', 'float32'), got {in_dt!r}")

    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if is_weight_2d:
        er = True if dual else is_k_major
        ec = True if dual else (not is_k_major)
        out_r: BlockScaledTensor | None = None
        out_c: BlockScaledTensor | None = None
        w_q = w_sf = w_qt = w_sft = ts_h = inv_h = None
        if out is not None:
            if dual:
                if not isinstance(out, tuple) or len(out) != 2:
                    raise TypeError(f"{fn}: dual=True requires out=(out_row, out_col) 2-tuple or None")
                out_r, out_c = out
            elif is_k_major:
                out_r = out
            else:
                out_c = out
            if out_r is not None and not isinstance(out_r, BlockScaledTensor):
                raise TypeError(f"{fn}: {'out_row' if dual else 'out'} must be a BlockScaledTensor or None")
            if out_c is not None and not isinstance(out_c, BlockScaledTensor):
                raise TypeError(f"{fn}: {'out_col' if dual else 'out'} must be a BlockScaledTensor or None")
            ts_r = inv_r = ts_c = inv_c = None
            if out_r is not None and M >= 16 and K >= 16 and (M % 16) == 0 and (K % 16) == 0:
                w_q, w_sf, ts_r, inv_r = _check_nvfp4_out_bst(
                    out_r,
                    fmt=eff_fmt,
                    expected_logical=(M, K),
                    expected_code_shape=(M, K // 2),
                    expected_sf_bytes=nvfp4_scale_buffer_bytes(M, K),
                    expect_k_major=True,
                    arg_name="out_row" if dual else "out",
                    fn_name=fn,
                )
            if out_c is not None and M >= 16 and K >= 16 and (M % 16) == 0 and (K % 16) == 0:
                w_qt, w_sft, ts_c, inv_c = _check_nvfp4_out_bst(
                    out_c,
                    fmt=eff_fmt,
                    expected_logical=(M, K),
                    expected_code_shape=(K, M // 2),
                    expected_sf_bytes=nvfp4_scale_buffer_bytes(K, M),
                    expect_k_major=False,
                    arg_name="out_col" if dual else "out",
                    fn_name=fn,
                )
            if ts_r is not None and ts_c is not None:
                if int(ts_r.data_ptr()) != int(ts_c.data_ptr()) or int(inv_r.data_ptr()) != int(inv_c.data_ptr()):
                    raise ValueError(
                        f"{fn}: dual=True out_row and out_col must share the same (tensor_scale, inv_tensor_scale) pair"
                    )
            ts_h, inv_h = (ts_r, inv_r) if ts_r is not None else (ts_c, inv_c)

        # Validate workspace, dims, alignment, capture, device, and non-overlap BEFORE kernel fetch / alloc.
        part_buf, s_buf, ts_out, inv_out = _parse_and_validate_nvfp4_workspace(
            workspace, ts_h, inv_h, fn_name=fn
        )
        validate_nvfp4_weight_2d_quant(
            x,
            w_q,
            w_sf,
            w_qt,
            w_sft,
            s_buf,
            n=M,
            k=K,
            emit_row=er,
            emit_col=ec,
            in_dtype=in_dt,
            sf_layout=eff_fmt.layout,
            capturing=(_capture.depth > 0),
        )
        out_buf_items = [("w_q", w_q), ("w_sf", w_sf), ("w_qt", w_qt), ("w_sft", w_sft)]
        _check_nvfp4_buffer_overlaps(
            x=x,
            seed_tensor=None,
            code_scale_outs=out_buf_items,
            part_buf=part_buf,
            s_buf=s_buf,
            ts_out=ts_out,
            inv_out=inv_out,
            fn_name=fn,
        )
        if _capture.depth > 0 and (part_buf is None or s_buf is None):
            missing = "'workspace'" if part_buf is None else "'s_buf' / 'out.tensor_scale'"
            raise CaptureError(f"{fn}: {missing} must be pre-allocated during CUDA Graph capture for NVFP4")

        # Resolve ONE unified stream across ALL live inputs, pre-allocated outputs, and workspace BEFORE alloc/launch.
        stream_ref = _pick_stream_ref(
            [("x", x), *out_buf_items, ("part_buf", part_buf), ("s_buf", s_buf), ("ts", ts_out), ("inv", inv_out)]
        )
        eff_stream = resolve_stream(ref=stream_ref, stream=stream)

        # Warm/fetch kernels BEFORE allocations so capture miss raises CaptureError cleanly.
        nk_ap, nk_af = get_nvfp4_amax_kernels(
            eff_target, in_dtype=in_dt, rht_mode="none", pdl=use_pdl, cache_dir=cache_dir
        )
        nk_w2d = get_nvfp4_quant_weight_2d_kernel(
            eff_target, in_dtype=in_dt, emit_row=er, emit_col=ec, pdl=use_pdl, cache_dir=cache_dir
        )

        need_part_buf = not (
            part_buf is None
            and _capture.depth == 0
            and _supports_single_cta_amax(nk_ap)
            and nvfp4_amax_use_single_cta(
                M * K,
                rht_mode="none",
                rows=M,
                cols=K,
                in_dtype=in_dt,
                aligned_32b=((int(x.data_ptr()) & 31) == 0),
            )
        )
        part_buf, s_buf, ts_out, inv_out = _allocate_missing_nvfp4_workspace_and_sbuf(
            x,
            part_buf,
            s_buf,
            ts_out,
            inv_out,
            eff_stream=eff_stream,
            fn_name=fn,
            need_part_buf=need_part_buf,
        )
        code_dt = _alloc_nvfp4_code_dtype(x)
        if (er and out_r is None) or (ec and out_c is None):
            with _allocation_stream(x, eff_stream) as foreign_ext:
                if er and out_r is None:
                    w_q = alloc_like(x, (M, K // 2), dtype=code_dt)
                    w_sf = alloc_like(x, (nvfp4_scale_buffer_bytes(M, K),), dtype="uint8")
                    _record_foreign_stream(w_q, foreign_ext)
                    _record_foreign_stream(w_sf, foreign_ext)
                    out_r = BlockScaledTensor(
                        codes=w_q,
                        scales=w_sf,
                        format=eff_fmt,
                        logical_shape=(M, K),
                        block_axis=-1,
                        tensor_scale=ts_out,
                        inv_tensor_scale=inv_out,
                    )
                if ec and out_c is None:
                    w_qt = alloc_like(x, (K, M // 2), dtype=code_dt)
                    w_sft = alloc_like(x, (nvfp4_scale_buffer_bytes(K, M),), dtype="uint8")
                    _record_foreign_stream(w_qt, foreign_ext)
                    _record_foreign_stream(w_sft, foreign_ext)
                    out_c = BlockScaledTensor(
                        codes=w_qt,
                        scales=w_sft,
                        format=eff_fmt,
                        logical_shape=(M, K),
                        block_axis=-2,
                        tensor_scale=ts_out,
                        inv_tensor_scale=inv_out,
                    )

        if _capture.depth > 0:
            _capture.keep(ts_out, inv_out)
        launch_nvfp4_amax(
            x,
            part_buf,
            s_buf,
            rows=M,
            cols=K,
            in_dtype=in_dt,
            rht_mode="none",
            nk_part=nk_ap,
            nk_fin=nk_af,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )
        launch_nvfp4_quant_weight_2d_16x16(
            x,
            w_q,
            w_sf,
            w_qt,
            w_sft,
            s_buf,
            n=M,
            k=K,
            in_dtype=in_dt,
            emit_row=er,
            emit_col=ec,
            nk=nk_w2d,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )
        _bump_version(ts_out)
        _bump_version(inv_out)
        if dual:
            assert out_r is not None and out_c is not None
            return out_r, out_c
        res = out_r if er else out_c
        assert res is not None
        return res

    # 1x16 row or col NVFP4
    use_rht = pol.transform == "h16_rht"
    use_sr = pol.rounding == "rs_satfinite"
    rht_mode = ("row" if is_k_major else "col") if use_rht else "none"

    q_out = sf_out = ts_h = inv_h = None
    if out is not None:
        if not isinstance(out, BlockScaledTensor):
            raise TypeError(f"{fn}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
        if is_k_major:
            if M >= 1 and K >= 16 and (K % 16) == 0:
                q_out, sf_out, ts_h, inv_h = _check_nvfp4_out_bst(
                    out,
                    fmt=eff_fmt,
                    expected_logical=(M, K),
                    expected_code_shape=(M, K // 2),
                    expected_sf_bytes=nvfp4_scale_buffer_bytes(M, K),
                    expect_k_major=True,
                    arg_name="out",
                    fn_name=fn,
                )
        else:
            if M >= 16 and K >= 16 and (M % 16) == 0 and (K % 16) == 0:
                q_out, sf_out, ts_h, inv_h = _check_nvfp4_out_bst(
                    out,
                    fmt=eff_fmt,
                    expected_logical=(M, K),
                    expected_code_shape=(K, M // 2),
                    expected_sf_bytes=nvfp4_scale_buffer_bytes(K, M),
                    expect_k_major=False,
                    arg_name="out",
                    fn_name=fn,
                )

    part_buf, s_buf, ts_out, inv_out = _parse_and_validate_nvfp4_workspace(
        workspace, ts_h, inv_h, fn_name=fn
    )
    if is_k_major:
        validate_nvfp4_row_quant(
            x,
            q_out,
            sf_out,
            s_buf,
            m=M,
            k=K,
            in_dtype=in_dt,
            seed_tensor=seed_tensor,
            sf_layout=eff_fmt.layout,
            capturing=(_capture.depth > 0),
        )
    else:
        validate_nvfp4_col_quant(
            x,
            q_out,
            sf_out,
            s_buf,
            m=M,
            k=K,
            in_dtype=in_dt,
            seed_tensor=seed_tensor,
            sf_layout=eff_fmt.layout,
            capturing=(_capture.depth > 0),
        )
    out_buf_items = [("q_out", q_out), ("sf_out", sf_out)]
    _check_nvfp4_buffer_overlaps(
        x=x,
        seed_tensor=seed_tensor,
        code_scale_outs=out_buf_items,
        part_buf=part_buf,
        s_buf=s_buf,
        ts_out=ts_out,
        inv_out=inv_out,
        fn_name=fn,
    )
    if _capture.depth > 0 and (part_buf is None or s_buf is None):
        missing = "'workspace'" if part_buf is None else "'s_buf' / 'out.tensor_scale'"
        raise CaptureError(f"{fn}: {missing} must be pre-allocated during CUDA Graph capture for NVFP4")

    stream_ref = _pick_stream_ref(
        [
            ("x", x),
            *out_buf_items,
            ("part_buf", part_buf),
            ("s_buf", s_buf),
            ("ts", ts_out),
            ("inv", inv_out),
            ("seed_tensor", seed_tensor),
        ]
    )
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    nk_ap, nk_af = get_nvfp4_amax_kernels(
        eff_target, in_dtype=in_dt, rht_mode=rht_mode, pdl=use_pdl, cache_dir=cache_dir
    )
    if is_k_major:
        nk_q = get_nvfp4_quant_row_kernel(
            eff_target, in_dtype=in_dt, use_rht=use_rht, use_sr=use_sr, pdl=use_pdl, cache_dir=cache_dir
        )
    else:
        nk_q = get_nvfp4_quant_col_kernel(
            eff_target, in_dtype=in_dt, use_rht=use_rht, use_sr=use_sr, pdl=use_pdl, cache_dir=cache_dir
        )

    need_part_buf = not (
        part_buf is None
        and _capture.depth == 0
        and _supports_single_cta_amax(nk_ap)
        and nvfp4_amax_use_single_cta(
            M * K,
            rht_mode=rht_mode,
            rows=M,
            cols=K,
            in_dtype=in_dt,
            aligned_32b=((int(x.data_ptr()) & 31) == 0),
        )
    )
    part_buf, s_buf, ts_out, inv_out = _allocate_missing_nvfp4_workspace_and_sbuf(
        x,
        part_buf,
        s_buf,
        ts_out,
        inv_out,
        eff_stream=eff_stream,
        fn_name=fn,
        need_part_buf=need_part_buf,
    )
    if out is None:
        code_dt = _alloc_nvfp4_code_dtype(x)
        c_shape = (M, K // 2) if is_k_major else (K, M // 2)
        sf_bytes = nvfp4_scale_buffer_bytes(M, K) if is_k_major else nvfp4_scale_buffer_bytes(K, M)
        with _allocation_stream(x, eff_stream) as foreign_ext:
            q_out = alloc_like(x, c_shape, dtype=code_dt)
            sf_out = alloc_like(x, (sf_bytes,), dtype="uint8")
            _record_foreign_stream(q_out, foreign_ext)
            _record_foreign_stream(sf_out, foreign_ext)
        out = BlockScaledTensor(
            codes=q_out,
            scales=sf_out,
            format=eff_fmt,
            logical_shape=(M, K),
            block_axis=-1 if is_k_major else -2,
            tensor_scale=ts_out,
            inv_tensor_scale=inv_out,
        )

    if _capture.depth > 0:
        _capture.keep(ts_out, inv_out)
    launch_nvfp4_amax(
        x,
        part_buf,
        s_buf,
        rows=M,
        cols=K,
        in_dtype=in_dt,
        rht_mode=rht_mode,
        sign_mask=sign_mask,
        nk_part=nk_ap,
        nk_fin=nk_af,
        target=eff_target,
        stream=eff_stream,
        pdl=use_pdl,
    )
    if is_k_major:
        launch_nvfp4_quant_row_1x16(
            x,
            q_out,
            sf_out,
            s_buf,
            m=M,
            k=K,
            in_dtype=in_dt,
            use_rht=use_rht,
            use_sr=use_sr,
            sign_mask=sign_mask,
            seed=seed,
            seed_tensor=seed_tensor,
            nk=nk_q,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )
    else:
        launch_nvfp4_quant_col_1x16(
            x,
            q_out,
            sf_out,
            s_buf,
            m=M,
            k=K,
            in_dtype=in_dt,
            use_rht=use_rht,
            use_sr=use_sr,
            sign_mask=sign_mask,
            seed=seed,
            seed_tensor=seed_tensor,
            nk=nk_q,
            target=eff_target,
            stream=eff_stream,
            pdl=use_pdl,
        )
    _bump_version(ts_out)
    _bump_version(inv_out)
    return out


def quantize_blockscaled(
    x: Any,
    fmt: BlockScaled,
    policy: QuantPolicy | None = None,
    *,
    axis: int = -1,
    dual: bool = False,
    scale_granularity: str = "per_tensor",
    out: BlockScaledTensor | tuple[BlockScaledTensor, BlockScaledTensor] | None = None,
    workspace: Any = None,
    seed: int = 0,
    seed_tensor: Any = None,
    sign_mask: int = _NVFP4_DEFAULT_SIGN_MASK,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
) -> BlockScaledTensor | tuple[BlockScaledTensor, BlockScaledTensor]:
    """Unified guarded Layer-2 GPU quantizer across NVFP4, DeepSeek FP8 blockwise, and OCP MXFP8.

    Dispatches strictly to Layer-2 CuTe AOT kernels with zero upward imports, fail-loud
    precondition guards, and zero allocations during CUDA Graph capture when ``out`` (and
    ``workspace`` for 2-level per-tensor NVFP4) are pre-allocated.
    """
    fn = "quantize_blockscaled"
    if not isinstance(fmt, BlockScaled):
        raise TypeError(f"{fn}: fmt must be a BlockScaled instance, got {type(fmt).__name__}")
    pol = QuantPolicy() if policy is None else policy
    if not isinstance(pol, QuantPolicy):
        raise TypeError(f"{fn}: policy must be a QuantPolicy or None, got {type(policy).__name__}")
    if not isinstance(dual, bool):
        raise TypeError(f"{fn}: dual must be a bool, got {type(dual).__name__}")
    if not isinstance(scale_granularity, str) or scale_granularity not in ("per_tensor", "per_row"):
        raise ValueError(
            f"{fn}: scale_granularity must be 'per_tensor' or 'per_row', got {scale_granularity!r}"
        )
    if not hasattr(x, "shape"):
        raise TypeError(f"{fn}: x must be a CUDA tensor with a .shape attribute, got {type(x).__name__}")

    if pol.nan_policy != "propagate":
        raise NotImplementedError(
            f"{fn}: QuantPolicy.nan_policy={pol.nan_policy!r} is not implemented (only 'propagate')"
        )
    is_nvfp4_1x16 = (fmt.elem == dt.e2m1 and fmt.scale == dt.e4m3 and fmt.block_shape == (1, 16))
    if scale_granularity == "per_row" and not is_nvfp4_1x16:
        raise NotImplementedError(
            f"{fn}: scale_granularity='per_row' is only supported for NVFP4 (e2m1, e4m3, 1x16), "
            f"not {fmt.name!r}"
        )
    if fmt.layout == "sm103_8x4x4" and not is_nvfp4_1x16:
        raise NotImplementedError(
            f"{fn}: GPU quantization for layout='sm103_8x4x4' is only supported for NVFP4 (e2m1, e4m3, 1x16), "
            f"not {fmt.name!r}"
        )
    if fmt.layout not in ("cutlass_128x4", "sm103_8x4x4", "flat_2d"):
        raise ValueError(f"{fn}: unsupported BlockScaled layout {fmt.layout!r}")

    ndim = len(x.shape)
    if ndim < 2:
        raise ValueError(f"{fn}: x must have rank >= 2, got shape {tuple(x.shape)}")
    raw_axis, is_k_major = _strict_axis(axis, ndim, fn)

    # 1. MXFP4 (explicit fail-loud)
    if fmt.elem == dt.e2m1 and fmt.scale == dt.e8m0:
        raise NotImplementedError(f"{fn}: GPU quantization for MXFP4 ({fmt.name}) is not implemented")

    # 2. NVFP4 / NVFP4_RNE (and explicit fail-loud for NVFP4_MODELOPT flat_2d & nv_ceil)
    if fmt.elem == dt.e2m1 and fmt.scale == dt.e4m3 and fmt.block_shape == (1, 16):
        return _quantize_nvfp4_unified(
            x,
            fmt,
            pol,
            is_k_major=is_k_major,
            dual=dual,
            scale_granularity=scale_granularity,
            out=out,
            workspace=workspace,
            seed=seed,
            seed_tensor=seed_tensor,
            sign_mask=sign_mask,
            pdl=pdl,
            target=target,
            stream=stream,
            cache_dir=cache_dir,
        )

    # 3. DeepSeek FP8 Blockwise (1x128 & 128x128)
    if fmt.elem == dt.e4m3 and fmt.scale == dt.f32 and fmt.layout == "flat_2d" and fmt.rule == "fp32_amax":
        if fmt.rounding != "rn_satfinite":
            raise NotImplementedError(f"{fn}: FP8 blockwise rounding {fmt.rounding!r} is not supported")
        if fmt.tensor_scale is not None:
            raise ValueError(f"{fn}: FP8 blockwise does not support tensor_scale={fmt.tensor_scale}")
        if dual:
            raise NotImplementedError(f"{fn}: dual=True is not supported for {fmt.name}")
        if pol.scale_rule is not None and pol.scale_rule != "fp32_amax":
            raise ValueError(
                f"{fn}: QuantPolicy.scale_rule={pol.scale_rule!r} is incompatible with {fmt.name} ('fp32_amax')"
            )
        if pol.rounding != "rn_satfinite":
            raise NotImplementedError(f"{fn}: {fmt.name} does not support rounding={pol.rounding!r}")
        if pol.transform is not None:
            raise NotImplementedError(f"{fn}: {fmt.name} does not support transform={pol.transform!r}")
        if pol.two_level is True:
            raise NotImplementedError(f"{fn}: {fmt.name} does not support two_level=True")
        if pol.quant_block_shape is not None and pol.quant_block_shape != fmt.block_shape:
            raise ValueError(
                f"{fn}: QuantPolicy.quant_block_shape={pol.quant_block_shape} conflicts with "
                f"{fmt.name}.block_shape={fmt.block_shape}"
            )
        if fmt.block_shape not in ((1, 128), (128, 128)):
            raise NotImplementedError(f"{fn}: unsupported FP8 block_shape={fmt.block_shape} ({fmt.name})")
        if not is_k_major:
            raise NotImplementedError(f"{fn}: {fmt.name} only supports K-major axis=-1 (got axis={raw_axis})")
        eff_eps = _DEFAULT_FP8_EPS if pol.eps is None else pol.eps

        out_fp8 = out_scale = None
        if out is not None:
            if not isinstance(out, BlockScaledTensor):
                raise TypeError(f"{fn}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
            ofmt = out.format
            if (
                ofmt.elem != fmt.elem
                or ofmt.scale != fmt.scale
                or ofmt.block_shape != fmt.block_shape
                or ofmt.layout != fmt.layout
                or ofmt.rule != fmt.rule
                or ofmt.rounding != fmt.rounding
                or ofmt.tensor_scale != fmt.tensor_scale
            ):
                raise ValueError(f"{fn}: out.format ({ofmt.name}) != requested format ({fmt.name})")
            if out.logical_shape != tuple(int(v) for v in x.shape):
                raise ValueError(
                    f"{fn}: out.logical_shape {out.logical_shape} != expected {tuple(int(v) for v in x.shape)}"
                )
            if out.is_k_major != is_k_major:
                raise ValueError(f"{fn}: out.is_k_major={out.is_k_major} != expected {is_k_major}")
            out_fp8, out_scale = out.codes, out.scales

        if fmt.block_shape == (1, 128):
            q, sc = quantize_fp8_1x128(
                x,
                out_fp8=out_fp8,
                out_scale=out_scale,
                eps=eff_eps,
                target=target,
                stream=stream,
                cache_dir=cache_dir,
            )
            if out is not None:
                return out
            return BlockScaledTensor(
                codes=q,
                scales=sc,
                format=fmt,
                logical_shape=(int(x.shape[0]), int(x.shape[1])),
                block_axis=-1,
            )
        q, sc = quantize_fp8_128x128(
            x,
            out_fp8=out_fp8,
            out_scale=out_scale,
            eps=eff_eps,
            target=target,
            stream=stream,
            cache_dir=cache_dir,
        )
        if out is not None:
            return out
        return BlockScaledTensor(
            codes=q,
            scales=sc,
            format=fmt,
            logical_shape=tuple(int(v) for v in x.shape),
            block_axis=-1,
        )

    # 4. OCP MXFP8 (MX8, MX8_E5M2, MXFP8_FLAT, MX8_E5M2.flat())
    if fmt.elem in (dt.e4m3, dt.e5m2) and fmt.scale == dt.e8m0 and fmt.block_shape == (1, 32) and fmt.rule == "mx":
        if pol.scale_rule is not None and pol.scale_rule != "mx":
            raise ValueError(
                f"{fn}: QuantPolicy.scale_rule={pol.scale_rule!r} is incompatible with {fmt.name} ('mx')"
            )
        if pol.rounding != "rn_satfinite":
            raise NotImplementedError(f"{fn}: {fmt.name} does not support rounding={pol.rounding!r}")
        if pol.transform is not None:
            raise NotImplementedError(f"{fn}: {fmt.name} does not support transform={pol.transform!r}")
        if pol.two_level is True:
            raise NotImplementedError(f"{fn}: {fmt.name} does not support two_level=True")
        if pol.quant_block_shape is not None and pol.quant_block_shape != (1, 32):
            raise ValueError(
                f"{fn}: QuantPolicy.quant_block_shape={pol.quant_block_shape} conflicts with {fmt.name} (1, 32)"
            )
        if pol.eps is not None and pol.eps != 0.0:
            raise ValueError(f"{fn}: {fmt.name} requires QuantPolicy.eps to be None or 0.0, got {pol.eps!r}")

        if dual:
            out_row: BlockScaledTensor | None = None
            out_col: BlockScaledTensor | None = None
            if out is not None:
                if not isinstance(out, tuple) or len(out) != 2:
                    raise TypeError(f"{fn}: dual=True requires out=(out_row, out_col) 2-tuple or None")
                out_row, out_col = out
            return quantize_mx8_dual(
                x,
                fmt,
                out_row=out_row,
                out_col=out_col,
                pdl=pdl,
                target=target,
                stream=stream,
                cache_dir=cache_dir,
            )
        if is_k_major:
            return quantize_mx8_row(
                x, fmt, out=out, pdl=pdl, target=target, stream=stream, cache_dir=cache_dir  # type: ignore[arg-type]
            )
        return quantize_mx8_col(
            x, fmt, out=out, pdl=pdl, target=target, stream=stream, cache_dir=cache_dir  # type: ignore[arg-type]
        )

    raise NotImplementedError(
        f"{fn}: unsupported BlockScaled format {fmt.name!r} "
        f"(elem={fmt.elem.name}, scale={fmt.scale.name}, block_shape={fmt.block_shape}, "
        f"rule={fmt.rule!r}, layout={fmt.layout!r})"
    )


# ---------------------------------------------------------------------------
# 4. Lazy Factory & Spec Re-Exports (Zero Top-Level cutlass/cuda/torch/numpy)
# ---------------------------------------------------------------------------

_LAZY: dict[str, tuple[str, str]] = {
    # FP8 blockwise quantizer factories & spec builder
    "list_fp8_block_quant_aot_specs": ("._fp8_block_cute", "list_fp8_block_quant_aot_specs"),
    "make_quantize_fp8_1x128_kernel": ("._fp8_block_cute", "make_quantize_fp8_1x128_kernel"),
    "make_quantize_fp8_128x128_kernel": ("._fp8_block_cute", "make_quantize_fp8_128x128_kernel"),
    # NVFP4 quantizer & amax factories, constants, and spec builders
    "NVFP4_DEFAULT_SIGN_MASK": ("._nvfp4_cute", "NVFP4_DEFAULT_SIGN_MASK"),
    "NVFP4_E2M1_MAX": ("._nvfp4_cute", "NVFP4_E2M1_MAX"),
    "NVFP4_MIN_S_TENSOR": ("._nvfp4_cute", "NVFP4_MIN_S_TENSOR"),
    "NVFP4_SF_VEC": ("._nvfp4_cute", "NVFP4_SF_VEC"),
    "NVFP4_TENSOR_AMAX": ("._nvfp4_cute", "NVFP4_TENSOR_AMAX"),
    "NVFP4_UE4M3_MAX": ("._nvfp4_cute", "NVFP4_UE4M3_MAX"),
    "NVFP4_VALID_IN_DTYPES": ("._nvfp4_cute", "NVFP4_VALID_IN_DTYPES"),
    "NVFP4_VALID_RHT_MODES": ("._nvfp4_cute", "NVFP4_VALID_RHT_MODES"),
    "list_nvfp4_quant_aot_specs": ("._nvfp4_cute", "list_nvfp4_quant_aot_specs"),
    "list_nvfp4_quant_per_row_aot_specs": ("._nvfp4_cute", "list_nvfp4_quant_per_row_aot_specs"),
    "make_nvfp4_amax_dual_finalize": ("._nvfp4_cute", "make_nvfp4_amax_dual_finalize"),
    "make_nvfp4_amax_dual_part": ("._nvfp4_cute", "make_nvfp4_amax_dual_part"),
    "make_nvfp4_amax_finalize": ("._nvfp4_cute", "make_nvfp4_amax_finalize"),
    "make_nvfp4_amax_part": ("._nvfp4_cute", "make_nvfp4_amax_part"),
    "make_nvfp4_quant_col_1x16": ("._nvfp4_cute", "make_nvfp4_quant_col_1x16"),
    "make_nvfp4_quant_row_1x16": ("._nvfp4_cute", "make_nvfp4_quant_row_1x16"),
    "make_nvfp4_quant_row_1x16_per_row": ("._nvfp4_cute", "make_nvfp4_quant_row_1x16_per_row"),
    "make_nvfp4_quant_weight_2d_16x16": ("._nvfp4_cute", "make_nvfp4_quant_weight_2d_16x16"),
    "nvfp4_amax_dual_finalize_spec": ("._nvfp4_cute", "nvfp4_amax_dual_finalize_spec"),
    "nvfp4_amax_dual_grid": ("._nvfp4_cute", "nvfp4_amax_dual_grid"),
    "nvfp4_amax_dual_part_spec": ("._nvfp4_cute", "nvfp4_amax_dual_part_spec"),
    "nvfp4_amax_finalize_spec": ("._nvfp4_cute", "nvfp4_amax_finalize_spec"),
    "nvfp4_amax_grid_x": ("._nvfp4_cute", "nvfp4_amax_grid_x"),
    "nvfp4_amax_part_spec": ("._nvfp4_cute", "nvfp4_amax_part_spec"),
    "nvfp4_amax_use_single_cta": ("._nvfp4_cute", "nvfp4_amax_use_single_cta"),
    "nvfp4_quant_col_spec": ("._nvfp4_cute", "nvfp4_quant_col_spec"),
    "nvfp4_quant_row_per_row_spec": ("._nvfp4_cute", "nvfp4_quant_row_per_row_spec"),
    "nvfp4_quant_row_spec": ("._nvfp4_cute", "nvfp4_quant_row_spec"),
    "nvfp4_quant_weight_2d_spec": ("._nvfp4_cute", "nvfp4_quant_weight_2d_spec"),
    "nvfp4_scale_buffer_bytes": ("._nvfp4_cute", "nvfp4_scale_buffer_bytes"),
    "supports_hw_e2m1_sr": ("._nvfp4_cute", "supports_hw_e2m1_sr"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_rel, attr = target
    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


__all__ = [
    "BlockScaledTensor",
    "NVFP4_DEFAULT_SIGN_MASK",
    "NVFP4_E2M1_MAX",
    "NVFP4_MIN_S_TENSOR",
    "NVFP4_SF_VEC",
    "NVFP4_TENSOR_AMAX",
    "NVFP4_UE4M3_MAX",
    "NVFP4_VALID_IN_DTYPES",
    "NVFP4_VALID_RHT_MODES",
    "build_mx8_program",
    "clear_mx8_launcher_cache",
    "cutlass_128x4_scale_bytes",
    "get_fp8_128x128_runner",
    "get_fp8_1x128_runner",
    "get_mx8_launcher",
    "get_nvfp4_amax_dual_kernels",
    "get_nvfp4_amax_kernels",
    "get_nvfp4_quant_col_kernel",
    "get_nvfp4_quant_row_kernel",
    "get_nvfp4_quant_row_per_row_kernel",
    "get_nvfp4_quant_weight_2d_kernel",
    "launch_nvfp4_amax",
    "launch_nvfp4_amax_dual",
    "launch_nvfp4_quant_col_1x16",
    "launch_nvfp4_quant_row_1x16",
    "launch_nvfp4_quant_row_1x16_per_row",
    "launch_nvfp4_quant_weight_2d_16x16",
    "list_fp8_block_quant_aot_specs",
    "list_mx8_quant_configs",
    "list_nvfp4_quant_aot_specs",
    "list_nvfp4_quant_per_row_aot_specs",
    "make_nvfp4_amax_dual_finalize",
    "make_nvfp4_amax_dual_part",
    "make_nvfp4_amax_finalize",
    "make_nvfp4_amax_part",
    "make_nvfp4_quant_col_1x16",
    "make_nvfp4_quant_row_1x16",
    "make_nvfp4_quant_row_1x16_per_row",
    "make_nvfp4_quant_weight_2d_16x16",
    "make_quantize_fp8_128x128_kernel",
    "make_quantize_fp8_1x128_kernel",
    "nvfp4_amax_dual_finalize_spec",
    "nvfp4_amax_dual_grid",
    "nvfp4_amax_dual_part_spec",
    "nvfp4_amax_finalize_spec",
    "nvfp4_amax_grid_x",
    "nvfp4_amax_part_spec",
    "nvfp4_amax_use_single_cta",
    "nvfp4_quant_col_spec",
    "nvfp4_quant_row_per_row_spec",
    "nvfp4_quant_row_spec",
    "nvfp4_quant_weight_2d_spec",
    "nvfp4_scale_buffer_bytes",
    "quantize_blockscaled",
    "quantize_fp8_128x128",
    "quantize_fp8_1x128",
    "quantize_mx8_col",
    "quantize_mx8_dual",
    "quantize_mx8_row",
    "supports_hw_e2m1_sr",
    "validate_fp8_128x128_quant",
    "validate_fp8_1x128_quant",
    "validate_mx8_col_quant",
    "validate_mx8_dual_quant",
    "validate_mx8_row_quant",
    "validate_nvfp4_amax",
    "validate_nvfp4_col_quant",
    "validate_nvfp4_dual_amax",
    "validate_nvfp4_layout",
    "validate_nvfp4_per_row_quant",
    "validate_nvfp4_row_quant",
    "validate_nvfp4_weight_2d_quant",
    "validate_splitk_reduce_scaled",
]
