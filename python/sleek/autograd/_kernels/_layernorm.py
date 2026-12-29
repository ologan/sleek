# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) Blackwell ``[Add+]LayerNorm`` fwd, fwd+MX8, and 2-stage zero-``_dgrow`` bwd kernels."""
from __future__ import annotations

from typing import Any

from .._cute_norms_rt import (
    _CuteAotKernel,
    compile_cute_w2a_cubin,
    generate_cute_w2a_ptx,
    load_cute_w2a_kernel,
    resolve_unified_stream,
)
from ._common import (
    cached_cubin,
    dtype_name,
    resolve_target,
    supports_v8_256b,
)
from ._mx8 import validate_mx8_width
from ._reduce import get_partial_dw_reduce_kernel

_LN_FWD_MODES: dict[str, tuple[int, int, int]] = {
    "w32v4x1": (32, 1, 8),
    "w32v4x2": (32, 2, 8),
    "w32v4x3": (32, 3, 8),
    "w32v4x4": (32, 4, 8),
    "c256v4x1": (256, 1, 8),
    "c192v4x2": (192, 2, 8),
    "c256v4x2": (256, 2, 8),
    "w32v2x1": (32, 1, 4),
    "w32v2x2": (32, 2, 4),
    "w32v2x4": (32, 4, 4),
    "c256v2x1": (256, 1, 4),
    "c256v2x2": (256, 2, 4),
    "c256v2x4": (256, 4, 4),
}

_LN_BWD_MODES: dict[str, tuple[int, int, int, int]] = {
    # mode -> (lanes_per_row, n_blocks, blk_elems, max_d)
    "q8v4": (8, 1, 8, 64),
    "h16v4": (16, 1, 8, 128),
    "w32v4": (32, 1, 8, 256),
    "g64v4": (64, 1, 8, 512),
    "g96v4": (96, 1, 8, 768),
    "g128v4": (128, 1, 8, 1024),
    "c256v4x1": (256, 1, 8, 2048),
    "c256v4x2": (256, 2, 8, 4096),
    "c256v2x1": (256, 1, 4, 1024),
    "c256v2x2": (256, 2, 4, 2048),
    "c256v2x4": (256, 4, 4, 4096),
}

_LN_LOWP = ("bfloat16", "float16")
_LN_PARAM_DTYPES = ("bfloat16", "float16", "float32")
_DT_TAG = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}


def _ln_fwd_block_x(mode: str) -> int:
    """Return CTA thread count for ``fast_layernorm_fwd`` mode (192T for ``c192v4x2``, 256T else)."""
    return 192 if mode == "c192v4x2" else 256


def _ln_bwd_block_x(mode: str) -> int:
    """Return CTA thread count for ``fast_layernorm_bwd`` mode.

    Multi-group modes (``g64v4``, ``g96v4``, ``g128v4``) scale threads/CTA so 2 CTAs/SM saturate
    Blackwell SM occupancy (32-36 active warps/SM) without changing ``fast_norm_max_ctas``.
    """
    if mode == "g96v4":
        return 576
    if mode in ("g64v4", "g128v4"):
        return 512
    return 256


def layernorm_fwd_mode(d: int) -> str:
    """Select specialized warp-per-row / CTA-per-row mode for ``fast_layernorm_fwd`` (``4 <= D <= 4096, D % 4 == 0``)."""
    di = int(d)
    if di < 4 or di > 4096 or (di % 4) != 0:
        raise ValueError(f"fast LayerNorm forward requires 4 <= D <= 4096 and D % 4 == 0, got {d}")
    if (di % 8) == 0:
        if di <= 256:
            return "w32v4x1"
        if di <= 512:
            return "w32v4x2"
        if di <= 768:
            return "w32v4x3"
        if di <= 1024:
            return "w32v4x4"
        if di <= 2048:
            return "c256v4x1"
        return "c256v4x2"
    if di <= 128:
        return "w32v2x1"
    if di <= 256:
        return "w32v2x2"
    if di <= 512:
        return "w32v2x4"
    if di <= 1024:
        return "c256v2x1"
    if di <= 2048:
        return "c256v2x2"
    return "c256v2x4"


def layernorm_bwd_mode(d: int) -> str:
    """Select specialized multi-row / CTA-per-row mode for ``fast_layernorm_bwd`` (``4 <= D <= 4096, D % 4 == 0``)."""
    di = int(d)
    if di < 4 or di > 4096 or (di % 4) != 0:
        raise ValueError(f"fast LayerNorm backward requires 4 <= D <= 4096 and D % 4 == 0, got {d}")
    if (di % 8) == 0:
        if di <= 64:
            return "q8v4"
        if di <= 128:
            return "h16v4"
        if di <= 256:
            return "w32v4"
        if di <= 512:
            return "g64v4"
        if di <= 768:
            return "g96v4"
        if di <= 1024:
            return "g128v4"
        if di <= 2048:
            return "c256v4x1"
        return "c256v4x2"
    if di <= 1024:
        return "c256v2x1"
    if di <= 2048:
        return "c256v2x2"
    return "c256v2x4"


def _ln_fwd_spec(
    target: str,
    fused_add: bool,
    dt_x: str,
    dt_w: str,
    dt_b: str | None,
    save_stats: bool,
    mode: str,
) -> tuple[dict[str, Any], str, int]:
    if dt_x not in _LN_LOWP:
        raise ValueError(f"Unsupported activation dtype for fast LayerNorm forward: {dt_x!r}")
    if dt_w not in _LN_PARAM_DTYPES:
        raise ValueError(f"Unsupported weight dtype for fast LayerNorm forward: {dt_w!r}")
    if dt_b is not None and dt_b not in _LN_PARAM_DTYPES:
        raise ValueError(f"Unsupported bias dtype for fast LayerNorm forward: {dt_b!r}")
    if mode not in _LN_FWD_MODES:
        raise ValueError(f"Unsupported LayerNorm forward mode {mode!r}; expected one of {sorted(_LN_FWD_MODES)}")
    lpr, n_blk, be = _LN_FWD_MODES[mode]
    bx = _ln_fwd_block_x(mode)
    use_v8 = supports_v8_256b(target)
    do_add = bool(fused_add)
    do_st = bool(save_stats)
    eff_dt_b = None if dt_b is None else str(dt_b)
    b_tag = "" if eff_dt_b is None else f"_b{_DT_TAG[eff_dt_b]}"
    max_regs = 64 if str(target).strip().lower().startswith("sm_107") else 48
    name = (
        f"w2a_{'add_' if do_add else ''}layernorm_fwd_{mode}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}"
        f"{b_tag}{'_st' if do_st else ''}{'_v8' if use_v8 else ''}"
    )
    return {
        "norm_kind": "ln",
        "fused_add": do_add,
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "dt_b": eff_dt_b,
        "save_stats": do_st,
        "lanes_per_row": lpr,
        "n_blocks": n_blk,
        "blk_elems": be,
        "use_v8": use_v8,
        "unit_offset": False,
        "bx": bx,
    }, name, max_regs


def _ln_fwd_mx8_spec(
    target: str,
    d: int,
    fused_add: bool,
    pdl: bool,
    dt_w: str,
    dt_b: str | None,
    save_stats: bool,
) -> tuple[dict[str, Any], str, int]:
    di = validate_mx8_width(d, kernel_name="generate_layernorm_fwd_mx8_ptx")
    if dt_w not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported weight dtype for LayerNorm-MX8 forward: {dt_w!r}")
    if dt_b is not None and dt_b not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported bias dtype for LayerNorm-MX8 forward: {dt_b!r}")
    use_v8 = supports_v8_256b(target)
    do_add = bool(fused_add)
    single_pass = di <= 768
    use_pdl = bool(pdl)
    do_st = bool(save_stats)
    eff_dt_b = None if dt_b is None else str(dt_b)
    b_tag = "" if eff_dt_b is None else f"_b{_DT_TAG[eff_dt_b]}"
    name = (
        f"w2a_{'add_' if do_add else ''}layernorm_mx8_d{di}_{_DT_TAG[dt_w]}{b_tag}"
        f"{'_st' if do_st else ''}{'_pdl' if use_pdl else ''}{'_v8' if use_v8 else ''}"
        f"{'_sp' if single_pass else '_mp'}"
    )
    return {
        "norm_kind": "ln",
        "d": di,
        "fused_add": do_add,
        "pdl": use_pdl,
        "dt_w": str(dt_w),
        "dt_b": eff_dt_b,
        "save_stats": do_st,
        "unit_offset": False,
        "use_v8": use_v8,
        "single_pass": single_pass,
    }, name, 64


def _ln_bwd_spec(
    target: str,
    with_dh_in: bool,
    dt_x: str,
    dt_w: str,
    two_dx_out: bool,
    need_dw: bool,
    need_db: bool,
    mode: str,
    dt_grad: str,
    dt_dx: str | None,
) -> tuple[dict[str, Any], str, int | None, int]:
    eff_dt_dx = dt_grad if dt_dx is None else str(dt_dx)
    if dt_x not in _LN_LOWP:
        raise ValueError(f"Unsupported activation dtype for fast LayerNorm backward: {dt_x!r}")
    if dt_w not in _LN_PARAM_DTYPES:
        raise ValueError(f"Unsupported weight dtype for fast LayerNorm backward: {dt_w!r}")
    if dt_grad not in _LN_PARAM_DTYPES:
        raise ValueError(f"Unsupported gradient dtype for fast LayerNorm backward: {dt_grad!r}")
    if eff_dt_dx not in _LN_PARAM_DTYPES:
        raise ValueError(f"Unsupported dx dtype for fast LayerNorm backward: {eff_dt_dx!r}")
    if mode not in _LN_BWD_MODES:
        raise ValueError(f"Unsupported LayerNorm backward mode {mode!r}; expected one of {sorted(_LN_BWD_MODES)}")
    lpr, n_blk, be, md = _LN_BWD_MODES[mode]
    bx = _ln_bwd_block_x(mode)
    use_v8 = supports_v8_256b(target)
    dhi = bool(with_dh_in)
    two_out = bool(two_dx_out)
    ndw = bool(need_dw)
    ndb = bool(need_db)
    is_sm107 = str(target).strip().lower().startswith("sm_107")
    need_f32_off = (dt_grad == "float32") or (eff_dt_dx == "float32")
    if mode == "c256v4x2":
        max_regs: int | None = None
    elif mode == "g96v4" and not need_f32_off:
        max_regs = 56
    else:
        max_regs = 64
    min_ctas = 2 if (bx >= 512 and not is_sm107 and not (mode == "g96v4" and need_f32_off)) else 0
    name = (
        f"w2a_{'add_' if dhi else ''}layernorm_bwd_{mode}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}_"
        f"{_DT_TAG[dt_grad]}_{_DT_TAG[eff_dt_dx]}_{'2out' if two_out else '1out'}"
        f"{'_dw' if ndw else ''}{'_db' if ndb else ''}{'_v8' if use_v8 else ''}"
    )
    return {
        "norm_kind": "ln",
        "with_dh_in": dhi,
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "two_dx_out": two_out,
        "need_dw": ndw,
        "need_db": ndb,
        "lanes_per_row": lpr,
        "n_blocks": n_blk,
        "blk_elems": be,
        "max_d": md,
        "bx": bx,
        "dt_grad": str(dt_grad),
        "dt_dx": eff_dt_dx,
        "use_v8": use_v8,
        "unit_offset": False,
        "min_blocks_per_mp": min_ctas,
    }, name, max_regs, bx


# ---------------------------------------------------------------------------
# Public PTX generation shims (CuTe-DSL backed)
# ---------------------------------------------------------------------------


def generate_layernorm_fwd_ptx(
    *,
    target: str,
    fused_add: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
    mode: str = "w32v4x3",
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized ``[Add+]LayerNorm`` forward."""
    kw, name, max_regs = _ln_fwd_spec(str(target), fused_add, dt_x, dt_w, dt_b, save_stats, mode)
    return generate_cute_w2a_ptx(
        "norms", "make_norm_fwd", factory_kwargs=kw, target=str(target), name=name, max_regs=max_regs
    )


def generate_layernorm_fwd_mx8_ptx(
    target: str,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused ``[Add+]LayerNorm -> BF16 + Row-MX8`` forward."""
    kw, name, max_regs = _ln_fwd_mx8_spec(str(target), d, fused_add, pdl, dt_w, dt_b, save_stats)
    return generate_cute_w2a_ptx(
        "norms", "make_norm_fwd_mx8", factory_kwargs=kw, target=str(target), name=name, max_regs=max_regs
    )


def generate_layernorm_bwd_fused_ptx(
    *,
    target: str,
    with_dh_in: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    need_dw: bool = True,
    need_db: bool = True,
    mode: str = "g128v4",
    dt_grad: str = "bfloat16",
    dt_dx: str | None = None,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for persistent-CTA ``[Add+]LayerNorm`` backward."""
    kw, name, max_regs, _bx = _ln_bwd_spec(
        str(target), with_dh_in, dt_x, dt_w, two_dx_out, need_dw, need_db, mode, dt_grad, dt_dx
    )
    return generate_cute_w2a_ptx(
        "norms", "make_norm_bwd", factory_kwargs=kw, target=str(target), name=name, max_regs=max_regs
    )


# ---------------------------------------------------------------------------
# Cubin compilation caches (CuTe-DSL AOT backed)
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=512)
def compile_layernorm_fwd_cubin(
    target: str,
    *,
    fused_add: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
    mode: str = "w32v4x3",
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name, max_regs = _ln_fwd_spec(str(target), fused_add, dt_x, dt_w, dt_b, save_stats, mode)
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=256)
def compile_layernorm_fwd_mx8_cubin(
    target: str,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name, max_regs = _ln_fwd_mx8_spec(str(target), d, fused_add, pdl, dt_w, dt_b, save_stats)
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=1024)
def compile_layernorm_bwd_fused_cubin(
    target: str,
    *,
    with_dh_in: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    need_dw: bool = True,
    need_db: bool = True,
    mode: str = "g128v4",
    allow_spill: bool = False,
    dt_grad: str = "bfloat16",
    dt_dx: str | None = None,
    lint: bool = True,
):
    del lint
    kw, name, max_regs, _bx = _ln_bwd_spec(
        str(target), with_dh_in, dt_x, dt_w, two_dx_out, need_dw, need_db, mode, dt_grad, dt_dx
    )
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
    )


# ---------------------------------------------------------------------------
# Cached Layer-2 CuTe AOT kernel loaders & zero-alloc TLS C-ABI launchers
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=512)
def _get_ln_fwd_cached(
    target: str,
    fused_add: bool,
    dt_x: str,
    dt_w: str,
    dt_b: str | None,
    save_stats: bool,
    eff_mode: str,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs = _ln_fwd_spec(target, fused_add, dt_x, dt_w, dt_b, save_stats, eff_mode)
    return load_cute_w2a_kernel(
        "norms",
        "make_norm_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=True,
        max_regs=max_regs,
        allow_spill=allow_spill,
        grid_dims=1,
        attrs={"_sleek_mode": eff_mode},
    )


def get_fast_layernorm_fwd_kernel(
    target: str | None,
    *,
    fused_add: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
    d: int | None = None,
    mode: str | None = None,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    eff_mode = layernorm_fwd_mode(d) if (mode is None and d is not None) else ("w32v4x3" if mode is None else str(mode))
    return _get_ln_fwd_cached(
        tgt,
        bool(fused_add),
        str(dt_x),
        str(dt_w),
        (None if dt_b is None else str(dt_b)),
        bool(save_stats),
        eff_mode,
        bool(allow_spill),
    )


@cached_cubin(maxsize=256)
def _get_ln_fwd_mx8_cached(
    target: str,
    d: int,
    fused_add: bool,
    pdl: bool,
    dt_w: str,
    dt_b: str | None,
    save_stats: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs = _ln_fwd_mx8_spec(target, d, fused_add, pdl, dt_w, dt_b, save_stats)
    return load_cute_w2a_kernel(
        "norms",
        "make_norm_fwd_mx8",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=max_regs,
        allow_spill=allow_spill,
        grid_dims=1,
    )


def get_fast_layernorm_fwd_mx8_kernel(
    target: str | None,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    dt_b: str | None = "bfloat16",
    save_stats: bool = True,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    return _get_ln_fwd_mx8_cached(
        tgt,
        int(d),
        bool(fused_add),
        bool(pdl),
        str(dt_w),
        (None if dt_b is None else str(dt_b)),
        bool(save_stats),
        bool(allow_spill),
    )


@cached_cubin(maxsize=1024)
def _get_ln_bwd_cached(
    target: str,
    with_dh_in: bool,
    dt_x: str,
    dt_w: str,
    two_dx_out: bool,
    need_dw: bool,
    need_db: bool,
    eff_mode: str,
    dt_grad: str,
    eff_dt_dx: str,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs, bx = _ln_bwd_spec(
        target, with_dh_in, dt_x, dt_w, two_dx_out, need_dw, need_db, eff_mode, dt_grad, eff_dt_dx
    )
    return load_cute_w2a_kernel(
        "norms",
        "make_norm_bwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=True,
        max_regs=max_regs,
        allow_spill=allow_spill,
        grid_dims=1,
        attrs={"_sleek_bx": bx},
    )


def get_fast_layernorm_bwd_kernels(
    target: str | None,
    *,
    with_dh_in: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    need_dw: bool = True,
    need_db: bool = True,
    d: int | None = None,
    mode: str | None = None,
    allow_spill: bool = False,
    dt_dw: str | None = None,
    dt_db: str | None = None,
    dt_grad: str = "bfloat16",
    dt_dx: str | None = None,
) -> tuple[Any, Any | None, Any | None]:
    tgt = str(resolve_target(target))
    eff_mode = layernorm_bwd_mode(d) if (mode is None and d is not None) else ("g128v4" if mode is None else str(mode))
    eff_dt_dx = str(dt_grad) if dt_dx is None else str(dt_dx)
    nk_bwd = _get_ln_bwd_cached(
        tgt,
        bool(with_dh_in),
        str(dt_x),
        str(dt_w),
        bool(two_dx_out),
        bool(need_dw),
        bool(need_db),
        eff_mode,
        str(dt_grad),
        eff_dt_dx,
        bool(allow_spill),
    )
    nk_red_w = None
    if need_dw:
        eff_dw = str(dt_w if dt_dw is None else dt_dw)
        nk_red_w = get_partial_dw_reduce_kernel(tgt, eff_dw, allow_spill=bool(allow_spill))
    nk_red_b = None
    if need_db:
        eff_db = str(dt_w if dt_db is None else dt_db)
        nk_red_b = get_partial_dw_reduce_kernel(tgt, eff_db, allow_spill=bool(allow_spill))
    return nk_bwd, nk_red_w, nk_red_b


def launch_fast_layernorm_fwd(
    nk_fwd: Any,
    x: Any,
    w: Any,
    y: Any,
    *,
    m: int,
    d: int,
    eps: float = 1e-5,
    res: Any | None = None,
    h: Any | None = None,
    b: Any | None = None,
    mean: Any | None = None,
    rstd: Any | None = None,
    mode: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``[Add+]LayerNorm`` forward kernel (zero-PyTorch, PDL, graph-safe)."""
    mi, di = int(m), int(d)
    if mi <= 0 or di <= 0:
        return
    eff_stream = resolve_unified_stream(x, res, w, b, y, h, mean, rstd, stream=stream)
    eff_mode: str | None = str(mode) if mode is not None else getattr(nk_fwd, "_sleek_mode", None)
    if eff_mode is None:
        eff_mode = layernorm_fwd_mode(di)
    bx = _ln_fwd_block_x(eff_mode)
    rows_per_cta = bx // _LN_FWD_MODES[eff_mode][0]
    gx = (mi + rows_per_cta - 1) // rows_per_cta
    inv_d = 1.0 / float(di)
    eps_f = float(eps)
    if isinstance(nk_fwd, _CuteAotKernel):
        ptrs: list[int] = [int(x.data_ptr())]
        if res is not None:
            ptrs.append(int(res.data_ptr()))
        ptrs.append(int(w.data_ptr()))
        if b is not None:
            ptrs.append(int(b.data_ptr()))
        ptrs.append(int(y.data_ptr()))
        if h is not None:
            ptrs.append(int(h.data_ptr()))
        if mean is not None and rstd is not None:
            ptrs.extend([int(mean.data_ptr()), int(rstd.data_ptr())])
        nk_fwd.call(
            *ptrs,
            mi,
            di,
            inv_d,
            eps_f,
            gx,
            stream=eff_stream,
            ref=None,
            keep_tensors=(x, res, w, b, y, h, mean, rstd),
        )
    else:
        args: list[Any] = [x]
        if res is not None:
            args.append(res)
        args.append(w)
        if b is not None:
            args.append(b)
        args.append(y)
        if h is not None:
            args.append(h)
        if mean is not None and rstd is not None:
            args.extend([mean, rstd])
        args.extend([("u32", mi), ("u32", di), ("f32", inv_d), ("f32", eps_f)])
        nk_fwd.launch((gx, 1, 1), (bx, 1, 1), args, stream=eff_stream, pdl=bool(pdl))


def launch_fast_layernorm_fwd_mx8(
    x: Any,
    w: Any,
    y_bf16: Any,
    y_qr_u8: Any,
    y_sr_u8: Any,
    *,
    m: int | None = None,
    d: int | None = None,
    eps: float = 1e-5,
    res: Any | None = None,
    h_bf16: Any | None = None,
    b: Any | None = None,
    mean: Any | None = None,
    rstd: Any | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``[Add+]LayerNorm -> BF16 + Row-MX8 (E4M3 + UE8M0 128x4)`` kernel (zero-PyTorch, PDL, graph-safe)."""
    eff_m = int(x.shape[0]) if m is None else int(m)
    eff_d = int(x.shape[1]) if d is None else int(d)
    if eff_m <= 0 or eff_d <= 0:
        return
    if (res is None) != (h_bf16 is None):
        raise ValueError("launch_fast_layernorm_fwd_mx8 requires both `res` and `h_bf16` when fused_add is enabled")
    if (mean is None) != (rstd is None):
        raise ValueError("launch_fast_layernorm_fwd_mx8 requires both `mean` and `rstd` when save_stats is enabled")
    fused_add = res is not None
    save_stats = mean is not None
    if nk is None:
        nk = get_fast_layernorm_fwd_mx8_kernel(
            target,
            eff_d,
            fused_add=fused_add,
            pdl=bool(pdl),
            dt_w=dtype_name(w),
            dt_b=(None if b is None else dtype_name(b)),
            save_stats=save_stats,
        )
    eff_stream = resolve_unified_stream(x, res, w, b, y_bf16, h_bf16, y_qr_u8, y_sr_u8, mean, rstd, stream=stream)
    gx = ((eff_m + 127) // 128) * 16
    eps_f = float(eps)
    if isinstance(nk, _CuteAotKernel):
        ptrs: list[int] = [int(x.data_ptr())]
        if fused_add:
            ptrs.append(int(res.data_ptr()))
        ptrs.append(int(w.data_ptr()))
        if b is not None:
            ptrs.append(int(b.data_ptr()))
        ptrs.append(int(y_bf16.data_ptr()))
        if fused_add:
            ptrs.append(int(h_bf16.data_ptr()))
        ptrs.extend([int(y_qr_u8.data_ptr()), int(y_sr_u8.data_ptr())])
        if save_stats:
            ptrs.extend([int(mean.data_ptr()), int(rstd.data_ptr())])
        nk.call(
            *ptrs,
            eff_m,
            eps_f,
            gx,
            stream=eff_stream,
            ref=None,
            keep_tensors=(x, res, w, b, y_bf16, h_bf16, y_qr_u8, y_sr_u8, mean, rstd),
        )
    else:
        args: list[Any] = [x]
        if fused_add:
            args.append(res)
        args.append(w)
        if b is not None:
            args.append(b)
        args.append(y_bf16)
        if fused_add:
            args.append(h_bf16)
        args.extend([y_qr_u8, y_sr_u8])
        if save_stats:
            args.extend([mean, rstd])
        args.extend([("u32", eff_m), ("f32", eps_f)])
        nk.launch((gx, 1, 1), (256, 1, 1), args, stream=eff_stream, pdl=bool(pdl))


def launch_fast_layernorm_bwd(
    nk_bwd: Any,
    nk_red_w: Any | None,
    nk_red_b: Any | None,
    h: Any,
    w: Any,
    dy: Any,
    mean: Any,
    rstd: Any,
    dx: Any,
    *,
    m: int,
    d: int,
    gx: int,
    dh_in: Any | None = None,
    dres: Any | None = None,
    dw_part: Any | None = None,
    dw: Any | None = None,
    db_part: Any | None = None,
    db: Any | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``[Add+]LayerNorm`` backward + deterministic ``dw_part``/``db_part`` reduction (0 ``_dgrow``, PDL)."""
    mi, di, gxi = int(m), int(d), int(gx)
    if di <= 0:
        return
    eff_stream = resolve_unified_stream(h, w, dy, dh_in, mean, rstd, dx, dres, dw_part, dw, db_part, db, stream=stream)
    eff_gx = 0
    if mi > 0:
        if gxi <= 0:
            raise ValueError(f"launch_fast_layernorm_bwd requires gx > 0 when m > 0, got gx={gxi}")
        eff_gx = gxi
        inv_d = 1.0 / float(di)
        if isinstance(nk_bwd, _CuteAotKernel):
            ptrs: list[int] = [int(h.data_ptr()), int(w.data_ptr()), int(dy.data_ptr())]
            if dh_in is not None:
                ptrs.append(int(dh_in.data_ptr()))
            ptrs.extend([int(mean.data_ptr()), int(rstd.data_ptr()), int(dx.data_ptr())])
            if dres is not None:
                ptrs.append(int(dres.data_ptr()))
            if dw_part is not None:
                ptrs.append(int(dw_part.data_ptr()))
            if db_part is not None:
                ptrs.append(int(db_part.data_ptr()))
            nk_bwd.call(
                *ptrs,
                mi,
                di,
                eff_gx,
                inv_d,
                eff_gx,
                stream=eff_stream,
                ref=None,
                keep_tensors=(h, w, dy, dh_in, mean, rstd, dx, dres, dw_part, db_part),
            )
        else:
            bwd_args: list[Any] = [h, w, dy]
            if dh_in is not None:
                bwd_args.append(dh_in)
            bwd_args.extend([mean, rstd, dx])
            if dres is not None:
                bwd_args.append(dres)
            if dw_part is not None:
                bwd_args.append(dw_part)
            if db_part is not None:
                bwd_args.append(db_part)
            bwd_args.extend([("u32", mi), ("u32", di), ("u32", eff_gx), ("f32", inv_d)])
            bx = int(getattr(nk_bwd, "_sleek_bx", None) or 256)
            nk_bwd.launch((eff_gx, 1, 1), (bx, 1, 1), bwd_args, stream=eff_stream, pdl=bool(pdl))

    red_gx = (di + 255) // 256
    if nk_red_w is not None and dw is not None and (dw_part is not None or mi <= 0):
        if isinstance(nk_red_w, _CuteAotKernel):
            nk_red_w.call(
                int(dw_part.data_ptr()) if dw_part is not None else 0,
                int(dw.data_ptr()),
                eff_gx,
                di,
                red_gx,
                stream=eff_stream,
                ref=None,
                keep_tensors=(dw_part, dw),
            )
        elif dw_part is not None:
            nk_red_w.launch(
                (red_gx, 1, 1),
                (256, 1, 1),
                [dw_part, dw, ("u32", eff_gx), ("u32", di)],
                stream=eff_stream,
                pdl=bool(pdl),
            )
    if nk_red_b is not None and db is not None and (db_part is not None or mi <= 0):
        if isinstance(nk_red_b, _CuteAotKernel):
            nk_red_b.call(
                int(db_part.data_ptr()) if db_part is not None else 0,
                int(db.data_ptr()),
                eff_gx,
                di,
                red_gx,
                stream=eff_stream,
                ref=None,
                keep_tensors=(db_part, db),
            )
        elif db_part is not None:
            nk_red_b.launch(
                (red_gx, 1, 1),
                (256, 1, 1),
                [db_part, db, ("u32", eff_gx), ("u32", di)],
                stream=eff_stream,
                pdl=bool(pdl),
            )


__all__ = [
    "_LN_BWD_MODES",
    "_LN_FWD_MODES",
    "_ln_bwd_block_x",
    "compile_layernorm_bwd_fused_cubin",
    "compile_layernorm_fwd_cubin",
    "compile_layernorm_fwd_mx8_cubin",
    "generate_layernorm_bwd_fused_ptx",
    "generate_layernorm_fwd_mx8_ptx",
    "generate_layernorm_fwd_ptx",
    "get_fast_layernorm_bwd_kernels",
    "get_fast_layernorm_fwd_kernel",
    "get_fast_layernorm_fwd_mx8_kernel",
    "launch_fast_layernorm_bwd",
    "launch_fast_layernorm_fwd",
    "launch_fast_layernorm_fwd_mx8",
    "layernorm_bwd_mode",
    "layernorm_fwd_mode",
]
