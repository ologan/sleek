# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) Blackwell ``[Add+]RMSNorm`` fwd, fwd+MX8, and R110-parity bwd kernels.

Provides:
- Legacy 256-thread int modes (``norm_bwd_v4_chunks``, ``norm_fwd_mode`` incl. ``w32v4x3``/``w32v4x4`` up to ``D=1024``)
- R110 LayerNorm-parity string modes (``rmsnorm_fwd_mode``, ``rmsnorm_bwd_mode`` incl. 256-bit ``L2::256B.v8`` on
  ``sm_10x``, multi-group ``g64v4``/``g96v4``/``g128v4`` with per-group named barriers, ``need_dw=False``, and mixed
  ``dt_grad`` / ``dt_dx``)
- Fused ``[Add+]RMSNorm -> BF16 + Row-MX8`` supporting arbitrary ``D >= 32, D % 32 == 0`` (incl. ``D > 4096``).
"""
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
from ._rmsnorm_gated import (
    compile_rms_norm_gated_bwd_cubin,
    compile_rms_norm_gated_fwd_cubin,
    generate_rms_norm_gated_bwd_ptx,
    generate_rms_norm_gated_fwd_ptx,
    get_rms_norm_gated_bwd_kernels,
    get_rms_norm_gated_fwd_kernel,
    launch_rms_norm_gated_bwd,
    launch_rms_norm_gated_fwd,
    rms_norm_gated_bwd_mode,
    rms_norm_gated_fwd_mode,
)

# Specialized multi-row-per-CTA legacy int mode table (256T/CTA):
#   mode -> (lanes_per_row, vec_elems, use_v4_128b, max_d, tag)
_MULTIROW_MODES: dict[int, tuple[int, int, bool, int, str]] = {
    64: (8, 8, True, 64, "q8v4"),
    60: (16, 4, False, 64, "h16v2"),
    128: (16, 8, True, 128, "h16v4"),
    124: (32, 4, False, 128, "w32v2"),
    256: (32, 8, True, 256, "w32v4"),
    252: (32, 8, False, 256, "w32v2x2"),
    512: (64, 8, True, 512, "g64v4"),
    508: (128, 4, False, 512, "g128v2"),
}

# Forward-specific multi-row int modes: D <= 1024 (% 8 == 0) fits in 1 warp/row (0 bar.sync, 0 SMEM).
_FWD_MULTIROW_MODES: dict[int, tuple[int, int, bool, int, str]] = {
    64: (8, 8, True, 64, "q8v4"),
    60: (16, 4, False, 64, "h16v2"),
    128: (16, 8, True, 128, "h16v4"),
    124: (32, 4, False, 128, "w32v2"),
    256: (32, 8, True, 256, "w32v4"),
    252: (32, 8, False, 256, "w32v2x2"),
    512: (32, 16, True, 512, "w32v4x2"),
    508: (128, 4, False, 512, "g128v2"),
    768: (32, 24, True, 768, "w32v4x3"),
    1024: (32, 32, True, 1024, "w32v4x4"),
}

# R110 LayerNorm-parity string forward modes: mode -> (lanes_per_row, n_blocks, blk_elems)
_RMS_FWD_MODES: dict[str, tuple[int, int, int]] = {
    "q8v4": (8, 1, 8),
    "h16v4": (16, 1, 8),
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

# R110 LayerNorm-parity string backward modes: mode -> (lanes_per_row, n_blocks, blk_elems, max_d)
_RMS_BWD_MODES: dict[str, tuple[int, int, int, int]] = {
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

_RMS_LOWP = ("bfloat16", "float16")
_RMS_PARAM_DTYPES = ("bfloat16", "float16", "float32")
_DT_TAG = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}
_LEGACY_BWD_48REG_MODES = frozenset((60, 64, 124, 128, 252, 256, 508, 512, 1, 2))


def _rms_fwd_block_x(mode: int | str) -> int:
    """Return CTA thread count for an RMSNorm forward mode (192T for ``c192v4x2``, 256T else)."""
    return 192 if mode == "c192v4x2" else 256


def _rms_bwd_block_x(mode: int | str) -> int:
    """Return CTA thread count for an RMSNorm backward mode (288T for ``g96v4``, 512T for ``g64v4``/``g128v4``, 256T else)."""
    if mode == "g96v4":
        return 288
    if mode in ("g64v4", "g128v4"):
        return 512
    return 256


def norm_bwd_v4_chunks(d: int) -> int:
    """Return specialized legacy 256-thread mode / chunk count for single-pass RMSNorm backward (``1 <= D <= 4096``)."""
    di = int(d)
    if di <= 0 or di > 4096:
        raise ValueError(f"fast single-pass RMSNorm backward supports 1 <= D <= 4096, got {d}")
    aligned8 = (di % 8) == 0
    if di <= 64:
        return 64 if aligned8 else 60
    if di <= 128:
        return 128 if aligned8 else 124
    if di <= 256:
        return 256 if aligned8 else 252
    if di <= 512:
        return 512 if aligned8 else 508
    if di <= 1024:
        return 1
    if di <= 2048:
        return 2
    return 4


def norm_fwd_mode(d: int) -> int:
    """Return specialized 256-thread mode for single-pass RMSNorm / Add+RMSNorm forward (warp-per-row up to ``D=1024``)."""
    di = int(d)
    if di <= 0 or di > 4096:
        raise ValueError(f"fast single-pass RMSNorm forward supports 1 <= D <= 4096, got {d}")
    aligned8 = (di % 8) == 0
    if di <= 64:
        return 64 if aligned8 else 60
    if di <= 128:
        return 128 if aligned8 else 124
    if di <= 256:
        return 256 if aligned8 else 252
    if di <= 512:
        return 512 if aligned8 else 508
    if aligned8 and di <= 768:
        return 768
    if aligned8 and di <= 1024:
        return 1024
    if di <= 1024:
        return 1
    if di <= 2048:
        return 2
    return 4


def rmsnorm_fwd_mode(d: int) -> str:
    """Select specialized R110 string mode for ``fast_rmsnorm_fwd`` (``4 <= D <= 4096, D % 4 == 0``)."""
    di = int(d)
    if di < 4 or di > 4096 or (di % 4) != 0:
        raise ValueError(f"fast RMSNorm forward requires 4 <= D <= 4096 and D % 4 == 0, got {d}")
    if (di % 8) == 0:
        if di <= 64:
            return "q8v4"
        if di <= 128:
            return "h16v4"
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
        if di <= 3072:
            return "c192v4x2"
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


def rmsnorm_bwd_mode(d: int) -> str:
    """Select specialized R110 multi-row / multi-group mode for ``fast_rmsnorm_bwd`` (``4 <= D <= 4096, D % 4 == 0``)."""
    di = int(d)
    if di < 4 or di > 4096 or (di % 4) != 0:
        raise ValueError(f"fast RMSNorm backward requires 4 <= D <= 4096 and D % 4 == 0, got {d}")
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


def _resolve_rms_fwd_cfg(mode: int | str) -> tuple[int, int, int, str]:
    """Return ``(lanes_per_row, n_blocks, blk_elems, tag)`` for an int or string RMSNorm forward mode."""
    if isinstance(mode, str):
        if mode not in _RMS_FWD_MODES:
            raise ValueError(f"Unsupported RMSNorm forward mode {mode!r}; expected one of {sorted(_RMS_FWD_MODES)}")
        lanes_per_row, n_blocks, blk_elems = _RMS_FWD_MODES[mode]
        return lanes_per_row, n_blocks, blk_elems, mode
    if mode in _FWD_MULTIROW_MODES:
        lanes_per_row, vec_elems, use_v4_128b, _max_d, tag = _FWD_MULTIROW_MODES[mode]
        blk_elems = 8 if use_v4_128b else 4
        n_blocks = vec_elems // blk_elems
        return lanes_per_row, n_blocks, blk_elems, tag
    if mode in (1, 2, 4):
        return 256, mode, 4, f"c{mode}"
    raise ValueError(
        f"mode must be in (1, 2, 4), {sorted(_FWD_MULTIROW_MODES)}, or {sorted(_RMS_FWD_MODES)}, got {mode!r}"
    )


def _resolve_rms_bwd_cfg(mode: int | str) -> tuple[int, int, int, int, int, str]:
    """Return ``(lanes_per_row, n_blocks, blk_elems, max_d, bx, tag)`` for an int or string RMSNorm backward mode."""
    if isinstance(mode, str):
        if mode not in _RMS_BWD_MODES:
            raise ValueError(f"Unsupported RMSNorm backward mode {mode!r}; expected one of {sorted(_RMS_BWD_MODES)}")
        lpr, n_blk, be, md = _RMS_BWD_MODES[mode]
        return lpr, n_blk, be, md, _rms_bwd_block_x(mode), mode
    if mode in _MULTIROW_MODES:
        lpr, vec_elems, use_v4_128b, md, tag = _MULTIROW_MODES[mode]
        be = 8 if use_v4_128b else 4
        n_blk = vec_elems // be
        return lpr, n_blk, be, md, 256, f"mr{mode}_{tag}"
    if mode in (1, 2, 4):
        return 256, mode, 4, 1024 * mode, 256, f"c{mode}"
    raise ValueError(
        f"n_v4_chunks/mode must be in (1, 2, 4), {sorted(_MULTIROW_MODES)}, or {sorted(_RMS_BWD_MODES)}, got {mode!r}"
    )


def _rms_fwd_spec(
    target: str,
    with_residual: bool,
    dt_x: str,
    dt_w: str,
    save_rstd: bool,
    mode: int | str,
    unit_offset: bool,
) -> tuple[dict[str, Any], str, int]:
    if dt_x not in _RMS_LOWP:
        raise ValueError(f"Unsupported activation dtype for fast RMSNorm forward: {dt_x!r}")
    if dt_w not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported weight dtype for fast RMSNorm forward: {dt_w!r}")
    lpr, n_blk, be, tag = _resolve_rms_fwd_cfg(mode)
    bx = _rms_fwd_block_x(mode)
    use_v8 = supports_v8_256b(target)
    do_add = bool(with_residual)
    do_rs = bool(save_rstd)
    uo = bool(unit_offset)
    max_regs = 64 if str(target).strip().lower().startswith("sm_107") else 48
    name = (
        f"w2a_{'add_' if do_add else ''}rmsnorm_fwd_{tag}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}"
        f"{'_rs' if do_rs else ''}{'_uo1' if uo else ''}{'_v8' if use_v8 else ''}"
    )
    return {
        "norm_kind": "rms",
        "fused_add": do_add,
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "dt_b": None,
        "save_stats": do_rs,
        "lanes_per_row": lpr,
        "n_blocks": n_blk,
        "blk_elems": be,
        "use_v8": use_v8,
        "unit_offset": uo,
        "bx": bx,
    }, name, max_regs


def _rms_fwd_mx8_spec(
    target: str,
    d: int,
    fused_add: bool,
    pdl: bool,
    dt_w: str,
    save_rstd: bool,
    unit_offset: bool,
) -> tuple[dict[str, Any], str, int]:
    di = validate_mx8_width(d, kernel_name="generate_rmsnorm_fwd_mx8_ptx")
    if dt_w not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported weight dtype for RMSNorm-MX8 forward: {dt_w!r}")
    use_v8 = supports_v8_256b(target) and (di > 256)
    n_blocks = di // 32
    blks_per_step = 16 if use_v8 else 8
    n_iters = (n_blocks + blks_per_step - 1) // blks_per_step
    if use_v8:
        single_pass = (di <= 768) if str(target).strip().lower().startswith("sm_107") else (n_iters <= 2)
    else:
        single_pass = n_iters <= 4
    do_add = bool(fused_add)
    use_pdl = bool(pdl)
    do_rs = bool(save_rstd)
    uo = bool(unit_offset)
    name = (
        f"w2a_{'add_' if do_add else ''}rmsnorm_mx8_d{di}_{_DT_TAG[dt_w]}"
        f"{'_rs' if do_rs else ''}{'_pdl' if use_pdl else ''}{'_uo1' if uo else ''}"
        f"{'_v8' if use_v8 else ''}{'_sp' if single_pass else '_mp'}"
    )
    return {
        "norm_kind": "rms",
        "d": di,
        "fused_add": do_add,
        "pdl": use_pdl,
        "dt_w": str(dt_w),
        "dt_b": None,
        "save_stats": do_rs,
        "unit_offset": uo,
        "use_v8": use_v8,
        "single_pass": single_pass,
    }, name, 64


def _rms_bwd_spec(
    target: str,
    with_dh_in: bool,
    dt_x: str,
    dt_w: str,
    two_dx_out: bool,
    n_v4_chunks: int | str,
    dt_grad: str,
    need_dw: bool,
    dt_dx: str | None,
    mode: int | str | None,
    unit_offset: bool,
) -> tuple[dict[str, Any], str, int | None, int]:
    eff_mode: int | str = n_v4_chunks if mode is None else mode
    eff_dt_dx = dt_grad if dt_dx is None else str(dt_dx)
    if dt_x not in _RMS_LOWP:
        raise ValueError(f"Unsupported activation dtype for fast RMSNorm backward: {dt_x!r}")
    if dt_w not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported weight dtype for fast RMSNorm backward: {dt_w!r}")
    if dt_grad not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported gradient dtype for fast RMSNorm backward: {dt_grad!r}")
    if eff_dt_dx not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported dx dtype for fast RMSNorm backward: {eff_dt_dx!r}")
    lpr, n_blk, be, md, bx, tag = _resolve_rms_bwd_cfg(eff_mode)
    use_v8 = supports_v8_256b(target)
    dhi = bool(with_dh_in)
    two_out = bool(two_dx_out)
    ndw = bool(need_dw)
    uo = bool(unit_offset)
    need_f32_off = (dt_grad == "float32") or (eff_dt_dx == "float32")
    is_sm107 = str(target).strip().lower().startswith("sm_107")
    if eff_mode in ("c256v4x2", "c256v2x4", 4) or (eff_mode == "c256v4x1" and need_f32_off):
        max_regs: int | None = None
    elif eff_mode == "g96v4" and (not dhi) and (dt_grad != "float32"):
        max_regs = None
    elif eff_mode == "g96v4" and (dt_grad != "float32"):
        max_regs = 64
    elif isinstance(eff_mode, int) and eff_mode in _LEGACY_BWD_48REG_MODES and (not is_sm107):
        max_regs = 48
    else:
        max_regs = 64
    min_ctas = 2 if (bx >= 512 and not is_sm107) else 0
    name = (
        f"w2a_{'add_' if dhi else ''}rmsnorm_bwd_{tag}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}_"
        f"{_DT_TAG[dt_grad]}_{_DT_TAG[eff_dt_dx]}_{'2out' if two_out else '1out'}"
        f"{'_dw' if ndw else '_nodw'}{'_uo1' if uo else ''}{'_v8' if use_v8 else ''}"
    )
    return {
        "norm_kind": "rms",
        "with_dh_in": dhi,
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "two_dx_out": two_out,
        "need_dw": ndw,
        "need_db": False,
        "lanes_per_row": lpr,
        "n_blocks": n_blk,
        "blk_elems": be,
        "max_d": md,
        "bx": bx,
        "dt_grad": str(dt_grad),
        "dt_dx": eff_dt_dx,
        "use_v8": use_v8,
        "unit_offset": uo,
        "min_blocks_per_mp": min_ctas,
    }, name, max_regs, bx


# ---------------------------------------------------------------------------
# Public PTX generation shims (CuTe-DSL backed)
# ---------------------------------------------------------------------------


def generate_rmsnorm_bwd_fused_ptx(
    *,
    target: str,
    with_dh_in: bool,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    n_v4_chunks: int | str = 1,
    dt_grad: str = "bfloat16",
    need_dw: bool = True,
    dt_dx: str | None = None,
    mode: int | str | None = None,
    unit_offset: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused ``[Add+]RMSNorm`` backward."""
    kw, name, max_regs, _bx = _rms_bwd_spec(
        str(target), with_dh_in, dt_x, dt_w, two_dx_out, n_v4_chunks, dt_grad, need_dw, dt_dx, mode, unit_offset
    )
    return generate_cute_w2a_ptx(
        "norms",
        "make_norm_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        symbol_name=(name if unit_offset else None),
    )


def generate_rmsnorm_fwd_ptx(
    *,
    target: str,
    with_residual: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    mode: int | str = 1,
    unit_offset: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized ``[Add+]RMSNorm`` forward."""
    kw, name, max_regs = _rms_fwd_spec(str(target), with_residual, dt_x, dt_w, save_rstd, mode, unit_offset)
    return generate_cute_w2a_ptx(
        "norms",
        "make_norm_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        symbol_name=(name if unit_offset else None),
    )


def generate_add_rmsnorm_fwd_ptx(
    *,
    target: str,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    mode: int | str = 1,
    unit_offset: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused ``Add+RMSNorm`` forward."""
    return generate_rmsnorm_fwd_ptx(
        target=target,
        with_residual=True,
        dt_x=dt_x,
        dt_w=dt_w,
        save_rstd=save_rstd,
        mode=mode,
        unit_offset=unit_offset,
    )


def generate_rmsnorm_fwd_mx8_ptx(
    target: str,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    save_rstd: bool = False,
    unit_offset: bool = False,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused ``[Add+]RMSNorm -> BF16 + Row-MX8`` forward."""
    kw, name, max_regs = _rms_fwd_mx8_spec(str(target), d, fused_add, pdl, dt_w, save_rstd, unit_offset)
    return generate_cute_w2a_ptx(
        "norms",
        "make_norm_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        symbol_name=(name if unit_offset else None),
    )


# ---------------------------------------------------------------------------
# Cubin compilation caches (CuTe-DSL AOT backed)
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=64)
def _compile_norm_dw_reduce_cubin(target: str, dt_out: str, allow_spill: bool = False):
    if dt_out not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported dt_out for norm_dw_reduce: {dt_out!r}")
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_dw_reduce",
        factory_kwargs={"dt_out": str(dt_out), "pdl": True},
        target=str(target),
        name=f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}",
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=64)
def _get_norm_dw_reduce_kernel(target: str, dt_out: str, allow_spill: bool = False) -> _CuteAotKernel:
    if dt_out not in _RMS_PARAM_DTYPES:
        raise ValueError(f"Unsupported dt_out for norm_dw_reduce: {dt_out!r}")
    return load_cute_w2a_kernel(
        "norms",
        "make_norm_dw_reduce",
        factory_kwargs={"dt_out": str(dt_out), "pdl": True},
        target=str(target),
        name=f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}",
        pdl=True,
        allow_spill=bool(allow_spill),
        grid_dims=1,
        attrs={"_sleek_bx": 32},
    )


@cached_cubin(maxsize=1024)
def compile_rmsnorm_bwd_fused_cubin(
    target: str,
    with_dh_in: bool,
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    n_v4_chunks: int | str = 1,
    allow_spill: bool = False,
    dt_grad: str = "bfloat16",
    *,
    dt_x: str = "bfloat16",
    need_dw: bool = True,
    dt_dx: str | None = None,
    dt_dw: str | None = None,
    mode: int | str | None = None,
    unit_offset: bool = False,
    lint: bool = True,
):
    del lint
    kw, name, max_regs, _bx = _rms_bwd_spec(
        str(target), with_dh_in, dt_x, dt_w, two_dx_out, n_v4_chunks, dt_grad, need_dw, dt_dx, mode, unit_offset
    )
    if need_dw:
        dw_dts: set[str] = {str(dt_w), "float32"}
        if dt_dw is not None:
            dw_dts.add(str(dt_dw))
        for _dt in sorted(dw_dts):
            _compile_norm_dw_reduce_cubin(str(target), _dt, bool(allow_spill))
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
        symbol_name=(name if unit_offset else None),
    )


@cached_cubin(maxsize=512)
def compile_rmsnorm_fwd_cubin(
    target: str,
    with_residual: bool = False,
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    mode: int | str = 1,
    allow_spill: bool = False,
    lint: bool = True,
    *,
    dt_x: str = "bfloat16",
    unit_offset: bool = False,
):
    del lint
    kw, name, max_regs = _rms_fwd_spec(str(target), with_residual, dt_x, dt_w, save_rstd, mode, unit_offset)
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
        symbol_name=(name if unit_offset else None),
    )


def compile_add_rmsnorm_fwd_cubin(
    target: str,
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    mode: int | str = 1,
    allow_spill: bool = False,
    lint: bool = True,
    *,
    dt_x: str = "bfloat16",
    unit_offset: bool = False,
):
    return compile_rmsnorm_fwd_cubin(
        target=target,
        with_residual=True,
        dt_w=dt_w,
        save_rstd=save_rstd,
        mode=mode,
        allow_spill=allow_spill,
        lint=lint,
        dt_x=dt_x,
        unit_offset=bool(unit_offset),
    )


@cached_cubin(maxsize=256)
def compile_rmsnorm_fwd_mx8_cubin(
    target: str,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    save_rstd: bool = False,
    unit_offset: bool = False,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name, max_regs = _rms_fwd_mx8_spec(str(target), d, fused_add, pdl, dt_w, save_rstd, unit_offset)
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=max_regs,
        allow_spill=bool(allow_spill),
        symbol_name=(name if unit_offset else None),
    )


# ---------------------------------------------------------------------------
# Cached Layer-2 CuTe AOT kernel loaders & zero-alloc TLS C-ABI launchers
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=1024)
def _get_rms_bwd_cached(
    target: str,
    with_dh_in: bool,
    dt_x: str,
    dt_w: str,
    two_dx_out: bool,
    eff_mode: int | str,
    dt_grad: str,
    eff_dt_dx: str,
    need_dw: bool,
    unit_offset: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs, bx = _rms_bwd_spec(
        target, with_dh_in, dt_x, dt_w, two_dx_out, eff_mode, dt_grad, need_dw, eff_dt_dx, eff_mode, unit_offset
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


def get_fast_rmsnorm_bwd_kernels(
    target: str | None,
    with_dh_in: bool,
    dt_w: str,
    two_dx_out: bool = False,
    n_v4_chunks: int | str = 1,
    allow_spill: bool = False,
    *,
    dt_x: str = "bfloat16",
    dt_dw: str | None = None,
    dt_grad: str = "bfloat16",
    need_dw: bool = True,
    dt_dx: str | None = None,
    d: int | None = None,
    mode: int | str | None = None,
    unit_offset: bool = False,
) -> tuple[Any, Any | None]:
    tgt = str(resolve_target(target))
    eff_mode: int | str = (
        mode if mode is not None else (rmsnorm_bwd_mode(d) if d is not None else n_v4_chunks)
    )
    eff_dt_dx = str(dt_grad) if dt_dx is None else str(dt_dx)
    nk_bwd = _get_rms_bwd_cached(
        tgt,
        bool(with_dh_in),
        str(dt_x),
        str(dt_w),
        bool(two_dx_out),
        eff_mode,
        str(dt_grad),
        eff_dt_dx,
        bool(need_dw),
        bool(unit_offset),
        bool(allow_spill),
    )
    if not need_dw:
        return nk_bwd, None
    eff_dt_dw = str(dt_w if dt_dw is None else dt_dw)
    nk_red = _get_norm_dw_reduce_kernel(tgt, eff_dt_dw, allow_spill=bool(allow_spill))
    return nk_bwd, nk_red


@cached_cubin(maxsize=512)
def _get_rms_fwd_cached(
    target: str,
    with_residual: bool,
    dt_x: str,
    dt_w: str,
    save_rstd: bool,
    eff_mode: int | str,
    unit_offset: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs = _rms_fwd_spec(target, with_residual, dt_x, dt_w, save_rstd, eff_mode, unit_offset)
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


def get_fast_rmsnorm_fwd_kernel(
    target: str | None,
    *,
    with_residual: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    d: int | None = None,
    mode: int | str | None = None,
    unit_offset: bool = False,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    eff_mode: int | str = norm_fwd_mode(d) if (mode is None and d is not None) else (1 if mode is None else mode)
    return _get_rms_fwd_cached(
        tgt,
        bool(with_residual),
        str(dt_x),
        str(dt_w),
        bool(save_rstd),
        eff_mode,
        bool(unit_offset),
        bool(allow_spill),
    )


def get_fast_add_rmsnorm_fwd_kernel(
    target: str | None,
    *,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    save_rstd: bool = True,
    d: int | None = None,
    mode: int | str | None = None,
    unit_offset: bool = False,
    allow_spill: bool = False,
) -> Any:
    return get_fast_rmsnorm_fwd_kernel(
        target,
        with_residual=True,
        dt_x=dt_x,
        dt_w=dt_w,
        save_rstd=save_rstd,
        d=d,
        mode=mode,
        unit_offset=unit_offset,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=256)
def _get_rms_fwd_mx8_cached(
    target: str,
    d: int,
    fused_add: bool,
    pdl: bool,
    dt_w: str,
    save_rstd: bool,
    unit_offset: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name, max_regs = _rms_fwd_mx8_spec(target, d, fused_add, pdl, dt_w, save_rstd, unit_offset)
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


def get_fast_rmsnorm_fwd_mx8_kernel(
    target: str | None,
    d: int,
    *,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    save_rstd: bool = False,
    unit_offset: bool = False,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    return _get_rms_fwd_mx8_cached(
        tgt,
        int(d),
        bool(fused_add),
        bool(pdl),
        str(dt_w),
        bool(save_rstd),
        bool(unit_offset),
        bool(allow_spill),
    )


def launch_fast_rmsnorm_bwd(
    nk_bwd: Any,
    nk_red: Any | None,
    h: Any,
    w: Any,
    dy: Any,
    rstd: Any,
    dx: Any,
    dw_part: Any | None = None,
    dw: Any | None = None,
    *,
    m: int,
    d: int,
    gx: int,
    dh_in: Any | None = None,
    dres: Any | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``[Add+]RMSNorm`` backward + optional deterministic ``dw_part`` reduction (zero-PyTorch, PDL, graph-safe)."""
    mi, di, gxi = int(m), int(d), int(gx)
    if di <= 0:
        return
    eff_stream = resolve_unified_stream(h, w, dy, dh_in, rstd, dx, dres, dw_part, dw, stream=stream)
    eff_gx = 0
    if mi > 0:
        if gxi <= 0:
            raise ValueError(f"launch_fast_rmsnorm_bwd requires gx > 0 when m > 0, got gx={gxi}")
        bx = int(getattr(nk_bwd, "_sleek_bx", None) or 256)
        can_halve = dw_part is None or (nk_red is not None and dw is not None)
        eff_gx = (gxi // 2) if (can_halve and bx == 288 and gxi >= 100 and mi <= gxi * 24) else gxi
        inv_d = 1.0 / float(di)
        if isinstance(nk_bwd, _CuteAotKernel):
            ptrs: list[int] = [int(h.data_ptr()), int(w.data_ptr()), int(dy.data_ptr())]
            if dh_in is not None:
                ptrs.append(int(dh_in.data_ptr()))
            ptrs.extend([int(rstd.data_ptr()), int(dx.data_ptr())])
            if dres is not None:
                ptrs.append(int(dres.data_ptr()))
            if dw_part is not None:
                ptrs.append(int(dw_part.data_ptr()))
            nk_bwd.call(
                *ptrs,
                mi,
                di,
                eff_gx,
                inv_d,
                eff_gx,
                stream=eff_stream,
                ref=None,
                keep_tensors=(h, w, dy, dh_in, rstd, dx, dres, dw_part),
            )
        else:
            bwd_args: list[Any] = [h, w, dy]
            if dh_in is not None:
                bwd_args.append(dh_in)
            bwd_args.extend([rstd, dx])
            if dres is not None:
                bwd_args.append(dres)
            if dw_part is not None:
                bwd_args.append(dw_part)
            bwd_args.extend([("u32", mi), ("u32", di), ("u32", eff_gx), ("f32", inv_d)])
            nk_bwd.launch((eff_gx, 1, 1), (bx, 1, 1), bwd_args, stream=eff_stream, pdl=bool(pdl))

    if nk_red is not None and dw is not None and (dw_part is not None or mi <= 0):
        red_bx = int(getattr(nk_red, "_sleek_bx", None) or 256)
        red_gx = (di + red_bx - 1) // red_bx
        if isinstance(nk_red, _CuteAotKernel):
            nk_red.call(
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
            nk_red.launch(
                (red_gx, 1, 1),
                (256, 1, 1),
                [dw_part, dw, ("u32", eff_gx), ("u32", di)],
                stream=eff_stream,
                pdl=bool(pdl),
            )


def launch_fast_rmsnorm_fwd(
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
    rstd: Any | None = None,
    mode: int | str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``[Add+]RMSNorm`` forward kernel (zero-PyTorch, PDL, graph-safe)."""
    mi, di = int(m), int(d)
    if mi <= 0 or di <= 0:
        return
    eff_stream = resolve_unified_stream(x, res, w, y, h, rstd, stream=stream)
    eff_mode: int | str | None = mode if mode is not None else getattr(nk_fwd, "_sleek_mode", None)
    if eff_mode is None:
        eff_mode = norm_fwd_mode(di)
    lanes_per_row, _, _, _ = _resolve_rms_fwd_cfg(eff_mode)
    bx = _rms_fwd_block_x(eff_mode)
    rows_per_cta = bx // lanes_per_row
    gx = (mi + rows_per_cta - 1) // rows_per_cta
    inv_d = 1.0 / float(di)
    eps_f = float(eps)
    if isinstance(nk_fwd, _CuteAotKernel):
        ptrs: list[int] = [int(x.data_ptr())]
        if res is not None:
            ptrs.append(int(res.data_ptr()))
        ptrs.extend([int(w.data_ptr()), int(y.data_ptr())])
        if h is not None:
            ptrs.append(int(h.data_ptr()))
        if rstd is not None:
            ptrs.append(int(rstd.data_ptr()))
        nk_fwd.call(
            *ptrs,
            mi,
            di,
            inv_d,
            eps_f,
            gx,
            stream=eff_stream,
            ref=None,
            keep_tensors=(x, res, w, y, h, rstd),
        )
    else:
        args: list[Any] = [x]
        if res is not None:
            args.append(res)
        args.extend([w, y])
        if h is not None:
            args.append(h)
        if rstd is not None:
            args.append(rstd)
        args.extend([("u32", mi), ("u32", di), ("f32", inv_d), ("f32", eps_f)])
        nk_fwd.launch((gx, 1, 1), (bx, 1, 1), args, stream=eff_stream, pdl=bool(pdl))


def launch_fast_add_rmsnorm_fwd(
    nk_fwd: Any,
    x: Any,
    res: Any,
    w: Any,
    y: Any,
    h: Any,
    *,
    m: int,
    d: int,
    eps: float = 1e-5,
    rstd: Any | None = None,
    mode: int | str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``Add+RMSNorm`` forward kernel (zero-PyTorch, PDL, graph-safe)."""
    launch_fast_rmsnorm_fwd(
        nk_fwd,
        x,
        w,
        y,
        m=m,
        d=d,
        eps=eps,
        res=res,
        h=h,
        rstd=rstd,
        mode=mode,
        stream=stream,
        pdl=pdl,
    )


def launch_fast_rmsnorm_fwd_mx8(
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
    rstd: Any | None = None,
    unit_offset: bool = False,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``[Add+]RMSNorm -> BF16 + Row-MX8 (E4M3 + UE8M0 128x4)`` kernel (zero-PyTorch, PDL, graph-safe)."""
    eff_m = int(x.shape[0]) if m is None else int(m)
    eff_d = int(x.shape[1]) if d is None else int(d)
    if eff_m <= 0 or eff_d <= 0:
        return
    if (res is None) != (h_bf16 is None):
        raise ValueError("launch_fast_rmsnorm_fwd_mx8 requires both `res` and `h_bf16` when fused_add is enabled")
    fused_add = res is not None
    save_rstd = rstd is not None
    if nk is None:
        nk = get_fast_rmsnorm_fwd_mx8_kernel(
            target,
            eff_d,
            fused_add=fused_add,
            pdl=bool(pdl),
            dt_w=dtype_name(w),
            save_rstd=save_rstd,
            unit_offset=bool(unit_offset),
        )
    eff_stream = resolve_unified_stream(x, res, w, y_bf16, h_bf16, y_qr_u8, y_sr_u8, rstd, stream=stream)
    gx = ((eff_m + 127) // 128) * 16
    eps_f = float(eps)
    if isinstance(nk, _CuteAotKernel):
        ptrs: list[int] = [int(x.data_ptr())]
        if fused_add:
            ptrs.append(int(res.data_ptr()))
        ptrs.extend([int(w.data_ptr()), int(y_bf16.data_ptr())])
        if fused_add:
            ptrs.append(int(h_bf16.data_ptr()))
        ptrs.extend([int(y_qr_u8.data_ptr()), int(y_sr_u8.data_ptr())])
        if save_rstd:
            ptrs.append(int(rstd.data_ptr()))
        nk.call(
            *ptrs,
            eff_m,
            eps_f,
            gx,
            stream=eff_stream,
            ref=None,
            keep_tensors=(x, res, w, y_bf16, h_bf16, y_qr_u8, y_sr_u8, rstd),
        )
    else:
        args: list[Any] = [x]
        if fused_add:
            args.append(res)
        args.extend([w, y_bf16])
        if fused_add:
            args.append(h_bf16)
        args.extend([y_qr_u8, y_sr_u8])
        if save_rstd:
            args.append(rstd)
        args.extend([("u32", eff_m), ("f32", eps_f)])
        nk.launch((gx, 1, 1), (256, 1, 1), args, stream=eff_stream, pdl=bool(pdl))


def _generate_rmsnorm_bwd_multirow_ptx(
    *,
    target: str,
    with_dh_in: bool,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    mode: int = 256,
    dt_grad: str = "bfloat16",
    need_dw: bool = True,
    dt_dx: str | None = None,
    unit_offset: bool = False,
) -> tuple[str, str]:
    """Compatibility alias forwarding legacy multirow RMSNorm backward to CuTe DSL."""
    return generate_rmsnorm_bwd_fused_ptx(
        target=target,
        with_dh_in=with_dh_in,
        dt_x=dt_x,
        dt_w=dt_w,
        two_dx_out=two_dx_out,
        n_v4_chunks=mode,
        dt_grad=dt_grad,
        need_dw=need_dw,
        dt_dx=dt_dx,
        mode=mode,
        unit_offset=unit_offset,
    )


__all__ = [
    "_FWD_MULTIROW_MODES",
    "_MULTIROW_MODES",
    "_RMS_BWD_MODES",
    "_RMS_FWD_MODES",
    "_generate_rmsnorm_bwd_multirow_ptx",
    "_rms_bwd_block_x",
    "compile_add_rmsnorm_fwd_cubin",
    "compile_rms_norm_gated_bwd_cubin",
    "compile_rms_norm_gated_fwd_cubin",
    "compile_rmsnorm_bwd_fused_cubin",
    "compile_rmsnorm_fwd_cubin",
    "compile_rmsnorm_fwd_mx8_cubin",
    "generate_add_rmsnorm_fwd_ptx",
    "generate_rms_norm_gated_bwd_ptx",
    "generate_rms_norm_gated_fwd_ptx",
    "generate_rmsnorm_bwd_fused_ptx",
    "generate_rmsnorm_fwd_mx8_ptx",
    "generate_rmsnorm_fwd_ptx",
    "get_fast_add_rmsnorm_fwd_kernel",
    "get_fast_rmsnorm_bwd_kernels",
    "get_fast_rmsnorm_fwd_kernel",
    "get_fast_rmsnorm_fwd_mx8_kernel",
    "get_rms_norm_gated_bwd_kernels",
    "get_rms_norm_gated_fwd_kernel",
    "launch_fast_add_rmsnorm_fwd",
    "launch_fast_rmsnorm_bwd",
    "launch_fast_rmsnorm_fwd",
    "launch_fast_rmsnorm_fwd_mx8",
    "launch_rms_norm_gated_bwd",
    "launch_rms_norm_gated_fwd",
    "norm_bwd_v4_chunks",
    "norm_fwd_mode",
    "rms_norm_gated_bwd_mode",
    "rms_norm_gated_fwd_mode",
    "rmsnorm_bwd_mode",
    "rmsnorm_fwd_mode",
]
