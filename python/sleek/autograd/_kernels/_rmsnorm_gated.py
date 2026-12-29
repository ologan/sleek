# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) Blackwell PDL ``rms_norm_gated`` forward & backward kernels."""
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
    resolve_target,
    supports_pdl,
)

_RNG_DTYPES = ("bfloat16", "float16", "float32")
_DT_TAG = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}


def rms_norm_gated_fwd_mode(d: int) -> str:
    """Select ``rms_norm_gated`` forward mode (``warp`` for ``D <= 1024``, ``cta`` for ``D > 1024``)."""
    di = int(d)
    if di <= 0:
        raise ValueError(f"rms_norm_gated requires D > 0, got {d}")
    return "warp" if di <= 1024 else "cta"


def rms_norm_gated_bwd_mode(d: int) -> int | str:
    """Select ``rms_norm_gated`` backward mode (fast register-resident ``1/2/4`` for ``D <= 4096, D % 4 == 0``; ``generic`` else)."""
    di = int(d)
    if di <= 0:
        raise ValueError(f"rms_norm_gated requires D > 0, got {d}")
    if di <= 4096 and (di % 4) == 0:
        if di <= 1024:
            return 1
        if di <= 2048:
            return 2
        return 4
    return "generic"


def _rng_fwd_spec(
    target: str,
    dt_x: str,
    dt_w: str,
    dt_out: str | None,
    unit_offset: bool,
    mode: str,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    eff_dt_out = dt_x if dt_out is None else str(dt_out)
    for nm, dt in (("dt_x", dt_x), ("dt_w", dt_w), ("dt_out", eff_dt_out)):
        if dt not in _RNG_DTYPES:
            raise ValueError(f"Unsupported {nm} for rms_norm_gated_fwd: {dt!r}")
    if mode not in ("warp", "cta"):
        raise ValueError(f"rms_norm_gated_fwd mode must be 'warp' or 'cta', got {mode!r}")
    use_pdl = bool(pdl) and supports_pdl(target)
    uo = bool(unit_offset)
    name = (
        f"w2a_rng_fwd_{mode}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}_{_DT_TAG[eff_dt_out]}"
        f"{'_uo1' if uo else ''}{'_pdl' if use_pdl else ''}"
    )
    return {
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "dt_out": eff_dt_out,
        "unit_offset": uo,
        "mode": str(mode),
        "pdl": use_pdl,
    }, name


def _rng_bwd_spec(
    target: str,
    dt_x: str,
    dt_w: str,
    dt_dy: str,
    dt_dx: str,
    dt_dz: str,
    need_dx: bool,
    need_dz: bool,
    need_dw: bool,
    unit_offset: bool,
    mode: int | str,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    for nm, dt in (("dt_x", dt_x), ("dt_w", dt_w), ("dt_dy", dt_dy), ("dt_dx", dt_dx), ("dt_dz", dt_dz)):
        if dt not in _RNG_DTYPES:
            raise ValueError(f"Unsupported {nm} for rms_norm_gated_bwd: {dt!r}")
    if mode not in (1, 2, 4, "generic"):
        raise ValueError(f"rms_norm_gated_bwd mode must be 1, 2, 4, or 'generic', got {mode!r}")
    ndx, ndz, ndw = bool(need_dx), bool(need_dz), bool(need_dw)
    uo = bool(unit_offset)
    use_pdl = bool(pdl) and supports_pdl(target)
    mode_tag = "gen" if mode == "generic" else f"c{int(mode)}"
    dx_t = _DT_TAG[dt_dx] if ndx else "nx"
    dz_t = _DT_TAG[dt_dz] if ndz else "nz"
    name = (
        f"w2a_rng_bwd_{mode_tag}_{_DT_TAG[dt_x]}_{_DT_TAG[dt_w]}_{_DT_TAG[dt_dy]}_"
        f"{dx_t}_{dz_t}_x{int(ndx)}z{int(ndz)}w{int(ndw)}{'_uo1' if uo else ''}{'_pdl' if use_pdl else ''}"
    )
    return {
        "dt_x": str(dt_x),
        "dt_w": str(dt_w),
        "dt_dy": str(dt_dy),
        "dt_dx": str(dt_dx),
        "dt_dz": str(dt_dz),
        "need_dx": ndx,
        "need_dz": ndz,
        "need_dw": ndw,
        "unit_offset": uo,
        "mode": mode,
        "pdl": use_pdl,
        "cache_gw_c2": not str(target).strip().lower().startswith("sm_107"),
    }, name


def generate_rms_norm_gated_fwd_ptx(
    *,
    target: str,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_out: str | None = None,
    unit_offset: bool = False,
    mode: str = "warp",
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for ``rms_norm_gated`` forward."""
    kw, name = _rng_fwd_spec(str(target), dt_x, dt_w, dt_out, unit_offset, mode, pdl)
    return generate_cute_w2a_ptx("misc", "make_rms_norm_gated_fwd", factory_kwargs=kw, target=str(target), name=name)


def generate_rms_norm_gated_bwd_ptx(
    *,
    target: str,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    dt_dz: str = "bfloat16",
    need_dx: bool = True,
    need_dz: bool = True,
    need_dw: bool = True,
    unit_offset: bool = False,
    mode: int | str = 1,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for ``rms_norm_gated`` backward."""
    kw, name = _rng_bwd_spec(
        str(target), dt_x, dt_w, dt_dy, dt_dx, dt_dz, need_dx, need_dz, need_dw, unit_offset, mode, pdl
    )
    return generate_cute_w2a_ptx(
        "norms",
        "make_rms_norm_gated_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
    )


@cached_cubin(maxsize=256)
def compile_rms_norm_gated_fwd_cubin(
    target: str,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_out: str | None = None,
    *,
    unit_offset: bool = False,
    mode: str = "warp",
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name = _rng_fwd_spec(str(target), dt_x, dt_w, dt_out, unit_offset, mode, pdl)
    return compile_cute_w2a_cubin(
        "misc",
        "make_rms_norm_gated_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=64)
def _compile_rng_dw_reduce_cubin(target: str, dt_out: str, allow_spill: bool = False, pdl: bool = True):
    if dt_out not in _RNG_DTYPES:
        raise ValueError(f"Unsupported dt_out for norm_dw_reduce: {dt_out!r}")
    eff_pdl = bool(pdl) and supports_pdl(str(target))
    kname = f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}" if eff_pdl else f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}_nopdl"
    return compile_cute_w2a_cubin(
        "norms",
        "make_norm_dw_reduce",
        factory_kwargs={"dt_out": str(dt_out), "pdl": eff_pdl},
        target=str(target),
        name=kname,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=64)
def _get_rng_dw_reduce_kernel(target: str, dt_out: str, allow_spill: bool = False, pdl: bool = True) -> _CuteAotKernel:
    if dt_out not in _RNG_DTYPES:
        raise ValueError(f"Unsupported dt_out for norm_dw_reduce: {dt_out!r}")
    eff_pdl = bool(pdl) and supports_pdl(str(target))
    kname = f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}" if eff_pdl else f"w2a_norm_dw_reduce_{_DT_TAG[dt_out]}_nopdl"
    return load_cute_w2a_kernel(
        "norms",
        "make_norm_dw_reduce",
        factory_kwargs={"dt_out": str(dt_out), "pdl": eff_pdl},
        target=str(target),
        name=kname,
        pdl=eff_pdl,
        allow_spill=bool(allow_spill),
        grid_dims=1,
        attrs={"_sleek_bx": 32},
    )


@cached_cubin(maxsize=512)
def compile_rms_norm_gated_bwd_cubin(
    target: str,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    dt_dz: str = "bfloat16",
    *,
    dt_dw: str | None = None,
    need_dx: bool = True,
    need_dz: bool = True,
    need_dw: bool = True,
    unit_offset: bool = False,
    mode: int | str = 1,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name = _rng_bwd_spec(
        str(target), dt_x, dt_w, dt_dy, dt_dx, dt_dz, need_dx, need_dz, need_dw, unit_offset, mode, pdl
    )
    if need_dw:
        dw_dts: set[str] = {str(dt_w), "float32"}
        if dt_dw is not None:
            dw_dts.add(str(dt_dw))
        for _dt in sorted(dw_dts):
            _compile_rng_dw_reduce_cubin(str(target), _dt, bool(allow_spill), pdl=kw["pdl"])
    return compile_cute_w2a_cubin(
        "norms",
        "make_rms_norm_gated_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=256)
def _get_rng_fwd_cached(
    target: str,
    dt_x: str,
    dt_w: str,
    dt_out: str,
    unit_offset: bool,
    mode: str,
    pdl: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name = _rng_fwd_spec(target, dt_x, dt_w, dt_out, unit_offset, mode, pdl)
    return load_cute_w2a_kernel(
        "misc",
        "make_rms_norm_gated_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        allow_spill=allow_spill,
        grid_dims=1,
        attrs={"_sleek_mode": mode},
    )


def get_rms_norm_gated_fwd_kernel(
    target: str | None,
    *,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_out: str | None = None,
    unit_offset: bool = False,
    d: int | None = None,
    mode: str | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    eff_dt_out = str(dt_x if dt_out is None else dt_out)
    eff_mode = mode if mode is not None else (rms_norm_gated_fwd_mode(d) if d is not None else "warp")
    return _get_rng_fwd_cached(
        tgt, str(dt_x), str(dt_w), eff_dt_out, bool(unit_offset), str(eff_mode), bool(pdl), bool(allow_spill)
    )


@cached_cubin(maxsize=512)
def _get_rng_bwd_cached(
    target: str,
    dt_x: str,
    dt_w: str,
    dt_dy: str,
    dt_dx: str,
    dt_dz: str,
    need_dx: bool,
    need_dz: bool,
    need_dw: bool,
    unit_offset: bool,
    mode: int | str,
    pdl: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name = _rng_bwd_spec(
        target, dt_x, dt_w, dt_dy, dt_dx, dt_dz, need_dx, need_dz, need_dw, unit_offset, mode, pdl
    )
    return load_cute_w2a_kernel(
        "norms",
        "make_rms_norm_gated_bwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=64,
        allow_spill=allow_spill,
        grid_dims=1,
    )


def get_rms_norm_gated_bwd_kernels(
    target: str | None,
    *,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    dt_dz: str = "bfloat16",
    dt_dw: str | None = None,
    need_dx: bool = True,
    need_dz: bool = True,
    need_dw: bool = True,
    unit_offset: bool = False,
    d: int | None = None,
    mode: int | str | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[Any, Any | None]:
    tgt = str(resolve_target(target))
    eff_mode: int | str = mode if mode is not None else (rms_norm_gated_bwd_mode(d) if d is not None else 1)
    nk_bwd = _get_rng_bwd_cached(
        tgt,
        str(dt_x),
        str(dt_w),
        str(dt_dy),
        str(dt_dx),
        str(dt_dz),
        bool(need_dx),
        bool(need_dz),
        bool(need_dw),
        bool(unit_offset),
        eff_mode,
        bool(pdl),
        bool(allow_spill),
    )
    if not need_dw:
        return nk_bwd, None
    eff_dt_dw = str(dt_w if dt_dw is None else dt_dw)
    nk_red = _get_rng_dw_reduce_kernel(tgt, eff_dt_dw, allow_spill=bool(allow_spill), pdl=bool(pdl))
    return nk_bwd, nk_red


def launch_rms_norm_gated_fwd(
    nk_fwd: Any,
    x: Any,
    z: Any,
    w: Any,
    y: Any,
    *,
    m: int,
    d: int,
    eps: float = 1e-6,
    mode: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT PDL ``rms_norm_gated`` forward kernel (zero-PyTorch, graph-safe)."""
    mi, di = int(m), int(d)
    if mi <= 0 or di <= 0:
        return
    eff_stream = resolve_unified_stream(x, z, w, y, stream=stream)
    eff_mode = mode if mode is not None else getattr(nk_fwd, "_sleek_mode", rms_norm_gated_fwd_mode(di))
    gx = ((mi + 7) // 8) if eff_mode == "warp" else mi
    if isinstance(nk_fwd, _CuteAotKernel):
        nk_fwd.call(
            int(x.data_ptr()),
            int(z.data_ptr()),
            int(w.data_ptr()),
            int(y.data_ptr()),
            mi,
            di,
            1.0 / float(di),
            float(eps),
            int(gx),
            stream=eff_stream,
            ref=None,
            keep_tensors=(x, z, w, y),
        )
        return
    nk_fwd.launch(
        (int(gx), 1, 1),
        (256, 1, 1),
        [x, z, w, y, ("u32", mi), ("u32", di), ("f32", 1.0 / float(di)), ("f32", float(eps))],
        stream=eff_stream,
        pdl=bool(pdl),
    )


def launch_rms_norm_gated_bwd(
    nk_bwd: Any,
    nk_red: Any | None,
    x: Any,
    z: Any,
    w: Any,
    dy: Any,
    *,
    dx: Any | None = None,
    dz: Any | None = None,
    dw_part: Any | None = None,
    dw: Any | None = None,
    m: int,
    d: int,
    gx: int,
    eps: float = 1e-6,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT PDL ``rms_norm_gated`` backward + deterministic ``dw_part`` reduction (zero-PyTorch, graph-safe)."""
    mi, di, gxi = int(m), int(d), int(gx)
    if di <= 0:
        return
    eff_stream = resolve_unified_stream(x, z, w, dy, dx, dz, dw_part, dw, stream=stream)
    eff_gx = 0
    if mi > 0:
        if gxi <= 0:
            raise ValueError(f"launch_rms_norm_gated_bwd requires gx > 0 when m > 0, got gx={gxi}")
        can_halve = dw_part is None or (nk_red is not None and dw is not None)
        eff_gx = (gxi // 2) if (can_halve and gxi >= 100 and mi <= gxi * 24 and di >= 1024) else gxi
        if isinstance(nk_bwd, _CuteAotKernel):
            cargs: list[Any] = [int(x.data_ptr()), int(z.data_ptr()), int(w.data_ptr()), int(dy.data_ptr())]
            if dx is not None:
                cargs.append(int(dx.data_ptr()))
            if dz is not None:
                cargs.append(int(dz.data_ptr()))
            if dw_part is not None:
                cargs.append(int(dw_part.data_ptr()))
            cargs.extend([mi, di, eff_gx, 1.0 / float(di), float(eps), eff_gx])
            nk_bwd.call(
                *cargs,
                stream=eff_stream,
                ref=None,
                keep_tensors=(x, z, w, dy, dx, dz, dw_part),
            )
        else:
            args: list[Any] = [x, z, w, dy]
            if dx is not None:
                args.append(dx)
            if dz is not None:
                args.append(dz)
            if dw_part is not None:
                args.append(dw_part)
            args.extend([("u32", mi), ("u32", di), ("u32", eff_gx), ("f32", 1.0 / float(di)), ("f32", float(eps))])
            nk_bwd.launch((eff_gx, 1, 1), (256, 1, 1), args, stream=eff_stream, pdl=bool(pdl))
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


__all__ = [
    "compile_rms_norm_gated_bwd_cubin",
    "compile_rms_norm_gated_fwd_cubin",
    "generate_rms_norm_gated_bwd_ptx",
    "generate_rms_norm_gated_fwd_ptx",
    "get_rms_norm_gated_bwd_kernels",
    "get_rms_norm_gated_fwd_kernel",
    "launch_rms_norm_gated_bwd",
    "launch_rms_norm_gated_fwd",
    "rms_norm_gated_bwd_mode",
    "rms_norm_gated_fwd_mode",
]
