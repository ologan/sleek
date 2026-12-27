# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) ``gelu_tanh`` / ``gelu_tanh_fwd_mx8`` kernels + gated-activation re-exports."""
from __future__ import annotations

from typing import Any

from .._cute_w1a_rt import (
    _CuteAotKernel,
    compile_cute_w1a_cubin,
    generate_cute_w1a_ptx,
    load_cute_w1a_kernel,
)
from ._common import (
    cached_cubin,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ._gated_act import (
    _ACT_DTYPES,
    _gelu_vec_width,
    _u32_div_magic,
    compile_geglu_bwd_cubin,
    compile_geglu_fwd_cubin,
    compile_geglu_fwd_mx8,
    compile_geglu_fwd_mx8_cubin,
    compile_geglu_packed_bwd_cubin,
    compile_geglu_packed_fwd_cubin,
    compile_geglu_packed_fwd_mx8,
    compile_geglu_packed_fwd_mx8_cubin,
    compile_swiglu_fwd_mx8,
    compile_swiglu_fwd_mx8_cubin,
    compile_swiglu_packed_bwd_cubin,
    compile_swiglu_packed_fwd_cubin,
    compile_swiglu_packed_fwd_mx8,
    compile_swiglu_packed_fwd_mx8_cubin,
    generate_geglu_bwd_ptx,
    generate_geglu_fwd_mx8_ptx,
    generate_geglu_fwd_ptx,
    generate_geglu_packed_bwd_ptx,
    generate_geglu_packed_fwd_mx8_ptx,
    generate_geglu_packed_fwd_ptx,
    generate_swiglu_fwd_mx8_ptx,
    generate_swiglu_packed_bwd_ptx,
    generate_swiglu_packed_fwd_mx8_ptx,
    generate_swiglu_packed_fwd_ptx,
    get_geglu_bwd_kernel,
    get_geglu_fwd_kernel,
    get_geglu_fwd_mx8,
    get_geglu_fwd_mx8_kernel,
    get_geglu_packed_bwd_kernel,
    get_geglu_packed_fwd_kernel,
    get_geglu_packed_fwd_mx8,
    get_geglu_packed_fwd_mx8_kernel,
    get_swiglu_fwd_mx8,
    get_swiglu_fwd_mx8_kernel,
    get_swiglu_packed_bwd_kernel,
    get_swiglu_packed_fwd_kernel,
    get_swiglu_packed_fwd_mx8,
    get_swiglu_packed_fwd_mx8_kernel,
    launch_geglu_bwd,
    launch_geglu_fwd,
    launch_geglu_fwd_mx8,
    launch_geglu_packed_bwd,
    launch_geglu_packed_fwd,
    launch_geglu_packed_fwd_mx8,
    launch_swiglu_fwd_mx8,
    launch_swiglu_packed_bwd,
    launch_swiglu_packed_fwd,
    launch_swiglu_packed_fwd_mx8,
)
from ._mx8 import validate_mx8_width


def _gelu_fwd_spec(target: str, dt_in: str, dt_out: str) -> tuple[dict[str, Any], str]:
    if dt_in not in _ACT_DTYPES or dt_out not in _ACT_DTYPES:
        raise ValueError(f"gelu_tanh_fwd expects bfloat16/float16/float32, got {dt_in!r} -> {dt_out!r}")
    use_v8 = supports_v8_256b(target)
    use_pdl = supports_pdl(target)
    name = f"w1a_gelu_tanh_fwd_{dt_in}_{dt_out}_v{8 if use_v8 else 4}" + ("" if use_pdl else "_nopdl")
    return {"dt_in": str(dt_in), "dt_out": str(dt_out), "use_v8": use_v8, "pdl": use_pdl}, name


def _gelu_bwd_spec(target: str, dt_x: str, dt_dy: str, dt_dx: str) -> tuple[dict[str, Any], str]:
    if dt_x not in _ACT_DTYPES or dt_dy not in _ACT_DTYPES or dt_dx not in _ACT_DTYPES:
        raise ValueError(f"gelu_tanh_bwd expects bfloat16/float16/float32, got {(dt_x, dt_dy, dt_dx)!r}")
    use_v8 = supports_v8_256b(target)
    use_pdl = supports_pdl(target)
    name = f"w1a_gelu_tanh_bwd_{dt_x}_{dt_dy}_{dt_dx}_v{8 if use_v8 else 4}" + ("" if use_pdl else "_nopdl")
    return {"dt_x": str(dt_x), "dt_dy": str(dt_dy), "dt_dx": str(dt_dx), "use_v8": use_v8, "pdl": use_pdl}, name


def _gelu_mx8_spec(target: str, d: int, pdl: bool) -> tuple[dict[str, Any], str]:
    validate_mx8_width(d, kernel_name="generate_gelu_tanh_fwd_mx8_ptx")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w1a_gelu_tanh_fwd_mx8_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    return {"use_v8": use_v8, "pdl": use_pdl}, name


def _gelu_fwd_max_regs(target: str) -> int:
    return 48 if "107" in str(target) else 40


def _gelu_bwd_max_regs(target: str) -> int:
    return 64 if "107" in str(target) else 48


def generate_gelu_tanh_fwd_ptx(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized ``gelu(approximate='tanh')`` forward + PDL."""
    kw, name = _gelu_fwd_spec(str(target), dt_in, dt_out)
    return generate_cute_w1a_ptx(
        "make_gelu_tanh_fwd", factory_kwargs=kw, target=str(target), name=name, max_regs=_gelu_fwd_max_regs(target)
    )


def generate_gelu_tanh_bwd_ptx(
    target: str,
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized ``gelu(approximate='tanh')`` backward + PDL."""
    kw, name = _gelu_bwd_spec(str(target), dt_x, dt_dy, dt_dx)
    return generate_cute_w1a_ptx(
        "make_gelu_tanh_bwd", factory_kwargs=kw, target=str(target), name=name, max_regs=_gelu_bwd_max_regs(target)
    )


def generate_gelu_tanh_fwd_mx8_ptx(
    target: str,
    d: int,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused ``gelu_tanh -> BF16 + Row-MX8``."""
    kw, name = _gelu_mx8_spec(str(target), d, pdl)
    return generate_cute_w1a_ptx("make_gelu_tanh_fwd_mx8", factory_kwargs=kw, target=str(target), name=name, max_regs=64)


@cached_cubin(maxsize=32)
def compile_gelu_tanh_fwd_cubin(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _gelu_fwd_spec(str(target), dt_in, dt_out)
    return compile_cute_w1a_cubin(
        "make_gelu_tanh_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_gelu_fwd_max_regs(target),
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=64)
def compile_gelu_tanh_bwd_cubin(
    target: str,
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _gelu_bwd_spec(str(target), dt_x, dt_dy, dt_dx)
    return compile_cute_w1a_cubin(
        "make_gelu_tanh_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_gelu_bwd_max_regs(target),
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_gelu_tanh_fwd_mx8_cubin(
    target: str,
    d: int,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _gelu_mx8_spec(str(target), d, pdl)
    return compile_cute_w1a_cubin(
        "make_gelu_tanh_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=32)
def _get_gelu_fwd_cached(target: str, dt_in: str, dt_out: str, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _gelu_fwd_spec(target, dt_in, dt_out)
    return load_cute_w1a_kernel(
        "make_gelu_tanh_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=_gelu_fwd_max_regs(target),
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def _get_gelu_bwd_cached(target: str, dt_x: str, dt_dy: str, dt_dx: str, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _gelu_bwd_spec(target, dt_x, dt_dy, dt_dx)
    return load_cute_w1a_kernel(
        "make_gelu_tanh_bwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=_gelu_bwd_max_regs(target),
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=16)
def _get_gelu_mx8_cached(target: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w1a_gelu_tanh_fwd_mx8_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    return load_cute_w1a_kernel(
        "make_gelu_tanh_fwd_mx8",
        factory_kwargs={"use_v8": use_v8, "pdl": use_pdl},
        target=target,
        name=name,
        pdl=use_pdl,
        max_regs=64,
        allow_spill=allow_spill,
    )


def get_gelu_tanh_fwd_kernel(
    target: str | None,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    allow_spill: bool = False,
) -> _CuteAotKernel:
    return _get_gelu_fwd_cached(str(resolve_target(target)), str(dt_in), str(dt_out), bool(allow_spill))


def get_gelu_tanh_bwd_kernel(
    target: str | None,
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    allow_spill: bool = False,
) -> _CuteAotKernel:
    return _get_gelu_bwd_cached(str(resolve_target(target)), str(dt_x), str(dt_dy), str(dt_dx), bool(allow_spill))


def get_gelu_tanh_fwd_mx8_kernel(
    target: str | None,
    d: int,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    validate_mx8_width(d, kernel_name="get_gelu_tanh_fwd_mx8_kernel")
    tgt = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(tgt)
    return _get_gelu_mx8_cached(tgt, use_pdl, bool(allow_spill))


def launch_gelu_tanh_fwd(
    nk: Any,
    x: Any,
    y: Any,
    *,
    numel: int,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``gelu(approximate='tanh')`` forward CuTe-AOT kernel."""
    del pdl
    n = int(numel)
    if n <= 0:
        return
    if n > 0xFFFFFFFF:
        raise ValueError(f"launch_gelu_tanh_fwd: numel={n} exceeds uint32 maximum (0xFFFFFFFF)")
    if nk is None:
        nk = get_gelu_tanh_fwd_kernel(None, dt_in, dt_out)
    all_16 = dt_in in ("bfloat16", "float16") and dt_out in ("bfloat16", "float16")
    vec = 16 if all_16 else _gelu_vec_width(nk.target, dt_in, dt_out)
    gx = ((n + vec - 1) // vec + 255) // 256
    nk.call(int(x.data_ptr()), int(y.data_ptr()), n, int(gx), stream=stream, ref=x, keep_tensors=(x, y))


def launch_gelu_tanh_bwd(
    nk: Any,
    x: Any,
    dy: Any,
    dx: Any,
    *,
    numel: int,
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``gelu(approximate='tanh')`` backward CuTe-AOT kernel."""
    del pdl
    n = int(numel)
    if n <= 0:
        return
    if n > 0xFFFFFFFF:
        raise ValueError(f"launch_gelu_tanh_bwd: numel={n} exceeds uint32 maximum (0xFFFFFFFF)")
    if nk is None:
        nk = get_gelu_tanh_bwd_kernel(None, dt_x, dt_dy, dt_dx)
    all_16 = dt_x in ("bfloat16", "float16") and dt_dy in ("bfloat16", "float16") and dt_dx in ("bfloat16", "float16")
    vec = 16 if all_16 else _gelu_vec_width(nk.target, dt_x, dt_dy, dt_dx)
    gx = ((n + vec - 1) // vec + 255) // 256
    nk.call(
        int(x.data_ptr()), int(dy.data_ptr()), int(dx.data_ptr()), n, int(gx), stream=stream, ref=x, keep_tensors=(x, dy, dx)
    )


def launch_gelu_tanh_fwd_mx8(
    x: Any,
    y_bf16: Any,
    y_qr_u8: Any,
    y_sr_u8: Any,
    *,
    m: int | None = None,
    d: int | None = None,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch fused ``gelu(approximate='tanh') -> BF16 + Row-MX8 (E4M3 + UE8M0 128x4)`` CuTe-AOT kernel."""
    eff_m = int(x.shape[0]) if m is None else int(m)
    eff_d = int(x.shape[1]) if d is None else int(d)
    if eff_m <= 0:
        return
    validate_mx8_width(eff_d, kernel_name="launch_gelu_tanh_fwd_mx8")
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_gelu_tanh_fwd_mx8_kernel(target, eff_d, pdl=use_pdl)
    gx = ((eff_m + 127) // 128) * 16
    nk.call(
        int(x.data_ptr()),
        int(y_bf16.data_ptr()),
        int(y_qr_u8.data_ptr()),
        int(y_sr_u8.data_ptr()),
        eff_m,
        eff_d,
        int(gx),
        stream=stream,
        ref=x,
        keep_tensors=(x, y_bf16, y_qr_u8, y_sr_u8),
    )


__all__ = [
    "_gelu_vec_width",
    "_u32_div_magic",
    "compile_geglu_bwd_cubin",
    "compile_geglu_fwd_cubin",
    "compile_geglu_fwd_mx8",
    "compile_geglu_fwd_mx8_cubin",
    "compile_geglu_packed_bwd_cubin",
    "compile_geglu_packed_fwd_cubin",
    "compile_geglu_packed_fwd_mx8",
    "compile_geglu_packed_fwd_mx8_cubin",
    "compile_gelu_tanh_bwd_cubin",
    "compile_gelu_tanh_fwd_cubin",
    "compile_gelu_tanh_fwd_mx8_cubin",
    "compile_swiglu_fwd_mx8",
    "compile_swiglu_fwd_mx8_cubin",
    "compile_swiglu_packed_bwd_cubin",
    "compile_swiglu_packed_fwd_cubin",
    "compile_swiglu_packed_fwd_mx8",
    "compile_swiglu_packed_fwd_mx8_cubin",
    "generate_geglu_bwd_ptx",
    "generate_geglu_fwd_mx8_ptx",
    "generate_geglu_fwd_ptx",
    "generate_geglu_packed_bwd_ptx",
    "generate_geglu_packed_fwd_mx8_ptx",
    "generate_geglu_packed_fwd_ptx",
    "generate_gelu_tanh_bwd_ptx",
    "generate_gelu_tanh_fwd_mx8_ptx",
    "generate_gelu_tanh_fwd_ptx",
    "generate_swiglu_fwd_mx8_ptx",
    "generate_swiglu_packed_bwd_ptx",
    "generate_swiglu_packed_fwd_mx8_ptx",
    "generate_swiglu_packed_fwd_ptx",
    "get_geglu_bwd_kernel",
    "get_geglu_fwd_kernel",
    "get_geglu_fwd_mx8",
    "get_geglu_fwd_mx8_kernel",
    "get_geglu_packed_bwd_kernel",
    "get_geglu_packed_fwd_kernel",
    "get_geglu_packed_fwd_mx8",
    "get_geglu_packed_fwd_mx8_kernel",
    "get_gelu_tanh_bwd_kernel",
    "get_gelu_tanh_fwd_kernel",
    "get_gelu_tanh_fwd_mx8_kernel",
    "get_swiglu_fwd_mx8",
    "get_swiglu_fwd_mx8_kernel",
    "get_swiglu_packed_bwd_kernel",
    "get_swiglu_packed_fwd_kernel",
    "get_swiglu_packed_fwd_mx8",
    "get_swiglu_packed_fwd_mx8_kernel",
    "launch_geglu_bwd",
    "launch_geglu_fwd",
    "launch_geglu_fwd_mx8",
    "launch_geglu_packed_bwd",
    "launch_geglu_packed_fwd",
    "launch_geglu_packed_fwd_mx8",
    "launch_gelu_tanh_bwd",
    "launch_gelu_tanh_fwd",
    "launch_gelu_tanh_fwd_mx8",
    "launch_swiglu_fwd_mx8",
    "launch_swiglu_packed_bwd",
    "launch_swiglu_packed_fwd",
    "launch_swiglu_packed_fwd_mx8",
]
