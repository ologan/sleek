# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) gated-activation kernels (``SwiGLU`` / ``GeGLU``, unpacked, packed, Row-MX8)."""
from __future__ import annotations

import math
from typing import Any, Literal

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
from ._mx8 import validate_mx8_width

GatedActKind = Literal["silu", "gelu_tanh"]

_LOWP_16 = ("bfloat16", "float16")
_ACT_DTYPES = ("bfloat16", "float16", "float32")
_ACT_PREFIX: dict[str, str] = {"silu": "swiglu", "gelu_tanh": "geglu"}


def _check_gated_act(act: str) -> GatedActKind:
    if act not in _ACT_PREFIX:
        raise ValueError(f"Unsupported gated activation {act!r}; expected 'silu' or 'gelu_tanh'")
    return act  # type: ignore[return-value]


def _gelu_vec_width(target: str, *dtypes: str) -> int:
    """Return vector elements/thread for activation kernels (256-bit on ``sm_10x``, 128-bit on ``sm_120a``)."""
    all_16 = all(dt in _LOWP_16 for dt in dtypes)
    if supports_v8_256b(target):
        return 16 if all_16 else 8
    return 8 if all_16 else 4


def _u32_div_magic(d: int) -> tuple[int, int, int]:
    """Return ``(magic_mul, sh1, sh2)`` for exact branchless ``u32`` division ``q = n // d`` (``0 <= n < 2**32``)."""
    di = int(d)
    if di <= 0:
        raise ValueError(f"_u32_div_magic requires d >= 1, got {d}")
    if di == 1:
        return 0, 0, 0
    lg = (di - 1).bit_length()
    if (di & (di - 1)) == 0:
        return 0, 1, lg - 1
    m_prime = ((1 << 32) * ((1 << lg) - di)) // di + 1
    return int(m_prime), 1, lg - 1


# ---------------------------------------------------------------------------
# Unified CuTe-DSL PTX generators (backwards-compatible shim exports)
# ---------------------------------------------------------------------------


def _mx8_factory_spec(target: str, d: int, *, act: GatedActKind, packed: bool, pdl: bool) -> tuple[dict[str, Any], str]:
    eff_act = _check_gated_act(act)
    prefix = _ACT_PREFIX[eff_act]
    label = f"generate_{prefix}_packed_fwd_mx8_ptx" if packed else f"generate_{prefix}_fwd_mx8_ptx"
    validate_mx8_width(d, kernel_name=label)
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w1a_{prefix}_{'pk_' if packed else ''}fwd_mx8_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    return {"act": eff_act, "packed": bool(packed), "use_v8": use_v8, "pdl": use_pdl}, name


def _fwd_factory_spec(
    target: str,
    *,
    act: GatedActKind,
    packed: bool,
    dt_g: str,
    dt_u: str,
    dt_out: str,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    eff_act = _check_gated_act(act)
    prefix = _ACT_PREFIX[eff_act]
    if packed:
        dt_u = dt_g
    for dt_n in (dt_g, dt_u, dt_out):
        if dt_n not in _ACT_DTYPES:
            label = f"{prefix}_packed_fwd" if packed else f"{prefix}_fwd"
            raise ValueError(f"{label} expects bfloat16/float16/float32, got {(dt_g, dt_u, dt_out)!r}")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = (
        f"w1a_{prefix}_pk_fwd_{dt_g}_{dt_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
        if packed
        else f"w1a_{prefix}_fwd_{dt_g}_{dt_u}_{dt_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    )
    return {
        "act": eff_act,
        "packed": bool(packed),
        "dt_g": str(dt_g),
        "dt_u": str(dt_u),
        "dt_out": str(dt_out),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def _bwd_factory_spec(
    target: str,
    *,
    act: GatedActKind,
    packed: bool,
    dt_g: str,
    dt_u: str,
    dt_dy: str,
    dt_dg: str,
    dt_du: str,
    need_dg: bool,
    need_du: bool,
    pdl: bool,
) -> tuple[dict[str, Any], str]:
    eff_act = _check_gated_act(act)
    prefix = _ACT_PREFIX[eff_act]
    if packed:
        dt_u = dt_g
        dt_du = dt_dg
        need_dg = True
        need_du = True
    if not need_dg and not need_du:
        raise ValueError(f"{prefix}_bwd requires at least one of need_dg or need_du")
    for dt_n in (dt_g, dt_u, dt_dy, dt_dg, dt_du):
        if dt_n not in _ACT_DTYPES:
            label = f"{prefix}_packed_bwd" if packed else f"{prefix}_bwd"
            raise ValueError(f"{label} expects bfloat16/float16/float32, got {(dt_g, dt_u, dt_dy, dt_dg, dt_du)!r}")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = (
        f"w1a_{prefix}_pk_bwd_{dt_g}_{dt_dy}_{dt_dg}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
        if packed
        else f"w1a_{prefix}_bwd_{dt_g}_{dt_u}_{dt_dy}_{dt_dg}_{dt_du}_g{int(need_dg)}u{int(need_du)}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    )
    return {
        "act": eff_act,
        "packed": bool(packed),
        "dt_g": str(dt_g),
        "dt_u": str(dt_u),
        "dt_dy": str(dt_dy),
        "dt_dg": str(dt_dg),
        "dt_du": str(dt_du),
        "need_dg": bool(need_dg),
        "need_du": bool(need_du),
        "use_v8": use_v8,
        "pdl": use_pdl,
    }, name


def generate_gated_act_fwd_mx8_ptx(
    target: str,
    d: int,
    *,
    act: GatedActKind,
    packed: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    kw, name = _mx8_factory_spec(str(target), d, act=act, packed=packed, pdl=pdl)
    return generate_cute_w1a_ptx("make_gated_act_fwd_mx8", factory_kwargs=kw, target=str(target), name=name, max_regs=64)


def generate_gated_act_fwd_ptx(
    target: str,
    *,
    act: GatedActKind,
    packed: bool = False,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    pdl: bool = True,
) -> tuple[str, str]:
    kw, name = _fwd_factory_spec(str(target), act=act, packed=packed, dt_g=dt_g, dt_u=dt_u, dt_out=dt_out, pdl=pdl)
    return generate_cute_w1a_ptx("make_gated_act_fwd", factory_kwargs=kw, target=str(target), name=name, max_regs=64)


def generate_gated_act_bwd_ptx(
    target: str,
    *,
    act: GatedActKind,
    packed: bool = False,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    need_dg: bool = True,
    need_du: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    kw, name = _bwd_factory_spec(
        str(target),
        act=act,
        packed=packed,
        dt_g=dt_g,
        dt_u=dt_u,
        dt_dy=dt_dy,
        dt_dg=dt_dg,
        dt_du=dt_du,
        need_dg=need_dg,
        need_du=need_du,
        pdl=pdl,
    )
    return generate_cute_w1a_ptx("make_gated_act_bwd", factory_kwargs=kw, target=str(target), name=name, max_regs=64)


# ---------------------------------------------------------------------------
# Named SwiGLU & GeGLU PTX generators
# ---------------------------------------------------------------------------


def generate_swiglu_fwd_mx8_ptx(target: str, d: int, *, pdl: bool = True) -> tuple[str, str]:
    return generate_gated_act_fwd_mx8_ptx(target, d, act="silu", packed=False, pdl=pdl)


def generate_swiglu_packed_fwd_mx8_ptx(target: str, d: int, *, pdl: bool = True) -> tuple[str, str]:
    return generate_gated_act_fwd_mx8_ptx(target, d, act="silu", packed=True, pdl=pdl)


def generate_swiglu_packed_fwd_ptx(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_fwd_ptx(target, act="silu", packed=True, dt_g=dt_in, dt_u=dt_in, dt_out=dt_out, pdl=pdl)


def generate_swiglu_packed_bwd_ptx(
    target: str,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_bwd_ptx(
        target, act="silu", packed=True, dt_g=dt_in, dt_u=dt_in, dt_dy=dt_dy, dt_dg=dt_dx, dt_du=dt_dx, pdl=pdl
    )


def generate_geglu_fwd_mx8_ptx(target: str, d: int, *, pdl: bool = True) -> tuple[str, str]:
    return generate_gated_act_fwd_mx8_ptx(target, d, act="gelu_tanh", packed=False, pdl=pdl)


def generate_geglu_packed_fwd_mx8_ptx(target: str, d: int, *, pdl: bool = True) -> tuple[str, str]:
    return generate_gated_act_fwd_mx8_ptx(target, d, act="gelu_tanh", packed=True, pdl=pdl)


def generate_geglu_fwd_ptx(
    target: str,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_fwd_ptx(target, act="gelu_tanh", packed=False, dt_g=dt_g, dt_u=dt_u, dt_out=dt_out, pdl=pdl)


def generate_geglu_bwd_ptx(
    target: str,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    *,
    need_dg: bool = True,
    need_du: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_bwd_ptx(
        target,
        act="gelu_tanh",
        packed=False,
        dt_g=dt_g,
        dt_u=dt_u,
        dt_dy=dt_dy,
        dt_dg=dt_dg,
        dt_du=dt_du,
        need_dg=need_dg,
        need_du=need_du,
        pdl=pdl,
    )


def generate_geglu_packed_fwd_ptx(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_fwd_ptx(
        target, act="gelu_tanh", packed=True, dt_g=dt_in, dt_u=dt_in, dt_out=dt_out, pdl=pdl
    )


def generate_geglu_packed_bwd_ptx(
    target: str,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    return generate_gated_act_bwd_ptx(
        target, act="gelu_tanh", packed=True, dt_g=dt_in, dt_u=dt_in, dt_dy=dt_dy, dt_dg=dt_dx, dt_du=dt_dx, pdl=pdl
    )


# ---------------------------------------------------------------------------
# Cubin LRU caches (@cached_cubin)
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=128)
def compile_swiglu_fwd_mx8_cubin(
    target: str, d: int, *, pdl: bool = True, allow_spill: bool = False, lint: bool = True
):
    kw, name = _mx8_factory_spec(str(target), d, act="silu", packed=False, pdl=pdl)
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


compile_swiglu_fwd_mx8 = compile_swiglu_fwd_mx8_cubin


@cached_cubin(maxsize=128)
def compile_swiglu_packed_fwd_mx8_cubin(
    target: str, d: int, *, pdl: bool = True, allow_spill: bool = False, lint: bool = True
):
    kw, name = _mx8_factory_spec(str(target), d, act="silu", packed=True, pdl=pdl)
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


compile_swiglu_packed_fwd_mx8 = compile_swiglu_packed_fwd_mx8_cubin


@cached_cubin(maxsize=64)
def compile_swiglu_packed_fwd_cubin(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _fwd_factory_spec(str(target), act="silu", packed=True, dt_g=dt_in, dt_u=dt_in, dt_out=dt_out, pdl=pdl)
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_swiglu_packed_bwd_cubin(
    target: str,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _bwd_factory_spec(
        str(target),
        act="silu",
        packed=True,
        dt_g=dt_in,
        dt_u=dt_in,
        dt_dy=dt_dy,
        dt_dg=dt_dx,
        dt_du=dt_dx,
        need_dg=True,
        need_du=True,
        pdl=pdl,
    )
    return compile_cute_w1a_cubin(
        "make_gated_act_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_geglu_fwd_mx8_cubin(
    target: str, d: int, *, pdl: bool = True, allow_spill: bool = False, lint: bool = True
):
    kw, name = _mx8_factory_spec(str(target), d, act="gelu_tanh", packed=False, pdl=pdl)
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


compile_geglu_fwd_mx8 = compile_geglu_fwd_mx8_cubin


@cached_cubin(maxsize=128)
def compile_geglu_packed_fwd_mx8_cubin(
    target: str, d: int, *, pdl: bool = True, allow_spill: bool = False, lint: bool = True
):
    kw, name = _mx8_factory_spec(str(target), d, act="gelu_tanh", packed=True, pdl=pdl)
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd_mx8",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


compile_geglu_packed_fwd_mx8 = compile_geglu_packed_fwd_mx8_cubin


@cached_cubin(maxsize=64)
def compile_geglu_fwd_cubin(
    target: str,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _fwd_factory_spec(
        str(target), act="gelu_tanh", packed=False, dt_g=dt_g, dt_u=dt_u, dt_out=dt_out, pdl=pdl
    )
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_geglu_bwd_cubin(
    target: str,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    *,
    need_dg: bool = True,
    need_du: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _bwd_factory_spec(
        str(target),
        act="gelu_tanh",
        packed=False,
        dt_g=dt_g,
        dt_u=dt_u,
        dt_dy=dt_dy,
        dt_dg=dt_dg,
        dt_du=dt_du,
        need_dg=need_dg,
        need_du=need_du,
        pdl=pdl,
    )
    return compile_cute_w1a_cubin(
        "make_gated_act_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=64)
def compile_geglu_packed_fwd_cubin(
    target: str,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _fwd_factory_spec(
        str(target), act="gelu_tanh", packed=True, dt_g=dt_in, dt_u=dt_in, dt_out=dt_out, pdl=pdl
    )
    return compile_cute_w1a_cubin(
        "make_gated_act_fwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_geglu_packed_bwd_cubin(
    target: str,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = _bwd_factory_spec(
        str(target),
        act="gelu_tanh",
        packed=True,
        dt_g=dt_in,
        dt_u=dt_in,
        dt_dy=dt_dy,
        dt_dg=dt_dx,
        dt_du=dt_dx,
        need_dg=True,
        need_du=True,
        pdl=pdl,
    )
    return compile_cute_w1a_cubin(
        "make_gated_act_bwd",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=64,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


# ---------------------------------------------------------------------------
# Cached Layer-2 CuTe-AOT kernel loaders
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=32)
def _get_gated_mx8_cached(target: str, act: str, packed: bool, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    prefix = _ACT_PREFIX[act]
    name = f"w1a_{prefix}_{'pk_' if packed else ''}fwd_mx8_v{8 if use_v8 else 4}_pdl{int(use_pdl)}"
    return load_cute_w1a_kernel(
        "make_gated_act_fwd_mx8",
        factory_kwargs={"act": act, "packed": packed, "use_v8": use_v8, "pdl": use_pdl},
        target=target,
        name=name,
        pdl=use_pdl,
        max_regs=64,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=64)
def _get_gated_fwd_cached(
    target: str, act: str, packed: bool, dt_g: str, dt_u: str, dt_out: str, pdl: bool, allow_spill: bool
) -> _CuteAotKernel:
    kw, name = _fwd_factory_spec(target, act=act, packed=packed, dt_g=dt_g, dt_u=dt_u, dt_out=dt_out, pdl=pdl)  # type: ignore[arg-type]
    return load_cute_w1a_kernel(
        "make_gated_act_fwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=64,
        allow_spill=allow_spill,
    )


@cached_cubin(maxsize=128)
def _get_gated_bwd_cached(
    target: str,
    act: str,
    packed: bool,
    dt_g: str,
    dt_u: str,
    dt_dy: str,
    dt_dg: str,
    dt_du: str,
    need_dg: bool,
    need_du: bool,
    pdl: bool,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name = _bwd_factory_spec(
        target,
        act=act,  # type: ignore[arg-type]
        packed=packed,
        dt_g=dt_g,
        dt_u=dt_u,
        dt_dy=dt_dy,
        dt_dg=dt_dg,
        dt_du=dt_du,
        need_dg=need_dg,
        need_du=need_du,
        pdl=pdl,
    )
    return load_cute_w1a_kernel(
        "make_gated_act_bwd",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=64,
        allow_spill=allow_spill,
    )


def get_swiglu_fwd_mx8_kernel(target: str | None, d: int, *, pdl: bool = True, allow_spill: bool = False) -> _CuteAotKernel:
    validate_mx8_width(d, kernel_name="get_swiglu_fwd_mx8_kernel")
    tgt = str(resolve_target(target))
    return _get_gated_mx8_cached(tgt, "silu", False, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


get_swiglu_fwd_mx8 = get_swiglu_fwd_mx8_kernel


def get_swiglu_packed_fwd_mx8_kernel(
    target: str | None, d: int, *, pdl: bool = True, allow_spill: bool = False
) -> _CuteAotKernel:
    validate_mx8_width(d, kernel_name="get_swiglu_packed_fwd_mx8_kernel")
    tgt = str(resolve_target(target))
    return _get_gated_mx8_cached(tgt, "silu", True, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


get_swiglu_packed_fwd_mx8 = get_swiglu_packed_fwd_mx8_kernel


def get_swiglu_packed_fwd_kernel(
    target: str | None,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_fwd_cached(
        tgt, "silu", True, str(dt_in), str(dt_in), str(dt_out), bool(pdl) and supports_pdl(tgt), bool(allow_spill)
    )


def get_swiglu_packed_bwd_kernel(
    target: str | None,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_bwd_cached(
        tgt,
        "silu",
        True,
        str(dt_in),
        str(dt_in),
        str(dt_dy),
        str(dt_dx),
        str(dt_dx),
        True,
        True,
        bool(pdl) and supports_pdl(tgt),
        bool(allow_spill),
    )


def get_geglu_fwd_mx8_kernel(target: str | None, d: int, *, pdl: bool = True, allow_spill: bool = False) -> _CuteAotKernel:
    validate_mx8_width(d, kernel_name="get_geglu_fwd_mx8_kernel")
    tgt = str(resolve_target(target))
    return _get_gated_mx8_cached(tgt, "gelu_tanh", False, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


get_geglu_fwd_mx8 = get_geglu_fwd_mx8_kernel


def get_geglu_packed_fwd_mx8_kernel(
    target: str | None, d: int, *, pdl: bool = True, allow_spill: bool = False
) -> _CuteAotKernel:
    validate_mx8_width(d, kernel_name="get_geglu_packed_fwd_mx8_kernel")
    tgt = str(resolve_target(target))
    return _get_gated_mx8_cached(tgt, "gelu_tanh", True, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


get_geglu_packed_fwd_mx8 = get_geglu_packed_fwd_mx8_kernel


def get_geglu_fwd_kernel(
    target: str | None,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_fwd_cached(
        tgt, "gelu_tanh", False, str(dt_g), str(dt_u), str(dt_out), bool(pdl) and supports_pdl(tgt), bool(allow_spill)
    )


def get_geglu_bwd_kernel(
    target: str | None,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    *,
    need_dg: bool = True,
    need_du: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_bwd_cached(
        tgt,
        "gelu_tanh",
        False,
        str(dt_g),
        str(dt_u),
        str(dt_dy),
        str(dt_dg),
        str(dt_du),
        bool(need_dg),
        bool(need_du),
        bool(pdl) and supports_pdl(tgt),
        bool(allow_spill),
    )


def get_geglu_packed_fwd_kernel(
    target: str | None,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_fwd_cached(
        tgt, "gelu_tanh", True, str(dt_in), str(dt_in), str(dt_out), bool(pdl) and supports_pdl(tgt), bool(allow_spill)
    )


def get_geglu_packed_bwd_kernel(
    target: str | None,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_gated_bwd_cached(
        tgt,
        "gelu_tanh",
        True,
        str(dt_in),
        str(dt_in),
        str(dt_dy),
        str(dt_dx),
        str(dt_dx),
        True,
        True,
        bool(pdl) and supports_pdl(tgt),
        bool(allow_spill),
    )


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------


def _launch_gated_fwd_mx8(
    get_kernel_fn: Any,
    gate: Any,
    up: Any,
    y_bf16: Any,
    y_qr_u8: Any,
    y_sr_u8: Any,
    *,
    m: int | None,
    d: int | None,
    nk: Any | None,
    target: str | None,
    stream: Any,
    pdl: bool,
) -> None:
    eff_m = int(gate.shape[0]) if m is None else int(m)
    eff_d = int(gate.shape[1]) if d is None else int(d)
    if eff_m <= 0:
        return
    validate_mx8_width(eff_d, kernel_name="launch_gated_fwd_mx8")
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_kernel_fn(target, eff_d, pdl=use_pdl)
    gx = ((eff_m + 127) // 128) * 16
    nk.call(
        int(gate.data_ptr()),
        int(up.data_ptr()),
        int(y_bf16.data_ptr()),
        int(y_qr_u8.data_ptr()),
        int(y_sr_u8.data_ptr()),
        eff_m,
        eff_d,
        int(gx),
        stream=stream,
        ref=gate,
        keep_tensors=(gate, up, y_bf16, y_qr_u8, y_sr_u8),
    )


def _launch_gated_packed_fwd_mx8(
    get_kernel_fn: Any,
    gate_up: Any,
    y_bf16: Any,
    y_qr_u8: Any,
    y_sr_u8: Any,
    *,
    m: int | None,
    d: int | None,
    nk: Any | None,
    target: str | None,
    stream: Any,
    pdl: bool,
) -> None:
    eff_m = int(math.prod(gate_up.shape[:-1])) if m is None else int(m)
    eff_d = (int(gate_up.shape[-1]) // 2) if d is None else int(d)
    if eff_m <= 0:
        return
    validate_mx8_width(eff_d, kernel_name="launch_gated_packed_fwd_mx8")
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_kernel_fn(target, eff_d, pdl=use_pdl)
    gx = ((eff_m + 127) // 128) * 16
    nk.call(
        int(gate_up.data_ptr()),
        0,
        int(y_bf16.data_ptr()),
        int(y_qr_u8.data_ptr()),
        int(y_sr_u8.data_ptr()),
        eff_m,
        eff_d,
        int(gx),
        stream=stream,
        ref=gate_up,
        keep_tensors=(gate_up, y_bf16, y_qr_u8, y_sr_u8),
    )


def _launch_gated_packed_fwd(
    get_kernel_fn: Any,
    nk: Any,
    gate_up: Any,
    y: Any,
    *,
    m: int,
    d: int,
    dt_in: str,
    dt_out: str,
    stream: Any,
    pdl: bool,
) -> None:
    mi, di = int(m), int(d)
    if mi <= 0 or di <= 0:
        return
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_kernel_fn(None, dt_in, dt_out, pdl=use_pdl)
    vec = _gelu_vec_width(nk.target, dt_in, dt_out)
    row_vecs = (di + vec - 1) // vec
    mag, sh1, sh2 = _u32_div_magic(row_vecs)
    gx = (mi * row_vecs + 255) // 256
    nk.call(
        int(gate_up.data_ptr()),
        int(y.data_ptr()),
        mi,
        di,
        row_vecs,
        mag,
        sh1,
        sh2,
        int(gx),
        stream=stream,
        ref=gate_up,
        keep_tensors=(gate_up, y),
    )


def _launch_gated_packed_bwd(
    get_kernel_fn: Any,
    nk: Any,
    gate_up: Any,
    dy: Any,
    d_gate_up: Any,
    *,
    m: int,
    d: int,
    dt_in: str,
    dt_dy: str,
    dt_dx: str,
    stream: Any,
    pdl: bool,
) -> None:
    mi, di = int(m), int(d)
    if mi <= 0 or di <= 0:
        return
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_kernel_fn(None, dt_in, dt_dy, dt_dx, pdl=use_pdl)
    vec = _gelu_vec_width(nk.target, dt_in, dt_dy, dt_dx)
    row_vecs = (di + vec - 1) // vec
    mag, sh1, sh2 = _u32_div_magic(row_vecs)
    gx = (mi * row_vecs + 255) // 256
    nk.call(
        int(gate_up.data_ptr()),
        int(dy.data_ptr()),
        int(d_gate_up.data_ptr()),
        mi,
        di,
        row_vecs,
        mag,
        sh1,
        sh2,
        int(gx),
        stream=stream,
        ref=gate_up,
        keep_tensors=(gate_up, dy, d_gate_up),
    )


def launch_swiglu_fwd_mx8(
    gate: Any,
    up: Any,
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
    _launch_gated_fwd_mx8(
        get_swiglu_fwd_mx8_kernel, gate, up, y_bf16, y_qr_u8, y_sr_u8, m=m, d=d, nk=nk, target=target, stream=stream, pdl=pdl
    )


def launch_swiglu_packed_fwd_mx8(
    gate_up: Any,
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
    _launch_gated_packed_fwd_mx8(
        get_swiglu_packed_fwd_mx8_kernel,
        gate_up,
        y_bf16,
        y_qr_u8,
        y_sr_u8,
        m=m,
        d=d,
        nk=nk,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def launch_swiglu_packed_fwd(
    nk: Any,
    gate_up: Any,
    y: Any,
    *,
    m: int,
    d: int,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    _launch_gated_packed_fwd(
        get_swiglu_packed_fwd_kernel, nk, gate_up, y, m=m, d=d, dt_in=dt_in, dt_out=dt_out, stream=stream, pdl=pdl
    )


def launch_swiglu_packed_bwd(
    nk: Any,
    gate_up: Any,
    dy: Any,
    d_gate_up: Any,
    *,
    m: int,
    d: int,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    _launch_gated_packed_bwd(
        get_swiglu_packed_bwd_kernel,
        nk,
        gate_up,
        dy,
        d_gate_up,
        m=m,
        d=d,
        dt_in=dt_in,
        dt_dy=dt_dy,
        dt_dx=dt_dx,
        stream=stream,
        pdl=pdl,
    )


def launch_geglu_fwd_mx8(
    gate: Any,
    up: Any,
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
    _launch_gated_fwd_mx8(
        get_geglu_fwd_mx8_kernel, gate, up, y_bf16, y_qr_u8, y_sr_u8, m=m, d=d, nk=nk, target=target, stream=stream, pdl=pdl
    )


def launch_geglu_packed_fwd_mx8(
    gate_up: Any,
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
    _launch_gated_packed_fwd_mx8(
        get_geglu_packed_fwd_mx8_kernel,
        gate_up,
        y_bf16,
        y_qr_u8,
        y_sr_u8,
        m=m,
        d=d,
        nk=nk,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def launch_geglu_fwd(
    nk: Any,
    gate: Any,
    up: Any,
    y: Any,
    *,
    numel: int,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    n = int(numel)
    if n <= 0:
        return
    use_pdl = bool(pdl)
    if nk is None:
        nk = get_geglu_fwd_kernel(None, dt_g, dt_u, dt_out, pdl=use_pdl)
    vec = _gelu_vec_width(nk.target, dt_g, dt_u, dt_out)
    gx = ((n + vec - 1) // vec + 255) // 256
    nk.call(
        int(gate.data_ptr()),
        int(up.data_ptr()),
        int(y.data_ptr()),
        n,
        int(gx),
        stream=stream,
        ref=gate,
        keep_tensors=(gate, up, y),
    )


def launch_geglu_bwd(
    nk: Any,
    gate: Any,
    up: Any,
    dy: Any,
    *,
    dg: Any | None = None,
    du: Any | None = None,
    numel: int,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    n = int(numel)
    if n <= 0 or (dg is None and du is None):
        return
    use_pdl = bool(pdl)
    need_dg, need_du = dg is not None, du is not None
    if nk is None:
        nk = get_geglu_bwd_kernel(
            None, dt_g, dt_u, dt_dy, dt_dg, dt_du, need_dg=need_dg, need_du=need_du, pdl=use_pdl
        )
    active_dts = [dt_g, dt_dy]
    if need_dg:
        active_dts.extend([dt_u, dt_dg])
    if need_du:
        active_dts.append(dt_du)
    vec = _gelu_vec_width(nk.target, *active_dts)
    gx = ((n + vec - 1) // vec + 255) // 256
    nk.call(
        int(gate.data_ptr()),
        int(up.data_ptr()) if up is not None else 0,
        int(dy.data_ptr()),
        int(dg.data_ptr()) if dg is not None else 0,
        int(du.data_ptr()) if du is not None else 0,
        n,
        int(gx),
        stream=stream,
        ref=gate,
        keep_tensors=(gate, up, dy, dg, du),
    )


def launch_geglu_packed_fwd(
    nk: Any,
    gate_up: Any,
    y: Any,
    *,
    m: int,
    d: int,
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    _launch_gated_packed_fwd(
        get_geglu_packed_fwd_kernel, nk, gate_up, y, m=m, d=d, dt_in=dt_in, dt_out=dt_out, stream=stream, pdl=pdl
    )


def launch_geglu_packed_bwd(
    nk: Any,
    gate_up: Any,
    dy: Any,
    d_gate_up: Any,
    *,
    m: int,
    d: int,
    dt_in: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    stream: Any = None,
    pdl: bool = True,
) -> None:
    _launch_gated_packed_bwd(
        get_geglu_packed_bwd_kernel,
        nk,
        gate_up,
        dy,
        d_gate_up,
        m=m,
        d=d,
        dt_in=dt_in,
        dt_dy=dt_dy,
        dt_dx=dt_dx,
        stream=stream,
        pdl=pdl,
    )


__all__ = [
    "GatedActKind",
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
    "compile_swiglu_fwd_mx8",
    "compile_swiglu_fwd_mx8_cubin",
    "compile_swiglu_packed_bwd_cubin",
    "compile_swiglu_packed_fwd_cubin",
    "compile_swiglu_packed_fwd_mx8",
    "compile_swiglu_packed_fwd_mx8_cubin",
    "generate_gated_act_bwd_ptx",
    "generate_gated_act_fwd_mx8_ptx",
    "generate_gated_act_fwd_ptx",
    "generate_geglu_bwd_ptx",
    "generate_geglu_fwd_mx8_ptx",
    "generate_geglu_fwd_ptx",
    "generate_geglu_packed_bwd_ptx",
    "generate_geglu_packed_fwd_mx8_ptx",
    "generate_geglu_packed_fwd_ptx",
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
    "launch_swiglu_fwd_mx8",
    "launch_swiglu_packed_bwd",
    "launch_swiglu_packed_fwd",
    "launch_swiglu_packed_fwd_mx8",
]
