# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL Layer-2 AOT compilers & launchers for BF16-SR ``AdamW``, GPU ``tick_u32``, and MT grad/loss ops.

All five kernels (``adamw_bf16_sr``, ``tick_u32``, ``mt_grad_accum_f32``, ``mt_grad_scale_f32``,
and ``loss_accum_f32``) are compiled via ``sleek.autograd._cute_optim`` (CuTe DSL -> Layer-2 AOT
``.so`` + cached PTX) with zero hand-written PTX strings.

Notes on Blackwell hardware stochastic rounding (``cvt.rs.bf16x2.f32``):
  - Under ``ptxas 13.5``, ``cvt.rs.bf16x2.f32`` assembles ONLY on arch-specific datacenter
    Blackwell targets ``sm_100a``, ``sm_103a``, and ``sm_107a``.
  - Portable family targets (``sm_100f``, ``sm_103f``, ``sm_107f``) and workstation Blackwell
    targets (``sm_120a``, ``sm_121a``) emit exact IEEE-safe software bit-add stochastic rounding
    (unbiased for positive/negative finite floats, NaN/Inf preserving, 0 B stack spills).
"""
from __future__ import annotations

from typing import Any

from .._aot import dsl_ptx_for
from ..ptx import (
    ptx_version_for,
    supports_f32x2,
    supports_pdl,
)
from ._cute_optim import (
    CuteScalarLaunch,
    _aot_to_cubin_tuple,
    _extract_ptx_entry_name,
    compile_adamw_bf16_sr_aot,
    compile_loss_accum_f32_aot,
    compile_mt_grad_accum_f32_aot,
    compile_mt_grad_scale_f32_aot,
    compile_tick_u32_aot,
)
from ._kernels._common import cached_cubin

# Backwards-compatible private aliases (used by _optim_base.py, _optim.py, _gpu_runner.py)
_target_supports_pdl = supports_pdl
_target_supports_f32x2 = supports_f32x2
_ptx_version_for = ptx_version_for


def generate_adamw_bf16_sr_ptx(
    *,
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    with_lr_scale: bool = False,
    device_seed: bool = False,
    with_found_inf: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for Masterless BF16 Stochastic-Rounding ``AdamW``."""
    use_pdl = bool(pdl) and supports_pdl(target)
    art = compile_adamw_bf16_sr_aot(
        target=target,
        dt_g=dt_g,
        use_hw_cvt_rs=use_hw_cvt_rs,
        with_lr_scale=with_lr_scale,
        device_seed=device_seed,
        with_found_inf=with_found_inf,
        pdl=use_pdl,
        allow_spill=False,
    )
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_tick_u32_ptx(
    *,
    target: str,
    with_clip: bool,
    with_grad_scale: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-thread GPU ``tick_u32`` kernel."""
    use_pdl = bool(pdl) and supports_pdl(target)
    art = compile_tick_u32_aot(
        target=target,
        with_clip=with_clip,
        with_grad_scale=with_grad_scale,
        pdl=use_pdl,
        allow_spill=False,
    )
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_mt_grad_accum_f32_ptx(
    target: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-launch persistent MT FP32 grad accum."""
    art = compile_mt_grad_accum_f32_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_mt_grad_scale_f32_ptx(
    target: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-launch persistent MT FP32 grad scale."""
    art = compile_mt_grad_scale_f32_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_loss_accum_f32_ptx(
    target: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-thread GPU scalar loss accum/reset."""
    art = compile_loss_accum_f32_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


@cached_cubin(maxsize=64)
def compile_adamw_bf16_sr_cubin(
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    with_lr_scale: bool = False,
    device_seed: bool = False,
    with_found_inf: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check the CuTe DSL Masterless BF16-SR ``AdamW`` kernel."""
    use_pdl = bool(pdl) and supports_pdl(target)
    art = compile_adamw_bf16_sr_aot(
        target=target,
        dt_g=dt_g,
        use_hw_cvt_rs=use_hw_cvt_rs,
        with_lr_scale=with_lr_scale,
        device_seed=device_seed,
        with_found_inf=with_found_inf,
        pdl=use_pdl,
        allow_spill=allow_spill,
    )
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=32)
def compile_tick_u32_cubin(
    target: str,
    with_clip: bool,
    allow_spill: bool = False,
    with_grad_scale: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check the CuTe DSL 1-thread GPU ``tick_u32`` kernel."""
    use_pdl = bool(pdl) and supports_pdl(target)
    art = compile_tick_u32_aot(
        target=target,
        with_clip=with_clip,
        with_grad_scale=with_grad_scale,
        pdl=use_pdl,
        allow_spill=allow_spill,
    )
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=16)
def compile_mt_grad_accum_f32_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL 1-launch MT FP32 grad-accum kernel."""
    art = compile_mt_grad_accum_f32_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=16)
def compile_mt_grad_scale_f32_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL 1-launch MT FP32 grad-scale kernel."""
    art = compile_mt_grad_scale_f32_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=16)
def compile_loss_accum_f32_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL 1-thread GPU scalar loss-accum kernel."""
    art = compile_loss_accum_f32_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=32)


class _NoOpScalarLaunch:
    """Zero-element no-op launcher matching the ``CuteScalarLaunch`` callable interface."""

    __slots__ = ("name", "_keep")

    def __init__(self, name: str = "adamw_bf16_sr_noop", keep: tuple[Any, ...] = ()) -> None:
        self.name = name
        self._keep = keep

    def launch(self, stream: Any = None) -> None:
        del stream

    __call__ = launch


def prepare_adamw_bf16_sr_launch(
    *,
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None,
    allow_spill: bool,
    pdl: bool,
    p: Any,
    g: Any,
    m_t: Any,
    v_t: Any,
    s_lr: Any,
    s_inv_bc1: Any,
    s_inv_bc2: Any,
    s_clip_scale: Any,
    step_buf: Any,
    numel: int,
    s_seed: Any,
    param_id: int,
    lr_scale: float,
    wd_eff: float,
    b1: float,
    b2: float,
    eps: float,
    found_inf: Any | None = None,
) -> CuteScalarLaunch | _NoOpScalarLaunch:
    """Prepare a zero-allocation Layer-2 ``CuteScalarLaunch`` handle for Masterless BF16-SR ``AdamW``."""
    n_el = int(numel)
    if n_el < 0:
        raise ValueError(f"prepare_adamw_bf16_sr_launch: numel must be >= 0, got {numel}")
    if n_el == 0:
        return _NoOpScalarLaunch()
    has_finf = found_inf is not None
    art = compile_adamw_bf16_sr_aot(
        target=target,
        dt_g=dt_g,
        use_hw_cvt_rs=use_hw_cvt_rs,
        with_lr_scale=True,
        device_seed=True,
        with_found_inf=has_finf,
        pdl=pdl,
        allow_spill=allow_spill,
    )
    grid_x = (n_el + 255) // 256
    typed_args: list[tuple[str, Any]] = [
        ("u64", p),
        ("u64", g),
        ("u64", m_t),
        ("u64", v_t),
        ("u64", s_lr),
        ("u64", s_inv_bc1),
        ("u64", s_inv_bc2),
        ("u64", s_clip_scale),
        ("u64", step_buf),
        ("u32", n_el),
        ("u64", s_seed),
        ("u32", int(param_id)),
        ("f32", float(lr_scale)),
        ("f32", float(wd_eff)),
        ("f32", float(b1)),
        ("f32", float(b2)),
        ("f32", float(eps)),
    ]
    if has_finf:
        typed_args.append(("u64", found_inf))
    typed_args.append(("i32", int(grid_x)))
    return CuteScalarLaunch(art, typed_args)


__all__ = [
    "_target_supports_f32x2",
    "_target_supports_pdl",
    "compile_adamw_bf16_sr_cubin",
    "compile_loss_accum_f32_cubin",
    "compile_mt_grad_accum_f32_cubin",
    "compile_mt_grad_scale_f32_cubin",
    "compile_tick_u32_cubin",
    "generate_adamw_bf16_sr_ptx",
    "generate_loss_accum_f32_ptx",
    "generate_mt_grad_accum_f32_ptx",
    "generate_mt_grad_scale_f32_ptx",
    "generate_tick_u32_ptx",
    "prepare_adamw_bf16_sr_launch",
]
