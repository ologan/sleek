# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 compilers for generic Masterless BF16-SR ``AdamW`` and GPU ``tick_u32`` kernels.

Notes on Blackwell hardware stochastic rounding (``cvt.rs.bf16x2.f32``):
  - Under ``ptxas 13.5``, ``cvt.rs.bf16x2.f32`` assembles ONLY on arch-specific datacenter
    Blackwell targets ``sm_100a`` and ``sm_103a``.
  - Portable family targets (``sm_100f``, ``sm_103f``) and workstation Blackwell targets
    (``sm_120a``, ``sm_121a``) emit exact IEEE-safe software bit-add stochastic rounding
    (unbiased for positive/negative finite floats, NaN/Inf preserving, 0 B stack spills).
"""
from __future__ import annotations

import functools

from ..ptx import compile_ptx_to_cubin
from ..quant import (
    emit_ptx_load_elem,
    emit_ptx_lowbias32,
    emit_ptx_store_param,
    supports_hw_bf16_sr,
)


def _ptx_version_for(target: str) -> str:
    return "9.5" if str(target).strip().lower().startswith(("sm_107", "sm_110")) else "8.8"


def generate_adamw_bf16_sr_ptx(
    *,
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    with_lr_scale: bool = False,
) -> tuple[str, str]:
    """Generate clean-room PTX for Masterless BF16 Stochastic-Rounding AdamW (FP32 m, v; no master copy).

    When ``with_lr_scale=True``, accepts ``.param .f32 p_lr_scale`` (between ``p_param_id`` and ``p_wd``)
    and computes ``%lr_eff = %lr_base * %lr_scale`` for both decoupled weight decay and step updates.
    """
    hw_rs = supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not supports_hw_bf16_sr(target):
        hw_rs = False
    ptx_ver = _ptx_version_for(target)
    lrs_sfx = "_lrs" if with_lr_scale else ""
    kname = f"sleek_adamw_bf16_sr{lrs_sfx}_{dt_g}_hw{int(hw_rs)}"
    params_block: list[str] = [
        "    .param .u64 p_param,",
        "    .param .u64 p_grad,",
        "    .param .u64 p_m,",
        "    .param .u64 p_v,",
        "    .param .u64 p_lr,",
        "    .param .u64 p_inv_bc1,",
        "    .param .u64 p_inv_bc2,",
        "    .param .u64 p_clip_scale,",
        "    .param .u64 p_step_u32,",
        "    .param .u32 p_numel,",
        "    .param .u32 p_seed,",
        "    .param .u32 p_param_id,",
    ]
    if with_lr_scale:
        params_block.append("    .param .f32 p_lr_scale,")
    params_block.extend(
        [
            "    .param .f32 p_wd,",
            "    .param .f32 p_b1,",
            "    .param .f32 p_b2,",
            "    .param .f32 p_eps",
        ]
    )
    lr_reg = "%lr_eff" if with_lr_scale else "%lr"
    lr_reg_decl = (
        "    .reg .f32 %lr_base, %lr_scale, %lr_eff, %inv_bc1, %inv_bc2, %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps, %decay;"
        if with_lr_scale
        else "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps, %decay;"
    )
    lr_load_lines = (
        [
            "    ld.param.u64 %rd_sc, [p_lr];         ld.global.f32 %lr_base, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];    ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];    ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale]; ld.global.f32 %clip_s, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_step_u32];   ld.global.u32 %step, [%rd_sc];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %pid, [p_param_id];",
            "    ld.param.f32 %lr_scale, [p_lr_scale];",
            "    mul.f32 %lr_eff, %lr_base, %lr_scale;",
        ]
        if with_lr_scale
        else [
            "    ld.param.u64 %rd_sc, [p_lr];         ld.global.f32 %lr, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];    ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];    ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale]; ld.global.f32 %clip_s, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_step_u32];   ld.global.u32 %step, [%rd_sc];",
            "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %pid, [p_param_id];",
        ]
    )
    lines: list[str] = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        *params_block,
        ") {",
        "    .reg .pred %p_ok, %p_fin;",
        "    .reg .b16 %tmp_h0, %sr_u16, %rn_u16;",
        "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %idx, %numel, %seed, %pid, %step, %rng_u0, %tmp_u<3>;",
        "    .reg .b32 %rs_d, %rs_r;",
        "    .reg .u64 %rd_p, %rd_g, %rd_m, %rd_v, %rd_sc, %tmp_rd0;",
        lr_reg_decl,
        "    .reg .f32 %pval, %gval, %mv, %vv, %m_hat, %v_hat, %denom, %upd, %p_new, %tmp_f0;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.lt.u32 %p_ok, %idx, %numel;",
        "    @!%p_ok bra EXIT;",
        "",
        "    ld.param.u64 %rd_p, [p_param];",
        "    ld.param.u64 %rd_g, [p_grad];",
        "    ld.param.u64 %rd_m, [p_m];",
        "    ld.param.u64 %rd_v, [p_v];",
        *lr_load_lines,
        "    ld.param.f32 %wd, [p_wd];",
        "    ld.param.f32 %b1, [p_b1];",
        "    ld.param.f32 %b2, [p_b2];",
        "    ld.param.f32 %eps, [p_eps];",
        "    sub.f32 %one_m_b1, 0f3F800000, %b1;",
        "    sub.f32 %one_m_b2, 0f3F800000, %b2;",
        f"    mul.f32 %tmp_f0, {lr_reg}, %wd;",
        "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
    ]
    emit_ptx_load_elem(lines, "bfloat16", "%rd_p", "%idx", "%pval", "%p_ok")
    emit_ptx_load_elem(lines, dt_g, "%rd_g", "%idx", "%gval", "%p_ok")
    lines.extend(
        [
            "    mul.f32 %gval, %gval, %clip_s;",
            "    mul.wide.u32 %tmp_rd0, %idx, 4;",
            "    add.u64 %tmp_rd0, %rd_m, %tmp_rd0;",
            "    ld.global.f32 %mv, [%tmp_rd0];",
            "    mul.f32 %mv, %b1, %mv;",
            "    fma.rn.f32 %mv, %one_m_b1, %gval, %mv;",
            "    st.global.f32 [%tmp_rd0], %mv;",
            "    mul.wide.u32 %tmp_rd0, %idx, 4;",
            "    add.u64 %tmp_rd0, %rd_v, %tmp_rd0;",
            "    ld.global.f32 %vv, [%tmp_rd0];",
            "    mul.f32 %tmp_f0, %gval, %gval;",
            "    mul.f32 %vv, %b2, %vv;",
            "    fma.rn.f32 %vv, %one_m_b2, %tmp_f0, %vv;",
            "    st.global.f32 [%tmp_rd0], %vv;",
            "    mul.f32 %m_hat, %mv, %inv_bc1;",
            "    mul.f32 %v_hat, %vv, %inv_bc2;",
            "    sqrt.rn.f32 %denom, %v_hat;",
            "    add.f32 %denom, %denom, %eps;",
            "    div.rn.f32 %upd, %m_hat, %denom;",
            "    mul.f32 %p_new, %pval, %decay;",
            "    neg.f32 %upd, %upd;",
            f"    fma.rn.f32 %p_new, {lr_reg}, %upd, %p_new;",
        ]
    )
    emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", "%idx", "0x00000000")
    emit_ptx_store_param(
        lines,
        "bfloat16",
        "%rd_p",
        "%idx",
        "%p_new",
        "%rng_u0",
        "%p_ok",
        stochastic_rounding=True,
        use_hw_cvt_rs=hw_rs,
    )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_tick_u32_ptx(*, target: str, with_clip: bool) -> tuple[str, str]:
    """1-thread pure-PTX tick kernel updating ``step_u32, b1p, b2p, inv_bc1, inv_bc2, inv_bc2_next`` (+ clip)."""
    ptx_ver = _ptx_version_for(target)
    kname = f"sleek_opt_tick_{'clip' if with_clip else 'noclip'}"
    lines: list[str] = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_step_u32,",
        "    .param .u64 p_b1p,",
        "    .param .u64 p_b2p,",
        "    .param .u64 p_inv_bc1,",
        "    .param .u64 p_inv_bc2,",
        "    .param .u64 p_inv_bc2_next,",
    ]
    if with_clip:
        lines.extend(
            [
                "    .param .u64 p_total_sq,",
                "    .param .u64 p_grad_norm,",
                "    .param .u64 p_clip_scale,",
                "    .param .f32 p_max_norm,",
            ]
        )
    lines.extend(
        [
            "    .param .f32 p_b1,",
            "    .param .f32 p_b2",
            ") {",
            "    .reg .pred %p_clip;",
            "    .reg .u32 %st;",
            "    .reg .u64 %rd0;",
            "    .reg .f32 %b1, %b2, %b1p, %b2p, %b2p_n, %t0, %ib1, %ib2, %ib2n;",
        ]
    )
    if with_clip:
        lines.append("    .reg .f32 %tsq, %gn, %mn, %cs;")
    lines.extend(
        [
            "    ld.param.u64 %rd0, [p_step_u32];",
            "    ld.global.u32 %st, [%rd0];",
            "    add.u32 %st, %st, 1;",
            "    st.global.u32 [%rd0], %st;",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.u64 %rd0, [p_b1p];",
            "    ld.global.f32 %b1p, [%rd0];",
            "    mul.f32 %b1p, %b1p, %b1;",
            "    st.global.f32 [%rd0], %b1p;",
            "    ld.param.u64 %rd0, [p_b2p];",
            "    ld.global.f32 %b2p, [%rd0];",
            "    mul.f32 %b2p, %b2p, %b2;",
            "    st.global.f32 [%rd0], %b2p;",
            "    sub.f32 %t0, 0f3F800000, %b1p;",
            "    div.rn.f32 %ib1, 0f3F800000, %t0;",
            "    ld.param.u64 %rd0, [p_inv_bc1];",
            "    st.global.f32 [%rd0], %ib1;",
            "    sub.f32 %t0, 0f3F800000, %b2p;",
            "    div.rn.f32 %ib2, 0f3F800000, %t0;",
            "    ld.param.u64 %rd0, [p_inv_bc2];",
            "    st.global.f32 [%rd0], %ib2;",
            "    mul.f32 %b2p_n, %b2p, %b2;",
            "    sub.f32 %t0, 0f3F800000, %b2p_n;",
            "    div.rn.f32 %ib2n, 0f3F800000, %t0;",
            "    ld.param.u64 %rd0, [p_inv_bc2_next];",
            "    st.global.f32 [%rd0], %ib2n;",
        ]
    )
    if with_clip:
        lines.extend(
            [
                "    ld.param.u64 %rd0, [p_total_sq];",
                "    ld.global.f32 %tsq, [%rd0];",
                "    sqrt.rn.f32 %gn, %tsq;",
                "    ld.param.u64 %rd0, [p_grad_norm];",
                "    st.global.f32 [%rd0], %gn;",
                "    ld.param.f32 %mn, [p_max_norm];",
                "    setp.gt.f32 %p_clip, %gn, %mn;",
                "    add.f32 %t0, %gn, 0f358637BD;",
                "    div.rn.f32 %cs, %mn, %t0;",
                "    selp.f32 %cs, %cs, 0f3F800000, %p_clip;",
                "    ld.param.u64 %rd0, [p_clip_scale];",
                "    st.global.f32 [%rd0], %cs;",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=64)
def compile_adamw_bf16_sr_cubin(
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    with_lr_scale: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check the Masterless BF16-SR AdamW kernel."""
    kname, ptx = generate_adamw_bf16_sr_ptx(
        target=target,
        dt_g=dt_g,
        use_hw_cvt_rs=use_hw_cvt_rs,
        with_lr_scale=with_lr_scale,
    )
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=16)
def compile_tick_u32_cubin(
    target: str,
    with_clip: bool,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check the 1-thread GPU ``tick_u32`` scalar/clip kernel."""
    kname, ptx = generate_tick_u32_ptx(target=target, with_clip=with_clip)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


__all__ = [
    "generate_adamw_bf16_sr_ptx",
    "generate_tick_u32_ptx",
    "compile_adamw_bf16_sr_cubin",
    "compile_tick_u32_cubin",
]
