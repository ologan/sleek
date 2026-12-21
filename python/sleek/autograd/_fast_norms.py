# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell fast single-pass PTX kernels for norms backward, vectorized CE, and GQA dK/dV fold.

All kernels enforce ``0 B`` local-memory stack spills via ``ptxas -v`` across ``sm_120a``, ``sm_100f``,
and ``sm_103f``, are 100% bit-deterministic, 100% ``CUDAGraph``-capturable, and 100% PyTorch-free.
"""
from __future__ import annotations

import functools
from typing import Any

from .._ptx_runtime import (
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

FAST_NORM_MAX_CTAS = 64


def norm_bwd_v4_chunks(d: int) -> int:
    """Return specialized ``v2.b32`` (4-BF16) chunk count per thread for ``256``-thread single-pass norm backward."""
    if d <= 1024:
        return 1
    if d <= 2048:
        return 2
    if d <= 4096:
        return 4
    raise ValueError(f"fast single-pass RMSNorm backward supports D <= 4096, got {d}")


def generate_rmsnorm_bwd_fused_ptx(
    *,
    target: str,
    with_dh_in: bool,
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    n_v4_chunks: int = 1,
    dt_grad: str = "bfloat16",
) -> tuple[str, str]:
    """Vectorized 4-wide single-pass fused ``[Add+]RMSNorm`` backward with CTA-partial ``dw``.

    Supports BF16 ``h`` with ``dt_w in {"bfloat16", "float32"}``, ``dt_grad in {"bfloat16", "float32"}``
    (for ``dy``, ``dh_in``, ``dx``, and optional ``dres``), optional fused incoming residual gradient
    ``dh_in``, optional fused dual store ``(dx, dres)``, and ``D <= 4096`` with ``D % 4 == 0`` using
    register-resident ``w`` and ``dw`` accumulators.
    """
    if dt_w not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported weight dtype for fast RMSNorm backward: {dt_w!r}")
    if dt_grad not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported gradient dtype for fast RMSNorm backward: {dt_grad!r}")
    if n_v4_chunks not in (1, 2, 4):
        raise ValueError(f"n_v4_chunks must be 1, 2, or 4, got {n_v4_chunks}")

    n_e = 4 * n_v4_chunks
    g_tag = "_g32" if dt_grad == "float32" else ""
    kname = (
        f"sleek_{'add_' if with_dh_in else ''}rmsnorm_bwd_v4_"
        f"{'w32' if dt_w == 'float32' else 'w16'}_{'2out' if two_dx_out else '1out'}_c{n_v4_chunks}{g_tag}"
    )
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_h,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dy,",
    ]
    if with_dh_in:
        lines.append("    .param .u64 p_dh_in,")
    lines.extend(
        [
            "    .param .u64 p_rstd,",
            "    .param .u64 p_dx,",
        ]
    )
    if two_dx_out:
        lines.append("    .param .u64 p_dres,")
    lines.extend(
        [
            "    .param .u64 p_dw_part,",
            "    .param .u32 p_m,",
            "    .param .u32 p_d,",
            "    .param .u32 p_grid_x,",
            "    .param .f32 p_inv_d",
            ") {",
            "    .shared .align 4 .f32 sm_dot[8];",
            "    .reg .pred %p_ok, %p_c, %p_l0;",
            "    .reg .b16 %h<4>;",
            "    .reg .b32 %u0, %u1;",
            "    .reg .u32 %r_tid, %r_cta, %lane, %warp, %m, %d, %d4, %gx, %row, %c4;",
            "    .reg .u64 %rd_h, %rd_w, %rd_dy, %rd_dhi, %rd_rs, %rd_dx, %rd_dr, %rd_dwp, %row_off, %g_off, %p_off, %tmp_rd0;",
            "    .reg .f32 %inv_d, %rs, %hv, %dyv, %dhiv, %dot, %sh, %dxv, %acc, %gv<4>;",
            f"    .reg .f32 %w_reg<{n_e}>, %dw_reg<{n_e}>, %xh_reg<{n_e}>, %dyw_reg<{n_e}>;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_cta, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp, %r_tid, 5;",
            "    ld.param.u64 %rd_h, [p_h];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u64 %rd_dy, [p_dy];",
        ]
    )
    if with_dh_in:
        lines.append("    ld.param.u64 %rd_dhi, [p_dh_in];")
    lines.extend(
        [
            "    ld.param.u64 %rd_rs, [p_rstd];",
            "    ld.param.u64 %rd_dx, [p_dx];",
        ]
    )
    if two_dx_out:
        lines.append("    ld.param.u64 %rd_dr, [p_dres];")
    lines.extend(
        [
            "    ld.param.u64 %rd_dwp, [p_dw_part];",
            "    ld.param.u32 %m, [p_m];",
            "    ld.param.u32 %d, [p_d];",
            "    shr.u32 %d4, %d, 2;",
            "    ld.param.u32 %gx, [p_grid_x];",
            "    ld.param.f32 %inv_d, [p_inv_d];",
            "",
            "    // Preload w[4*(tid + 256*c) .. +3] into registers",
        ]
    )
    for c in range(n_v4_chunks):
        b = 4 * c
        lines.extend(
            [
                f"    add.u32 %c4, %r_tid, {256 * c};",
                "    setp.lt.u32 %p_c, %c4, %d4;",
            ]
        )
        for j in range(4):
            lines.append(f"    mov.f32 %w_reg{b + j}, 0f00000000;")
            lines.append(f"    mov.f32 %dw_reg{b + j}, 0f00000000;")
        lines.append(f"    @!%p_c bra SKIP_W_{c};")
        if dt_w == "float32":
            lines.extend(
                [
                    "    mul.wide.u32 %tmp_rd0, %c4, 16;",
                    "    add.u64 %tmp_rd0, %rd_w, %tmp_rd0;",
                    f"    ld.global.v4.f32 {{%w_reg{b}, %w_reg{b + 1}, %w_reg{b + 2}, %w_reg{b + 3}}}, [%tmp_rd0];",
                ]
            )
        else:
            lines.extend(
                [
                    "    mul.wide.u32 %tmp_rd0, %c4, 8;",
                    "    add.u64 %tmp_rd0, %rd_w, %tmp_rd0;",
                    "    ld.global.v2.b32 {%u0, %u1}, [%tmp_rd0];",
                    "    mov.b32 {%h0, %h1}, %u0;",
                    "    mov.b32 {%h2, %h3}, %u1;",
                    f"    cvt.f32.bf16 %w_reg{b}, %h0;",
                    f"    cvt.f32.bf16 %w_reg{b + 1}, %h1;",
                    f"    cvt.f32.bf16 %w_reg{b + 2}, %h2;",
                    f"    cvt.f32.bf16 %w_reg{b + 3}, %h3;",
                ]
            )
        lines.append(f"SKIP_W_{c}:")

    lines.extend(
        [
            "",
            "    mov.u32 %row, %r_cta;",
            "LOOP_ROW:",
            "    setp.ge.u32 %p_ok, %row, %m;",
            "    @%p_ok bra DONE_ROWS;",
            "    mul.wide.u32 %tmp_rd0, %row, 4;",
            "    add.u64 %tmp_rd0, %rd_rs, %tmp_rd0;",
            "    ld.global.f32 %rs, [%tmp_rd0];",
            "    mul.wide.u32 %row_off, %row, %d;",
            "    shl.b64 %row_off, %row_off, 1;",
            *(["    shl.b64 %g_off, %row_off, 1;"] if dt_grad == "float32" else []),
            "    mov.f32 %dot, 0f00000000;",
        ]
    )

    for c in range(n_v4_chunks):
        b = 4 * c
        lines.extend(
            [
                f"    add.u32 %c4, %r_tid, {256 * c};",
                "    setp.lt.u32 %p_c, %c4, %d4;",
                f"    @!%p_c bra SKIP_LD_{c};",
                "    mul.wide.u32 %tmp_rd0, %c4, 8;",
                "    add.u64 %p_off, %row_off, %tmp_rd0;",
                "    add.u64 %tmp_rd0, %rd_h, %p_off;",
                "    ld.global.v2.b32 {%u0, %u1}, [%tmp_rd0];",
                "    mov.b32 {%h0, %h1}, %u0;",
                "    mov.b32 {%h2, %h3}, %u1;",
            ]
        )
        for j in range(4):
            lines.extend(
                [
                    f"    cvt.f32.bf16 %hv, %h{j};",
                    f"    mul.f32 %xh_reg{b + j}, %hv, %rs;",
                ]
            )
        if dt_grad == "float32":
            lines.extend(
                [
                    "    mul.wide.u32 %tmp_rd0, %c4, 16;",
                    "    add.u64 %tmp_rd0, %g_off, %tmp_rd0;",
                    "    add.u64 %tmp_rd0, %rd_dy, %tmp_rd0;",
                    "    ld.global.v4.f32 {%gv0, %gv1, %gv2, %gv3}, [%tmp_rd0];",
                ]
            )
            for j in range(4):
                lines.extend(
                    [
                        f"    mul.f32 %dyw_reg{b + j}, %gv{j}, %w_reg{b + j};",
                        f"    fma.rn.f32 %dot, %dyw_reg{b + j}, %xh_reg{b + j}, %dot;",
                        f"    fma.rn.f32 %dw_reg{b + j}, %gv{j}, %xh_reg{b + j}, %dw_reg{b + j};",
                    ]
                )
        else:
            lines.extend(
                [
                    "    add.u64 %tmp_rd0, %rd_dy, %p_off;",
                    "    ld.global.v2.b32 {%u0, %u1}, [%tmp_rd0];",
                    "    mov.b32 {%h0, %h1}, %u0;",
                    "    mov.b32 {%h2, %h3}, %u1;",
                ]
            )
            for j in range(4):
                lines.extend(
                    [
                        f"    cvt.f32.bf16 %dyv, %h{j};",
                        f"    mul.f32 %dyw_reg{b + j}, %dyv, %w_reg{b + j};",
                        f"    fma.rn.f32 %dot, %dyw_reg{b + j}, %xh_reg{b + j}, %dot;",
                        f"    fma.rn.f32 %dw_reg{b + j}, %dyv, %xh_reg{b + j}, %dw_reg{b + j};",
                    ]
                )
        lines.append(f"SKIP_LD_{c}:")

    lines.extend(emit_cta_reduce_sum_256("%dot", "sm_dot", label="AFTER_DOT_ST"))
    lines.append("    mul.f32 %dot, %dot, %inv_d;")

    for c in range(n_v4_chunks):
        b = 4 * c
        if dt_grad == "float32":
            lines.extend(
                [
                    f"    add.u32 %c4, %r_tid, {256 * c};",
                    "    setp.lt.u32 %p_c, %c4, %d4;",
                    f"    @!%p_c bra SKIP_ST_{c};",
                    "    mul.wide.u32 %tmp_rd0, %c4, 16;",
                    "    add.u64 %p_off, %g_off, %tmp_rd0;",
                ]
            )
            if with_dh_in:
                lines.extend(
                    [
                        "    add.u64 %tmp_rd0, %rd_dhi, %p_off;",
                        "    ld.global.v4.f32 {%gv0, %gv1, %gv2, %gv3}, [%tmp_rd0];",
                    ]
                )
            for j in range(4):
                lines.extend(
                    [
                        f"    neg.f32 %acc, %xh_reg{b + j};",
                        f"    fma.rn.f32 %dxv, %acc, %dot, %dyw_reg{b + j};",
                        "    mul.f32 %dxv, %dxv, %rs;",
                    ]
                )
                if with_dh_in:
                    lines.append(f"    add.f32 %dxv, %dxv, %gv{j};")
                lines.append(f"    mov.f32 %gv{j}, %dxv;")
            lines.extend(
                [
                    "    add.u64 %tmp_rd0, %rd_dx, %p_off;",
                    "    st.global.v4.f32 [%tmp_rd0], {%gv0, %gv1, %gv2, %gv3};",
                ]
            )
            if two_dx_out:
                lines.extend(
                    [
                        "    add.u64 %tmp_rd0, %rd_dr, %p_off;",
                        "    st.global.v4.f32 [%tmp_rd0], {%gv0, %gv1, %gv2, %gv3};",
                    ]
                )
            lines.append(f"SKIP_ST_{c}:")
        else:
            lines.extend(
                [
                    f"    add.u32 %c4, %r_tid, {256 * c};",
                    "    setp.lt.u32 %p_c, %c4, %d4;",
                    f"    @!%p_c bra SKIP_ST_{c};",
                    "    mul.wide.u32 %tmp_rd0, %c4, 8;",
                    "    add.u64 %p_off, %row_off, %tmp_rd0;",
                ]
            )
            if with_dh_in:
                lines.extend(
                    [
                        "    add.u64 %tmp_rd0, %rd_dhi, %p_off;",
                        "    ld.global.v2.b32 {%u0, %u1}, [%tmp_rd0];",
                        "    mov.b32 {%h0, %h1}, %u0;",
                        "    mov.b32 {%h2, %h3}, %u1;",
                    ]
                )
            for j in range(4):
                lines.extend(
                    [
                        f"    neg.f32 %acc, %xh_reg{b + j};",
                        f"    fma.rn.f32 %dxv, %acc, %dot, %dyw_reg{b + j};",
                        "    mul.f32 %dxv, %dxv, %rs;",
                    ]
                )
                if with_dh_in:
                    lines.extend(
                        [
                            f"    cvt.f32.bf16 %dhiv, %h{j};",
                            "    add.f32 %dxv, %dxv, %dhiv;",
                        ]
                    )
                lines.append(f"    cvt.rn.bf16.f32 %h{j}, %dxv;")
            lines.extend(
                [
                    "    mov.b32 %u0, {%h0, %h1};",
                    "    mov.b32 %u1, {%h2, %h3};",
                    "    add.u64 %tmp_rd0, %rd_dx, %p_off;",
                    "    st.global.v2.b32 [%tmp_rd0], {%u0, %u1};",
                ]
            )
            if two_dx_out:
                lines.extend(
                    [
                        "    add.u64 %tmp_rd0, %rd_dr, %p_off;",
                        "    st.global.v2.b32 [%tmp_rd0], {%u0, %u1};",
                    ]
                )
            lines.append(f"SKIP_ST_{c}:")

    lines.extend(
        [
            "    bar.sync 0;",
            "    add.u32 %row, %row, %gx;",
            "    bra LOOP_ROW;",
            "DONE_ROWS:",
            "    mul.wide.u32 %row_off, %r_cta, %d;",
            "    shl.b64 %row_off, %row_off, 2;",
        ]
    )
    for c in range(n_v4_chunks):
        b = 4 * c
        lines.extend(
            [
                f"    add.u32 %c4, %r_tid, {256 * c};",
                "    setp.lt.u32 %p_c, %c4, %d4;",
                f"    @!%p_c bra SKIP_DW_{c};",
                "    mul.wide.u32 %tmp_rd0, %c4, 16;",
                "    add.u64 %tmp_rd0, %row_off, %tmp_rd0;",
                "    add.u64 %tmp_rd0, %rd_dwp, %tmp_rd0;",
                f"    st.global.v4.f32 [%tmp_rd0], {{%dw_reg{b}, %dw_reg{b + 1}, %dw_reg{b + 2}, %dw_reg{b + 3}}};",
                f"SKIP_DW_{c}:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_partial_dw_reduce_ptx(*, target: str, dt_out: str) -> tuple[str, str]:
    """Deterministic ascending sum of ``dw_part[0..grid_x-1, col] -> dw[col]``."""
    kname = f"sleek_partial_dw_reduce_{dt_out}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_part,",
        "    .param .u64 p_out,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_d",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h0;",
        "    .reg .u32 %r_tid, %r_cta, %r_ntid, %col, %rows, %d, %r;",
        "    .reg .u64 %rd_p, %rd_o, %off, %stride, %tmp_rd0;",
        "    .reg .f32 %acc, %v;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %col, %r_cta, %r_ntid, %r_tid;",
        "    ld.param.u32 %d, [p_d];",
        "    setp.ge.u32 %p_ok, %col, %d;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_p, [p_part];",
        "    ld.param.u64 %rd_o, [p_out];",
        "    ld.param.u32 %rows, [p_rows];",
        "    mul.wide.u32 %stride, %d, 4;",
        "    mul.wide.u32 %off, %col, 4;",
        "    add.u64 %off, %rd_p, %off;",
        "    mov.f32 %acc, 0f00000000;",
        "    mov.u32 %r, 0;",
        "LOOP_R:",
        "    setp.ge.u32 %p_ok, %r, %rows;",
        "    @%p_ok bra DONE_R;",
        "    ld.global.f32 %v, [%off];",
        "    add.f32 %acc, %acc, %v;",
        "    add.u64 %off, %off, %stride;",
        "    add.u32 %r, %r, 1;",
        "    bra LOOP_R;",
        "DONE_R:",
    ]
    if dt_out == "bfloat16":
        lines.extend(
            [
                "    cvt.rn.bf16.f32 %h0, %acc;",
                "    mul.wide.u32 %tmp_rd0, %col, 2;",
                "    add.u64 %tmp_rd0, %rd_o, %tmp_rd0;",
                "    st.global.u16 [%tmp_rd0], %h0;",
            ]
        )
    else:
        lines.extend(
            [
                "    mul.wide.u32 %tmp_rd0, %col, 4;",
                "    add.u64 %tmp_rd0, %rd_o, %tmp_rd0;",
                "    st.global.f32 [%tmp_rd0], %acc;",
            ]
        )
    lines.extend(["EXIT:", "    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_xent_bwd_vec4_ptx(*, target: str, dt_targets: str, dt_dx: str = "bfloat16") -> tuple[str, str]:
    """Vectorized 4-BF16-per-load (``v2.b32``) single-pass CE backward using saved ``lse`` (BF16 or F32 ``dx``)."""
    if dt_dx not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported dx dtype for fast CE backward: {dt_dx!r}")
    dx_tag = "_f32" if dt_dx == "float32" else ""
    kname = f"sleek_xent_bwd_vec4_{dt_targets}{dx_tag}"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_targets,",
        "    .param .u64 p_lse,",
        "    .param .u64 p_d_loss,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_vocab,",
        "    .param .f32 p_inv_m",
        ") {",
        "    .reg .pred %p_ok, %p_t;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %u0, %u1;",
        "    .reg .s32 %tgt, %cs;",
        "    .reg .s64 %tmp_sd0;",
        "    .reg .u32 %r_tid, %r_row, %rows, %vocab, %v4, %c4, %col;",
        "    .reg .u64 %rd_lg, %rd_tg, %rd_lse, %rd_dl, %rd_dx, %row_off, %row_off_dx, %tmp_rd0;",
        "    .reg .f32 %lse, %dl, %inv_m, %scale, %z, %p_v, %g_v, %gv<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u64 %rd_lg, [p_logits];",
        "    ld.param.u64 %rd_tg, [p_targets];",
        "    ld.param.u64 %rd_lse, [p_lse];",
        "    ld.param.u64 %rd_dl, [p_d_loss];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u32 %vocab, [p_vocab];",
        "    ld.param.f32 %inv_m, [p_inv_m];",
        "",
        "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
        "    add.u64 %tmp_rd0, %rd_lse, %tmp_rd0;",
        "    ld.global.f32 %lse, [%tmp_rd0];",
        "    ld.global.f32 %dl, [%rd_dl];",
        "    mul.f32 %scale, %dl, %inv_m;",
    ]
    if dt_targets == "int32":
        lines.extend(
            [
                "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
                "    add.u64 %tmp_rd0, %rd_tg, %tmp_rd0;",
                "    ld.global.s32 %tgt, [%tmp_rd0];",
            ]
        )
    else:
        lines.extend(
            [
                "    mul.wide.u32 %tmp_rd0, %r_row, 8;",
                "    add.u64 %tmp_rd0, %rd_tg, %tmp_rd0;",
                "    ld.global.s64 %tmp_sd0, [%tmp_rd0];",
                "    cvt.s32.s64 %tgt, %tmp_sd0;",
            ]
        )
    lines.extend(
        [
            "    mul.wide.u32 %row_off, %r_row, %vocab;",
            "    shl.b64 %row_off, %row_off, 1;",
            *(["    shl.b64 %row_off_dx, %row_off, 1;"] if dt_dx == "float32" else []),
            "    shr.u32 %v4, %vocab, 2;",
            "    mov.u32 %c4, %r_tid;",
            "LOOP_V4:",
            "    setp.ge.u32 %p_ok, %c4, %v4;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %c4, 8;",
            "    add.u64 %tmp_rd0, %row_off, %tmp_rd0;",
            "    add.u64 %tmp_rd0, %rd_lg, %tmp_rd0;",
            "    ld.global.v2.b32 {%u0, %u1}, [%tmp_rd0];",
            "    mov.b32 {%h0, %h1}, %u0;",
            "    mov.b32 {%h2, %h3}, %u1;",
            "    shl.b32 %col, %c4, 2;",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    cvt.f32.bf16 %z, %h{k};",
                "    sub.f32 %z, %z, %lse;",
                "    mul.f32 %z, %z, 0f3FB8AA3B;",
                "    ex2.approx.f32 %p_v, %z;",
                f"    add.u32 %cs, %col, {k};",
                "    setp.eq.s32 %p_t, %cs, %tgt;",
                "    @%p_t sub.f32 %p_v, %p_v, 0f3F800000;",
                "    mul.f32 %g_v, %p_v, %scale;",
                (f"    mov.f32 %gv{k}, %g_v;" if dt_dx == "float32" else f"    cvt.rn.bf16.f32 %h{k}, %g_v;"),
            ]
        )
    if dt_dx == "float32":
        lines.extend(
            [
                "    mul.wide.u32 %tmp_rd0, %c4, 16;",
                "    add.u64 %tmp_rd0, %row_off_dx, %tmp_rd0;",
                "    add.u64 %tmp_rd0, %rd_dx, %tmp_rd0;",
                "    st.global.v4.f32 [%tmp_rd0], {%gv0, %gv1, %gv2, %gv3};",
                "    add.u32 %c4, %c4, 256;",
                "    bra LOOP_V4;",
                "EXIT:",
                "    ret;",
                "}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "    mov.b32 %u0, {%h0, %h1};",
                "    mov.b32 %u1, {%h2, %h3};",
                "    mul.wide.u32 %tmp_rd0, %c4, 8;",
                "    add.u64 %tmp_rd0, %row_off, %tmp_rd0;",
                "    add.u64 %tmp_rd0, %rd_dx, %tmp_rd0;",
                "    st.global.v2.b32 [%tmp_rd0], {%u0, %u1};",
                "    add.u32 %c4, %c4, 256;",
                "    bra LOOP_V4;",
                "EXIT:",
                "    ret;",
                "}",
                "",
            ]
        )
    return kname, "\n".join(lines)


def generate_gqa_fold_dkv_ptx(*, target: str) -> tuple[str, str]:
    """Vectorized 2-D-grid (4-BF16 ``v2.b32``) deterministic ascending fold of ``(B, H_q, T, D) -> (B, H_kv, T, D)``."""
    kname = "sleek_gqa_fold_dkv_v4_bf16"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dk_hq,",
        "    .param .u64 p_dv_hq,",
        "    .param .u64 p_dk_out,",
        "    .param .u64 p_dv_out,",
        "    .param .u32 p_td4,",
        "    .param .u32 p_gqa_ratio",
        ") {",
        "    .reg .pred %p_ok;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %u0, %u1;",
        "    .reg .u32 %r_tid, %r_bx, %r_bh, %r_ntid, %v4_idx, %td4, %ratio, %g;",
        "    .reg .u64 %rd_k_in, %rd_v_in, %rd_k_out, %rd_v_out, %head_stride, %base_in, %off_out, %p_cur;",
        "    .reg .f32 %ak<4>, %av<4>, %v;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_bh, %ctaid.y;",
        "    mov.u32 %r_ntid, %ntid.x;",
        "    mad.lo.u32 %v4_idx, %r_bx, %r_ntid, %r_tid;",
        "    ld.param.u32 %td4, [p_td4];",
        "    setp.ge.u32 %p_ok, %v4_idx, %td4;",
        "    @%p_ok bra EXIT;",
        "    ld.param.u32 %ratio, [p_gqa_ratio];",
        "    ld.param.u64 %rd_k_in, [p_dk_hq];",
        "    ld.param.u64 %rd_v_in, [p_dv_hq];",
        "    ld.param.u64 %rd_k_out, [p_dk_out];",
        "    ld.param.u64 %rd_v_out, [p_dv_out];",
        "",
        "    // head_stride = td4 * 8 bytes; off_out = (r_bh * td4 + v4_idx) * 8 bytes",
        "    mul.wide.u32 %head_stride, %td4, 8;",
        "    mul.wide.u32 %off_out, %r_bh, %td4;",
        "    cvt.u64.u32 %p_cur, %v4_idx;",
        "    add.u64 %off_out, %off_out, %p_cur;",
        "    shl.b64 %off_out, %off_out, 3;",
        "    mul.lo.u32 %g, %r_bh, %ratio;",
        "    mul.wide.u32 %base_in, %g, %td4;",
        "    add.u64 %base_in, %base_in, %p_cur;",
        "    shl.b64 %base_in, %base_in, 3;",
        "    mov.f32 %ak0, 0f00000000;",
        "    mov.f32 %ak1, 0f00000000;",
        "    mov.f32 %ak2, 0f00000000;",
        "    mov.f32 %ak3, 0f00000000;",
        "    mov.f32 %av0, 0f00000000;",
        "    mov.f32 %av1, 0f00000000;",
        "    mov.f32 %av2, 0f00000000;",
        "    mov.f32 %av3, 0f00000000;",
        "    mov.u32 %g, 0;",
        "LOOP_G:",
        "    setp.ge.u32 %p_ok, %g, %ratio;",
        "    @%p_ok bra DONE_G;",
        "    add.u64 %p_cur, %rd_k_in, %base_in;",
        "    ld.global.v2.b32 {%u0, %u1}, [%p_cur];",
        "    mov.b32 {%h0, %h1}, %u0;",
        "    mov.b32 {%h2, %h3}, %u1;",
        "    cvt.f32.bf16 %v, %h0; add.f32 %ak0, %ak0, %v;",
        "    cvt.f32.bf16 %v, %h1; add.f32 %ak1, %ak1, %v;",
        "    cvt.f32.bf16 %v, %h2; add.f32 %ak2, %ak2, %v;",
        "    cvt.f32.bf16 %v, %h3; add.f32 %ak3, %ak3, %v;",
        "    add.u64 %p_cur, %rd_v_in, %base_in;",
        "    ld.global.v2.b32 {%u0, %u1}, [%p_cur];",
        "    mov.b32 {%h0, %h1}, %u0;",
        "    mov.b32 {%h2, %h3}, %u1;",
        "    cvt.f32.bf16 %v, %h0; add.f32 %av0, %av0, %v;",
        "    cvt.f32.bf16 %v, %h1; add.f32 %av1, %av1, %v;",
        "    cvt.f32.bf16 %v, %h2; add.f32 %av2, %av2, %v;",
        "    cvt.f32.bf16 %v, %h3; add.f32 %av3, %av3, %v;",
        "    add.u64 %base_in, %base_in, %head_stride;",
        "    add.u32 %g, %g, 1;",
        "    bra LOOP_G;",
        "DONE_G:",
        "    cvt.rn.bf16.f32 %h0, %ak0;",
        "    cvt.rn.bf16.f32 %h1, %ak1;",
        "    cvt.rn.bf16.f32 %h2, %ak2;",
        "    cvt.rn.bf16.f32 %h3, %ak3;",
        "    mov.b32 %u0, {%h0, %h1};",
        "    mov.b32 %u1, {%h2, %h3};",
        "    add.u64 %p_cur, %rd_k_out, %off_out;",
        "    st.global.v2.b32 [%p_cur], {%u0, %u1};",
        "    cvt.rn.bf16.f32 %h0, %av0;",
        "    cvt.rn.bf16.f32 %h1, %av1;",
        "    cvt.rn.bf16.f32 %h2, %av2;",
        "    cvt.rn.bf16.f32 %h3, %av3;",
        "    mov.b32 %u0, {%h0, %h1};",
        "    mov.b32 %u1, {%h2, %h3};",
        "    add.u64 %p_cur, %rd_v_out, %off_out;",
        "    st.global.v2.b32 [%p_cur], {%u0, %u1};",
        "EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=128)
def compile_rmsnorm_bwd_fused_cubin(
    target: str,
    with_dh_in: bool,
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    n_v4_chunks: int = 1,
    allow_spill: bool = False,
    dt_grad: str = "bfloat16",
):
    kname, ptx = generate_rmsnorm_bwd_fused_ptx(
        target=target,
        with_dh_in=with_dh_in,
        dt_w=dt_w,
        two_dx_out=two_dx_out,
        n_v4_chunks=n_v4_chunks,
        dt_grad=dt_grad,
    )
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=16)
def compile_partial_dw_reduce_cubin(target: str, dt_out: str, allow_spill: bool = False):
    kname, ptx = generate_partial_dw_reduce_ptx(target=target, dt_out=dt_out)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=32)
def compile_xent_bwd_vec4_cubin(
    target: str,
    dt_targets: str,
    allow_spill: bool = False,
    dt_dx: str = "bfloat16",
):
    kname, ptx = generate_xent_bwd_vec4_ptx(target=target, dt_targets=dt_targets, dt_dx=dt_dx)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=8)
def compile_gqa_fold_dkv_cubin(target: str, allow_spill: bool = False):
    kname, ptx = generate_gqa_fold_dkv_ptx(target=target)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


def get_fast_rmsnorm_bwd_kernels(
    target: str | None,
    with_dh_in: bool,
    dt_w: str,
    two_dx_out: bool = False,
    n_v4_chunks: int = 1,
    allow_spill: bool = False,
    *,
    dt_dw: str | None = None,
    dt_grad: str = "bfloat16",
) -> tuple[Any, Any]:
    tgt = str(resolve_target(target))
    eff_dt_dw = dt_w if dt_dw is None else str(dt_dw)
    kn1, c1, _, _ = compile_rmsnorm_bwd_fused_cubin(
        tgt, with_dh_in, dt_w, two_dx_out, n_v4_chunks, allow_spill, dt_grad
    )
    kn2, c2, _, _ = compile_partial_dw_reduce_cubin(tgt, eff_dt_dw, allow_spill)
    return (
        get_native_kernel(
            "fast_norms", ("fast_rmsnorm_bwd_v4", tgt, with_dh_in, dt_w, two_dx_out, n_v4_chunks, dt_grad), kn1, c1
        ),
        get_native_kernel("fast_norms", ("partial_dw_reduce", tgt, eff_dt_dw), kn2, c2),
    )


def get_fast_xent_bwd_vec4_kernel(
    target: str | None,
    dt_targets: str,
    allow_spill: bool = False,
    *,
    dt_dx: str = "bfloat16",
) -> Any:
    tgt = str(resolve_target(target))
    kn, c, _, _ = compile_xent_bwd_vec4_cubin(tgt, dt_targets, allow_spill, dt_dx)
    return get_native_kernel("fast_norms", ("xent_bwd_vec4", tgt, dt_targets, dt_dx), kn, c)


def get_gqa_fold_dkv_kernel(target: str | None, allow_spill: bool = False) -> Any:
    tgt = str(resolve_target(target))
    kn, c, _, _ = compile_gqa_fold_dkv_cubin(tgt, allow_spill)
    return get_native_kernel("fast_norms", ("gqa_fold_dkv_v4", tgt), kn, c)


def launch_fast_rmsnorm_bwd(
    nk_bwd: Any,
    nk_red: Any,
    h: Any,
    w: Any,
    dy: Any,
    rstd: Any,
    dx: Any,
    dw_part: Any,
    dw: Any,
    *,
    m: int,
    d: int,
    gx: int,
    dh_in: Any | None = None,
    dres: Any | None = None,
    stream: Any = None,
) -> None:
    """Launch fused 4-BF16 ``[Add+]RMSNorm`` backward + deterministic ``dw_part`` reduction (zero-PyTorch, graph-safe)."""
    eff_stream = resolve_stream(ref=h, stream=stream)
    bwd_args: list[Any] = [h, w, dy]
    if dh_in is not None:
        bwd_args.append(dh_in)
    bwd_args.extend([rstd, dx])
    if dres is not None:
        bwd_args.append(dres)
    bwd_args.extend(
        [
            dw_part,
            ("u32", int(m)),
            ("u32", int(d)),
            ("u32", int(gx)),
            ("f32", 1.0 / float(d)),
        ]
    )
    nk_bwd.launch((int(gx), 1, 1), (256, 1, 1), bwd_args, stream=eff_stream)
    nk_red.launch(
        ((int(d) + 255) // 256, 1, 1),
        (256, 1, 1),
        [dw_part, dw, ("u32", int(gx)), ("u32", int(d))],
        stream=eff_stream,
    )


def launch_fast_xent_bwd_vec4(
    nk: Any,
    logits: Any,
    targets: Any,
    lse: Any,
    d_loss: Any,
    dx: Any,
    *,
    m: int,
    v: int,
    inv_m: float,
    stream: Any = None,
) -> None:
    """Launch vectorized 4-BF16 saved-LSE cross-entropy backward kernel (zero-PyTorch, graph-safe)."""
    eff_stream = resolve_stream(ref=logits, stream=stream)
    nk.launch(
        (int(m), 1, 1),
        (256, 1, 1),
        [
            logits,
            targets,
            lse,
            d_loss,
            dx,
            ("u32", int(m)),
            ("u32", int(v)),
            ("f32", float(inv_m)),
        ],
        stream=eff_stream,
    )


__all__ = [
    "FAST_NORM_MAX_CTAS",
    "norm_bwd_v4_chunks",
    "compile_rmsnorm_bwd_fused_cubin",
    "compile_partial_dw_reduce_cubin",
    "compile_xent_bwd_vec4_cubin",
    "compile_gqa_fold_dkv_cubin",
    "get_fast_rmsnorm_bwd_kernels",
    "get_fast_xent_bwd_vec4_kernel",
    "get_gqa_fold_dkv_kernel",
    "launch_fast_rmsnorm_bwd",
    "launch_fast_xent_bwd_vec4",
]
