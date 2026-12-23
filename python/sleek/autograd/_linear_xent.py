# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell Fused Chunked Linear Cross-Entropy kernels & CPU reference.

Eliminates materializing full ``[M, V]`` logits and ``[M, V]`` ``d_logits`` during LLM training:
  - Streams token chunks ``B_c`` through ONE static ``[B_c, V]`` BF16 scratch slice (``<= 16 MiB``),
  - Single-pass CTA-per-row online LSE forward (``sleek_chunk_xent_fwd``) supporting ``ignore_index``,
    ``label_smoothing``, PaLM/Chameleon ``z_loss``, and Gemma/Grok ``softcap``,
  - Device-resident mean reducer (``sleek_xent_reduce_mean``) computing ``(loss, inv_valid)`` without
    host syncs (100% ``CUDAGraph``-safe even when valid-token counts vary per batch),
  - Single-pass in-place backward (``sleek_chunk_xent_bwd_inplace``) overwriting the same ``[B_c, V]``
    scratch buffer with ``d_logits_c``, paired with Sleek BF16 GEMM ``d_hidden_c`` and in-place
    accumulating ``d_weight += d_logits_c^T @ h_c`` (zero extra ``[V, D]`` scratch).
"""
from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..ptx import (
    compile_ptx_to_cubin,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

_DEFAULT_SCRATCH_BYTES = 64 << 20  # 64 MiB target scratch for [B_c, V] BF16 (e.g. B_c=256 at V=128K)


def choose_chunk_size(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Choose chunk size ``B_c`` keeping ``[B_c, V]`` BF16 scratch <= 16 MiB and GEMM-aligned."""
    m_i = int(m)
    v_i = int(v)
    if m_i <= 0 or v_i <= 0:
        raise ValueError(f"linear_cross_entropy requires M > 0 and V > 0, got M={m_i}, V={v_i}")
    if isinstance(chunk_size, str):
        if chunk_size != "auto":
            raise ValueError(f"chunk_size must be a positive int or 'auto', got {chunk_size!r}")
        raw = max(1, _DEFAULT_SCRATCH_BYTES // max(1, v_i * 2))
        if raw >= m_i:
            return m_i
        # Prefer multiples of 64 (or 32/16 for huge vocab) for Tensor Core efficiency
        for align in (128, 64, 32, 16):
            if raw >= align:
                cand = (raw // align) * align
                return min(m_i, max(align, cand))
        return min(m_i, max(1, raw))
    bc = int(chunk_size)
    if bc <= 0:
        raise ValueError(f"chunk_size must be > 0, got {bc}")
    return min(m_i, bc)


def linear_cross_entropy_fwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Exact FP64 NumPy forward returning ``(mean_loss, lse, valid_mask, inv_valid)``."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    raw = h @ w.T
    if softcap > 0.0:
        z = float(softcap) * np.tanh(raw / float(softcap))
    else:
        z = raw
    mx = np.max(z, axis=-1, keepdims=True)
    lse = (mx[:, 0] + np.log(np.sum(np.exp(z - mx), axis=-1))).astype(np.float64)
    valid = tg != int(ignore_index)
    safe_tg = np.where(valid, tg, 0)
    z_tgt = z[np.arange(m), safe_tg]
    eps_ls = float(label_smoothing)
    if eps_ls > 0.0:
        mean_z = np.mean(z, axis=-1)
        nll = (1.0 - eps_ls) * (lse - z_tgt) + eps_ls * (lse - mean_z)
    else:
        nll = lse - z_tgt
    if z_loss > 0.0:
        nll = nll + float(z_loss) * (lse * lse)
    row_loss = np.where(valid, nll, 0.0)
    n_valid = float(np.sum(valid))
    inv_valid = (1.0 / n_valid) if n_valid > 0.0 else 0.0
    mean_loss = float(np.sum(row_loss) * inv_valid)
    return mean_loss, lse, valid, inv_valid


def linear_cross_entropy_bwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    d_loss: float,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    need_dh: bool = True,
    need_dw: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Exact FP64 NumPy backward matching chunked fused linear cross-entropy."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    v = w.shape[0]
    raw = h @ w.T
    if softcap > 0.0:
        t_val = np.tanh(raw / float(softcap))
        z = float(softcap) * t_val
        dz_draw = 1.0 - t_val * t_val
    else:
        z = raw
        dz_draw = None
    mx = np.max(z, axis=-1, keepdims=True)
    ex = np.exp(z - mx)
    s = np.sum(ex, axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(s[:, 0])
    p = ex / s

    valid = tg != int(ignore_index)
    n_valid = float(np.sum(valid))
    scale = (float(d_loss) / n_valid) if n_valid > 0.0 else 0.0
    eps_ls = float(label_smoothing)
    zl = float(z_loss)

    dl_dz = p * (1.0 + 2.0 * zl * lse[:, None])
    if eps_ls > 0.0:
        dl_dz = dl_dz - (eps_ls / float(v))
    valid_rows = np.nonzero(valid)[0]
    if valid_rows.size > 0:
        dl_dz[valid_rows, tg[valid_rows]] -= (1.0 - eps_ls)
    if dz_draw is not None:
        dl_dz = dl_dz * dz_draw
    dl_dz = np.where(valid[:, None], dl_dz * scale, 0.0)

    dh = (dl_dz @ w) if need_dh else None
    dw = (dl_dz.T @ h) if need_dw else None
    return dh, dw


def _emit_ptx_load_target(lines: list[str], dt_targets: str, ptr_reg: str, idx_reg: str, out_s32: str) -> None:
    if dt_targets == "int32":
        lines.extend(
            [
                f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 4;",
                f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;",
                f"    ld.global.s32 {out_s32}, [%tmp_rd0];",
            ]
        )
    elif dt_targets == "int64":
        lines.extend(
            [
                f"    mul.wide.u32 %tmp_rd0, {idx_reg}, 8;",
                f"    add.u64 %tmp_rd0, {ptr_reg}, %tmp_rd0;",
                "    ld.global.s64 %tmp_sd0, [%tmp_rd0];",
                f"    cvt.s32.s64 {out_s32}, %tmp_sd0;",
            ]
        )
    else:
        raise TypeError(f"linear_cross_entropy targets must be int32 or int64, got {dt_targets!r}")


def generate_chunk_xent_fwd_ptx(*, target: str, dt_targets: str) -> tuple[str, str]:
    """Single-pass CTA-per-row (256 threads) online LSE + NLL + softcap + z_loss + label_smoothing kernel."""
    kname = f"sleek_chunk_xent_fwd_{dt_targets}"
    # Online softmax merge: given (m_a, s_a) and (m_b, s_b):
    #   m_new = max(m_a, m_b)
    #   s_new = s_a * exp2((m_a - m_new) * LOG2E) + s_b * exp2((m_b - m_new) * LOG2E)
    # 256 threads = 8 warps; warp butterfly merge + 8-slot smem merge in warp 0.
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_targets,",
        "    .param .u64 p_row_loss,",
        "    .param .u64 p_lse,",
        "    .param .u64 p_valid,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_vocab,",
        "    .param .s32 p_ignore_index,",
        "    .param .f32 p_label_smoothing,",
        "    .param .f32 p_z_loss,",
        "    .param .f32 p_softcap",
        ") {",
        "    .shared .align 4 .f32 sm_m[8];",
        "    .shared .align 4 .f32 sm_s[8];",
        "    .shared .align 4 .f32 sm_sumz[8];",
        "    .reg .pred %p_ok, %p_cap, %p_ls, %p_valid, %p_w0, %p_l0, %p_in, %p_mpos;",
        "    .reg .b16 %h0;",
        "    .reg .s32 %tgt, %ign;",
        "    .reg .s64 %tmp_sd0;",
        "    .reg .u32 %r_tid, %r_row, %lane, %warp, %rows, %vocab, %col, %tmp_u0;",
        "    .reg .u64 %rd_lg, %rd_tg, %rd_rl, %rd_lse, %rd_val, %row_base, %tmp_rd0;",
        "    .reg .f32 %eps_ls, %zl, %cap, %inv_cap, %z, %t_val, %m_cur, %s_cur, %sumz;",
        "    .reg .f32 %m_oth, %s_oth, %m_new, %d_a, %d_b, %e_a, %e_b, %sh_v;",
        "    .reg .f32 %lse, %z_tgt, %mean_z, %nll, %rl, %vf, %tmp_f<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_lg, [p_logits];",
        "    ld.param.u64 %rd_tg, [p_targets];",
        "    ld.param.u64 %rd_rl, [p_row_loss];",
        "    ld.param.u64 %rd_lse, [p_lse];",
        "    ld.param.u64 %rd_val, [p_valid];",
        "    ld.param.u32 %vocab, [p_vocab];",
        "    ld.param.s32 %ign, [p_ignore_index];",
        "    ld.param.f32 %eps_ls, [p_label_smoothing];",
        "    ld.param.f32 %zl, [p_z_loss];",
        "    ld.param.f32 %cap, [p_softcap];",
        "    setp.gt.f32 %p_cap, %cap, 0f00000000;",
        "    mov.f32 %inv_cap, 0f3F800000;",
        "    @%p_cap div.rn.f32 %inv_cap, 0f3F800000, %cap;",
        "    setp.gt.f32 %p_ls, %eps_ls, 0f00000000;",
        "",
        "    // Row base pointer: rd_lg + row * vocab * 2",
        "    mul.wide.u32 %row_base, %r_row, %vocab;",
        "    shl.b64 %row_base, %row_base, 1;",
        "    add.u64 %row_base, %rd_lg, %row_base;",
        "",
        "    mov.f32 %m_cur, 0fFF7FFFFF;",  # -FLT_MAX
        "    mov.f32 %s_cur, 0f00000000;",
        "    mov.f32 %sumz, 0f00000000;",
        "    mov.u32 %col, %r_tid;",
        "LOOP_COL:",
        "    setp.ge.u32 %p_ok, %col, %vocab;",
        "    @%p_ok bra LOOP_DONE;",
        "    mul.wide.u32 %tmp_rd0, %col, 2;",
        "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
        "    ld.global.u16 %h0, [%tmp_rd0];",
        "    cvt.f32.bf16 %z, %h0;",
        "    @!%p_cap bra NO_CAP;",
        "    mul.f32 %t_val, %z, %inv_cap;",
        "    tanh.approx.f32 %t_val, %t_val;",
        "    mul.f32 %z, %cap, %t_val;",
        "NO_CAP:",
        "    @%p_ls add.f32 %sumz, %sumz, %z;",
        "    max.f32 %m_new, %m_cur, %z;",
        "    sub.f32 %d_a, %m_cur, %m_new;",
        "    mul.f32 %d_a, %d_a, 0f3FB8AA3B;",  # LOG2_E = 1.44269504
        "    ex2.approx.f32 %e_a, %d_a;",
        "    sub.f32 %d_b, %z, %m_new;",
        "    mul.f32 %d_b, %d_b, 0f3FB8AA3B;",
        "    ex2.approx.f32 %e_b, %d_b;",
        "    fma.rn.f32 %s_cur, %s_cur, %e_a, %e_b;",
        "    mov.f32 %m_cur, %m_new;",
        "    add.u32 %col, %col, 256;",
        "    bra LOOP_COL;",
        "LOOP_DONE:",
        "",
        "    // Warp butterfly merge of (m_cur, s_cur) and sumz",
    ]
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %m_oth, %m_cur, {off}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %s_oth, %s_cur, {off}, 31, 0xffffffff;",
                "    max.f32 %m_new, %m_cur, %m_oth;",
                "    sub.f32 %d_a, %m_cur, %m_new;",
                "    mul.f32 %d_a, %d_a, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_a, %d_a;",
                "    sub.f32 %d_b, %m_oth, %m_new;",
                "    mul.f32 %d_b, %d_b, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_b, %d_b;",
                "    mul.f32 %s_cur, %s_cur, %e_a;",
                "    fma.rn.f32 %s_cur, %s_oth, %e_b, %s_cur;",
                "    mov.f32 %m_cur, %m_new;",
                f"    shfl.sync.bfly.b32 %sh_v, %sumz, {off}, 31, 0xffffffff;",
                "    add.f32 %sumz, %sumz, %sh_v;",
            ]
        )

    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AFTER_SM_ST;",
            "    shl.b32 %tmp_u0, %warp, 2;",
            "    mov.u64 %tmp_rd0, sm_m;",
            "    cvt.u64.u32 %row_base, %tmp_u0;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %m_cur;",
            "    mov.u64 %tmp_rd0, sm_s;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %s_cur;",
            "    mov.u64 %tmp_rd0, sm_sumz;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %sumz;",
            "    // Restore %row_base for thread 0 target lookup below",
            "    mul.wide.u32 %row_base, %r_row, %vocab;",
            "    shl.b64 %row_base, %row_base, 1;",
            "    add.u64 %row_base, %rd_lg, %row_base;",
            "AFTER_SM_ST:",
            "    bar.sync 0;",
            "",
            "    setp.eq.u32 %p_w0, %r_tid, 0;",
            "    @!%p_w0 bra EXIT;",
            "    ld.shared.f32 %m_cur, [sm_m+0];",
            "    ld.shared.f32 %s_cur, [sm_s+0];",
            "    ld.shared.f32 %sumz, [sm_sumz+0];",
        ]
    )
    for w_i in range(1, 8):
        off_b = w_i * 4
        lines.extend(
            [
                f"    ld.shared.f32 %m_oth, [sm_m+{off_b}];",
                f"    ld.shared.f32 %s_oth, [sm_s+{off_b}];",
                "    max.f32 %m_new, %m_cur, %m_oth;",
                "    sub.f32 %d_a, %m_cur, %m_new;",
                "    mul.f32 %d_a, %d_a, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_a, %d_a;",
                "    sub.f32 %d_b, %m_oth, %m_new;",
                "    mul.f32 %d_b, %d_b, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_b, %d_b;",
                "    mul.f32 %s_cur, %s_cur, %e_a;",
                "    fma.rn.f32 %s_cur, %s_oth, %e_b, %s_cur;",
                "    mov.f32 %m_cur, %m_new;",
                f"    ld.shared.f32 %sh_v, [sm_sumz+{off_b}];",
                "    add.f32 %sumz, %sumz, %sh_v;",
            ]
        )

    lines.extend(
        [
            "    // lse = m_cur + ln(s_cur) = m_cur + log2(s_cur) * LN2",
            "    lg2.approx.f32 %tmp_f0, %s_cur;",
            "    fma.rn.f32 %lse, %tmp_f0, 0f3F317218, %m_cur;",  # LN2 = 0.69314718
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_lse, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %lse;",
        ]
    )
    _emit_ptx_load_target(lines, dt_targets, "%rd_tg", "%r_row", "%tgt")
    lines.extend(
        [
            "    setp.ne.s32 %p_valid, %tgt, %ign;",
            "    @!%p_valid bra ROW_IGNORED;",
            "    cvt.u32.s32 %tmp_u0, %tgt;",
            "    mul.wide.u32 %tmp_rd0, %tmp_u0, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    ld.global.u16 %h0, [%tmp_rd0];",
            "    cvt.f32.bf16 %z_tgt, %h0;",
            "    @!%p_cap bra NO_CAP_TGT;",
            "    mul.f32 %t_val, %z_tgt, %inv_cap;",
            "    tanh.approx.f32 %t_val, %t_val;",
            "    mul.f32 %z_tgt, %cap, %t_val;",
            "NO_CAP_TGT:",
            "    sub.f32 %nll, %lse, %z_tgt;",
            "    @!%p_ls bra NO_LS;",
            "    cvt.rn.f32.u32 %tmp_f1, %vocab;",
            "    div.rn.f32 %mean_z, %sumz, %tmp_f1;",
            "    sub.f32 %tmp_f2, %lse, %mean_z;",
            "    sub.f32 %tmp_f3, 0f3F800000, %eps_ls;",
            "    mul.f32 %nll, %nll, %tmp_f3;",
            "    fma.rn.f32 %nll, %eps_ls, %tmp_f2, %nll;",
            "NO_LS:",
            "    mul.f32 %tmp_f0, %lse, %lse;",
            "    fma.rn.f32 %rl, %zl, %tmp_f0, %nll;",
            "    mov.f32 %vf, 0f3F800000;",
            "    bra STORE_ROW;",
            "ROW_IGNORED:",
            "    mov.f32 %rl, 0f00000000;",
            "    mov.f32 %vf, 0f00000000;",
            "STORE_ROW:",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_rl, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %rl;",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_val, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %vf;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def generate_xent_reduce_mean_ptx(*, target: str) -> tuple[str, str]:
    """1-CTA (256-thread) device reducer computing ``loss = sum(row_loss) / valid_cnt`` & ``inv_valid``."""
    kname = "sleek_xent_reduce_mean"
    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_row_loss,",
        "    .param .u64 p_valid,",
        "    .param .u64 p_loss_out,",
        "    .param .u64 p_inv_valid_out,",
        "    .param .u32 p_m",
        ") {",
        "    .shared .align 4 .f32 sm_l[8];",
        "    .shared .align 4 .f32 sm_v[8];",
        "    .reg .pred %p_ok, %p_l0, %p_w0, %p_pos;",
        "    .reg .u32 %r_tid, %lane, %warp, %m, %i;",
        "    .reg .u64 %rd_rl, %rd_val, %rd_lo, %rd_iv, %tmp_rd0;",
        "    .reg .f32 %sl, %sv, %t, %sh, %inv_v, %mean_l;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_rl, [p_row_loss];",
        "    ld.param.u64 %rd_val, [p_valid];",
        "    ld.param.u64 %rd_lo, [p_loss_out];",
        "    ld.param.u64 %rd_iv, [p_inv_valid_out];",
        "    ld.param.u32 %m, [p_m];",
        "    mov.f32 %sl, 0f00000000;",
        "    mov.f32 %sv, 0f00000000;",
        "    mov.u32 %i, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_ok, %i, %m;",
        "    @%p_ok bra DONE_M;",
        "    mul.wide.u32 %tmp_rd0, %i, 4;",
        "    add.u64 %tmp_rd0, %rd_rl, %tmp_rd0;",
        "    ld.global.f32 %t, [%tmp_rd0];",
        "    add.f32 %sl, %sl, %t;",
        "    mul.wide.u32 %tmp_rd0, %i, 4;",
        "    add.u64 %tmp_rd0, %rd_val, %tmp_rd0;",
        "    ld.global.f32 %t, [%tmp_rd0];",
        "    add.f32 %sv, %sv, %t;",
        "    add.u32 %i, %i, 256;",
        "    bra LOOP_M;",
        "DONE_M:",
    ]
    lines.extend(emit_warp_reduce_sum("%sl", "%sh"))
    lines.extend(emit_warp_reduce_sum("%sv", "%sh"))
    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AFTER_S;",
            "    mul.wide.u32 %tmp_rd0, %warp, 4;",
            "    mov.u64 %rd_rl, sm_l;",
            "    add.u64 %rd_rl, %rd_rl, %tmp_rd0;",
            "    st.shared.f32 [%rd_rl], %sl;",
            "    mov.u64 %rd_val, sm_v;",
            "    add.u64 %rd_val, %rd_val, %tmp_rd0;",
            "    st.shared.f32 [%rd_val], %sv;",
            "AFTER_S:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_w0, %r_tid, 0;",
            "    @!%p_w0 bra EXIT;",
            "    ld.shared.f32 %sl, [sm_l+0];",
            "    ld.shared.f32 %sv, [sm_v+0];",
        ]
    )
    for w_i in range(1, 8):
        off_b = w_i * 4
        lines.extend(
            [
                f"    ld.shared.f32 %sh, [sm_l+{off_b}];",
                "    add.f32 %sl, %sl, %sh;",
                f"    ld.shared.f32 %sh, [sm_v+{off_b}];",
                "    add.f32 %sv, %sv, %sh;",
            ]
        )
    lines.extend(
        [
            "    setp.gt.f32 %p_pos, %sv, 0f00000000;",
            "    div.rn.f32 %inv_v, 0f3F800000, %sv;",
            "    selp.f32 %inv_v, %inv_v, 0f00000000, %p_pos;",
            "    mul.f32 %mean_l, %sl, %inv_v;",
            "    st.global.f32 [%rd_lo], %mean_l;",
            "    st.global.f32 [%rd_iv], %inv_v;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def generate_chunk_xent_bwd_inplace_ptx(*, target: str, dt_targets: str) -> tuple[str, str]:
    """Single-pass in-place CTA-per-row backward overwriting ``logits_c`` with ``d_logits_c`` (BF16)."""
    kname = f"sleek_chunk_xent_bwd_ip_{dt_targets}"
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
        "    .param .u64 p_inv_valid,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_vocab,",
        "    .param .s32 p_ignore_index,",
        "    .param .f32 p_label_smoothing,",
        "    .param .f32 p_z_loss,",
        "    .param .f32 p_softcap",
        ") {",
        "    .reg .pred %p_ok, %p_cap, %p_valid, %p_ist;",
        "    .reg .b16 %h0;",
        "    .reg .s32 %tgt, %ign, %col_s;",
        "    .reg .s64 %tmp_sd0;",
        "    .reg .u32 %r_tid, %r_row, %rows, %vocab, %col;",
        "    .reg .u64 %rd_lg, %rd_tg, %rd_lse, %rd_dl, %rd_iv, %row_base, %tmp_rd0;",
        "    .reg .f32 %lse, %dl, %inv_v, %scale, %eps_ls, %one_m_ls, %ls_div_v, %zl, %z_fac, %cap, %inv_cap;",
        "    .reg .f32 %raw, %z, %t_val, %dz_dr, %p_val, %grad, %tmp_f0;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "",
        "    ld.param.u64 %rd_lg, [p_logits];",
        "    ld.param.u64 %rd_tg, [p_targets];",
        "    ld.param.u64 %rd_lse, [p_lse];",
        "    ld.param.u64 %rd_dl, [p_d_loss];",
        "    ld.param.u64 %rd_iv, [p_inv_valid];",
        "    ld.param.u32 %vocab, [p_vocab];",
        "    ld.param.s32 %ign, [p_ignore_index];",
        "    ld.param.f32 %eps_ls, [p_label_smoothing];",
        "    ld.param.f32 %zl, [p_z_loss];",
        "    ld.param.f32 %cap, [p_softcap];",
        "",
        "    mul.wide.u32 %row_base, %r_row, %vocab;",
        "    shl.b64 %row_base, %row_base, 1;",
        "    add.u64 %row_base, %rd_lg, %row_base;",
    ]
    _emit_ptx_load_target(lines, dt_targets, "%rd_tg", "%r_row", "%tgt")
    lines.extend(
        [
            "    setp.ne.s32 %p_valid, %tgt, %ign;",
            "    @!%p_valid bra ZERO_ROW;",
            "",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_lse, %tmp_rd0;",
            "    ld.global.f32 %lse, [%tmp_rd0];",
            "    ld.global.f32 %dl, [%rd_dl];",
            "    ld.global.f32 %inv_v, [%rd_iv];",
            "    mul.f32 %scale, %dl, %inv_v;",
            "    sub.f32 %one_m_ls, 0f3F800000, %eps_ls;",
            "    cvt.rn.f32.u32 %tmp_f0, %vocab;",
            "    div.rn.f32 %ls_div_v, %eps_ls, %tmp_f0;",
            "    mul.f32 %z_fac, %zl, %lse;",
            "    fma.rn.f32 %z_fac, 0f40000000, %z_fac, 0f3F800000;",  # 1 + 2 * z_loss * lse
            "    setp.gt.f32 %p_cap, %cap, 0f00000000;",
            "    mov.f32 %inv_cap, 0f3F800000;",
            "    @%p_cap div.rn.f32 %inv_cap, 0f3F800000, %cap;",
            "",
            "    mov.u32 %col, %r_tid;",
            "LOOP_BWD:",
            "    setp.ge.u32 %p_ok, %col, %vocab;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %col, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    ld.global.u16 %h0, [%tmp_rd0];",
            "    cvt.f32.bf16 %raw, %h0;",
            "    mov.f32 %z, %raw;",
            "    mov.f32 %dz_dr, 0f3F800000;",
            "    @!%p_cap bra NO_CAP_B;",
            "    mul.f32 %t_val, %raw, %inv_cap;",
            "    tanh.approx.f32 %t_val, %t_val;",
            "    mul.f32 %z, %cap, %t_val;",
            "    mul.f32 %tmp_f0, %t_val, %t_val;",
            "    sub.f32 %dz_dr, 0f3F800000, %tmp_f0;",
            "NO_CAP_B:",
            "    sub.f32 %tmp_f0, %z, %lse;",
            "    mul.f32 %tmp_f0, %tmp_f0, 0f3FB8AA3B;",  # LOG2_E
            "    ex2.approx.f32 %p_val, %tmp_f0;",
            "    mul.f32 %grad, %p_val, %z_fac;",
            "    sub.f32 %grad, %grad, %ls_div_v;",
            "    cvt.s32.u32 %col_s, %col;",
            "    setp.eq.s32 %p_ist, %col_s, %tgt;",
            "    @%p_ist sub.f32 %grad, %grad, %one_m_ls;",
            "    mul.f32 %grad, %grad, %dz_dr;",
            "    mul.f32 %grad, %grad, %scale;",
            "    cvt.rn.bf16.f32 %h0, %grad;",
            "    st.global.u16 [%tmp_rd0], %h0;",
            "    add.u32 %col, %col, 256;",
            "    bra LOOP_BWD;",
            "",
            "ZERO_ROW:",
            "    mov.u16 %h0, 0;",
            "    mov.u32 %col, %r_tid;",
            "LOOP_ZERO:",
            "    setp.ge.u32 %p_ok, %col, %vocab;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %col, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %h0;",
            "    add.u32 %col, %col, 256;",
            "    bra LOOP_ZERO;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=32)
def compile_chunk_xent_fwd_cubin(target: str, dt_targets: str, allow_spill: bool = False) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_chunk_xent_fwd_ptx(target=target, dt_targets=dt_targets)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=16)
def compile_xent_reduce_mean_cubin(target: str, allow_spill: bool = False) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_xent_reduce_mean_ptx(target=target)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=32)
def compile_chunk_xent_bwd_cubin(target: str, dt_targets: str, allow_spill: bool = False) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_chunk_xent_bwd_inplace_ptx(target=target, dt_targets=dt_targets)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


def get_chunk_xent_kernels(target: str | None, dt_targets: str, allow_spill: bool = False) -> tuple[Any, Any, Any]:
    """Return compiled cached ``(fwd_nk, reduce_nk, bwd_nk)`` ``NativeKernel``s for ``target``."""
    tgt = str(resolve_target(target))
    fn, fc, _, _ = compile_chunk_xent_fwd_cubin(tgt, dt_targets, allow_spill)
    rn, rc, _, _ = compile_xent_reduce_mean_cubin(tgt, allow_spill)
    bn, bc, _, _ = compile_chunk_xent_bwd_cubin(tgt, dt_targets, allow_spill)
    return (
        get_native_kernel("linear_xent", ("chunk_xent_fwd", tgt, dt_targets), fn, fc),
        get_native_kernel("linear_xent", ("xent_reduce_mean", tgt), rn, rc),
        get_native_kernel("linear_xent", ("chunk_xent_bwd", tgt, dt_targets), bn, bc),
    )


def run_linear_cross_entropy_fwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    row_loss: Any,
    valid: Any,
    lse: Any,
    loss_out: Any,
    inv_valid: Any,
    k_fwd_gemm: Any,
    nk_fwd: Any,
    nk_red: Any,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    stream: Any = None,
) -> None:
    """Shared zero-PyTorch chunked Linear+Cross-Entropy forward runner (used by ``_gpu_lower`` & ``sleek.torch``)."""
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    m = int(hidden.shape[0])
    v = int(vocab_size)
    ign = int(ignore_index)
    ls = float(label_smoothing)
    zl = float(z_loss)
    sc = float(softcap)
    for s, e in spans:
        rows = e - s
        lg_c = buf[:rows]
        k_fwd_gemm(a=hidden[s:e], b=weight, c=lg_c)
        nk_fwd.launch(
            (rows, 1, 1),
            (256, 1, 1),
            [
                lg_c,
                targets[s:e],
                row_loss[s:e],
                lse[s:e],
                valid[s:e],
                ("u32", rows),
                ("u32", v),
                ("i32", ign),
                ("f32", ls),
                ("f32", zl),
                ("f32", sc),
            ],
            stream=eff_stream,
        )
    nk_red.launch(
        (1, 1, 1),
        (256, 1, 1),
        [row_loss, valid, loss_out, inv_valid, ("u32", m)],
        stream=eff_stream,
    )


def run_linear_cross_entropy_bwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    lse: Any,
    inv_valid: Any,
    d_loss: Any,
    d_hidden: Any | None,
    d_weight: Any | None,
    k_fwd_gemm: Any,
    nk_bwd: Any,
    k_dh: Any | None,
    k_dw: Any | None,
    k_dw_acc: Any | None,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    stream: Any = None,
) -> None:
    """Shared zero-PyTorch chunked Linear+Cross-Entropy backward runner (used by ``_gpu_lower`` & ``sleek.torch``)."""
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    v = int(vocab_size)
    ign = int(ignore_index)
    ls = float(label_smoothing)
    zl = float(z_loss)
    sc = float(softcap)
    w_T = weight.T if (k_dh is not None and d_hidden is not None) else None
    for ci, (s, e) in enumerate(spans):
        rows = e - s
        h_c = hidden[s:e]
        lg_c = buf[:rows]
        k_fwd_gemm(a=h_c, b=weight, c=lg_c)
        nk_bwd.launch(
            (rows, 1, 1),
            (256, 1, 1),
            [
                lg_c,
                targets[s:e],
                lse[s:e],
                d_loss,
                inv_valid,
                ("u32", rows),
                ("u32", v),
                ("i32", ign),
                ("f32", ls),
                ("f32", zl),
                ("f32", sc),
            ],
            stream=eff_stream,
        )
        if k_dh is not None and d_hidden is not None:
            k_dh(a=lg_c, b=w_T, c=d_hidden[s:e])
        if d_weight is not None and k_dw is not None:
            if ci == 0:
                k_dw(a=lg_c.T, b=h_c.T, c=d_weight)
            else:
                assert k_dw_acc is not None
                k_dw_acc(a=lg_c.T, b=h_c.T, c=d_weight, c_out=d_weight)


def estimate_chunk_scratch_bytes(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Return total scratch bytes ``[B_c, V]`` BF16 + ``3*M + 1`` FP32 scalars vs ``2*2*M*V`` naive."""
    bc = choose_chunk_size(m, v, chunk_size)
    return bc * int(v) * 2 + (3 * int(m) + 1) * 4


def chunk_spans(m: int, bc: int) -> list[tuple[int, int]]:
    return [(s, min(int(m), s + bc)) for s in range(0, int(m), bc)]


def bytes_saved_vs_materialized(m: int, v: int, chunk_size: int | str = "auto") -> int:
    """Estimated VRAM saved vs materializing ``[M, V]`` BF16 logits + ``[M, V]`` BF16 ``d_logits``."""
    naive = 2 * int(m) * int(v) * 2
    chunked = estimate_chunk_scratch_bytes(m, v, chunk_size)
    return max(0, naive - chunked)


# ---------------------------------------------------------------------------
# Generic Chunked Linear Log-Probs + Online-LSE Entropy Primitive
# ---------------------------------------------------------------------------


def _ptx_version_for(target: str) -> str:
    return "9.5" if str(target).strip().startswith(("sm_107", "sm_110")) else "8.8"


def linear_logprobs_fwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 NumPy forward returning ``(logp, entropy, lse, valid_mask)`` without ``[M, V]`` output.

    Applies optional logit ``softcap`` (``cap * tanh(raw / cap)``) followed by ``1 / temperature``.
    Rows where ``targets == ignore_index`` return ``0.0`` for both ``logp`` and ``entropy``.
    """
    temp = float(temperature)
    if not (temp > 0.0 and math.isfinite(temp)):
        raise ValueError(f"linear_logprobs: temperature must be finite and > 0, got {temp}")
    sc = float(softcap)
    if sc < 0.0 or not math.isfinite(sc):
        raise ValueError(f"linear_logprobs: softcap must be finite and >= 0, got {sc}")
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    raw = h @ w.T
    z_cap = (sc * np.tanh(raw / sc)) if sc > 0.0 else raw
    z = z_cap * (1.0 / temp)
    mx = np.max(z, axis=-1, keepdims=True)
    shifted = z - mx
    ex = np.exp(shifted)
    s = np.sum(ex, axis=-1, keepdims=True)
    log_s = np.log(s[:, 0])
    lse = mx[:, 0] + log_s
    p = ex / s
    entropy = log_s - np.sum(p * shifted, axis=-1)
    valid = tg != int(ignore_index)
    safe_tg = np.where(valid, tg, 0)
    z_tgt = z[np.arange(m), safe_tg]
    logp = np.where(valid, z_tgt - lse, 0.0)
    entropy = np.where(valid, entropy, 0.0)
    return logp, entropy, lse, valid


def linear_logprobs_bwd_numpy(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    d_logp: np.ndarray | None,
    d_entropy: np.ndarray | None = None,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    need_dh: bool = True,
    need_dw: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Exact FP64 NumPy analytic backward for ``linear_logprobs`` given ``(d_logp, d_entropy)``."""
    temp = float(temperature)
    if not (temp > 0.0 and math.isfinite(temp)):
        raise ValueError(f"linear_logprobs: temperature must be finite and > 0, got {temp}")
    sc = float(softcap)
    if sc < 0.0 or not math.isfinite(sc):
        raise ValueError(f"linear_logprobs: softcap must be finite and >= 0, got {sc}")
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m = h.shape[0]
    raw = h @ w.T
    if sc > 0.0:
        t_val = np.tanh(raw / sc)
        z_cap = sc * t_val
        dz_cap_draw: np.ndarray | None = 1.0 - t_val * t_val
    else:
        z_cap = raw
        dz_cap_draw = None
    inv_temp = 1.0 / temp
    z = z_cap * inv_temp

    mx = np.max(z, axis=-1, keepdims=True)
    shifted = z - mx
    ex = np.exp(shifted)
    s = np.sum(ex, axis=-1, keepdims=True)
    log_s = np.log(s[:, 0])
    lse = mx[:, 0] + log_s
    p = ex / s
    entropy = log_s - np.sum(p * shifted, axis=-1)

    valid = tg != int(ignore_index)
    g_lp = np.asarray(d_logp, dtype=np.float64).reshape(m) if d_logp is not None else np.zeros((m,), dtype=np.float64)
    g_h = (
        np.asarray(d_entropy, dtype=np.float64).reshape(m)
        if d_entropy is not None
        else np.zeros((m,), dtype=np.float64)
    )

    # dL/dz_{t,v} = g_lp_t * 1[v == y_t] - p_{t,v} * (g_lp_t + g_h_t * (z_{t,v} - lse_t + H_t))
    log_p = z - lse[:, None]
    dl_dz = -p * (g_lp[:, None] + g_h[:, None] * (log_p + entropy[:, None]))
    valid_rows = np.nonzero(valid)[0]
    if valid_rows.size > 0:
        dl_dz[valid_rows, tg[valid_rows]] += g_lp[valid_rows]
    dl_dz = np.where(valid[:, None], dl_dz, 0.0)

    dl_draw = dl_dz * inv_temp
    if dz_cap_draw is not None:
        dl_draw = dl_draw * dz_cap_draw

    dh = (dl_draw @ w) if need_dh else None
    dw = (dl_draw.T @ h) if need_dw else None
    return dh, dw


def generate_chunk_logprobs_fwd_ptx(*, target: str, dt_targets: str) -> tuple[str, str]:
    """Single-pass CTA-per-row (256 threads) online LSE + Shannon entropy + selected-token log-prob kernel."""
    kname = f"sleek_chunk_logprobs_fwd_{dt_targets}"
    neg_1e10 = f32_hex(-1e10)
    ptx_ver = _ptx_version_for(target)
    lines: list[str] = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_targets,",
        "    .param .u64 p_logp,",
        "    .param .u64 p_lse,",
        "    .param .u64 p_entropy,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_vocab,",
        "    .param .s32 p_ignore_index,",
        "    .param .f32 p_inv_temp,",
        "    .param .f32 p_softcap,",
        "    .param .u32 p_write_entropy",
        ") {",
        "    .shared .align 4 .f32 sm_m[8];",
        "    .shared .align 4 .f32 sm_s[8];",
        "    .shared .align 4 .f32 sm_q[8];",
        "    .reg .pred %p_ok, %p_cap, %p_valid, %p_w0, %p_l0, %p_sa, %p_sb, %p_went;",
        "    .reg .b16 %h0;",
        "    .reg .s32 %tgt, %ign;",
        "    .reg .s64 %tmp_sd0;",
        "    .reg .u32 %r_tid, %r_row, %lane, %warp, %rows, %vocab, %col, %tmp_u0, %r_went;",
        "    .reg .u64 %rd_lg, %rd_tg, %rd_lp, %rd_lse, %rd_ent, %row_base, %tmp_rd0;",
        "    .reg .f32 %inv_t, %cap, %inv_cap, %z, %t_val, %m_cur, %s_cur, %q_cur;",
        "    .reg .f32 %m_oth, %s_oth, %q_oth, %m_new, %d_a, %d_b, %e_a, %e_b;",
        "    .reg .f32 %log_s, %lse, %ent, %z_tgt, %lp, %tmp_f<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u64 %rd_lg, [p_logits];",
        "    ld.param.u64 %rd_tg, [p_targets];",
        "    ld.param.u64 %rd_lp, [p_logp];",
        "    ld.param.u64 %rd_lse, [p_lse];",
        "    ld.param.u64 %rd_ent, [p_entropy];",
        "    ld.param.u32 %vocab, [p_vocab];",
        "    ld.param.s32 %ign, [p_ignore_index];",
        "    ld.param.f32 %inv_t, [p_inv_temp];",
        "    ld.param.f32 %cap, [p_softcap];",
        "    ld.param.u32 %r_went, [p_write_entropy];",
        "    setp.ne.u32 %p_went, %r_went, 0;",
        "    setp.gt.f32 %p_cap, %cap, 0f00000000;",
        "    mov.f32 %inv_cap, 0f3F800000;",
        "    @%p_cap div.rn.f32 %inv_cap, 0f3F800000, %cap;",
        "",
        "    mul.wide.u32 %row_base, %r_row, %vocab;",
        "    shl.b64 %row_base, %row_base, 1;",
        "    add.u64 %row_base, %rd_lg, %row_base;",
        "",
        "    mov.f32 %m_cur, 0fFF7FFFFF;",
        "    mov.f32 %s_cur, 0f00000000;",
        "    mov.f32 %q_cur, 0f00000000;",
        "    mov.u32 %col, %r_tid;",
        "LOOP_COL:",
        "    setp.ge.u32 %p_ok, %col, %vocab;",
        "    @%p_ok bra LOOP_DONE;",
        "    mul.wide.u32 %tmp_rd0, %col, 2;",
        "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
        "    ld.global.u16 %h0, [%tmp_rd0];",
        "    cvt.f32.bf16 %z, %h0;",
        "    @!%p_cap bra NO_CAP;",
        "    mul.f32 %t_val, %z, %inv_cap;",
        "    tanh.approx.f32 %t_val, %t_val;",
        "    mul.f32 %z, %cap, %t_val;",
        "NO_CAP:",
        "    mul.f32 %z, %z, %inv_t;",
        "    max.f32 %m_new, %m_cur, %z;",
        "    setp.gt.f32 %p_sa, %s_cur, 0f00000000;",
        "    sub.f32 %d_a, %m_cur, %m_new;",
        f"    max.f32 %d_a, %d_a, {neg_1e10};",
        "    selp.f32 %d_a, %d_a, 0f00000000, %p_sa;",
        "    mul.f32 %tmp_f0, %d_a, 0f3FB8AA3B;",
        "    ex2.approx.f32 %e_a, %tmp_f0;",
        "    sub.f32 %d_b, %z, %m_new;",
        f"    max.f32 %d_b, %d_b, {neg_1e10};",
        "    mul.f32 %tmp_f0, %d_b, 0f3FB8AA3B;",
        "    ex2.approx.f32 %e_b, %tmp_f0;",
        "    fma.rn.f32 %tmp_f1, %s_cur, %d_a, %q_cur;",
        "    mul.f32 %tmp_f1, %tmp_f1, %e_a;",
        "    fma.rn.f32 %q_cur, %e_b, %d_b, %tmp_f1;",
        "    fma.rn.f32 %s_cur, %s_cur, %e_a, %e_b;",
        "    mov.f32 %m_cur, %m_new;",
        "    add.u32 %col, %col, 256;",
        "    bra LOOP_COL;",
        "LOOP_DONE:",
        "",
        "    // Warp butterfly merge of (m_cur, s_cur, q_cur)",
    ]
    for off in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %m_oth, %m_cur, {off}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %s_oth, %s_cur, {off}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %q_oth, %q_cur, {off}, 31, 0xffffffff;",
                "    max.f32 %m_new, %m_cur, %m_oth;",
                "    setp.gt.f32 %p_sa, %s_cur, 0f00000000;",
                "    setp.gt.f32 %p_sb, %s_oth, 0f00000000;",
                "    sub.f32 %d_a, %m_cur, %m_new;",
                f"    max.f32 %d_a, %d_a, {neg_1e10};",
                "    selp.f32 %d_a, %d_a, 0f00000000, %p_sa;",
                "    mul.f32 %tmp_f0, %d_a, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_a, %tmp_f0;",
                "    sub.f32 %d_b, %m_oth, %m_new;",
                f"    max.f32 %d_b, %d_b, {neg_1e10};",
                "    selp.f32 %d_b, %d_b, 0f00000000, %p_sb;",
                "    mul.f32 %tmp_f0, %d_b, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_b, %tmp_f0;",
                "    fma.rn.f32 %tmp_f1, %s_cur, %d_a, %q_cur;",
                "    mul.f32 %tmp_f1, %tmp_f1, %e_a;",
                "    fma.rn.f32 %tmp_f2, %s_oth, %d_b, %q_oth;",
                "    fma.rn.f32 %q_cur, %tmp_f2, %e_b, %tmp_f1;",
                "    mul.f32 %s_cur, %s_cur, %e_a;",
                "    fma.rn.f32 %s_cur, %s_oth, %e_b, %s_cur;",
                "    mov.f32 %m_cur, %m_new;",
            ]
        )

    lines.extend(
        [
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra AFTER_SM_ST;",
            "    shl.b32 %tmp_u0, %warp, 2;",
            "    cvt.u64.u32 %row_base, %tmp_u0;",
            "    mov.u64 %tmp_rd0, sm_m;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %m_cur;",
            "    mov.u64 %tmp_rd0, sm_s;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %s_cur;",
            "    mov.u64 %tmp_rd0, sm_q;",
            "    add.u64 %tmp_rd0, %tmp_rd0, %row_base;",
            "    st.shared.f32 [%tmp_rd0], %q_cur;",
            "    mul.wide.u32 %row_base, %r_row, %vocab;",
            "    shl.b64 %row_base, %row_base, 1;",
            "    add.u64 %row_base, %rd_lg, %row_base;",
            "AFTER_SM_ST:",
            "    bar.sync 0;",
            "",
            "    setp.eq.u32 %p_w0, %r_tid, 0;",
            "    @!%p_w0 bra EXIT;",
            "    ld.shared.f32 %m_cur, [sm_m+0];",
            "    ld.shared.f32 %s_cur, [sm_s+0];",
            "    ld.shared.f32 %q_cur, [sm_q+0];",
        ]
    )
    for w_i in range(1, 8):
        off_b = w_i * 4
        lines.extend(
            [
                f"    ld.shared.f32 %m_oth, [sm_m+{off_b}];",
                f"    ld.shared.f32 %s_oth, [sm_s+{off_b}];",
                f"    ld.shared.f32 %q_oth, [sm_q+{off_b}];",
                "    max.f32 %m_new, %m_cur, %m_oth;",
                "    setp.gt.f32 %p_sa, %s_cur, 0f00000000;",
                "    setp.gt.f32 %p_sb, %s_oth, 0f00000000;",
                "    sub.f32 %d_a, %m_cur, %m_new;",
                f"    max.f32 %d_a, %d_a, {neg_1e10};",
                "    selp.f32 %d_a, %d_a, 0f00000000, %p_sa;",
                "    mul.f32 %tmp_f0, %d_a, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_a, %tmp_f0;",
                "    sub.f32 %d_b, %m_oth, %m_new;",
                f"    max.f32 %d_b, %d_b, {neg_1e10};",
                "    selp.f32 %d_b, %d_b, 0f00000000, %p_sb;",
                "    mul.f32 %tmp_f0, %d_b, 0f3FB8AA3B;",
                "    ex2.approx.f32 %e_b, %tmp_f0;",
                "    fma.rn.f32 %tmp_f1, %s_cur, %d_a, %q_cur;",
                "    mul.f32 %tmp_f1, %tmp_f1, %e_a;",
                "    fma.rn.f32 %tmp_f2, %s_oth, %d_b, %q_oth;",
                "    fma.rn.f32 %q_cur, %tmp_f2, %e_b, %tmp_f1;",
                "    mul.f32 %s_cur, %s_cur, %e_a;",
                "    fma.rn.f32 %s_cur, %s_oth, %e_b, %s_cur;",
                "    mov.f32 %m_cur, %m_new;",
            ]
        )

    lines.extend(
        [
            "    lg2.approx.f32 %tmp_f0, %s_cur;",
            "    mul.f32 %log_s, %tmp_f0, 0f3F317218;",
            "    add.f32 %lse, %m_cur, %log_s;",
            "    div.rn.f32 %tmp_f1, %q_cur, %s_cur;",
            "    sub.f32 %ent, %log_s, %tmp_f1;",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_lse, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %lse;",
        ]
    )
    _emit_ptx_load_target(lines, dt_targets, "%rd_tg", "%r_row", "%tgt")
    lines.extend(
        [
            "    setp.ne.s32 %p_valid, %tgt, %ign;",
            "    @!%p_valid bra ROW_IGNORED;",
            "    cvt.u32.s32 %tmp_u0, %tgt;",
            "    mul.wide.u32 %tmp_rd0, %tmp_u0, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    ld.global.u16 %h0, [%tmp_rd0];",
            "    cvt.f32.bf16 %z_tgt, %h0;",
            "    @!%p_cap bra NO_CAP_TGT;",
            "    mul.f32 %t_val, %z_tgt, %inv_cap;",
            "    tanh.approx.f32 %t_val, %t_val;",
            "    mul.f32 %z_tgt, %cap, %t_val;",
            "NO_CAP_TGT:",
            "    mul.f32 %z_tgt, %z_tgt, %inv_t;",
            "    sub.f32 %lp, %z_tgt, %lse;",
            "    bra STORE_ROW;",
            "ROW_IGNORED:",
            "    mov.f32 %lp, 0f00000000;",
            "    mov.f32 %ent, 0f00000000;",
            "STORE_ROW:",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_lp, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %lp;",
            "    @!%p_went bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %tmp_rd0, %rd_ent, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %ent;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def generate_chunk_logprobs_bwd_inplace_ptx(*, target: str, dt_targets: str) -> tuple[str, str]:
    """Single-pass in-place CTA-per-row backward overwriting ``logits_c`` with ``d_logits_c`` (BF16)."""
    kname = f"sleek_chunk_logprobs_bwd_ip_{dt_targets}"
    ptx_ver = _ptx_version_for(target)
    lines: list[str] = [
        f".version {ptx_ver}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_targets,",
        "    .param .u64 p_lse,",
        "    .param .u64 p_entropy,",
        "    .param .u64 p_d_logp,",
        "    .param .u64 p_d_ent,",
        "    .param .u32 p_rows,",
        "    .param .u32 p_vocab,",
        "    .param .s32 p_ignore_index,",
        "    .param .f32 p_inv_temp,",
        "    .param .f32 p_softcap,",
        "    .param .u32 p_has_dlp,",
        "    .param .u32 p_has_dent",
        ") {",
        "    .reg .pred %p_ok, %p_cap, %p_valid, %p_ist, %p_hdlp, %p_hdent;",
        "    .reg .b16 %h0;",
        "    .reg .s32 %tgt, %ign, %col_s;",
        "    .reg .s64 %tmp_sd0;",
        "    .reg .u32 %r_tid, %r_row, %rows, %vocab, %col, %r_hdlp, %r_hdent;",
        "    .reg .u64 %rd_lg, %rd_tg, %rd_lse, %rd_ent, %rd_dlp, %rd_dent, %row_base, %tmp_rd0;",
        "    .reg .f32 %lse, %ent, %g_lp, %g_h, %inv_t, %cap, %inv_cap;",
        "    .reg .f32 %raw, %z_cap, %z, %t_val, %dz_dr, %log_p, %p_val, %grad, %tmp_f0;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_row, %ctaid.x;",
        "    ld.param.u32 %rows, [p_rows];",
        "    setp.ge.u32 %p_ok, %r_row, %rows;",
        "    @%p_ok bra EXIT;",
        "",
        "    ld.param.u64 %rd_lg, [p_logits];",
        "    ld.param.u64 %rd_tg, [p_targets];",
        "    ld.param.u64 %rd_lse, [p_lse];",
        "    ld.param.u64 %rd_ent, [p_entropy];",
        "    ld.param.u64 %rd_dlp, [p_d_logp];",
        "    ld.param.u64 %rd_dent, [p_d_ent];",
        "    ld.param.u32 %vocab, [p_vocab];",
        "    ld.param.s32 %ign, [p_ignore_index];",
        "    ld.param.f32 %inv_t, [p_inv_temp];",
        "    ld.param.f32 %cap, [p_softcap];",
        "    ld.param.u32 %r_hdlp, [p_has_dlp];",
        "    ld.param.u32 %r_hdent, [p_has_dent];",
        "    setp.ne.u32 %p_hdlp, %r_hdlp, 0;",
        "    setp.ne.u32 %p_hdent, %r_hdent, 0;",
        "",
        "    mul.wide.u32 %row_base, %r_row, %vocab;",
        "    shl.b64 %row_base, %row_base, 1;",
        "    add.u64 %row_base, %rd_lg, %row_base;",
    ]
    _emit_ptx_load_target(lines, dt_targets, "%rd_tg", "%r_row", "%tgt")
    lines.extend(
        [
            "    setp.ne.s32 %p_valid, %tgt, %ign;",
            "    @!%p_valid bra ZERO_ROW;",
            "",
            "    mul.wide.u32 %tmp_rd0, %r_row, 4;",
            "    add.u64 %rd_lse, %rd_lse, %tmp_rd0;",
            "    ld.global.f32 %lse, [%rd_lse];",
            "    mov.f32 %g_lp, 0f00000000;",
            "    @!%p_hdlp bra NO_DLP;",
            "    add.u64 %rd_dlp, %rd_dlp, %tmp_rd0;",
            "    ld.global.f32 %g_lp, [%rd_dlp];",
            "NO_DLP:",
            "    mov.f32 %g_h, 0f00000000;",
            "    mov.f32 %ent, 0f00000000;",
            "    @!%p_hdent bra NO_DENT;",
            "    add.u64 %rd_dent, %rd_dent, %tmp_rd0;",
            "    ld.global.f32 %g_h, [%rd_dent];",
            "    add.u64 %rd_ent, %rd_ent, %tmp_rd0;",
            "    ld.global.f32 %ent, [%rd_ent];",
            "NO_DENT:",
            "    setp.gt.f32 %p_cap, %cap, 0f00000000;",
            "    mov.f32 %inv_cap, 0f3F800000;",
            "    @%p_cap div.rn.f32 %inv_cap, 0f3F800000, %cap;",
            "",
            "    mov.u32 %col, %r_tid;",
            "LOOP_BWD:",
            "    setp.ge.u32 %p_ok, %col, %vocab;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %col, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    ld.global.u16 %h0, [%tmp_rd0];",
            "    cvt.f32.bf16 %raw, %h0;",
            "    mov.f32 %z_cap, %raw;",
            "    mov.f32 %dz_dr, 0f3F800000;",
            "    @!%p_cap bra NO_CAP_B;",
            "    mul.f32 %t_val, %raw, %inv_cap;",
            "    tanh.approx.f32 %t_val, %t_val;",
            "    mul.f32 %z_cap, %cap, %t_val;",
            "    mul.f32 %tmp_f0, %t_val, %t_val;",
            "    sub.f32 %dz_dr, 0f3F800000, %tmp_f0;",
            "NO_CAP_B:",
            "    mul.f32 %z, %z_cap, %inv_t;",
            "    sub.f32 %log_p, %z, %lse;",
            "    mul.f32 %tmp_f0, %log_p, 0f3FB8AA3B;",
            "    ex2.approx.f32 %p_val, %tmp_f0;",
            "    add.f32 %tmp_f0, %log_p, %ent;",
            "    fma.rn.f32 %tmp_f0, %g_h, %tmp_f0, %g_lp;",
            "    mul.f32 %grad, %p_val, %tmp_f0;",
            "    neg.f32 %grad, %grad;",
            "    cvt.s32.u32 %col_s, %col;",
            "    setp.eq.s32 %p_ist, %col_s, %tgt;",
            "    @%p_ist add.f32 %grad, %grad, %g_lp;",
            "    mul.f32 %grad, %grad, %dz_dr;",
            "    mul.f32 %grad, %grad, %inv_t;",
            "    cvt.rn.bf16.f32 %h0, %grad;",
            "    st.global.u16 [%tmp_rd0], %h0;",
            "    add.u32 %col, %col, 256;",
            "    bra LOOP_BWD;",
            "",
            "ZERO_ROW:",
            "    mov.u16 %h0, 0;",
            "    mov.u32 %col, %r_tid;",
            "LOOP_ZERO:",
            "    setp.ge.u32 %p_ok, %col, %vocab;",
            "    @%p_ok bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %col, 2;",
            "    add.u64 %tmp_rd0, %row_base, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %h0;",
            "    add.u32 %col, %col, 256;",
            "    bra LOOP_ZERO;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=32)
def compile_chunk_logprobs_fwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_chunk_logprobs_fwd_ptx(target=target, dt_targets=dt_targets)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=32)
def compile_chunk_logprobs_bwd_cubin(
    target: str, dt_targets: str, allow_spill: bool = False
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_chunk_logprobs_bwd_inplace_ptx(target=target, dt_targets=dt_targets)
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


def get_chunk_logprobs_kernels(target: str | None, dt_targets: str, allow_spill: bool = False) -> tuple[Any, Any]:
    """Return cached ``(fwd_nk, bwd_nk)`` ``NativeKernel``s for ``linear_logprobs``."""
    tgt = str(resolve_target(target))
    fn, fc, _, _ = compile_chunk_logprobs_fwd_cubin(tgt, dt_targets, allow_spill)
    bn, bc, _, _ = compile_chunk_logprobs_bwd_cubin(tgt, dt_targets, allow_spill)
    return (
        get_native_kernel("linear_xent", ("chunk_logprobs_fwd", tgt, dt_targets), fn, fc),
        get_native_kernel("linear_xent", ("chunk_logprobs_bwd", tgt, dt_targets), bn, bc),
    )


def run_linear_logprobs_fwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    logp: Any,
    lse: Any,
    entropy: Any | None,
    k_fwd_gemm: Any,
    nk_fwd: Any,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    stream: Any = None,
) -> None:
    """Zero-PyTorch chunked Linear Log-Probs (+ optional Entropy) forward runner (CUDAGraph-safe)."""
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    v = int(vocab_size)
    ign = int(ignore_index)
    inv_t = 1.0 / float(temperature)
    sc = float(softcap)
    write_ent = 1 if entropy is not None else 0
    null_ptr = ("u64", 0)
    for s, e in spans:
        rows = e - s
        lg_c = buf[:rows]
        k_fwd_gemm(a=hidden[s:e], b=weight, c=lg_c)
        nk_fwd.launch(
            (rows, 1, 1),
            (256, 1, 1),
            [
                lg_c,
                targets[s:e],
                logp[s:e],
                lse[s:e],
                entropy[s:e] if entropy is not None else null_ptr,
                ("u32", rows),
                ("u32", v),
                ("i32", ign),
                ("f32", inv_t),
                ("f32", sc),
                ("u32", write_ent),
            ],
            stream=eff_stream,
        )


def run_linear_logprobs_bwd(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    buf: Any,
    lse: Any,
    entropy: Any | None,
    d_logp: Any | None,
    d_entropy: Any | None,
    d_hidden: Any | None,
    d_weight: Any | None,
    k_fwd_gemm: Any,
    nk_bwd: Any,
    k_dh: Any | None,
    k_dw: Any | None,
    k_dw_acc: Any | None,
    spans: Sequence[tuple[int, int]],
    vocab_size: int,
    ignore_index: int = -100,
    temperature: float = 1.0,
    softcap: float = 0.0,
    stream: Any = None,
) -> None:
    """Zero-PyTorch chunked Linear Log-Probs (+ optional Entropy) backward runner (CUDAGraph-safe)."""
    eff_stream = resolve_stream(ref=hidden, stream=stream)
    v = int(vocab_size)
    ign = int(ignore_index)
    inv_t = 1.0 / float(temperature)
    sc = float(softcap)
    has_dlp = 1 if d_logp is not None else 0
    has_dent = 1 if (d_entropy is not None and entropy is not None) else 0
    null_ptr = ("u64", 0)
    w_T = weight.T if (k_dh is not None and d_hidden is not None) else None
    for ci, (s, e) in enumerate(spans):
        rows = e - s
        h_c = hidden[s:e]
        lg_c = buf[:rows]
        k_fwd_gemm(a=h_c, b=weight, c=lg_c)
        nk_bwd.launch(
            (rows, 1, 1),
            (256, 1, 1),
            [
                lg_c,
                targets[s:e],
                lse[s:e],
                entropy[s:e] if has_dent else null_ptr,
                d_logp[s:e] if has_dlp else null_ptr,
                d_entropy[s:e] if has_dent else null_ptr,
                ("u32", rows),
                ("u32", v),
                ("i32", ign),
                ("f32", inv_t),
                ("f32", sc),
                ("u32", has_dlp),
                ("u32", has_dent),
            ],
            stream=eff_stream,
        )
        if k_dh is not None and d_hidden is not None:
            k_dh(a=lg_c, b=w_T, c=d_hidden[s:e])
        if d_weight is not None and k_dw is not None:
            if ci == 0:
                k_dw(a=lg_c.T, b=h_c.T, c=d_weight)
            else:
                assert k_dw_acc is not None
                k_dw_acc(a=lg_c.T, b=h_c.T, c=d_weight, c_out=d_weight)


__all__ = [
    "choose_chunk_size",
    "chunk_spans",
    "estimate_chunk_scratch_bytes",
    "bytes_saved_vs_materialized",
    "linear_cross_entropy_fwd_numpy",
    "linear_cross_entropy_bwd_numpy",
    "linear_logprobs_fwd_numpy",
    "linear_logprobs_bwd_numpy",
    "compile_chunk_xent_fwd_cubin",
    "compile_xent_reduce_mean_cubin",
    "compile_chunk_xent_bwd_cubin",
    "compile_chunk_logprobs_fwd_cubin",
    "compile_chunk_logprobs_bwd_cubin",
    "generate_chunk_logprobs_fwd_ptx",
    "generate_chunk_logprobs_bwd_inplace_ptx",
    "get_chunk_xent_kernels",
    "get_chunk_logprobs_kernels",
    "run_linear_cross_entropy_fwd",
    "run_linear_cross_entropy_bwd",
    "run_linear_logprobs_fwd",
    "run_linear_logprobs_bwd",
]
