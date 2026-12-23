# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 zero-spill GPU token sampler kernel emitters (greedy argmax and top-k/top-p)."""
from __future__ import annotations

from sleek.quant import emit_ptx_lowbias32

_LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634
_NEG_INF_HEX = "0fFF800000"  # -inf
_INV_2POW24_HEX = "0f33800000"  # 2^-24 = 1.0 / 16777216.0
_SCALE_2POW24_HEX = "0f4B800000"  # 2^24 = 16777216.0


def gpu_sample_greedy_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill deterministic BF16 argmax sampler (``[B, V] -> int32[B]``)."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_gpu_sample_greedy_bf16(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_V
) {{
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];

    .reg .pred %p_loop, %p_gt, %p_eq, %p_lt, %p_tie, %p_take, %p_l0, %p_t0;
    .reg .b16 %h_v;
    .reg .u32 %r_b, %r_tid, %r_warp, %r_lane, %r_V, %r_v, %r_best, %r_oi, %r_w, %r_off, %r_saddr;
    .reg .u64 %rd_logits, %rd_row, %rd_ptr, %rd_out, %rd_tmp;
    .reg .f32 %f_v, %f_best, %f_ov;

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    ld.param.u32 %r_V, [p_V];
    ld.param.u64 %rd_logits, [p_logits];

    mul.wide.u32 %rd_tmp, %r_b, %r_V;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row, %rd_logits, %rd_tmp;

    mov.f32 %f_best, {_NEG_INF_HEX};
    mov.u32 %r_best, 0x7FFFFFFF;
    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra REDUCE;

SCAN:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
    cvt.f32.bf16 %f_v, %h_v;
    setp.gt.f32 %p_gt, %f_v, %f_best;
    setp.eq.f32 %p_eq, %f_v, %f_best;
    setp.lt.u32 %p_lt, %r_v, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_v, %f_best, %p_take;
    selp.u32 %r_best, %r_v, %r_best, %p_take;
    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra SCAN;

REDUCE:
    // Warp butterfly argmax reduction (deterministic tie-break to smallest index)
    shfl.sync.bfly.b32 %f_ov, %f_best, 16, 31, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r_oi, %r_best, 16, 31, 0xFFFFFFFF;
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;

    shfl.sync.bfly.b32 %f_ov, %f_best, 8, 31, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r_oi, %r_best, 8, 31, 0xFFFFFFFF;
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;

    shfl.sync.bfly.b32 %f_ov, %f_best, 4, 31, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r_oi, %r_best, 4, 31, 0xFFFFFFFF;
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;

    shfl.sync.bfly.b32 %f_ov, %f_best, 2, 31, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r_oi, %r_best, 2, 31, 0xFFFFFFFF;
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;

    shfl.sync.bfly.b32 %f_ov, %f_best, 1, 31, 0xFFFFFFFF;
    shfl.sync.bfly.b32 %r_oi, %r_best, 1, 31, 0xFFFFFFFF;
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;

    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra AFTER_WARP_ST;
    shl.b32 %r_off, %r_warp, 2;
    mov.u32 %r_saddr, s_val;
    add.u32 %r_saddr, %r_saddr, %r_off;
    st.shared.f32 [%r_saddr], %f_best;
    mov.u32 %r_saddr, s_idx;
    add.u32 %r_saddr, %r_saddr, %r_off;
    st.shared.u32 [%r_saddr], %r_best;
AFTER_WARP_ST:
    bar.sync 0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;
    ld.shared.f32 %f_best, [s_val+0];
    ld.shared.u32 %r_best, [s_idx+0];
    mov.u32 %r_w, 1;
WARP_MERGE:
    shl.b32 %r_off, %r_w, 2;
    mov.u32 %r_saddr, s_val;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.f32 %f_ov, [%r_saddr];
    mov.u32 %r_saddr, s_idx;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u32 %r_oi, [%r_saddr];
    setp.gt.f32 %p_gt, %f_ov, %f_best;
    setp.eq.f32 %p_eq, %f_ov, %f_best;
    setp.lt.u32 %p_lt, %r_oi, %r_best;
    and.pred %p_tie, %p_eq, %p_lt;
    or.pred %p_take, %p_gt, %p_tie;
    selp.f32 %f_best, %f_ov, %f_best, %p_take;
    selp.u32 %r_best, %r_oi, %r_best, %p_take;
    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, 8;
    @%p_loop bra WARP_MERGE;

    // Guard empty vocab -> 0
    setp.eq.u32 %p_eq, %r_best, 0x7FFFFFFF;
    selp.u32 %r_best, 0, %r_best, %p_eq;

    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.u32 [%rd_out], %r_best;
DONE:
    ret;
}}
"""


def gpu_sample_top_k_p_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill GPU top-k / top-p / temperature sampler with ``lowbias32`` counter RNG.

    Uses a 2-level 256-bin BF16 descending-order radix histogram in 2 KB shared memory (larger logits
    map to smaller ``rev_key`` in ``0..65535`` so all histogram scans are canonical upward ``0..255``
    loops, with deterministic ``u64`` fixed-point accumulation for top-p mass) + chunked inverse-CDF scan.
    """
    prng_lines: list[str] = []
    emit_ptx_lowbias32(
        prng_lines,
        out_reg="%r_rng",
        seed_reg="%r_seed",
        step_reg="%r_step",
        pid_reg="%r_b",
        idx_reg="%r_zero",
        salt_hex="0x5A17C0DE",
    )
    prng_block = "\n".join(prng_lines)

    # Canonicalize NaN ((h & 0x7FFF) > 0x7F80) -> -inf (0xFF80) and -0.0 (0x8000) -> +0.0 (0x0000)
    # so NaN never outranks +inf or finite logits in any stage.
    canon_load = """\
    cvt.u32.u16 %r_h, %h_v;
    and.b32 %tmp_u0, %r_h, 0x7FFF;
    setp.gt.u32 %p_nan, %tmp_u0, 0x7F80;
    selp.u32 %r_h, 0xFF80, %r_h, %p_nan;
    setp.eq.u32 %p_nz, %r_h, 0x8000;
    selp.u32 %r_h, 0, %r_h, %p_nz;"""

    # Descending-order 16-bit BF16 key: larger float -> SMALLER rev_key in 0..65535.
    # Positive/zero (bit15==0): rev_key = h ^ 0x7FFF (0x7F80 +inf -> 0x007F, +0.0 -> 0x7FFF)
    # Negative (bit15==1):      rev_key = h          (0x8001 -> 0x8001, -inf/NaN 0xFF80 -> 0xFF80)
    to_rev_key = """\
    and.b32 %tmp_u0, %r_h, 0x8000;
    setp.ne.u32 %p_neg, %tmp_u0, 0;
    xor.b32 %tmp_u1, %r_h, 0x7FFF;
    selp.u32 %r_key, %r_h, %tmp_u1, %p_neg;"""

    def from_rev_key(kreg: str) -> str:
        return f"""\
    setp.lt.u32 %p_lt, {kreg}, 0x8000;
    xor.b32 %tmp_u1, {kreg}, 0x7FFF;
    selp.u32 %r_h, %tmp_u1, {kreg}, %p_lt;"""

    # Branchless probability weight guarding %f_max == +inf (+inf tokens -> 1.0, finite/-inf -> 0.0).
    def emit_weight(fv: str, fw: str) -> str:
        return f"""\
    sub.f32 {fw}, {fv}, %f_max;
    mul.f32 {fw}, {fw}, %f_invt;
    mul.f32 {fw}, {fw}, {_LOG2E_HEX};
    ex2.approx.ftz.f32 {fw}, {fw};
    setp.eq.f32 %p_vinf, {fv}, 0f7F800000;
    selp.f32 %f_infw, 0f3F800000, 0f00000000, %p_vinf;
    selp.f32 {fw}, %f_infw, {fw}, %p_max_inf;"""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_gpu_sample_topkp_bf16(
    .param .u64 p_logits,
    .param .u64 p_out,
    .param .u32 p_V,
    .param .f32 p_inv_temp,
    .param .u32 p_top_k,
    .param .f32 p_top_p,
    .param .u32 p_seed,
    .param .u32 p_step
) {{
    .shared .align 8 .u64 s_bins[256];
    .shared .align 4 .f32 s_red[8];
    .shared .align 4 .u32 s_tie_cnt[1];
    // s_ctrl: [0]=k_thresh (max allowed rev_key), [1]=hi_bin, [2]=eff_thresh, [3]=eff_tie_budget,
    //         [4]=max_val_bits, [5]=target_bits, [6]=cum_lo_or_rem_lo, [7]=found_or_rem_hi
    .shared .align 4 .u32 s_ctrl[8];

    .reg .pred %p_loop, %p_t0, %p_l0, %p_neg, %p_nz, %p_nan, %p_max_inf, %p_vinf, %p_zero;
    .reg .pred %p_use_k, %p_use_p, %p_eq, %p_gt, %p_ge, %p_lt, %p_done;
    .reg .b16 %h_v;
    .reg .u32 %r_b, %r_tid, %r_warp, %r_lane, %r_V, %r_topk, %r_seed, %r_step, %r_zero;
    .reg .u32 %r_v, %r_h, %r_key, %r_hi, %r_lo, %r_off, %r_saddr, %r_bin, %r_w, %r_i, %r_base, %r_lim;
    .reg .u32 %r_kth, %r_kbud, %r_eth, %r_ebud, %r_hibin, %r_flag, %r_found, %r_last, %r_tcnt, %r_rng;
    .reg .u32 %tmp_u0, %tmp_u1, %tmp_u2, %r_f32bits;
    .reg .u64 %rd_logits, %rd_row, %rd_ptr, %rd_out, %rd_tmp, %rd_old, %rd_val, %rd_cum, %rd_tot, %rd_tgt, %rd_pk;
    .reg .f32 %f_invt, %f_topp, %f_v, %f_max, %f_sh, %f_w, %f_sum, %f_z, %f_u, %f_tgt, %f_cdf, %f_thv, %f_wtie, %f_infw;
    .reg .f64 %fd_tot, %fd_p, %fd_tgt;

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_zero, 0;

    ld.param.u32 %r_V, [p_V];
    ld.param.f32 %f_invt, [p_inv_temp];
    ld.param.u32 %r_topk, [p_top_k];
    ld.param.f32 %f_topp, [p_top_p];
    ld.param.u32 %r_seed, [p_seed];
    ld.param.u32 %r_step, [p_step];
    ld.param.u64 %rd_logits, [p_logits];

    mul.wide.u32 %rd_tmp, %r_b, %r_V;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_row, %rd_logits, %rd_tmp;

    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.eq.u32 %p_l0, %r_lane, 0;

    // ---- Stage 1: max_val + high-byte descending count histogram ----
    shl.b32 %r_off, %r_tid, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    mov.u64 %rd_val, 0;
    st.shared.u64 [%r_saddr], %rd_val;
    bar.sync 0;

    mov.f32 %f_max, {_NEG_INF_HEX};
    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra S1_REDUCE;
S1_LOOP:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_v, %tmp_u0;
    max.f32 %f_max, %f_max, %f_v;

{to_rev_key}
    shr.u32 %r_hi, %r_key, 8;
    shl.b32 %r_off, %r_hi, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    atom.shared.add.u64 %rd_old, [%r_saddr], 1;

    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra S1_LOOP;

S1_REDUCE:
    shfl.sync.bfly.b32 %f_sh, %f_max, 16, 31, 0xFFFFFFFF;
    max.f32 %f_max, %f_max, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_max, 8, 31, 0xFFFFFFFF;
    max.f32 %f_max, %f_max, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_max, 4, 31, 0xFFFFFFFF;
    max.f32 %f_max, %f_max, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_max, 2, 31, 0xFFFFFFFF;
    max.f32 %f_max, %f_max, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_max, 1, 31, 0xFFFFFFFF;
    max.f32 %f_max, %f_max, %f_sh;
    @!%p_l0 bra S1_AFTER_WST;
    shl.b32 %r_off, %r_warp, 2;
    mov.u32 %r_saddr, s_red;
    add.u32 %r_saddr, %r_saddr, %r_off;
    st.shared.f32 [%r_saddr], %f_max;
S1_AFTER_WST:
    bar.sync 0;

    @!%p_t0 bra S1_SYNC;
    ld.shared.f32 %f_max, [s_red+0];
    mov.u32 %r_w, 1;
S1_WM:
    shl.b32 %r_off, %r_w, 2;
    mov.u32 %r_saddr, s_red;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.f32 %f_sh, [%r_saddr];
    max.f32 %f_max, %f_max, %f_sh;
    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, 8;
    @%p_loop bra S1_WM;
    mov.b32 %r_f32bits, %f_max;
    st.shared.u32 [s_ctrl+16], %r_f32bits;

    // Default: no top-k filtering (max allowed rev_key = 0xFFFF = all tokens)
    mov.u32 %r_kth, 0xFFFF;
    mov.u32 %r_kbud, 0xFFFFFFFF;
    st.shared.u32 [s_ctrl+0], %r_kth;
    st.shared.u32 [s_ctrl+12], %r_kbud;

    setp.gt.u32 %p_gt, %r_topk, 0;
    setp.lt.u32 %p_lt, %r_topk, %r_V;
    and.pred %p_use_k, %p_gt, %p_lt;
    @!%p_use_k bra S1_SYNC;

    mov.u64 %rd_cum, 0;
    cvt.u64.u32 %rd_tgt, %r_topk;
    mov.u32 %r_bin, 0;
S1_HI_SCAN:
    shl.b32 %r_off, %r_bin, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_val, [%r_saddr];
    add.u64 %rd_tot, %rd_cum, %rd_val;
    setp.ge.u64 %p_ge, %rd_tot, %rd_tgt;
    @%p_ge bra S1_HI_FOUND;
    mov.u64 %rd_cum, %rd_tot;
    add.u32 %r_bin, %r_bin, 1;
    setp.lt.u32 %p_loop, %r_bin, 256;
    @%p_loop bra S1_HI_SCAN;
    mov.u32 %r_bin, 255;
S1_HI_FOUND:
    st.shared.u32 [s_ctrl+4], %r_bin;
    cvt.u32.u64 %tmp_u0, %rd_cum;
    st.shared.u32 [s_ctrl+24], %tmp_u0;

S1_SYNC:
    bar.sync 0;
    ld.shared.u32 %r_f32bits, [s_ctrl+16];
    mov.b32 %f_max, %r_f32bits;
    // All -inf / NaN / empty vocab -> deterministic token 0
    setp.leu.f32 %p_eq, %f_max, {_NEG_INF_HEX};
    @%p_eq bra FALLBACK_ZERO;
    setp.eq.u32 %p_max_inf, %r_f32bits, 0x7F800000;

    // ---- Stage 1b: Top-K low-byte pass ----
    setp.gt.u32 %p_gt, %r_topk, 0;
    setp.lt.u32 %p_lt, %r_topk, %r_V;
    and.pred %p_use_k, %p_gt, %p_lt;
    @!%p_use_k bra AFTER_TOPK;

    ld.shared.u32 %r_hibin, [s_ctrl+4];
    shl.b32 %r_off, %r_tid, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    mov.u64 %rd_val, 0;
    st.shared.u64 [%r_saddr], %rd_val;
    bar.sync 0;

    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra S1B_SCAN_WAIT;
S1B_LOOP:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
{to_rev_key}
    shr.u32 %r_hi, %r_key, 8;
    setp.ne.u32 %p_eq, %r_hi, %r_hibin;
    @%p_eq bra S1B_NEXT;
    and.b32 %r_lo, %r_key, 0xFF;
    shl.b32 %r_off, %r_lo, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    atom.shared.add.u64 %rd_old, [%r_saddr], 1;
S1B_NEXT:
    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra S1B_LOOP;

S1B_SCAN_WAIT:
    bar.sync 0;
    @!%p_t0 bra S1B_SYNC;
    ld.shared.u32 %tmp_u0, [s_ctrl+24];
    cvt.u64.u32 %rd_cum, %tmp_u0;
    cvt.u64.u32 %rd_tgt, %r_topk;
    mov.u32 %r_bin, 0;
S1B_LO_SCAN:
    shl.b32 %r_off, %r_bin, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_val, [%r_saddr];
    add.u64 %rd_tot, %rd_cum, %rd_val;
    setp.ge.u64 %p_ge, %rd_tot, %rd_tgt;
    @%p_ge bra S1B_LO_FOUND;
    mov.u64 %rd_cum, %rd_tot;
    add.u32 %r_bin, %r_bin, 1;
    setp.lt.u32 %p_loop, %r_bin, 256;
    @%p_loop bra S1B_LO_SCAN;
    mov.u32 %r_bin, 255;
S1B_LO_FOUND:
    shl.b32 %tmp_u0, %r_hibin, 8;
    or.b32 %r_kth, %tmp_u0, %r_bin;
    sub.u64 %rd_tmp, %rd_tgt, %rd_cum;
    cvt.u32.u64 %r_kbud, %rd_tmp;
    st.shared.u32 [s_ctrl+0], %r_kth;
    st.shared.u32 [s_ctrl+12], %r_kbud;
S1B_SYNC:
    bar.sync 0;

AFTER_TOPK:
    ld.shared.u32 %r_kth, [s_ctrl+0];
    ld.shared.u32 %r_kbud, [s_ctrl+12];
    @%p_t0 st.shared.u32 [s_ctrl+8], %r_kth;
    bar.sync 0;

    // ---- Stage 2: Top-P nucleus cutoff (if 0 < top_p < 1.0) ----
    setp.lt.f32 %p_use_p, %f_topp, 0f3F800000;
    @!%p_use_p bra AFTER_TOPP;

    shl.b32 %r_off, %r_tid, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    mov.u64 %rd_val, 0;
    st.shared.u64 [%r_saddr], %rd_val;
    bar.sync 0;

    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra S2_HI_WAIT;
S2_HI_LOOP:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
{to_rev_key}
    // When top_k is active, skip rev_key >= k_thresh here (thread 0 adds exact tie budget below)
    @!%p_use_k bra S2_HI_INCL;
    setp.ge.u32 %p_ge, %r_key, %r_kth;
    @%p_ge bra S2_HI_NEXT;
S2_HI_INCL:
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_v, %tmp_u0;
{emit_weight("%f_v", "%f_w")}
    mul.f32 %f_w, %f_w, {_SCALE_2POW24_HEX};
    cvt.rni.u32.f32 %tmp_u0, %f_w;
    cvt.u64.u32 %rd_val, %tmp_u0;
    shr.u32 %r_hi, %r_key, 8;
    shl.b32 %r_off, %r_hi, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    atom.shared.add.u64 %rd_old, [%r_saddr], %rd_val;
S2_HI_NEXT:
    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra S2_HI_LOOP;

S2_HI_WAIT:
    bar.sync 0;
    @!%p_t0 bra S2_HI_SYNC;
    @!%p_use_k bra S2_HI_SUM;
{from_rev_key("%r_kth")}
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_thv, %tmp_u0;
{emit_weight("%f_thv", "%f_wtie")}
    mul.f32 %f_wtie, %f_wtie, {_SCALE_2POW24_HEX};
    cvt.rni.u32.f32 %tmp_u0, %f_wtie;
    mul.wide.u32 %rd_val, %tmp_u0, %r_kbud;
    shr.u32 %r_hi, %r_kth, 8;
    shl.b32 %r_off, %r_hi, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_old, [%r_saddr];
    add.u64 %rd_old, %rd_old, %rd_val;
    st.shared.u64 [%r_saddr], %rd_old;

S2_HI_SUM:
    mov.u64 %rd_tot, 0;
    mov.u32 %r_bin, 0;
S2_TOT_LP:
    shl.b32 %r_off, %r_bin, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_val, [%r_saddr];
    add.u64 %rd_tot, %rd_tot, %rd_val;
    add.u32 %r_bin, %r_bin, 1;
    setp.lt.u32 %p_loop, %r_bin, 256;
    @%p_loop bra S2_TOT_LP;

    cvt.rn.f64.u64 %fd_tot, %rd_tot;
    cvt.f64.f32 %fd_p, %f_topp;
    mul.rn.f64 %fd_tgt, %fd_tot, %fd_p;
    cvt.rpi.u64.f64 %rd_tgt, %fd_tgt;
    max.u64 %rd_tgt, %rd_tgt, 1;

    mov.u64 %rd_cum, 0;
    mov.u32 %r_bin, 0;
S2_HI_SCAN:
    shl.b32 %r_off, %r_bin, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_val, [%r_saddr];
    add.u64 %rd_tmp, %rd_cum, %rd_val;
    setp.ge.u64 %p_ge, %rd_tmp, %rd_tgt;
    @%p_ge bra S2_HI_FOUND;
    mov.u64 %rd_cum, %rd_tmp;
    add.u32 %r_bin, %r_bin, 1;
    setp.lt.u32 %p_loop, %r_bin, 256;
    @%p_loop bra S2_HI_SCAN;
    mov.u32 %r_bin, 255;
S2_HI_FOUND:
    st.shared.u32 [s_ctrl+4], %r_bin;
    sub.u64 %rd_tmp, %rd_tgt, %rd_cum;
    mov.b64 {{%tmp_u0, %tmp_u1}}, %rd_tmp;
    st.shared.u32 [s_ctrl+24], %tmp_u0;
    st.shared.u32 [s_ctrl+28], %tmp_u1;

S2_HI_SYNC:
    bar.sync 0;
    ld.shared.u32 %r_hibin, [s_ctrl+4];

    // Stage 2b: low-byte mass pass for hi == hi_p
    shl.b32 %r_off, %r_tid, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    mov.u64 %rd_val, 0;
    st.shared.u64 [%r_saddr], %rd_val;
    bar.sync 0;

    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra S2B_WAIT;
S2B_LOOP:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
{to_rev_key}
    shr.u32 %r_hi, %r_key, 8;
    setp.ne.u32 %p_eq, %r_hi, %r_hibin;
    @%p_eq bra S2B_NEXT;
    @!%p_use_k bra S2B_INCL;
    setp.ge.u32 %p_ge, %r_key, %r_kth;
    @%p_ge bra S2B_NEXT;
S2B_INCL:
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_v, %tmp_u0;
{emit_weight("%f_v", "%f_w")}
    mul.f32 %f_w, %f_w, {_SCALE_2POW24_HEX};
    cvt.rni.u32.f32 %tmp_u0, %f_w;
    cvt.u64.u32 %rd_val, %tmp_u0;
    and.b32 %r_lo, %r_key, 0xFF;
    shl.b32 %r_off, %r_lo, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    atom.shared.add.u64 %rd_old, [%r_saddr], %rd_val;
S2B_NEXT:
    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra S2B_LOOP;

S2B_WAIT:
    bar.sync 0;
    @!%p_t0 bra S2B_SYNC;
    @!%p_use_k bra S2B_SCAN_INIT;
    shr.u32 %r_hi, %r_kth, 8;
    setp.ne.u32 %p_eq, %r_hi, %r_hibin;
    @%p_eq bra S2B_SCAN_INIT;
{from_rev_key("%r_kth")}
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_thv, %tmp_u0;
{emit_weight("%f_thv", "%f_wtie")}
    mul.f32 %f_wtie, %f_wtie, {_SCALE_2POW24_HEX};
    cvt.rni.u32.f32 %tmp_u0, %f_wtie;
    mul.wide.u32 %rd_val, %tmp_u0, %r_kbud;
    and.b32 %r_lo, %r_kth, 0xFF;
    shl.b32 %r_off, %r_lo, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_old, [%r_saddr];
    add.u64 %rd_old, %rd_old, %rd_val;
    st.shared.u64 [%r_saddr], %rd_old;

S2B_SCAN_INIT:
    ld.shared.u32 %tmp_u0, [s_ctrl+24];
    ld.shared.u32 %tmp_u1, [s_ctrl+28];
    mov.b64 %rd_tgt, {{%tmp_u0, %tmp_u1}};
    mov.u64 %rd_cum, 0;
    mov.u32 %r_bin, 0;
S2B_LO_SCAN:
    shl.b32 %r_off, %r_bin, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_val, [%r_saddr];
    add.u64 %rd_tmp, %rd_cum, %rd_val;
    setp.ge.u64 %p_ge, %rd_tmp, %rd_tgt;
    @%p_ge bra S2B_LO_FOUND;
    mov.u64 %rd_cum, %rd_tmp;
    add.u32 %r_bin, %r_bin, 1;
    setp.lt.u32 %p_loop, %r_bin, 256;
    @%p_loop bra S2B_LO_SCAN;
    mov.u32 %r_bin, 255;
S2B_LO_FOUND:
    shl.b32 %tmp_u0, %r_hibin, 8;
    or.b32 %r_eth, %tmp_u0, %r_bin;
    // Tighter cutoff in rev_key means SMALLER rev_key! If p_thresh < k_thresh: tighten & uncap tie budget.
    setp.lt.u32 %p_lt, %r_eth, %r_kth;
    selp.u32 %tmp_u0, %r_eth, %r_kth, %p_lt;
    selp.u32 %tmp_u1, 0xFFFFFFFF, %r_kbud, %p_lt;
    st.shared.u32 [s_ctrl+8], %tmp_u0;
    st.shared.u32 [s_ctrl+12], %tmp_u1;
S2B_SYNC:
    bar.sync 0;

AFTER_TOPP:
    ld.shared.u32 %r_eth, [s_ctrl+8];
    ld.shared.u32 %r_ebud, [s_ctrl+12];

    // ---- Stage 3: Exact FP32 partition function Z_eff + lowbias32 target draw ----
    @%p_t0 st.shared.u32 [s_tie_cnt+0], %r_zero;
    bar.sync 0;

    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_v, %r_tid;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @!%p_loop bra S3_REDUCE;
S3_LOOP:
    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
{to_rev_key}
    setp.gt.u32 %p_gt, %r_key, %r_eth;
    @%p_gt bra S3_NEXT;
    setp.eq.u32 %p_eq, %r_key, %r_eth;
    @%p_eq bra S3_TIE;
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_v, %tmp_u0;
{emit_weight("%f_v", "%f_w")}
    add.f32 %f_sum, %f_sum, %f_w;
    bra S3_NEXT;
S3_TIE:
    atom.shared.add.u32 %tmp_u0, [s_tie_cnt+0], 1;
S3_NEXT:
    add.u32 %r_v, %r_v, 256;
    setp.lt.u32 %p_loop, %r_v, %r_V;
    @%p_loop bra S3_LOOP;

S3_REDUCE:
    shfl.sync.bfly.b32 %f_sh, %f_sum, 16, 31, 0xFFFFFFFF;
    add.f32 %f_sum, %f_sum, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_sum, 8, 31, 0xFFFFFFFF;
    add.f32 %f_sum, %f_sum, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_sum, 4, 31, 0xFFFFFFFF;
    add.f32 %f_sum, %f_sum, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_sum, 2, 31, 0xFFFFFFFF;
    add.f32 %f_sum, %f_sum, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_sum, 1, 31, 0xFFFFFFFF;
    add.f32 %f_sum, %f_sum, %f_sh;
    @!%p_l0 bra S3_AFTER_WST;
    shl.b32 %r_off, %r_warp, 2;
    mov.u32 %r_saddr, s_red;
    add.u32 %r_saddr, %r_saddr, %r_off;
    st.shared.f32 [%r_saddr], %f_sum;
S3_AFTER_WST:
    bar.sync 0;

    @!%p_t0 bra S3_SYNC;
    ld.shared.f32 %f_z, [s_red+0];
    mov.u32 %r_w, 1;
S3_WM:
    shl.b32 %r_off, %r_w, 2;
    mov.u32 %r_saddr, s_red;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.f32 %f_sh, [%r_saddr];
    add.f32 %f_z, %f_z, %f_sh;
    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, 8;
    @%p_loop bra S3_WM;

    ld.shared.u32 %r_tcnt, [s_tie_cnt+0];
    min.u32 %r_tcnt, %r_tcnt, %r_ebud;
    setp.eq.u32 %p_eq, %r_tcnt, 0;
    @%p_eq bra S3_PRNG;
{from_rev_key("%r_eth")}
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_thv, %tmp_u0;
{emit_weight("%f_thv", "%f_wtie")}
    cvt.rn.f32.u32 %f_u, %r_tcnt;
    fma.rn.f32 %f_z, %f_u, %f_wtie, %f_z;

S3_PRNG:
    // Guard degenerate f_z <= 0.0 or NaN -> deterministic token 0
    setp.leu.f32 %p_zero, %f_z, 0f00000000;
    @!%p_zero bra S3_DRAW;
    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.u32 [%rd_out], %r_zero;
    mov.u32 %tmp_u0, 1;
    st.shared.u32 [s_ctrl+28], %tmp_u0;
    bra S3_SYNC;
S3_DRAW:
{prng_block}
    shr.u32 %r_rng, %r_rng, 8;
    cvt.rn.f32.u32 %f_u, %r_rng;
    mul.f32 %f_u, %f_u, {_INV_2POW24_HEX};
    mul.f32 %f_tgt, %f_u, %f_z;
    mov.b32 %r_f32bits, %f_tgt;
    st.shared.u32 [s_ctrl+20], %r_f32bits;
    st.shared.u32 [s_ctrl+28], %r_zero;
S3_SYNC:
    bar.sync 0;
    ld.shared.u32 %r_found, [s_ctrl+28];
    setp.ne.u32 %p_done, %r_found, 0;
    @%p_done bra DONE;

    // ---- Stage 4: Chunked 256-element Inverse-CDF Scan ----
    ld.shared.u32 %r_f32bits, [s_ctrl+20];
    mov.b32 %f_tgt, %r_f32bits;
    mov.f32 %f_cdf, 0f00000000;
    mov.u32 %r_last, 0;
    mov.u32 %r_base, 0;
    setp.lt.u32 %p_loop, %r_base, %r_V;
    @!%p_loop bra S4_FALLBACK;

S4_CHUNK:
    add.u32 %r_v, %r_base, %r_tid;
    mov.u32 %r_flag, 0;
    mov.f32 %f_w, 0f00000000;
    setp.ge.u32 %p_ge, %r_v, %r_V;
    @%p_ge bra S4_ST_BIN;

    mul.wide.u32 %rd_tmp, %r_v, 2;
    add.u64 %rd_ptr, %rd_row, %rd_tmp;
    ld.global.u16 %h_v, [%rd_ptr];
{canon_load}
{to_rev_key}
    setp.gt.u32 %p_gt, %r_key, %r_eth;
    @%p_gt bra S4_ST_BIN;
    setp.eq.u32 %p_eq, %r_key, %r_eth;
    selp.u32 %r_flag, 1, 2, %p_eq;
    shl.b32 %tmp_u0, %r_h, 16;
    mov.b32 %f_v, %tmp_u0;
{emit_weight("%f_v", "%f_w")}

S4_ST_BIN:
    mov.b32 %r_f32bits, %f_w;
    mov.b64 %rd_pk, {{%r_f32bits, %r_flag}};
    shl.b32 %r_off, %r_tid, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    st.shared.u64 [%r_saddr], %rd_pk;
    bar.sync 0;

    @!%p_t0 bra S4_AFTER_SCAN;
    sub.u32 %r_lim, %r_V, %r_base;
    min.u32 %r_lim, %r_lim, 256;
    mov.u32 %r_i, 0;
S4_SCAN:
    shl.b32 %r_off, %r_i, 3;
    mov.u32 %r_saddr, s_bins;
    add.u32 %r_saddr, %r_saddr, %r_off;
    ld.shared.u64 %rd_pk, [%r_saddr];
    mov.b64 {{%r_f32bits, %r_flag}}, %rd_pk;
    setp.eq.u32 %p_eq, %r_flag, 0;
    @%p_eq bra S4_SCAN_NEXT;
    setp.eq.u32 %p_eq, %r_flag, 1;
    @!%p_eq bra S4_TAKE;
    setp.eq.u32 %p_eq, %r_ebud, 0;
    @%p_eq bra S4_SCAN_NEXT;
    sub.u32 %r_ebud, %r_ebud, 1;
S4_TAKE:
    mov.b32 %f_w, %r_f32bits;
    setp.leu.f32 %p_zero, %f_w, 0f00000000;
    @%p_zero bra S4_SCAN_NEXT;
    add.u32 %r_last, %r_base, %r_i;
    add.f32 %f_cdf, %f_cdf, %f_w;
    setp.gt.f32 %p_ge, %f_cdf, %f_tgt;
    @!%p_ge bra S4_SCAN_NEXT;
    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.u32 [%rd_out], %r_last;
    mov.u32 %tmp_u0, 1;
    st.shared.u32 [s_ctrl+28], %tmp_u0;
    bra S4_AFTER_SCAN;
S4_SCAN_NEXT:
    add.u32 %r_i, %r_i, 1;
    setp.lt.u32 %p_loop, %r_i, %r_lim;
    @%p_loop bra S4_SCAN;

S4_AFTER_SCAN:
    bar.sync 0;
    ld.shared.u32 %r_found, [s_ctrl+28];
    setp.ne.u32 %p_done, %r_found, 0;
    @%p_done bra DONE;
    add.u32 %r_base, %r_base, 256;
    setp.lt.u32 %p_loop, %r_base, %r_V;
    @%p_loop bra S4_CHUNK;

S4_FALLBACK:
    @!%p_t0 bra DONE;
    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.u32 [%rd_out], %r_last;
    bra DONE;

FALLBACK_ZERO:
    @!%p_t0 bra DONE;
    ld.param.u64 %rd_out, [p_out];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.u32 [%rd_out], %r_zero;
DONE:
    ret;
}}
"""
