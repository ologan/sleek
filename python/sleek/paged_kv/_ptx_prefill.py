# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 zero-spill 4-warp Blackwell Paged-KV Prefill kernel emitter."""
from __future__ import annotations

from ._allocator import _BLOCK_SHIFT
from ._ptx_write import _LN2_HEX, _LOG2E_HEX, _NEG_INF_HEX, _TWO_LOG2E_HEX


def paged_kv_prefill_ptx(
    target: str,
    *,
    head_dim: int,
    block_size: int,
    has_softcap: bool = False,
    packed: bool = True,
) -> str:
    """Emit pure-PTX 8.8 zero-spill 4-warp Blackwell Paged-KV Prefill kernel (supports prefix hits kv_len > q_len)."""
    if head_dim not in (64, 128):
        raise ValueError(f"paged_kv_prefill_ptx: head_dim must be 64 or 128, got {head_dim}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_prefill_ptx: block_size must be in (16, 32, 64), got {block_size}")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    lane_shift = 2 if head_dim == 64 else 3
    lane_f32_shift = 3 if head_dim == 64 else 4

    sc_tag = "_sc" if has_softcap else ""
    lay_tag = "pk" if packed else "pd"
    entry_name = f"sleek_paged_kv_prefill_{lay_tag}_bf16_d{head_dim}_bs{block_size}{sc_tag}"

    if head_dim == 64:
        vec_regs = """
    .reg .b32 %r_pk0, %r_lo, %r_hi;
    .reg .f32 %q0, %q1, %k0, %k1, %v0, %v1, %a0, %a1, %o0, %o1;"""
        load_q = """
    ld.global.b32 %r_pk0, [%rd_q];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %q0, %r_lo;
    mov.b32 %q1, %r_hi;"""
        load_k_dot = """
    ld.global.b32 %r_pk0, [%rd_k];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %k0, %r_lo;
    mov.b32 %k1, %r_hi;
    mul.f32 %f_dot, %q0, %k0;
    fma.rn.f32 %f_dot, %q1, %k1, %f_dot;"""
        load_v = """
    ld.global.b32 %r_pk0, [%rd_v];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %v0, %r_lo;
    mov.b32 %v1, %r_hi;"""
        init_acc = """
    mov.f32 %a0, %v0;
    mov.f32 %a1, %v1;"""
        upd_acc = """
    mul.f32 %a0, %a0, %f_alpha;
    fma.rn.f32 %a0, %f_p, %v0, %a0;
    mul.f32 %a1, %a1, %f_alpha;
    fma.rn.f32 %a1, %f_p, %v1, %a1;"""
        zero_acc = """
    mov.f32 %a0, 0f00000000;
    mov.f32 %a1, 0f00000000;"""
        smem_store_acc = """
    st.shared.v2.f32 [%r_sacc], {%a0, %a1};"""
        init_out_acc = """
    mov.f32 %o0, 0f00000000;
    mov.f32 %o1, 0f00000000;"""
        smem_merge_acc = """
    ld.shared.v2.f32 {%v0, %v1}, [%r_sacc];
    fma.rn.f32 %o0, %v0, %f_wsc, %o0;
    fma.rn.f32 %o1, %v1, %f_wsc, %o1;"""
        norm_store_out = """
    mul.f32 %o0, %o0, %f_invl;
    mul.f32 %o1, %o1, %f_invl;
    cvt.rn.bf16x2.f32 %r_pk0, %o1, %o0;
    st.global.b32 [%rd_o], %r_pk0;"""
        store_zero_out = """
    mov.b32 %r_pk0, 0;
    st.global.b32 [%rd_o], %r_pk0;"""
    else:
        vec_regs = """
    .reg .b32 %r_pk0, %r_pk1, %r_lo, %r_hi;
    .reg .f32 %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %a0, %a1, %a2, %a3, %o0, %o1, %o2, %o3;"""
        load_q = """
    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_q];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %q0, %r_lo;
    mov.b32 %q1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %q2, %r_lo;
    mov.b32 %q3, %r_hi;"""
        load_k_dot = """
    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_k];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %k0, %r_lo;
    mov.b32 %k1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %k2, %r_lo;
    mov.b32 %k3, %r_hi;
    mul.f32 %f_dot, %q0, %k0;
    fma.rn.f32 %f_dot, %q1, %k1, %f_dot;
    fma.rn.f32 %f_dot, %q2, %k2, %f_dot;
    fma.rn.f32 %f_dot, %q3, %k3, %f_dot;"""
        load_v = """
    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_v];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %v0, %r_lo;
    mov.b32 %v1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %v2, %r_lo;
    mov.b32 %v3, %r_hi;"""
        init_acc = """
    mov.f32 %a0, %v0;
    mov.f32 %a1, %v1;
    mov.f32 %a2, %v2;
    mov.f32 %a3, %v3;"""
        upd_acc = """
    mul.f32 %a0, %a0, %f_alpha;
    fma.rn.f32 %a0, %f_p, %v0, %a0;
    mul.f32 %a1, %a1, %f_alpha;
    fma.rn.f32 %a1, %f_p, %v1, %a1;
    mul.f32 %a2, %a2, %f_alpha;
    fma.rn.f32 %a2, %f_p, %v2, %a2;
    mul.f32 %a3, %a3, %f_alpha;
    fma.rn.f32 %a3, %f_p, %v3, %a3;"""
        zero_acc = """
    mov.f32 %a0, 0f00000000;
    mov.f32 %a1, 0f00000000;
    mov.f32 %a2, 0f00000000;
    mov.f32 %a3, 0f00000000;"""
        smem_store_acc = """
    st.shared.v4.f32 [%r_sacc], {%a0, %a1, %a2, %a3};"""
        init_out_acc = """
    mov.f32 %o0, 0f00000000;
    mov.f32 %o1, 0f00000000;
    mov.f32 %o2, 0f00000000;
    mov.f32 %o3, 0f00000000;"""
        smem_merge_acc = """
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%r_sacc];
    fma.rn.f32 %o0, %v0, %f_wsc, %o0;
    fma.rn.f32 %o1, %v1, %f_wsc, %o1;
    fma.rn.f32 %o2, %v2, %f_wsc, %o2;
    fma.rn.f32 %o3, %v3, %f_wsc, %o3;"""
        norm_store_out = """
    mul.f32 %o0, %o0, %f_invl;
    mul.f32 %o1, %o1, %f_invl;
    mul.f32 %o2, %o2, %f_invl;
    mul.f32 %o3, %o3, %f_invl;
    cvt.rn.bf16x2.f32 %r_pk0, %o1, %o0;
    cvt.rn.bf16x2.f32 %r_pk1, %o3, %o2;
    st.global.v2.b32 [%rd_o], {%r_pk0, %r_pk1};"""
        store_zero_out = """
    mov.b32 %r_pk0, 0;
    mov.b32 %r_pk1, 0;
    st.global.v2.b32 [%rd_o], {%r_pk0, %r_pk1};"""

    if has_softcap:
        softcap_code = f"""
    mul.f32 %f_u, %f_score, %f_inv_sc;
    min.f32 %f_u, %f_u, 0f41200000;
    max.f32 %f_u, %f_u, 0fC1200000;
    mul.f32 %f_u, %f_u, {_TWO_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_e2u, %f_u;
    sub.f32 %f_num, %f_e2u, 0f3F800000;
    add.f32 %f_den, %f_e2u, 0f3F800000;
    div.rn.f32 %f_u, %f_num, %f_den;
    mul.f32 %f_score, %f_sc, %f_u;"""
        softcap_regs = ".reg .f32 %f_sc, %f_inv_sc, %f_u, %f_e2u, %f_num, %f_den;"
        softcap_load = """
    ld.param.f32 %f_sc, [p_softcap];
    ld.param.f32 %f_inv_sc, [p_inv_softcap];"""
    else:
        softcap_code = ""
        softcap_regs = ""
        softcap_load = ""

    if packed:
        # 3-D packed (total_q, Hq, D): grid = (total_q, Hq, 1)
        # Resolve (b, local_q, q_len) from g_tok = ctaid.x scanning q_lens[0..B-1]
        resolve_seq = """
    mov.u32 %r_gtok, %ctaid.x;
    mov.u32 %r_hq, %ctaid.y;
    mad.lo.u32 %r_row_idx, %r_gtok, %r_Hq, %r_hq;
    mul.wide.u32 %rd_off, %r_row_idx, """ + str(head_dim * 2) + """;
    shl.b32 %r_lbytes, %r_lane, """ + str(lane_shift) + """;
    cvt.u64.u32 %rd_lbytes, %r_lbytes;
    ld.param.u64 %rd_o, [p_o];
    add.u64 %rd_o, %rd_o, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_lbytes;

    ld.param.u64 %rd_ql, [p_ql];
    mov.u32 %r_b, 0;
    mov.u32 %r_acc, 0;
SCAN_QL:
    setp.ge.u32 %p_empty, %r_b, %r_B;
    @%p_empty bra HANDLE_EMPTY;
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_tmp, %rd_ql, %rd_tmp;
    ld.global.s32 %s_ql, [%rd_tmp];
    max.s32 %s_ql, %s_ql, 0;
    mov.b32 %r_ql, %s_ql;
    add.u32 %r_next, %r_acc, %r_ql;
    setp.lt.u32 %p_found, %r_gtok, %r_next;
    @%p_found bra FOUND_SEQ;
    mov.u32 %r_acc, %r_next;
    add.u32 %r_b, %r_b, 1;
    bra SCAN_QL;
FOUND_SEQ:
    sub.u32 %r_lq, %r_gtok, %r_acc;"""
    else:
        # 4-D padded (B, Hq, Tq_max, D): grid = (B, Hq, Tq_max)
        resolve_seq = """
    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_hq, %ctaid.y;
    mov.u32 %r_lq, %ctaid.z;
    mad.lo.u32 %r_row_idx, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_row_idx, %r_row_idx, %r_Tq, %r_lq;
    mul.wide.u32 %rd_off, %r_row_idx, """ + str(head_dim * 2) + """;
    shl.b32 %r_lbytes, %r_lane, """ + str(lane_shift) + """;
    cvt.u64.u32 %rd_lbytes, %r_lbytes;
    ld.param.u64 %rd_o, [p_o];
    add.u64 %rd_o, %rd_o, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_lbytes;

    ld.param.u64 %rd_ql, [p_ql];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_tmp, %rd_ql, %rd_tmp;
    ld.global.s32 %s_ql, [%rd_tmp];
    max.s32 %s_ql, %s_ql, 0;
    mov.b32 %r_ql, %s_ql;
    setp.ge.u32 %p_empty, %r_lq, %r_ql;
    @%p_empty bra HANDLE_EMPTY;"""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_pt,
    .param .u64 p_ql,
    .param .u64 p_kvl,
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u32 p_B,
    .param .u32 p_hq,
    .param .u32 p_hkv,
    .param .u32 p_tq,
    .param .u32 p_max_blk,
    .param .u32 p_causal,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .f32 p_inv_softcap,
    .param .u32 p_num_blk
) {{
    .shared .align 16 .f32 s_m[4];
    .shared .align 16 .f32 s_l[4];
    .shared .align 16 .f32 s_acc[{4 * head_dim}];

    .reg .pred %p_empty, %p_found, %p_loop, %p_first, %p_l0, %p_w0, %p_lse, %p_causal, %p_sub;
    .reg .s32 %s_pblk, %s_kvl, %s_ql;
    .reg .u32 %r_b, %r_hq, %r_lq, %r_gtok, %r_tid, %r_warp, %r_lane;
    .reg .u32 %r_B, %r_Hq, %r_Hkv, %r_Tq, %r_mblk, %r_causal, %r_grp, %r_hkv;
    .reg .u32 %r_ql, %r_kvl, %r_acc, %r_next, %r_row_idx, %r_delta, %r_pos, %r_bidx, %r_boff, %r_actw, %r_w;
    .reg .u32 %r_lbytes, %r_sacc, %r_sm, %r_sl, %r_tmp;
    .reg .u64 %rd_q, %rd_kc, %rd_vc, %rd_pt, %rd_ql, %rd_kvl, %rd_o, %rd_lse;
    .reg .u64 %rd_k, %rd_v, %rd_tmp, %rd_off, %rd_pt_row, %rd_lbytes;
    .reg .f32 %f_scale, %f_dot, %f_shf, %f_score, %f_mw, %f_lw, %f_mnew, %f_alpha, %f_p;
    .reg .f32 %f_mtot, %f_ltot, %f_wsc, %f_sm, %f_sl, %f_invl, %f_lse;
    {vec_regs}
    {softcap_regs}

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u32 %r_B, [p_B];
    ld.param.u32 %r_Hq, [p_hq];
    ld.param.u32 %r_Hkv, [p_hkv];
    ld.param.u32 %r_Tq, [p_tq];
    ld.param.u32 %r_mblk, [p_max_blk];
    ld.param.u32 %r_causal, [p_causal];
    ld.param.f32 %f_scale, [p_scale];
    {softcap_load}

    {resolve_seq}

    // Load kv_len = clamp(kv_lens[b], 0, max_blocks * block_size) and apply causal mask with prefix offset
    ld.param.u64 %rd_kvl, [p_kvl];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_kvl, %rd_kvl, %rd_tmp;
    ld.global.s32 %s_kvl, [%rd_kvl];
    max.s32 %s_kvl, %s_kvl, 0;
    mov.b32 %r_kvl, %s_kvl;
    shl.b32 %r_tmp, %r_mblk, {bshift};
    min.u32 %r_kvl, %r_kvl, %r_tmp;
    setp.ne.u32 %p_causal, %r_causal, 0;
    @%p_causal bra DO_CAUSAL;
    bra AFTER_CAUSAL;
DO_CAUSAL:
    sub.u32 %r_delta, %r_ql, 1;
    sub.u32 %r_delta, %r_delta, %r_lq;
    setp.gt.u32 %p_sub, %r_kvl, %r_delta;
    selp.u32 %r_tmp, %r_delta, %r_kvl, %p_sub;
    sub.u32 %r_kvl, %r_kvl, %r_tmp;
AFTER_CAUSAL:

    setp.eq.u32 %p_empty, %r_kvl, 0;
    @%p_empty bra HANDLE_EMPTY;

    ld.param.u64 %rd_q, [p_q];
    add.u64 %rd_q, %rd_q, %rd_off;
    add.u64 %rd_q, %rd_q, %rd_lbytes;
    {load_q}

    div.u32 %r_grp, %r_Hq, %r_Hkv;
    div.u32 %r_hkv, %r_hq, %r_grp;

    ld.param.u64 %rd_pt, [p_pt];
    mul.lo.u32 %r_tmp, %r_b, %r_mblk;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_pt_row, %rd_pt, %rd_tmp;
    ld.param.u64 %rd_kc, [p_kc];
    ld.param.u64 %rd_vc, [p_vc];

    mov.u32 %r_pos, %r_warp;
    mov.f32 %f_mw, {_NEG_INF_HEX};
    mov.f32 %f_lw, 0f00000000;
    {zero_acc}
    setp.lt.u32 %p_loop, %r_pos, %r_kvl;
    @!%p_loop bra LOOP_DONE;

LOOP_BODY:
    shr.u32 %r_bidx, %r_pos, {bshift};
    and.b32 %r_boff, %r_pos, {bmask};
    mul.wide.u32 %rd_tmp, %r_bidx, 4;
    add.u64 %rd_tmp, %rd_pt_row, %rd_tmp;
    ld.global.s32 %s_pblk, [%rd_tmp];
    setp.lt.s32 %p_empty, %s_pblk, 0;
    @%p_empty bra NEXT_TOK;
    mov.b32 %r_tmp, %s_pblk;
    ld.param.u32 %r_bidx, [p_num_blk];
    setp.ge.u32 %p_empty, %r_tmp, %r_bidx;
    @%p_empty bra NEXT_TOK;

    shl.b32 %r_tmp, %s_pblk, {bshift};
    add.u32 %r_tmp, %r_tmp, %r_boff;
    mad.lo.u32 %r_tmp, %r_tmp, %r_Hkv, %r_hkv;
    mul.wide.u32 %rd_tmp, %r_tmp, {head_dim * 2};
    add.u64 %rd_tmp, %rd_tmp, %rd_lbytes;
    add.u64 %rd_k, %rd_kc, %rd_tmp;
    add.u64 %rd_v, %rd_vc, %rd_tmp;

    {load_k_dot}
    shfl.sync.bfly.b32 %f_shf, %f_dot, 16, 0x1F, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 8, 0x1F, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 4, 0x1F, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 2, 0x1F, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 1, 0x1F, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;

    mul.f32 %f_score, %f_dot, %f_scale;
    {softcap_code}

    {load_v}

    setp.eq.f32 %p_first, %f_lw, 0f00000000;
    @%p_first bra FIRST_TOK;

    max.f32 %f_mnew, %f_mw, %f_score;
    sub.f32 %f_alpha, %f_mw, %f_mnew;
    mul.f32 %f_alpha, %f_alpha, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_alpha, %f_alpha;
    sub.f32 %f_p, %f_score, %f_mnew;
    mul.f32 %f_p, %f_p, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_p, %f_p;
    fma.rn.f32 %f_lw, %f_lw, %f_alpha, %f_p;
    {upd_acc}
    mov.f32 %f_mw, %f_mnew;
    bra NEXT_TOK;

FIRST_TOK:
    mov.f32 %f_mw, %f_score;
    mov.f32 %f_lw, 0f3F800000;
    {init_acc}

NEXT_TOK:
    add.u32 %r_pos, %r_pos, 4;
    setp.lt.u32 %p_loop, %r_pos, %r_kvl;
    @%p_loop bra LOOP_BODY;

LOOP_DONE:
    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra SKIP_SM_SL;
    shl.b32 %r_tmp, %r_warp, 2;
    mov.u32 %r_sm, s_m;
    add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.f32 [%r_sm], %f_mw;
    mov.u32 %r_sl, s_l;
    add.u32 %r_sl, %r_sl, %r_tmp;
    st.shared.f32 [%r_sl], %f_lw;
SKIP_SM_SL:
    mul.lo.u32 %r_tmp, %r_warp, {head_dim * 4};
    shl.b32 %r_sacc, %r_lane, {lane_f32_shift};
    add.u32 %r_sacc, %r_sacc, %r_tmp;
    mov.u32 %r_tmp, s_acc;
    add.u32 %r_sacc, %r_sacc, %r_tmp;
    {smem_store_acc}

    bar.sync 0;

    setp.eq.u32 %p_w0, %r_warp, 0;
    @!%p_w0 bra EXIT;

    min.u32 %r_actw, %r_kvl, 4;
    mov.f32 %f_mtot, {_NEG_INF_HEX};
    mov.u32 %r_w, 0;
MAX_LOOP:
    shl.b32 %r_tmp, %r_w, 2;
    mov.u32 %r_sm, s_m;
    add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.f32 %f_sm, [%r_sm];
    max.f32 %f_mtot, %f_mtot, %f_sm;
    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, %r_actw;
    @%p_loop bra MAX_LOOP;

    mov.f32 %f_ltot, 0f00000000;
    {init_out_acc}
    mov.u32 %r_w, 0;
MERGE_LOOP:
    shl.b32 %r_tmp, %r_w, 2;
    mov.u32 %r_sl, s_l;
    add.u32 %r_sl, %r_sl, %r_tmp;
    ld.shared.f32 %f_sl, [%r_sl];
    setp.eq.f32 %p_empty, %f_sl, 0f00000000;
    @%p_empty bra MERGE_NEXT;
    mov.u32 %r_sm, s_m;
    add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.f32 %f_sm, [%r_sm];
    sub.f32 %f_wsc, %f_sm, %f_mtot;
    mul.f32 %f_wsc, %f_wsc, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_wsc, %f_wsc;
    fma.rn.f32 %f_ltot, %f_sl, %f_wsc, %f_ltot;

    mul.lo.u32 %r_tmp, %r_w, {head_dim * 4};
    shl.b32 %r_sacc, %r_lane, {lane_f32_shift};
    add.u32 %r_sacc, %r_sacc, %r_tmp;
    mov.u32 %r_tmp, s_acc;
    add.u32 %r_sacc, %r_sacc, %r_tmp;
    {smem_merge_acc}

MERGE_NEXT:
    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, %r_actw;
    @%p_loop bra MERGE_LOOP;

    setp.le.f32 %p_empty, %f_ltot, 0f00000000;
    @%p_empty bra HANDLE_EMPTY;

    div.rn.f32 %f_invl, 0f3F800000, %f_ltot;
    {norm_store_out}

    ld.param.u64 %rd_lse, [p_lse];
    setp.ne.u64 %p_lse, %rd_lse, 0;
    and.pred %p_lse, %p_lse, %p_l0;
    @!%p_lse bra EXIT;
    lg2.approx.ftz.f32 %f_lse, %f_ltot;
    fma.rn.f32 %f_lse, %f_lse, {_LN2_HEX}, %f_mtot;
    mul.wide.u32 %rd_tmp, %r_row_idx, 4;
    add.u64 %rd_lse, %rd_lse, %rd_tmp;
    st.global.f32 [%rd_lse], %f_lse;
    bra EXIT;

HANDLE_EMPTY:
    setp.eq.u32 %p_w0, %r_warp, 0;
    @!%p_w0 bra EXIT;
    {store_zero_out}
    ld.param.u64 %rd_lse, [p_lse];
    setp.eq.u32 %p_l0, %r_lane, 0;
    setp.ne.u64 %p_lse, %rd_lse, 0;
    and.pred %p_lse, %p_lse, %p_l0;
    @!%p_lse bra EXIT;
    mul.wide.u32 %rd_tmp, %r_row_idx, 4;
    add.u64 %rd_lse, %rd_lse, %rd_tmp;
    mov.f32 %f_lse, {_NEG_INF_HEX};
    st.global.f32 [%rd_lse], %f_lse;
EXIT:
    ret;
}}
"""
