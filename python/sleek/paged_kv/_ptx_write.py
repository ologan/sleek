# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 zero-spill paged KV write and fused RoPE + paged KV scatter emitters."""
from __future__ import annotations

from ._allocator import _BLOCK_SHIFT

_LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634
_TWO_LOG2E_HEX = "0f4038AA3B"  # 2.8853900817779268
_LN2_HEX = "0f3F317218"  # 0.6931471805599453
_NEG_INF_HEX = "0fFF800000"  # -inf


def paged_kv_write_ptx(target: str, *, head_dim: int, block_size: int) -> str:
    """Emit pure-PTX 8.8 zero-spill paged KV cache token-scatter kernel (1 warp per (token, kv_head))."""
    if head_dim not in (64, 128):
        raise ValueError(f"paged_kv_write_ptx: head_dim must be 64 or 128, got {head_dim}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_write_ptx: block_size must be in (16, 32, 64), got {block_size}")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    if head_dim == 64:
        lane_shift = 2  # 4 bytes (2 BF16) per lane * 32 lanes = 128 B
        ld_k = "ld.global.b32 %r_k0, [%rd_k];"
        st_k = "st.global.b32 [%rd_kc], %r_k0;"
        ld_v = "ld.global.b32 %r_v0, [%rd_v];"
        st_v = "st.global.b32 [%rd_vc], %r_v0;"
        extra_regs = ".reg .b32 %r_k0, %r_v0;"
    else:
        lane_shift = 3  # 8 bytes (4 BF16) per lane * 32 lanes = 256 B
        ld_k = "ld.global.v2.b32 {%r_k0, %r_k1}, [%rd_k];"
        st_k = "st.global.v2.b32 [%rd_kc], {%r_k0, %r_k1};"
        ld_v = "ld.global.v2.b32 {%r_v0, %r_v1}, [%rd_v];"
        st_v = "st.global.v2.b32 [%rd_vc], {%r_v0, %r_v1};"
        extra_regs = ".reg .b32 %r_k0, %r_k1, %r_v0, %r_v1;"

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry sleek_paged_kv_write_bf16_d{head_dim}_bs{block_size}(
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_slots,
    .param .u32 p_hkv,
    .param .u32 p_max_slots
) {{
    .reg .pred %p_skip;
    .reg .s32 %s_slot;
    .reg .u32 %r_tok, %r_hkv, %r_Hkv, %r_lane, %r_blk, %r_off, %r_lbytes;
    .reg .u64 %rd_k, %rd_v, %rd_kc, %rd_vc, %rd_sl, %rd_tmp, %rd_src_off, %rd_dst_off;
    {extra_regs}

    mov.u32 %r_tok, %ctaid.x;
    mov.u32 %r_hkv, %ctaid.y;
    mov.u32 %r_lane, %tid.x;
    ld.param.u32 %r_Hkv, [p_hkv];
    ld.param.u64 %rd_sl, [p_slots];

    mul.wide.u32 %rd_tmp, %r_tok, 4;
    add.u64 %rd_sl, %rd_sl, %rd_tmp;
    ld.global.s32 %s_slot, [%rd_sl];
    setp.lt.s32 %p_skip, %s_slot, 0;
    @%p_skip bra DONE;
    mov.b32 %r_off, %s_slot;
    ld.param.u32 %r_blk, [p_max_slots];
    setp.ge.u32 %p_skip, %r_off, %r_blk;
    @%p_skip bra DONE;

    // Decode slot -> (phys_block, off_in_block)
    shr.s32 %r_blk, %s_slot, {bshift};
    and.b32 %r_off, %s_slot, {bmask};

    // src byte offset = ((tok * Hkv + hkv) * D * 2) + lane * (4 or 8)
    mad.lo.u32 %r_lbytes, %r_tok, %r_Hkv, %r_hkv;
    mul.wide.u32 %rd_src_off, %r_lbytes, {head_dim * 2};
    shl.b32 %r_lbytes, %r_lane, {lane_shift};
    cvt.u64.u32 %rd_tmp, %r_lbytes;
    add.u64 %rd_src_off, %rd_src_off, %rd_tmp;

    // dst byte offset = (((blk * block_size + off) * Hkv + hkv) * D * 2) + lane_bytes
    shl.b32 %r_blk, %r_blk, {bshift};
    add.u32 %r_blk, %r_blk, %r_off;
    mad.lo.u32 %r_blk, %r_blk, %r_Hkv, %r_hkv;
    mul.wide.u32 %rd_dst_off, %r_blk, {head_dim * 2};
    add.u64 %rd_dst_off, %rd_dst_off, %rd_tmp;

    ld.param.u64 %rd_k, [p_k];
    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_kc, [p_kc];
    ld.param.u64 %rd_vc, [p_vc];
    add.u64 %rd_k, %rd_k, %rd_src_off;
    add.u64 %rd_v, %rd_v, %rd_src_off;
    add.u64 %rd_kc, %rd_kc, %rd_dst_off;
    add.u64 %rd_vc, %rd_vc, %rd_dst_off;

    {ld_k}
    {st_k}
    {ld_v}
    {st_v}
DONE:
    ret;
}}
"""


def rope_and_write_paged_kv_ptx(
    target: str,
    *,
    head_dim: int,
    block_size: int,
    interleaved: bool = False,
) -> str:
    """Emit pure-PTX 8.8 zero-spill fused RoPE(Q, K) + Paged-KV scatter kernel (1 warp per (token, head))."""
    if head_dim not in (64, 128):
        raise ValueError(f"rope_and_write_paged_kv_ptx: head_dim must be 64 or 128, got {head_dim}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"rope_and_write_paged_kv_ptx: block_size must be in (16, 32, 64), got {block_size}")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    mode_tag = "il" if interleaved else "ni"
    entry_name = f"sleek_rope_write_paged_kv_bf16_d{head_dim}_bs{block_size}_{mode_tag}"

    if head_dim == 64 and not interleaved:
        extra_regs = """
    .reg .b16 %h_x0, %h_x1, %h_y0, %h_y1;
    .reg .b32 %r_v0;
    .reg .f32 %f_c0, %f_s0, %f_x0, %f_x1, %f_y0, %f_y1, %f_t0, %f_t1;"""
        load_cs = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_c, %rd_cs_row, %rd_tmp;
    ld.global.f32 %f_c0, [%rd_c];
    add.u64 %rd_s, %rd_c, 128;
    ld.global.f32 %f_s0, [%rd_s];"""
        rot_body = """
    mul.wide.u32 %rd_tmp, %r_lane, 2;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    ld.global.u16 %h_x0, [%rd_src];
    ld.global.u16 %h_x1, [%rd_src+64];
    cvt.f32.bf16 %f_x0, %h_x0;
    cvt.f32.bf16 %f_x1, %h_x1;
    mul.f32 %f_t0, %f_x0, %f_c0;
    mul.f32 %f_t1, %f_x1, %f_s0;
    sub.f32 %f_y0, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x1, %f_c0;
    mul.f32 %f_t1, %f_x0, %f_s0;
    add.f32 %f_y1, %f_t0, %f_t1;
    cvt.rn.bf16.f32 %h_y0, %f_y0;
    cvt.rn.bf16.f32 %h_y1, %f_y1;
    st.global.u16 [%rd_dst], %h_y0;
    st.global.u16 [%rd_dst+64], %h_y1;"""
        copy_v = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_v, %rd_v, %rd_tmp;
    add.u64 %rd_vc, %rd_vc, %rd_tmp;
    ld.global.b32 %r_v0, [%rd_v];
    st.global.b32 [%rd_vc], %r_v0;"""
    elif head_dim == 64 and interleaved:
        extra_regs = """
    .reg .b32 %r_pk0, %r_lo, %r_hi, %r_v0;
    .reg .f32 %f_c0, %f_s0, %f_x0, %f_x1, %f_y0, %f_y1, %f_t0, %f_t1;"""
        load_cs = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_c, %rd_cs_row, %rd_tmp;
    ld.global.f32 %f_c0, [%rd_c];
    add.u64 %rd_s, %rd_c, 128;
    ld.global.f32 %f_s0, [%rd_s];"""
        rot_body = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    ld.global.b32 %r_pk0, [%rd_src];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %f_x0, %r_lo;
    mov.b32 %f_x1, %r_hi;
    mul.f32 %f_t0, %f_x0, %f_c0;
    mul.f32 %f_t1, %f_x1, %f_s0;
    sub.f32 %f_y0, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x1, %f_c0;
    mul.f32 %f_t1, %f_x0, %f_s0;
    add.f32 %f_y1, %f_t0, %f_t1;
    cvt.rn.bf16x2.f32 %r_pk0, %f_y1, %f_y0;
    st.global.b32 [%rd_dst], %r_pk0;"""
        copy_v = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_v, %rd_v, %rd_tmp;
    add.u64 %rd_vc, %rd_vc, %rd_tmp;
    ld.global.b32 %r_v0, [%rd_v];
    st.global.b32 [%rd_vc], %r_v0;"""
    elif head_dim == 128 and not interleaved:
        extra_regs = """
    .reg .b32 %r_pk0, %r_pk1, %r_lo, %r_hi, %r_v0, %r_v1;
    .reg .f32 %f_c0, %f_c1, %f_s0, %f_s1;
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_y0, %f_y1, %f_y2, %f_y3, %f_t0, %f_t1;"""
        load_cs = """
    mul.wide.u32 %rd_tmp, %r_lane, 8;
    add.u64 %rd_c, %rd_cs_row, %rd_tmp;
    ld.global.v2.f32 {%f_c0, %f_c1}, [%rd_c];
    add.u64 %rd_s, %rd_c, 256;
    ld.global.v2.f32 {%f_s0, %f_s1}, [%rd_s];"""
        rot_body = """
    mul.wide.u32 %rd_tmp, %r_lane, 4;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    ld.global.b32 %r_pk0, [%rd_src];
    ld.global.b32 %r_pk1, [%rd_src+128];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %f_x0, %r_lo;
    mov.b32 %f_x1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %f_x2, %r_lo;
    mov.b32 %f_x3, %r_hi;
    mul.f32 %f_t0, %f_x0, %f_c0;
    mul.f32 %f_t1, %f_x2, %f_s0;
    sub.f32 %f_y0, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x2, %f_c0;
    mul.f32 %f_t1, %f_x0, %f_s0;
    add.f32 %f_y2, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x1, %f_c1;
    mul.f32 %f_t1, %f_x3, %f_s1;
    sub.f32 %f_y1, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x3, %f_c1;
    mul.f32 %f_t1, %f_x1, %f_s1;
    add.f32 %f_y3, %f_t0, %f_t1;
    cvt.rn.bf16x2.f32 %r_pk0, %f_y1, %f_y0;
    cvt.rn.bf16x2.f32 %r_pk1, %f_y3, %f_y2;
    st.global.b32 [%rd_dst], %r_pk0;
    st.global.b32 [%rd_dst+128], %r_pk1;"""
        copy_v = """
    mul.wide.u32 %rd_tmp, %r_lane, 8;
    add.u64 %rd_v, %rd_v, %rd_tmp;
    add.u64 %rd_vc, %rd_vc, %rd_tmp;
    ld.global.v2.b32 {%r_v0, %r_v1}, [%rd_v];
    st.global.v2.b32 [%rd_vc], {%r_v0, %r_v1};"""
    else:  # head_dim == 128 and interleaved
        extra_regs = """
    .reg .b32 %r_pk0, %r_pk1, %r_lo, %r_hi, %r_v0, %r_v1;
    .reg .f32 %f_c0, %f_c1, %f_s0, %f_s1;
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_y0, %f_y1, %f_y2, %f_y3, %f_t0, %f_t1;"""
        load_cs = """
    mul.wide.u32 %rd_tmp, %r_lane, 8;
    add.u64 %rd_c, %rd_cs_row, %rd_tmp;
    ld.global.v2.f32 {%f_c0, %f_c1}, [%rd_c];
    add.u64 %rd_s, %rd_c, 256;
    ld.global.v2.f32 {%f_s0, %f_s1}, [%rd_s];"""
        rot_body = """
    mul.wide.u32 %rd_tmp, %r_lane, 8;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_src];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %f_x0, %r_lo;
    mov.b32 %f_x1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %f_x2, %r_lo;
    mov.b32 %f_x3, %r_hi;
    mul.f32 %f_t0, %f_x0, %f_c0;
    mul.f32 %f_t1, %f_x1, %f_s0;
    sub.f32 %f_y0, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x1, %f_c0;
    mul.f32 %f_t1, %f_x0, %f_s0;
    add.f32 %f_y1, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x2, %f_c1;
    mul.f32 %f_t1, %f_x3, %f_s1;
    sub.f32 %f_y2, %f_t0, %f_t1;
    mul.f32 %f_t0, %f_x3, %f_c1;
    mul.f32 %f_t1, %f_x2, %f_s1;
    add.f32 %f_y3, %f_t0, %f_t1;
    cvt.rn.bf16x2.f32 %r_pk0, %f_y1, %f_y0;
    cvt.rn.bf16x2.f32 %r_pk1, %f_y3, %f_y2;
    st.global.v2.b32 [%rd_dst], {%r_pk0, %r_pk1};"""
        copy_v = """
    mul.wide.u32 %rd_tmp, %r_lane, 8;
    add.u64 %rd_v, %rd_v, %rd_tmp;
    add.u64 %rd_vc, %rd_vc, %rd_tmp;
    ld.global.v2.b32 {%r_v0, %r_v1}, [%rd_v];
    st.global.v2.b32 [%rd_vc], {%r_v0, %r_v1};"""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_cs,
    .param .u64 p_pos,
    .param .u64 p_qout,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_slots,
    .param .u32 p_hq,
    .param .u32 p_hkv,
    .param .u32 p_max_pos,
    .param .u32 p_max_slots
) {{
    .reg .pred %p_skip, %p_isq;
    .reg .s32 %s_pos, %s_slot;
    .reg .u32 %r_tok, %r_h, %r_lane, %r_Hq, %r_Hkv, %r_hkv, %r_pos, %r_blk, %r_off, %r_idx;
    .reg .u64 %rd_tmp, %rd_cs, %rd_cs_row, %rd_c, %rd_s, %rd_src, %rd_dst, %rd_v, %rd_vc;
    .reg .u64 %rd_src_off, %rd_dst_off;
    {extra_regs}

    mov.u32 %r_tok, %ctaid.x;
    mov.u32 %r_h, %ctaid.y;
    mov.u32 %r_lane, %tid.x;
    ld.param.u32 %r_Hq, [p_hq];
    ld.param.u32 %r_Hkv, [p_hkv];

    // Load positions[tok] and bounds-check [0, max_pos)
    ld.param.u64 %rd_tmp, [p_pos];
    mul.wide.u32 %rd_src_off, %r_tok, 4;
    add.u64 %rd_tmp, %rd_tmp, %rd_src_off;
    ld.global.s32 %s_pos, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_pos, 0;
    @%p_skip bra DONE;
    mov.b32 %r_pos, %s_pos;
    ld.param.u32 %r_idx, [p_max_pos];
    setp.ge.u32 %p_skip, %r_pos, %r_idx;
    @%p_skip bra DONE;

    // Precompute cos_sin row pointer: p_cs + pos * D * 4
    ld.param.u64 %rd_cs, [p_cs];
    mul.wide.u32 %rd_tmp, %r_pos, {head_dim * 4};
    add.u64 %rd_cs_row, %rd_cs, %rd_tmp;

    setp.lt.u32 %p_isq, %r_h, %r_Hq;
    @%p_isq bra DO_Q;

    // KV branch: check 0 <= slot_mapping[tok] < max_slots
    ld.param.u64 %rd_tmp, [p_slots];
    add.u64 %rd_tmp, %rd_tmp, %rd_src_off;
    ld.global.s32 %s_slot, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_slot, 0;
    @%p_skip bra DONE;
    mov.b32 %r_off, %s_slot;
    ld.param.u32 %r_blk, [p_max_slots];
    setp.ge.u32 %p_skip, %r_off, %r_blk;
    @%p_skip bra DONE;

    {load_cs}

    sub.u32 %r_hkv, %r_h, %r_Hq;
    shr.s32 %r_blk, %s_slot, {bshift};
    and.b32 %r_off, %s_slot, {bmask};

    mad.lo.u32 %r_idx, %r_tok, %r_Hkv, %r_hkv;
    mul.wide.u32 %rd_src_off, %r_idx, {head_dim * 2};

    shl.b32 %r_blk, %r_blk, {bshift};
    add.u32 %r_blk, %r_blk, %r_off;
    mad.lo.u32 %r_blk, %r_blk, %r_Hkv, %r_hkv;
    mul.wide.u32 %rd_dst_off, %r_blk, {head_dim * 2};

    ld.param.u64 %rd_src, [p_k];
    ld.param.u64 %rd_dst, [p_kc];
    add.u64 %rd_src, %rd_src, %rd_src_off;
    add.u64 %rd_dst, %rd_dst, %rd_dst_off;
    {rot_body}

    ld.param.u64 %rd_v, [p_v];
    ld.param.u64 %rd_vc, [p_vc];
    add.u64 %rd_v, %rd_v, %rd_src_off;
    add.u64 %rd_vc, %rd_vc, %rd_dst_off;
    {copy_v}
    bra DONE;

DO_Q:
    {load_cs}
    mad.lo.u32 %r_idx, %r_tok, %r_Hq, %r_h;
    mul.wide.u32 %rd_src_off, %r_idx, {head_dim * 2};
    ld.param.u64 %rd_src, [p_q];
    ld.param.u64 %rd_dst, [p_qout];
    add.u64 %rd_src, %rd_src, %rd_src_off;
    add.u64 %rd_dst, %rd_dst, %rd_src_off;
    {rot_body}

DONE:
    ret;
}}
"""
