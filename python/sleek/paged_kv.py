# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Paged-KV Decode kernels and ``PagedKVCache`` (pure PTX 8.8, 0 B spills).

Provides:
  - ``PagedKVCache``: pre-allocated paged KV block pool ``[num_blocks, block_size, Hkv, D]`` with a
    zero-spill PTX ``write_tokens(k, v, slot_mapping)`` scatter kernel (CUDAGraph-safe).
  - ``paged_kv_decode(q, k_cache, v_cache, page_table=..., kv_lens=..., ...)``: 8-warp-per-head
    online-softmax Blackwell PTX 8.8 decode attention supporting ``D in {64, 128}``,
    ``block_size in {16, 32, 64}``, GQA/MQA/MHA, optional logit ``softcap``, arbitrary per-sequence
    ``kv_lens[B]``, empty-row finite ``0.0`` guard, 100% bit-exact determinism, and zero-recompilation
    ``CUDAGraph`` replay as ``kv_lens`` grows in-place on GPU.
"""
from __future__ import annotations

import math
from typing import Any

from ._ptx_runtime import (
    NativeKernel,
    compile_ptx_to_cubin,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "PagedKVCache",
    "paged_kv_decode",
    "paged_kv_decode_ptx",
    "paged_kv_write_ptx",
]

_LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634
_TWO_LOG2E_HEX = "0f4038AA3B"  # 2.8853900817779268
_LN2_HEX = "0f3F317218"  # 0.6931471805599453
_NEG_INF_HEX = "0fFF800000"  # -inf

_BLOCK_SHIFT = {16: 4, 32: 5, 64: 6}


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
    .param .u32 p_hkv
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


def paged_kv_decode_ptx(target: str, *, head_dim: int, block_size: int, has_softcap: bool = False) -> str:
    """Emit pure-PTX 8.8 zero-spill 8-warp Blackwell Paged-KV GQA Decode kernel (bit-deterministic)."""
    if head_dim not in (64, 128):
        raise ValueError(f"paged_kv_decode_ptx: head_dim must be 64 or 128, got {head_dim}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_decode_ptx: block_size must be in (16, 32, 64), got {block_size}")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    lane_shift = 2 if head_dim == 64 else 3  # bytes per lane in BF16
    lane_f32_shift = 3 if head_dim == 64 else 4  # bytes per lane in FP32 SMEM

    sc_tag = "_sc" if has_softcap else ""
    entry_name = f"sleek_paged_kv_decode_bf16_d{head_dim}_bs{block_size}{sc_tag}"

    # Per-lane Q/K/V/Acc register declarations & vector load/unpack/store templates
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
    // score = softcap * tanh(score / softcap), clamped to [-10, 10]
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

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_pt,
    .param .u64 p_kvl,
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u32 p_hq,
    .param .u32 p_hkv,
    .param .u32 p_tq,
    .param .u32 p_max_blk,
    .param .u32 p_causal,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .f32 p_inv_softcap
) {{
    .shared .align 16 .f32 s_m[8];
    .shared .align 16 .f32 s_l[8];
    .shared .align 16 .f32 s_acc[{8 * head_dim}];

    .reg .pred %p_empty, %p_loop, %p_first, %p_l0, %p_w0, %p_lse, %p_causal, %p_sub;
    .reg .s32 %s_pblk, %s_kvl;
    .reg .u32 %r_b, %r_hq, %r_tq, %r_tid, %r_warp, %r_lane;
    .reg .u32 %r_Hq, %r_Hkv, %r_Tq, %r_mblk, %r_causal, %r_grp, %r_hkv;
    .reg .u32 %r_kvl, %r_delta, %r_pos, %r_bidx, %r_boff, %r_actw, %r_w;
    .reg .u32 %r_lbytes, %r_sacc, %r_sm, %r_sl, %r_tmp;
    .reg .u64 %rd_q, %rd_kc, %rd_vc, %rd_pt, %rd_kvl, %rd_o, %rd_lse;
    .reg .u64 %rd_k, %rd_v, %rd_tmp, %rd_off, %rd_pt_row, %rd_lbytes;
    .reg .f32 %f_scale, %f_dot, %f_shf, %f_score, %f_mw, %f_lw, %f_mnew, %f_alpha, %f_p;
    .reg .f32 %f_mtot, %f_ltot, %f_wsc, %f_sm, %f_sl, %f_invl, %f_lse;
    {vec_regs}
    {softcap_regs}

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_hq, %ctaid.y;
    mov.u32 %r_tq, %ctaid.z;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u32 %r_Hq, [p_hq];
    ld.param.u32 %r_Hkv, [p_hkv];
    ld.param.u32 %r_Tq, [p_tq];
    ld.param.u32 %r_mblk, [p_max_blk];
    ld.param.u32 %r_causal, [p_causal];
    ld.param.f32 %f_scale, [p_scale];
    {softcap_load}

    // Read kv_len = kv_lens[b], clamp to >= 0, apply causal shift if Tq > 1 and causal == 1
    ld.param.u64 %rd_kvl, [p_kvl];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_kvl, %rd_kvl, %rd_tmp;
    ld.global.s32 %s_kvl, [%rd_kvl];
    max.s32 %s_kvl, %s_kvl, 0;
    mov.b32 %r_kvl, %s_kvl;
    setp.ne.u32 %p_causal, %r_causal, 0;
    @%p_causal bra DO_CAUSAL;
    bra AFTER_CAUSAL;
DO_CAUSAL:
    sub.u32 %r_delta, %r_Tq, 1;
    sub.u32 %r_delta, %r_delta, %r_tq;
    setp.gt.u32 %p_sub, %r_kvl, %r_delta;
    selp.u32 %r_tmp, %r_delta, %r_kvl, %p_sub;
    sub.u32 %r_kvl, %r_kvl, %r_tmp;
AFTER_CAUSAL:

    // Compute Q/O row index = (b * Hq + hq) * Tq + tq
    mad.lo.u32 %r_tmp, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_tmp, %r_tmp, %r_Tq, %r_tq;
    mul.wide.u32 %rd_off, %r_tmp, {head_dim * 2};
    shl.b32 %r_lbytes, %r_lane, {lane_shift};
    cvt.u64.u32 %rd_lbytes, %r_lbytes;

    ld.param.u64 %rd_o, [p_o];
    add.u64 %rd_o, %rd_o, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_lbytes;

    // Fast path for empty sequence (eff_kv_len == 0): output finite 0.0, lse = -inf
    setp.eq.u32 %p_empty, %r_kvl, 0;
    @%p_empty bra HANDLE_EMPTY;

    // Load query vector into per-lane registers
    ld.param.u64 %rd_q, [p_q];
    add.u64 %rd_q, %rd_q, %rd_off;
    add.u64 %rd_q, %rd_q, %rd_lbytes;
    {load_q}

    // GQA head mapping: hkv = hq / (Hq / Hkv)
    div.u32 %r_grp, %r_Hq, %r_Hkv;
    div.u32 %r_hkv, %r_hq, %r_grp;

    // Base pointers for page_table[b, :], K_cache, V_cache
    ld.param.u64 %rd_pt, [p_pt];
    mul.lo.u32 %r_tmp, %r_b, %r_mblk;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_pt_row, %rd_pt, %rd_tmp;
    ld.param.u64 %rd_kc, [p_kc];
    ld.param.u64 %rd_vc, [p_vc];

    // Warp strided loop: pos = warp, warp + 8, ...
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

    // KV token byte offset = (((phys_blk * block_size + boff) * Hkv + hkv) * D * 2) + lane_bytes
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

    setp.eq.u32 %p_first, %r_pos, %r_warp;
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
    add.u32 %r_pos, %r_pos, 8;
    setp.lt.u32 %p_loop, %r_pos, %r_kvl;
    @%p_loop bra LOOP_BODY;

LOOP_DONE:
    // Store warp partials to shared memory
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

    // Warp 0 deterministically merges warps 0..min(8, kvl)-1
    setp.eq.u32 %p_w0, %r_warp, 0;
    @!%p_w0 bra EXIT;

    min.u32 %r_actw, %r_kvl, 8;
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
    mov.u32 %r_sm, s_m;
    add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.f32 %f_sm, [%r_sm];
    mov.u32 %r_sl, s_l;
    add.u32 %r_sl, %r_sl, %r_tmp;
    ld.shared.f32 %f_sl, [%r_sl];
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

    add.u32 %r_w, %r_w, 1;
    setp.lt.u32 %p_loop, %r_w, %r_actw;
    @%p_loop bra MERGE_LOOP;

    div.rn.f32 %f_invl, 0f3F800000, %f_ltot;
    {norm_store_out}

    // Optional LSE write by lane 0 of warp 0
    ld.param.u64 %rd_lse, [p_lse];
    setp.ne.u64 %p_lse, %rd_lse, 0;
    and.pred %p_lse, %p_lse, %p_l0;
    @!%p_lse bra EXIT;
    lg2.approx.ftz.f32 %f_lse, %f_ltot;
    fma.rn.f32 %f_lse, %f_lse, {_LN2_HEX}, %f_mtot;
    mad.lo.u32 %r_tmp, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_tmp, %r_tmp, %r_Tq, %r_tq;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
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
    mad.lo.u32 %r_tmp, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_tmp, %r_tmp, %r_Tq, %r_tq;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_lse, %rd_lse, %rd_tmp;
    mov.f32 %f_lse, {_NEG_INF_HEX};
    st.global.f32 [%rd_lse], %f_lse;
EXIT:
    ret;
}}
"""


def _get_decode_kernel(target: str, head_dim: int, block_size: int, has_softcap: bool) -> NativeKernel:
    sc_tag = "_sc" if has_softcap else ""
    kname = f"sleek_paged_kv_decode_bf16_d{head_dim}_bs{block_size}{sc_tag}"

    def _compile() -> bytes:
        ptx = paged_kv_decode_ptx(target, head_dim=head_dim, block_size=block_size, has_softcap=has_softcap)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("paged_kv", ("decode", target, head_dim, block_size, has_softcap), kname, _compile)


def _get_write_kernel(target: str, head_dim: int, block_size: int) -> NativeKernel:
    kname = f"sleek_paged_kv_write_bf16_d{head_dim}_bs{block_size}"

    def _compile() -> bytes:
        ptx = paged_kv_write_ptx(target, head_dim=head_dim, block_size=block_size)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("paged_kv", ("write", target, head_dim, block_size), kname, _compile)


def _dtype_str(t: Any) -> str:
    d = getattr(t, "dtype", None)
    return str(getattr(d, "name", d)).replace("torch.", "")


def _is_torch_tensor(t: Any) -> bool:
    return type(t).__module__.startswith("torch")


def _alloc_like(q: Any, shape: tuple[int, ...], *, fp32: bool = False):
    if _is_torch_tensor(q):
        return q.new_empty(shape, dtype=(q.dtype if not fp32 else q.new_empty((), dtype=q.dtype).float().dtype))
    import sleek

    return sleek.empty(shape, dtype=(sleek.float32 if fp32 else q.dtype), device="cuda")


def paged_kv_decode(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: int | None = None,
):
    """Run Blackwell zero-spill Paged-KV GQA Decode on 4-D ``(B, Hq, Tq, D)`` or 3-D ``(B, Hq, D)`` queries.

    ``k_cache`` and ``v_cache`` have paged shape ``(num_blocks, block_size, Hkv, D)`` (BF16).
    ``page_table`` has shape ``(B, max_blocks)`` (int32) and ``kv_lens`` has shape ``(B,)`` (int32).
    Zero allocations when ``out`` (and ``lse`` if ``return_lse=True``) are pre-allocated — safe inside
    ``CUDAGraph`` even as ``kv_lens`` and ``page_table`` mutate in-place on GPU across decode steps.
    """
    q_ndim = len(q.shape)
    if q_ndim == 4:
        B, Hq, Tq, D = (int(x) for x in q.shape)
        out_shape = (B, Hq, Tq, D)
        lse_shape = (B, Hq, Tq)
    elif q_ndim == 3:
        B, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (B, Hq, D)
        lse_shape = (B, Hq)
    else:
        raise ValueError(
            f"paged_kv_decode expects q with shape (B, Hq, Tq, D) or (B, Hq, D), got {tuple(q.shape)}"
        )

    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"paged_kv_decode expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    _num_blocks, block_size, Hkv, Dk = (int(x) for x in k_cache.shape)
    if D != Dk:
        raise ValueError(f"paged_kv_decode: head_dim mismatch q={D} vs k_cache={Dk}")
    if D not in (64, 128):
        raise ValueError(f"paged_kv_decode: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_decode: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"paged_kv_decode: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(
            f"paged_kv_decode: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}"
        )
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_decode: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"paged_kv_decode: {name} must live on CUDA")
        got_dt = _dtype_str(t)
        if got_dt != want_dt:
            raise TypeError(f"paged_kv_decode: {name} must be {want_dt}, got {got_dt}")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"paged_kv_decode: {name} must be contiguous")

    if out is None:
        out = _alloc_like(q, out_shape, fp32=False)
    elif tuple(out.shape) != out_shape:
        raise ValueError(f"paged_kv_decode: out shape {tuple(out.shape)} != expected {out_shape}")

    if return_lse:
        if lse is None:
            lse = _alloc_like(q, lse_shape, fp32=True)
        elif tuple(lse.shape) != lse_shape:
            raise ValueError(f"paged_kv_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        lse_ptr = int(lse.data_ptr())
    else:
        lse_ptr = int(lse.data_ptr()) if lse is not None else 0

    eff_target = str(resolve_target(target))
    sc = float(softcap)
    has_sc = sc > 0.0
    inv_sc = (1.0 / sc) if has_sc else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    eff_stream = resolve_stream(ref=q, stream=stream)

    nk = _get_decode_kernel(eff_target, D, block_size, has_sc)
    nk.launch(
        grid=(B, Hq, Tq),
        block=(256, 1, 1),
        args=[
            q,
            k_cache,
            v_cache,
            page_table,
            kv_lens,
            out,
            ("u64", lse_ptr) if lse is None else lse,
            int(Hq),
            int(Hkv),
            int(Tq),
            int(max_blocks),
            1 if causal else 0,
            float(eff_scale),
            float(sc),
            float(inv_sc),
        ],
        stream=eff_stream,
    )
    return (out, lse) if return_lse else out


class PagedKVCache:
    """Zero-PyTorch pre-allocated paged KV block pool for Blackwell decode & ``CUDAGraph`` serving.

    Stores ``k_cache`` and ``v_cache`` in contiguous NHD paged layout
    ``(num_blocks, block_size, num_kv_heads, head_dim)`` and scatters incoming K/V tokens into physical
    slots via a zero-spill pure-PTX kernel (`write_tokens`).
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> None:
        if block_size not in _BLOCK_SHIFT:
            raise ValueError(f"PagedKVCache: block_size must be in (16, 32, 64), got {block_size}")
        if head_dim not in (64, 128):
            raise ValueError(f"PagedKVCache: head_dim must be 64 or 128, got {head_dim}")
        if num_blocks < 1 or num_kv_heads < 1:
            raise ValueError("PagedKVCache: num_blocks and num_kv_heads must be >= 1")
        if str(dtype) != "bfloat16":
            raise ValueError(f"PagedKVCache currently supports dtype='bfloat16', got {dtype!r}")

        import sleek

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = "bfloat16"
        self.target = target
        shape = (self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)
        self.k_cache = sleek.zeros(shape, dtype=sleek.bfloat16, device=device)
        self.v_cache = sleek.zeros(shape, dtype=sleek.bfloat16, device=device)

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> "PagedKVCache":
        """Allocate a zeroed ``PagedKVCache`` pool on GPU."""
        return cls(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
            target=target,
        )

    @property
    def nbytes(self) -> int:
        return int(self.k_cache.numel()) * int(self.k_cache.element_size()) + int(self.v_cache.numel()) * int(
            self.v_cache.element_size()
        )

    def write_tokens(self, k: Any, v: Any, slot_mapping: Any, *, stream: int | None = None) -> None:
        """Scatter ``N`` incoming tokens ``k, v: (N, Hkv, D)`` into ``slot_mapping: (N,)`` int32 slots.

        Negative slot entries are skipped (padding-safe). Zero allocations — CUDAGraph-safe.
        """
        if len(k.shape) != 3 or tuple(k.shape) != tuple(v.shape):
            raise ValueError(
                f"PagedKVCache.write_tokens expects k, v of shape (N, Hkv={self.num_kv_heads}, D={self.head_dim}), "
                f"got k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        n_tok, hkv, d = (int(x) for x in k.shape)
        if hkv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"PagedKVCache.write_tokens shape mismatch: expected (*, {self.num_kv_heads}, {self.head_dim}), "
                f"got {tuple(k.shape)}"
            )
        if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != n_tok:
            raise ValueError(
                f"PagedKVCache.write_tokens: slot_mapping must have shape ({n_tok},), got {tuple(slot_mapping.shape)}"
            )
        if _dtype_str(slot_mapping) != "int32":
            raise TypeError(f"PagedKVCache.write_tokens: slot_mapping must be int32, got {_dtype_str(slot_mapping)}")
        if n_tok == 0:
            return

        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=k, stream=stream)
        nk = _get_write_kernel(eff_target, self.head_dim, self.block_size)
        nk.launch(
            grid=(n_tok, self.num_kv_heads, 1),
            block=(32, 1, 1),
            args=[
                k,
                v,
                self.k_cache,
                self.v_cache,
                slot_mapping,
                int(self.num_kv_heads),
            ],
            stream=eff_stream,
        )

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        cap_tokens = self.num_blocks * self.block_size
        return (
            f"PagedKVCache(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"capacity={cap_tokens:,} tokens, Hkv={self.num_kv_heads}, D={self.head_dim}, "
            f"dtype={self.dtype}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()
