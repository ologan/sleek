# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Multi-Head Latent Attention (MLA) Absorbed Paged Decode & ``MLACache``.

Implements DeepSeek-V3/R1-style absorbed Multi-Head Latent Attention decode in pure PTX 8.8
with ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100f``, and ``sm_103f``:

  - ``MLACache``: pre-allocated paged latent KV block pool storing shared
    ``ckv_cache: [num_blocks, block_size, D_latent]`` and ``kpe_cache: [num_blocks, block_size, D_rope]``
    (BF16, shared across all query heads — ``~10-28x`` smaller than GQA KV caches), plus a zero-spill
    pure-PTX ``write_latent(ckv, kpe, slot_mapping)`` scatter kernel (CUDAGraph-safe).
  - ``mla_paged_decode(q_nope, q_pe, ckv_cache, kpe_cache, *, page_table, kv_lens, ...)``:
    8-warp-per-head online-softmax absorbed MLA decode supporting ``D_latent in {128, 256, 512}``,
    ``D_rope in {32, 64}``, ``block_size in {16, 32, 64}``, optional ``scale`` and logit ``softcap``,
    empty-row finite ``0.0`` / ``-inf`` LSE guard, 100% bit-exact determinism, single-pass ``ckv``
    reuse (loads each compressed latent vector once for both QK dot product and V accumulation), and
    zero-recompilation ``CUDAGraph`` replay as ``kv_lens`` grows in-place on GPU.
"""
from __future__ import annotations

import math
from typing import Any

from .ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "MLACache",
    "mla_paged_decode",
    "mla_paged_decode_ptx",
    "mla_write_latent_ptx",
]

_LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634
_TWO_LOG2E_HEX = "0f4038AA3B"  # 2.8853900817779268
_LN2_HEX = "0f3F317218"  # 0.6931471805599453
_NEG_INF_HEX = "0fFF800000"  # -inf

_BLOCK_SHIFT: dict[int, int] = {16: 4, 32: 5, 64: 6}
_VALID_D_LATENT = (128, 256, 512)
_VALID_D_ROPE = (32, 64)


def _validate_mla_dims(d_latent: int, d_rope: int, block_size: int, fn_name: str) -> None:
    if d_latent not in _VALID_D_LATENT:
        raise ValueError(f"{fn_name}: d_latent must be in {_VALID_D_LATENT}, got {d_latent}")
    if d_rope not in _VALID_D_ROPE:
        raise ValueError(f"{fn_name}: d_rope must be in {_VALID_D_ROPE}, got {d_rope}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"{fn_name}: block_size must be in {tuple(_BLOCK_SHIFT)}, got {block_size}")


def mla_write_latent_ptx(
    target: str,
    *,
    d_latent: int,
    d_rope: int,
    block_size: int,
) -> str:
    """Emit pure-PTX 8.8 zero-spill paged MLA latent-cache scatter kernel (1 warp per token)."""
    _validate_mla_dims(d_latent, d_rope, block_size, "mla_write_latent_ptx")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    entry_name = f"sleek_mla_write_latent_bf16_dl{d_latent}_dr{d_rope}_bs{block_size}"

    if d_latent == 128:
        ckv_lane_shift = 3  # 8 B (4 BF16) per lane -> 256 B/warp
        ckv_regs = ".reg .b32 %rc0, %rc1;"
        ckv_copy = """    ld.global.v2.b32 {%rc0, %rc1}, [%rd_ckv_s];
    st.global.v2.b32 [%rd_ckv_d], {%rc0, %rc1};"""
    elif d_latent == 256:
        ckv_lane_shift = 4  # 16 B (8 BF16) per lane -> 512 B/warp
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = """    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s];
    st.global.v4.b32 [%rd_ckv_d], {%rc0, %rc1, %rc2, %rc3};"""
    else:  # d_latent == 512
        ckv_lane_shift = 4  # 2 coalesced 512-B halves: lane*16 and lane*16 + 512
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = """    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s];
    st.global.v4.b32 [%rd_ckv_d], {%rc0, %rc1, %rc2, %rc3};
    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s+512];
    st.global.v4.b32 [%rd_ckv_d+512], {%rc0, %rc1, %rc2, %rc3};"""

    if d_rope == 32:
        kpe_lane_shift = 1  # 2 B (1 BF16) per lane -> 64 B/warp
        kpe_regs = ".reg .u16 %hk0;"
        kpe_copy = """    ld.global.u16 %hk0, [%rd_kpe_s];
    st.global.u16 [%rd_kpe_d], %hk0;"""
    else:  # d_rope == 64
        kpe_lane_shift = 2  # 4 B (2 BF16) per lane -> 128 B/warp
        kpe_regs = ".reg .b32 %rk0;"
        kpe_copy = """    ld.global.b32 %rk0, [%rd_kpe_s];
    st.global.b32 [%rd_kpe_d], %rk0;"""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_ckv,
    .param .u64 p_kpe,
    .param .u64 p_ckv_cache,
    .param .u64 p_kpe_cache,
    .param .u64 p_slots,
    .param .u32 p_max_slots
) {{
    .reg .pred %p_skip;
    .reg .s32 %s_slot;
    .reg .u32 %r_tok, %r_lane, %r_blk, %r_off, %r_lin, %r_lb;
    .reg .u64 %rd_sl, %rd_tmp, %rd_lb;
    .reg .u64 %rd_ckv_s, %rd_ckv_d, %rd_kpe_s, %rd_kpe_d;
    {ckv_regs}
    {kpe_regs}

    mov.u32 %r_tok, %ctaid.x;
    mov.u32 %r_lane, %tid.x;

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

    // Decode slot -> (phys_block, off_in_block) -> linear slot
    shr.s32 %r_blk, %s_slot, {bshift};
    and.b32 %r_off, %s_slot, {bmask};
    shl.b32 %r_lin, %r_blk, {bshift};
    add.u32 %r_lin, %r_lin, %r_off;

    // Scatter ckv: [N, D_latent] -> [num_blocks, block_size, D_latent]
    shl.b32 %r_lb, %r_lane, {ckv_lane_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u64 %rd_ckv_s, [p_ckv];
    mul.wide.u32 %rd_tmp, %r_tok, {d_latent * 2};
    add.u64 %rd_ckv_s, %rd_ckv_s, %rd_tmp;
    add.u64 %rd_ckv_s, %rd_ckv_s, %rd_lb;

    ld.param.u64 %rd_ckv_d, [p_ckv_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_latent * 2};
    add.u64 %rd_ckv_d, %rd_ckv_d, %rd_tmp;
    add.u64 %rd_ckv_d, %rd_ckv_d, %rd_lb;
{ckv_copy}

    // Scatter kpe: [N, D_rope] -> [num_blocks, block_size, D_rope]
    shl.b32 %r_lb, %r_lane, {kpe_lane_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u64 %rd_kpe_s, [p_kpe];
    mul.wide.u32 %rd_tmp, %r_tok, {d_rope * 2};
    add.u64 %rd_kpe_s, %rd_kpe_s, %rd_tmp;
    add.u64 %rd_kpe_s, %rd_kpe_s, %rd_lb;

    ld.param.u64 %rd_kpe_d, [p_kpe_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_rope * 2};
    add.u64 %rd_kpe_d, %rd_kpe_d, %rd_tmp;
    add.u64 %rd_kpe_d, %rd_kpe_d, %rd_lb;
{kpe_copy}

DONE:
    ret;
}}
"""


def _emit_bf16x2_unpack(pk_reg: str, f0_reg: str, f1_reg: str) -> list[str]:
    return [
        f"    shl.b32 %r_lo, {pk_reg}, 16;",
        f"    and.b32 %r_hi, {pk_reg}, 0xFFFF0000;",
        f"    mov.b32 {f0_reg}, %r_lo;",
        f"    mov.b32 {f1_reg}, %r_hi;",
    ]


def mla_paged_decode_ptx(
    target: str,
    *,
    d_latent: int,
    d_rope: int,
    block_size: int,
    has_softcap: bool = False,
) -> str:
    """Emit pure-PTX 8.8 zero-spill 8-warp Blackwell Absorbed Paged MLA Decode kernel (bit-deterministic)."""
    _validate_mla_dims(d_latent, d_rope, block_size, "mla_paged_decode_ptx")
    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    sc_tag = "_sc" if has_softcap else ""
    entry_name = f"sleek_mla_paged_decode_bf16_dl{d_latent}_dr{d_rope}_bs{block_size}{sc_tag}"

    n_pairs = d_latent // 64  # packed BF16x2 .b32 regs per lane: 2, 4, or 8
    n_elems = d_latent // 32  # FP32 accumulator regs per lane: 4, 8, or 16
    ckv_lane_shift = 3 if d_latent == 128 else 4  # 8 B for 128; 16 B per coalesced half for 256/512
    smem_lane_shift = 4 if d_latent == 128 else (5 if d_latent == 256 else 6)  # 16 / 32 / 64 B per lane

    # Register declarations (reuse %a0..%a{n_elems-1} as output accumulator during warp merge -> minimal regs!)
    rq_list = ", ".join(f"%rq{i}" for i in range(n_pairs))
    rc_list = ", ".join(f"%rc{i}" for i in range(n_pairs))
    acc_list = ", ".join(f"%a{i}" for i in range(n_elems))

    if d_rope == 32:
        kpe_lane_shift = 1
        rope_regs = "    .reg .b16 %h_pe;\n    .reg .f32 %qpe0;"
        load_qpe = "    ld.global.u16 %h_pe, [%rd_qpe];\n    cvt.f32.bf16 %qpe0, %h_pe;"
        load_kpe_dot = (
            "    ld.global.u16 %h_pe, [%rd_kpe];\n"
            "    cvt.f32.bf16 %fc0, %h_pe;\n"
            "    fma.rn.f32 %f_dot, %qpe0, %fc0, %f_dot;"
        )
    else:  # d_rope == 64
        kpe_lane_shift = 2
        rope_regs = "    .reg .b32 %r_pe;\n    .reg .f32 %qpe0, %qpe1;"
        load_qpe = "\n".join(
            [
                "    ld.global.b32 %r_pe, [%rd_qpe];",
                *_emit_bf16x2_unpack("%r_pe", "%qpe0", "%qpe1"),
            ]
        )
        load_kpe_dot = "\n".join(
            [
                "    ld.global.b32 %r_pe, [%rd_kpe];",
                *_emit_bf16x2_unpack("%r_pe", "%fc0", "%fc1"),
                "    fma.rn.f32 %f_dot, %qpe0, %fc0, %f_dot;",
                "    fma.rn.f32 %f_dot, %qpe1, %fc1, %f_dot;",
            ]
        )

    # Coalesced vector loads for q_nope and ckv_t
    if d_latent == 128:
        load_qnope = "    ld.global.v2.b32 {%rq0, %rq1}, [%rd_qn];"
        load_ckv = "    ld.global.v2.b32 {%rc0, %rc1}, [%rd_ckv];"
        store_out_vec = """    st.global.v2.b32 [%rd_o], {%rc0, %rc1};"""
        store_zero_vec = """    mov.b32 %rc0, 0;
    mov.b32 %rc1, 0;
    st.global.v2.b32 [%rd_o], {%rc0, %rc1};"""
    elif d_latent == 256:
        load_qnope = "    ld.global.v4.b32 {%rq0, %rq1, %rq2, %rq3}, [%rd_qn];"
        load_ckv = "    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv];"
        store_out_vec = """    st.global.v4.b32 [%rd_o], {%rc0, %rc1, %rc2, %rc3};"""
        store_zero_vec = """    mov.b32 %rc0, 0;
    mov.b32 %rc1, 0;
    mov.b32 %rc2, 0;
    mov.b32 %rc3, 0;
    st.global.v4.b32 [%rd_o], {%rc0, %rc1, %rc2, %rc3};"""
    else:  # d_latent == 512 (two coalesced 512-byte halves)
        load_qnope = """    ld.global.v4.b32 {%rq0, %rq1, %rq2, %rq3}, [%rd_qn];
    ld.global.v4.b32 {%rq4, %rq5, %rq6, %rq7}, [%rd_qn+512];"""
        load_ckv = """    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv];
    ld.global.v4.b32 {%rc4, %rc5, %rc6, %rc7}, [%rd_ckv+512];"""
        store_out_vec = """    st.global.v4.b32 [%rd_o], {%rc0, %rc1, %rc2, %rc3};
    st.global.v4.b32 [%rd_o+512], {%rc4, %rc5, %rc6, %rc7};"""
        store_zero_vec = """    mov.b32 %rc0, 0;
    mov.b32 %rc1, 0;
    mov.b32 %rc2, 0;
    mov.b32 %rc3, 0;
    st.global.v4.b32 [%rd_o], {%rc0, %rc1, %rc2, %rc3};
    st.global.v4.b32 [%rd_o+512], {%rc0, %rc1, %rc2, %rc3};"""

    # Dot product: q_nope . ckv_t (unpacking pairs on the fly keeps live register count low!)
    dot_lines: list[str] = ["    mov.f32 %f_dot, 0f00000000;"]
    for i in range(n_pairs):
        dot_lines.extend(_emit_bf16x2_unpack(f"%rq{i}", "%fq0", "%fq1"))
        dot_lines.extend(_emit_bf16x2_unpack(f"%rc{i}", "%fc0", "%fc1"))
        dot_lines.append("    fma.rn.f32 %f_dot, %fq0, %fc0, %f_dot;")
        dot_lines.append("    fma.rn.f32 %f_dot, %fq1, %fc1, %f_dot;")
    dot_ckv = "\n".join(dot_lines)

    # Zero accumulator
    zero_acc = "\n".join(f"    mov.f32 %a{i}, 0f00000000;" for i in range(n_elems))

    # First-token accumulator init: %a_{2i}, %a_{2i+1} = unpack(%rc{i})
    init_acc_lines: list[str] = []
    for i in range(n_pairs):
        init_acc_lines.extend(_emit_bf16x2_unpack(f"%rc{i}", f"%a{2 * i}", f"%a{2 * i + 1}"))
    init_acc = "\n".join(init_acc_lines)

    # Online-softmax accumulator update reusing %rc{i} (zero second load of ckv_t!)
    upd_acc_lines: list[str] = []
    for i in range(n_pairs):
        upd_acc_lines.extend(_emit_bf16x2_unpack(f"%rc{i}", "%fc0", "%fc1"))
        upd_acc_lines.append(f"    mul.f32 %a{2 * i}, %a{2 * i}, %f_alpha;")
        upd_acc_lines.append(f"    fma.rn.f32 %a{2 * i}, %f_p, %fc0, %a{2 * i};")
        upd_acc_lines.append(f"    mul.f32 %a{2 * i + 1}, %a{2 * i + 1}, %f_alpha;")
        upd_acc_lines.append(f"    fma.rn.f32 %a{2 * i + 1}, %f_p, %fc1, %a{2 * i + 1};")
    upd_acc = "\n".join(upd_acc_lines)

    # SMEM store/merge for 8-warp reduction (v4.f32 chunks)
    smem_store_lines: list[str] = []
    smem_merge_lines: list[str] = []
    for g in range(n_elems // 4):
        off = g * 16
        i0, i1, i2, i3 = 4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3
        addr = f"[%r_sacc+{off}]" if off else "[%r_sacc]"
        smem_store_lines.append(f"    st.shared.v4.f32 {addr}, {{%a{i0}, %a{i1}, %a{i2}, %a{i3}}};")
        smem_merge_lines.append(f"    ld.shared.v4.f32 {{%fc0, %fc1, %fq0, %fq1}}, {addr};")
        smem_merge_lines.append(f"    fma.rn.f32 %a{i0}, %fc0, %f_wsc, %a{i0};")
        smem_merge_lines.append(f"    fma.rn.f32 %a{i1}, %fc1, %f_wsc, %a{i1};")
        smem_merge_lines.append(f"    fma.rn.f32 %a{i2}, %fq0, %f_wsc, %a{i2};")
        smem_merge_lines.append(f"    fma.rn.f32 %a{i3}, %fq1, %f_wsc, %a{i3};")
    smem_store_acc = "\n".join(smem_store_lines)
    smem_merge_acc = "\n".join(smem_merge_lines)

    # Normalize & pack BF16x2 output into %rc0..%rc{n_pairs-1}
    norm_pack_lines: list[str] = []
    for i in range(n_pairs):
        norm_pack_lines.append(f"    mul.f32 %a{2 * i}, %a{2 * i}, %f_invl;")
        norm_pack_lines.append(f"    mul.f32 %a{2 * i + 1}, %a{2 * i + 1}, %f_invl;")
        norm_pack_lines.append(f"    cvt.rn.bf16x2.f32 %rc{i}, %a{2 * i + 1}, %a{2 * i};")
    norm_pack_out = "\n".join(norm_pack_lines) + "\n" + store_out_vec

    if has_softcap:
        softcap_regs = "    .reg .f32 %f_sc, %f_inv_sc, %f_u, %f_e2u, %f_num, %f_den;"
        softcap_load = """    ld.param.f32 %f_sc, [p_softcap];
    ld.param.f32 %f_inv_sc, [p_inv_softcap];"""
        softcap_code = f"""    mul.f32 %f_u, %f_score, %f_inv_sc;
    min.f32 %f_u, %f_u, 0f41200000;
    max.f32 %f_u, %f_u, 0fC1200000;
    mul.f32 %f_u, %f_u, {_TWO_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_e2u, %f_u;
    sub.f32 %f_num, %f_e2u, 0f3F800000;
    add.f32 %f_den, %f_e2u, 0f3F800000;
    div.rn.f32 %f_u, %f_num, %f_den;
    mul.f32 %f_score, %f_sc, %f_u;"""
    else:
        softcap_regs = ""
        softcap_load = ""
        softcap_code = ""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_qnope,
    .param .u64 p_qpe,
    .param .u64 p_ckv_cache,
    .param .u64 p_kpe_cache,
    .param .u64 p_pt,
    .param .u64 p_kvl,
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u32 p_h,
    .param .u32 p_max_blk,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .f32 p_inv_softcap,
    .param .u32 p_num_blk
) {{
    .shared .align 16 .f32 s_m[8];
    .shared .align 16 .f32 s_l[8];
    .shared .align 16 .f32 s_acc[{8 * d_latent}];

    .reg .pred %p_empty, %p_loop, %p_first, %p_l0, %p_w0, %p_lse;
    .reg .s32 %s_pblk, %s_kvl;
    .reg .u32 %r_h, %r_b, %r_H, %r_mblk, %r_tid, %r_warp, %r_lane;
    .reg .u32 %r_kvl, %r_pos, %r_bidx, %r_boff, %r_slot, %r_actw, %r_w;
    .reg .u32 %r_lb, %r_sacc, %r_sm, %r_sl, %r_tmp, %r_bh;
    .reg .b32 %r_lo, %r_hi;
    .reg .b32 {rq_list};
    .reg .b32 {rc_list};
    .reg .u64 %rd_qn, %rd_qpe, %rd_ckvc, %rd_kpec, %rd_pt, %rd_pt_row;
    .reg .u64 %rd_kvl, %rd_o, %rd_lse, %rd_ckv, %rd_kpe;
    .reg .u64 %rd_tmp, %rd_off, %rd_lb_ckv, %rd_lb_kpe;
    .reg .f32 %f_scale, %f_dot, %f_shf, %f_score, %f_mw, %f_lw, %f_mnew, %f_alpha, %f_p;
    .reg .f32 %f_mtot, %f_ltot, %f_wsc, %f_sm, %f_sl, %f_invl, %f_lse;
    .reg .f32 %fq0, %fq1, %fc0, %fc1;
    .reg .f32 {acc_list};
{rope_regs}
{softcap_regs}

    // Grid = (H, B, 1) so all heads of batch b share ckv/kpe pages concurrently in L2
    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_b, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u32 %r_H, [p_h];
    ld.param.u32 %r_mblk, [p_max_blk];
    ld.param.f32 %f_scale, [p_scale];
{softcap_load}

    // Load kv_len = clamp(kv_lens[b], 0, max_blocks * block_size)
    ld.param.u64 %rd_kvl, [p_kvl];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_kvl, %rd_kvl, %rd_tmp;
    ld.global.s32 %s_kvl, [%rd_kvl];
    max.s32 %s_kvl, %s_kvl, 0;
    mov.b32 %r_kvl, %s_kvl;
    shl.b32 %r_tmp, %r_mblk, {bshift};
    min.u32 %r_kvl, %r_kvl, %r_tmp;

    // Linear (b, h) row index and lane byte offsets
    mad.lo.u32 %r_bh, %r_b, %r_H, %r_h;
    shl.b32 %r_lb, %r_lane, {ckv_lane_shift};
    cvt.u64.u32 %rd_lb_ckv, %r_lb;
    shl.b32 %r_lb, %r_lane, {kpe_lane_shift};
    cvt.u64.u32 %rd_lb_kpe, %r_lb;

    // Output pointer: out[b, h, :] + lane_ckv_bytes
    ld.param.u64 %rd_o, [p_o];
    mul.wide.u32 %rd_off, %r_bh, {d_latent * 2};
    add.u64 %rd_o, %rd_o, %rd_off;
    add.u64 %rd_o, %rd_o, %rd_lb_ckv;

    // Fast path for empty sequence (kv_len == 0): exact finite 0.0 out, -inf LSE
    setp.eq.u32 %p_empty, %r_kvl, 0;
    @%p_empty bra HANDLE_EMPTY;

    // Load q_nope[b, h, :] into packed BF16x2 registers and q_pe[b, h, :] into FP32 registers
    ld.param.u64 %rd_qn, [p_qnope];
    add.u64 %rd_qn, %rd_qn, %rd_off;
    add.u64 %rd_qn, %rd_qn, %rd_lb_ckv;
{load_qnope}

    ld.param.u64 %rd_qpe, [p_qpe];
    mul.wide.u32 %rd_tmp, %r_bh, {d_rope * 2};
    add.u64 %rd_qpe, %rd_qpe, %rd_tmp;
    add.u64 %rd_qpe, %rd_qpe, %rd_lb_kpe;
{load_qpe}

    // Base pointers for page_table[b, :], ckv_cache, kpe_cache
    ld.param.u64 %rd_pt, [p_pt];
    mul.lo.u32 %r_tmp, %r_b, %r_mblk;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_pt_row, %rd_pt, %rd_tmp;
    ld.param.u64 %rd_ckvc, [p_ckv_cache];
    ld.param.u64 %rd_kpec, [p_kpe_cache];

    // Warp-strided loop: pos = warp, warp + 8, ...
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

    shl.b32 %r_slot, %s_pblk, {bshift};
    add.u32 %r_slot, %r_slot, %r_boff;

    // Single load of ckv_cache[phys_blk, boff, :] reused for BOTH dot product and V accumulation
    mul.wide.u32 %rd_tmp, %r_slot, {d_latent * 2};
    add.u64 %rd_ckv, %rd_ckvc, %rd_tmp;
    add.u64 %rd_ckv, %rd_ckv, %rd_lb_ckv;
{load_ckv}
{dot_ckv}

    // Add decoupled RoPE score: q_pe . kpe_cache[phys_blk, boff, :]
    mul.wide.u32 %rd_tmp, %r_slot, {d_rope * 2};
    add.u64 %rd_kpe, %rd_kpec, %rd_tmp;
    add.u64 %rd_kpe, %rd_kpe, %rd_lb_kpe;
{load_kpe_dot}

    // 32-lane butterfly warp reduction for full dot product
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
    add.u32 %r_pos, %r_pos, 8;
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
    mul.lo.u32 %r_tmp, %r_warp, {d_latent * 4};
    shl.b32 %r_sacc, %r_lane, {smem_lane_shift};
    add.u32 %r_sacc, %r_sacc, %r_tmp;
    mov.u32 %r_tmp, s_acc;
    add.u32 %r_sacc, %r_sacc, %r_tmp;
{smem_store_acc}

    bar.sync 0;

    // Warp 0 deterministically merges active warps 0..min(8, kvl)-1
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
{zero_acc}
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

    mul.lo.u32 %r_tmp, %r_w, {d_latent * 4};
    shl.b32 %r_sacc, %r_lane, {smem_lane_shift};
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
{norm_pack_out}

    // Optional LSE write by lane 0 of warp 0
    ld.param.u64 %rd_lse, [p_lse];
    setp.ne.u64 %p_lse, %rd_lse, 0;
    and.pred %p_lse, %p_lse, %p_l0;
    @!%p_lse bra EXIT;
    lg2.approx.ftz.f32 %f_lse, %f_ltot;
    fma.rn.f32 %f_lse, %f_lse, {_LN2_HEX}, %f_mtot;
    mul.wide.u32 %rd_tmp, %r_bh, 4;
    add.u64 %rd_lse, %rd_lse, %rd_tmp;
    st.global.f32 [%rd_lse], %f_lse;
    bra EXIT;

HANDLE_EMPTY:
    setp.eq.u32 %p_w0, %r_warp, 0;
    @!%p_w0 bra EXIT;
{store_zero_vec}
    ld.param.u64 %rd_lse, [p_lse];
    setp.eq.u32 %p_l0, %r_lane, 0;
    setp.ne.u64 %p_lse, %rd_lse, 0;
    and.pred %p_lse, %p_lse, %p_l0;
    @!%p_lse bra EXIT;
    mul.wide.u32 %rd_tmp, %r_bh, 4;
    add.u64 %rd_lse, %rd_lse, %rd_tmp;
    mov.f32 %f_lse, {_NEG_INF_HEX};
    st.global.f32 [%rd_lse], %f_lse;
EXIT:
    ret;
}}
"""


def _get_mla_decode_kernel(
    target: str,
    d_latent: int,
    d_rope: int,
    block_size: int,
    has_softcap: bool,
) -> NativeKernel:
    sc_tag = "_sc" if has_softcap else ""
    kname = f"sleek_mla_paged_decode_bf16_dl{d_latent}_dr{d_rope}_bs{block_size}{sc_tag}"

    def _compile() -> bytes:
        ptx = mla_paged_decode_ptx(
            target,
            d_latent=d_latent,
            d_rope=d_rope,
            block_size=block_size,
            has_softcap=has_softcap,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel(
        "mla",
        ("decode", target, d_latent, d_rope, block_size, has_softcap),
        kname,
        _compile,
    )


def _get_mla_write_kernel(
    target: str,
    d_latent: int,
    d_rope: int,
    block_size: int,
) -> NativeKernel:
    kname = f"sleek_mla_write_latent_bf16_dl{d_latent}_dr{d_rope}_bs{block_size}"

    def _compile() -> bytes:
        ptx = mla_write_latent_ptx(
            target,
            d_latent=d_latent,
            d_rope=d_rope,
            block_size=block_size,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel(
        "mla",
        ("write", target, d_latent, d_rope, block_size),
        kname,
        _compile,
    )


def _check_cuda_tensor(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def mla_paged_decode(
    q_nope: Any,
    q_pe: Any,
    ckv_cache: Any,
    kpe_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    scale: float | None = None,
    softcap: float = 0.0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run Blackwell zero-spill Absorbed Paged MLA Decode.

    Arguments:
      - ``q_nope``: ``[B, H, D_latent]`` (BF16) query with ``W_UK^T`` absorbed into latent space.
      - ``q_pe``: ``[B, H, D_rope]`` (BF16) decoupled RoPE query.
      - ``ckv_cache``: ``[num_blocks, block_size, D_latent]`` (BF16) shared compressed KV latent pool.
      - ``kpe_cache``: ``[num_blocks, block_size, D_rope]`` (BF16) shared RoPE key pool.
      - ``page_table``: ``[B, max_blocks]`` (int32) logical-to-physical page map.
      - ``kv_lens``: ``[B]`` (int32) per-sequence valid KV token lengths.
      - ``scale``: optional attention logit scale (default ``1 / sqrt(D_latent + D_rope)``).
      - ``softcap``: optional Gemma-style logit softcap ``softcap * tanh(score / softcap)``.
      - ``return_lse``: when ``True``, returns ``(out, lse)`` with ``lse: [B, H]`` FP32.
      - ``out`` / ``lse``: optional pre-allocated output tensors (zero allocations -> CUDAGraph-safe).
    """
    if len(q_nope.shape) != 3 or len(q_pe.shape) != 3:
        raise ValueError(
            f"mla_paged_decode expects 3-D q_nope [B, H, D_latent] and q_pe [B, H, D_rope], "
            f"got q_nope={tuple(q_nope.shape)}, q_pe={tuple(q_pe.shape)}"
        )
    B, H, d_latent = (int(x) for x in q_nope.shape)
    B_pe, H_pe, d_rope = (int(x) for x in q_pe.shape)
    if (B_pe, H_pe) != (B, H):
        raise ValueError(
            f"mla_paged_decode: q_pe leading dims {(B_pe, H_pe)} must match q_nope {(B, H)}"
        )
    if B < 0 or H <= 0:
        raise ValueError(f"mla_paged_decode: B must be >= 0 and H > 0, got B={B}, H={H}")

    if len(ckv_cache.shape) != 3 or len(kpe_cache.shape) != 3:
        raise ValueError(
            f"mla_paged_decode expects 3-D ckv_cache [num_blocks, block_size, D_latent] and "
            f"kpe_cache [num_blocks, block_size, D_rope], got ckv={tuple(ckv_cache.shape)}, "
            f"kpe={tuple(kpe_cache.shape)}"
        )
    num_blocks, block_size, ckv_d = (int(x) for x in ckv_cache.shape)
    kpe_nb, kpe_bs, kpe_d = (int(x) for x in kpe_cache.shape)
    if (kpe_nb, kpe_bs) != (num_blocks, block_size):
        raise ValueError(
            f"mla_paged_decode: ckv_cache pool {(num_blocks, block_size)} != kpe_cache {(kpe_nb, kpe_bs)}"
        )
    if ckv_d != d_latent:
        raise ValueError(f"mla_paged_decode: d_latent mismatch q_nope={d_latent} vs ckv_cache={ckv_d}")
    if kpe_d != d_rope:
        raise ValueError(f"mla_paged_decode: d_rope mismatch q_pe={d_rope} vs kpe_cache={kpe_d}")
    _validate_mla_dims(d_latent, d_rope, block_size, "mla_paged_decode")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(
            f"mla_paged_decode: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}"
        )
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(
            f"mla_paged_decode: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}"
        )

    for name, t, want_dt in (
        ("q_nope", q_nope, "bfloat16"),
        ("q_pe", q_pe, "bfloat16"),
        ("ckv_cache", ckv_cache, "bfloat16"),
        ("kpe_cache", kpe_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "mla_paged_decode")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"mla_paged_decode: softcap must be finite and >= 0.0, got {softcap!r}")

    out_shape = (B, H, d_latent)
    lse_shape = (B, H)
    if out is None:
        out = alloc_like(q_nope, out_shape, dtype="bfloat16")
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"mla_paged_decode: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "mla_paged_decode")

    if return_lse:
        if lse is None:
            lse = alloc_like(q_nope, lse_shape, dtype="float32")
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"mla_paged_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "mla_paged_decode")
        lse_arg: Any = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"mla_paged_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "mla_paged_decode")
        lse_arg = lse
    else:
        lse_arg = ("u64", 0)

    if B == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    has_sc = sc > 0.0
    inv_sc = (1.0 / sc) if has_sc else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_latent + d_rope)))
    eff_stream = resolve_stream(ref=q_nope, stream=stream)

    nk = _get_mla_decode_kernel(eff_target, d_latent, d_rope, block_size, has_sc)
    nk.launch(
        grid=(H, B, 1),
        block=(256, 1, 1),
        args=[
            q_nope,
            q_pe,
            ckv_cache,
            kpe_cache,
            page_table,
            kv_lens,
            out,
            lse_arg,
            int(H),
            int(max_blocks),
            float(eff_scale),
            float(sc),
            float(inv_sc),
            int(num_blocks),
        ],
        stream=eff_stream,
    )
    return (out, lse) if return_lse else out


class MLACache:
    """Zero-PyTorch pre-allocated paged latent KV cache for DeepSeek-V3/R1 absorbed MLA decode.

    Stores ``ckv_cache: [num_blocks, block_size, d_latent]`` and ``kpe_cache: [num_blocks, block_size, d_rope]``
    (BF16), shared across all query heads, with a zero-spill pure-PTX ``write_latent`` scatter kernel.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        d_latent: int = 512,
        d_rope: int = 64,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> None:
        _validate_mla_dims(d_latent, d_rope, block_size, "MLACache")
        if num_blocks < 1:
            raise ValueError(f"MLACache: num_blocks must be >= 1, got {num_blocks}")
        if str(dtype) != "bfloat16":
            raise ValueError(f"MLACache currently supports dtype='bfloat16', got {dtype!r}")

        import sleek

        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.d_latent = int(d_latent)
        self.d_rope = int(d_rope)
        self.dtype = "bfloat16"
        self.target = target
        self.ckv_cache = sleek.zeros(
            (self.num_blocks, self.block_size, self.d_latent),
            dtype=sleek.bfloat16,
            device=device,
        )
        self.kpe_cache = sleek.zeros(
            (self.num_blocks, self.block_size, self.d_rope),
            dtype=sleek.bfloat16,
            device=device,
        )

    @classmethod
    def allocate(
        cls,
        num_blocks: int,
        block_size: int,
        d_latent: int = 512,
        d_rope: int = 64,
        *,
        dtype: str = "bfloat16",
        device: str = "cuda",
        target: str | None = None,
    ) -> "MLACache":
        """Allocate a zeroed ``MLACache`` pool on GPU."""
        return cls(
            num_blocks=num_blocks,
            block_size=block_size,
            d_latent=d_latent,
            d_rope=d_rope,
            dtype=dtype,
            device=device,
            target=target,
        )

    @property
    def nbytes(self) -> int:
        return int(self.ckv_cache.numel()) * int(self.ckv_cache.element_size()) + int(
            self.kpe_cache.numel()
        ) * int(self.kpe_cache.element_size())

    def compression_ratio_vs_gqa(self, num_kv_heads: int, head_dim: int = 128) -> float:
        """Return KV-cache memory compression ratio relative to a standard GQA cache of ``(num_kv_heads, head_dim)``."""
        gqa_elems_per_tok = 2 * int(num_kv_heads) * int(head_dim)
        mla_elems_per_tok = self.d_latent + self.d_rope
        return float(gqa_elems_per_tok) / float(mla_elems_per_tok)

    def write_latent(
        self,
        ckv: Any,
        kpe: Any,
        slot_mapping: Any,
        *,
        stream: Any = None,
    ) -> None:
        """Scatter ``N`` latent tokens ``ckv: [N, D_latent]``, ``kpe: [N, D_rope]`` into ``slot_mapping: [N]``.

        Negative slots are skipped safely (padding-safe). Zero allocations — CUDAGraph-safe.
        """
        if len(ckv.shape) != 2 or len(kpe.shape) != 2:
            raise ValueError(
                f"MLACache.write_latent expects 2-D ckv [N, {self.d_latent}] and kpe [N, {self.d_rope}], "
                f"got ckv={tuple(ckv.shape)}, kpe={tuple(kpe.shape)}"
            )
        n_tok, dl = (int(x) for x in ckv.shape)
        n_kpe, dr = (int(x) for x in kpe.shape)
        if n_kpe != n_tok or dl != self.d_latent or dr != self.d_rope:
            raise ValueError(
                f"MLACache.write_latent shape mismatch: expected ({n_tok}, {self.d_latent}) & "
                f"({n_tok}, {self.d_rope}), got ckv={tuple(ckv.shape)}, kpe={tuple(kpe.shape)}"
            )
        if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != n_tok:
            raise ValueError(
                f"MLACache.write_latent: slot_mapping must have shape ({n_tok},), got {tuple(slot_mapping.shape)}"
            )
        _check_cuda_tensor("ckv", ckv, "bfloat16", "MLACache.write_latent")
        _check_cuda_tensor("kpe", kpe, "bfloat16", "MLACache.write_latent")
        _check_cuda_tensor("slot_mapping", slot_mapping, "int32", "MLACache.write_latent")
        if n_tok == 0:
            return

        eff_target = str(resolve_target(self.target))
        eff_stream = resolve_stream(ref=ckv, stream=stream)
        nk = _get_mla_write_kernel(eff_target, self.d_latent, self.d_rope, self.block_size)
        nk.launch(
            grid=(n_tok, 1, 1),
            block=(32, 1, 1),
            args=[ckv, kpe, self.ckv_cache, self.kpe_cache, slot_mapping, int(self.num_blocks * self.block_size)],
            stream=eff_stream,
        )

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        cap_tokens = self.num_blocks * self.block_size
        return (
            f"MLACache(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"capacity={cap_tokens:,} tokens, d_latent={self.d_latent}, d_rope={self.d_rope}, "
            f"dtype={self.dtype}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()
