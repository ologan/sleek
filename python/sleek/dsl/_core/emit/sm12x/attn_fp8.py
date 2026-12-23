# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 Workstation Blackwell (``sm_120a`` / ``sm_121a``) FP8 (``E4M3``) Attention Forward.

Clean-room pure-PTX 8.8 emitter compiled via ``sleek.ptx.compile_ptx_to_cubin`` -> ``NativeKernel``:
  - Uses native Blackwell warp Tensor Core ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``
    (``BM = 64``, ``BS = 64``, ``D in {64, 128}``, 4 warps = 128 threads, 2-stage ``cp.async.cg`` pipeline).
  - Exact ``SoftmaxOrder(block=64, p_round="e4m3")`` online softmax with exponent-exact ``2^8 = 256.0``
    probability bias (``p_scaled = exp2((s - m) * log2(e) + 8.0)``, quantized via
    ``cvt.rn.satfinite.e4m3x2.f32`` and register-to-register quad-shuffled directly into ``P @ V``
    operand-A fragments with zero SMEM round-trip!).
  - Supports 4-D ``(B, H, T, D)`` and 3-D ``(T, H, D)`` layouts, GQA/MQA/MHA, causal/bidirectional,
    arbitrary ``T >= 1`` / ``TKV >= 1``, per-head ``q_scale``/``k_scale``, ``per_channel`` / ``per_head`` /
    ``per_tensor`` / ``per_block`` ``v_scale``, and ``bf16_diagonal_band=True`` (hardware BF16 Tensor Core
    ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` on diagonal causal tiles so zero future-key
    V-scale leak occurs!).
  - Verified ``0 B`` stack/spills on ``sm_120a``, ``sleek_ptx.fence_lint == "pass"`` (and ``allow_racy=True``
    unfenced control ``"fail"``), bit-deterministic, and ``CUDAGraph`` capture/replay safe.
"""
from __future__ import annotations

import struct

from ...base import EmitError, Where
from ...softmax_order import FP8_P_BIAS_LOG2, LN2_F32, LOG2_E_F32

__all__ = [
    "fp8_attn_sm12x_ptx",
]


def _f32_hex(val: float) -> str:
    return f"0f{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08X}"


_LOG2E_HEX = _f32_hex(LOG2_E_F32)
_LN2_HEX = _f32_hex(LN2_F32)
_P_BIAS_HEX = _f32_hex(FP8_P_BIAS_LOG2)  # 8.0f -> 0f41000000
_NEG_INF_HEX = "0fFF800000"
_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")


def _emit_cp_async_kv_stage(
    stage_idx: int,
    kb_reg: str,
    *,
    head_dim: int,
    batched: bool,
    tag: str,
) -> list[str]:
    """Emit 128-thread coalesced 16-byte ``cp.async.cg`` load of one ``64 x D`` K (XOR-swizzled) + V (row-major) tile."""
    bd = head_dim
    # 128 threads loading 64 x D bytes in 16B chunks:
    #   D=128: 64*8 = 512 chunks -> 4 chunks/thread (rows trow + 0, 16, 32, 48; chunk = tid & 7)
    #   D=64 : 64*4 = 256 chunks -> 2 chunks/thread (rows trow + 0, 32; chunk = tid & 3)
    row_offsets = (0, 16, 32, 48) if bd == 128 else (0, 32)
    lines: list[str] = [
        f"    shl.b32 %r_kbase, {kb_reg}, 6;",
        f"    add.u32 %r_dk_{stage_idx}_{tag}, %r_base_k{stage_idx}, %r_smem_swz_t0;",
        f"    add.u32 %r_dv_{stage_idx}_{tag}, %r_base_v{stage_idx}, %r_smem_lin_t0;",
    ]
    for r_off in row_offsets:
        smem_off = r_off * bd
        addr_k = f"[%r_dk_{stage_idx}_{tag}+{smem_off}]" if smem_off else f"[%r_dk_{stage_idx}_{tag}]"
        addr_v = f"[%r_dv_{stage_idx}_{tag}+{smem_off}]" if smem_off else f"[%r_dv_{stage_idx}_{tag}]"
        lines.append(
            "    add.u32 %r_kr, %r_kbase, %r_trow;"
            if r_off == 0
            else f"    add.u32 %r_kr, %r_kbase, %r_trow;\n    add.u32 %r_kr, %r_kr, {r_off};"
        )
        lines.extend(
            [
                "    setp.lt.u32 %p_inb, %r_kr, %r_TKV;",
                "    selp.u32 %r_sz, 16, 0, %p_inb;",
                "    min.u32 %r_kr_s, %r_kr, %r_tkv_last;",
            ]
        )
        if batched:
            lines.append(f"    mul.wide.u32 %rd_tmp, %r_kr_s, {bd};")
        else:
            lines.append("    mul.wide.u32 %rd_tmp, %r_kr_s, %r_kv_rstride;")
        lines.extend(
            [
                "    add.u64 %rd_src, %rd_K_head, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_tc_bytes;",
                f"    cp.async.cg.shared.global {addr_k}, [%rd_src], 16, %r_sz;",
                "    add.u64 %rd_src, %rd_V_head, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_tc_bytes;",
                f"    cp.async.cg.shared.global {addr_v}, [%rd_src], 16, %r_sz;",
            ]
        )
    lines.append("    cp.async.commit_group;")
    return lines


def _emit_tile_compute(
    stage_idx: int,
    kb_reg: str,
    *,
    head_dim: int,
    causal: bool,
    batched: bool,
    v_scale_granularity: str,
    use_diag: bool,
    per_tile_vscale: bool,
    tag: str,
) -> list[str]:
    """Emit QK MMA + online 2^8-biased E4M3 softmax + quad-shuffle P pack + PV MMA for one 64-key tile."""
    bd = head_dim
    row_shift = 7 if bd == 128 else 6
    k_slices = bd // 32  # 4 for D=128, 2 for D=64
    n_out_tiles = bd // 8  # 16 for D=128, 8 for D=64
    lines: list[str] = [f"    shl.b32 %r_k_start, {kb_reg}, 6;"]

    # 1. Zero 32-reg score tile %s_{0..7}_{0..3}
    for j in range(8):
        for c in range(4):
            lines.append(f"    mov.f32 %s_{j}_{c}, 0f00000000;")

    # 2. QK GEMM: sQ[warp*16..+16, D] @ sK[0..64, D]^T via mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
    #    Compute ldmatrix row/swizzle indices locally so they stay dead across softmax/PV/DIAG_PV (-4 live regs).
    swz_mask = 7 if bd == 128 else 3
    lines.extend(
        [
            "    shl.b32 %r_tmp, %r_warp, 4;",
            "    and.b32 %r_qr, %r_lane, 15;",
            "    add.u32 %r_qr, %r_tmp, %r_qr;",
            f"    shl.b32 %r_row_q_off, %r_qr, {row_shift};",
            f"    and.b32 %r_tmp, %r_qr, {swz_mask};",
            "    shr.u32 %r_swz_q, %r_lane, 4;",
            "    xor.b32 %r_swz_q, %r_swz_q, %r_tmp;",
            "    shr.u32 %r_kr, %r_lane, 4;",
            "    shl.b32 %r_kr, %r_kr, 3;",
            "    and.b32 %r_tmp, %r_lane, 7;",
            "    add.u32 %r_kr, %r_kr, %r_tmp;",
            f"    shl.b32 %r_row_k_off, %r_kr, {row_shift};",
            f"    and.b32 %r_tmp, %r_kr, {swz_mask};",
            "    shr.u32 %r_swz_k, %r_lane, 3;",
            "    and.b32 %r_swz_k, %r_swz_k, 1;",
            "    xor.b32 %r_swz_k, %r_swz_k, %r_tmp;",
        ]
    )
    for ks in range(k_slices):
        xor_imm = ks * 2  # 32B step = 2 x 16B chunks!
        ldq = f"%r_lq_{stage_idx}_{tag}_{ks}"
        ldk = f"%r_lk_{stage_idx}_{tag}_{ks}"
        lines.extend(
            [
                f"    xor.b32 %r_tmp, %r_swz_q, {xor_imm};",
                "    shl.b32 %r_tmp, %r_tmp, 4;",
                "    add.u32 %r_off_tmp, %r_row_q_off, %r_tmp;",
                f"    add.u32 {ldq}, %r_base_q, %r_off_tmp;",
                f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ra0, %ra1, %ra2, %ra3}}, [{ldq}];",
                f"    xor.b32 %r_tmp, %r_swz_k, {xor_imm};",
                "    shl.b32 %r_tmp, %r_tmp, 4;",
                "    add.u32 %r_off_tmp, %r_row_k_off, %r_tmp;",
                f"    add.u32 {ldk}, %r_base_k{stage_idx}, %r_off_tmp;",
            ]
        )
        # 64 K-rows = 4 pairs of 16 rows (each ldmatrix.x4 loads 16 K-rows x 32 bytes = 2 m16n8k32 B tiles!)
        for p_idx in range(4):
            j0, j1 = 2 * p_idx, 2 * p_idx + 1
            k_pair_off = p_idx * 16 * bd
            k_addr = f"[{ldk}+{k_pair_off}]" if k_pair_off else f"[{ldk}]"
            lines.append(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, {k_addr};")
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                f"{{%s_{j0}_0, %s_{j0}_1, %s_{j0}_2, %s_{j0}_3}}, "
                f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                f"{{%s_{j0}_0, %s_{j0}_1, %s_{j0}_2, %s_{j0}_3}};"
            )
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                f"{{%s_{j1}_0, %s_{j1}_1, %s_{j1}_2, %s_{j1}_3}}, "
                f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb2, %rb3}}, "
                f"{{%s_{j1}_0, %s_{j1}_1, %s_{j1}_2, %s_{j1}_3}};"
            )

    # 3. Scale scores by eff_l2scale, apply bounds + causal mask, compute quad row max
    lines.extend(
        [
            f"    mov.f32 %f_mb0, {_NEG_INF_HEX};",
            f"    mov.f32 %f_mb1, {_NEG_INF_HEX};",
        ]
    )
    for j in range(8):
        for sub in (0, 1):
            col_off = 8 * j + sub
            lines.extend(
                [
                    f"    add.u32 %r_kj, %r_k_start, %r_tig2;",
                    f"    add.u32 %r_kj, %r_kj, {col_off};",
                    "    setp.ge.u32 %p_koob, %r_kj, %r_TKV;",
                    # Row 0 (gid)
                    f"    mul.f32 %s_{j}_{sub}, %s_{j}_{sub}, %f_l2scale;",
                ]
            )
            if causal:
                lines.extend(
                    [
                        "    setp.gt.s32 %p_cm, %r_kj, %s_qpos0;",
                        "    or.pred %p_msk, %p_koob, %p_cm;",
                        "    or.pred %p_msk, %p_msk, %p_q0_oob;",
                    ]
                )
            else:
                lines.append("    or.pred %p_msk, %p_koob, %p_q0_oob;")
            lines.extend(
                [
                    f"    selp.f32 %s_{j}_{sub}, {_NEG_INF_HEX}, %s_{j}_{sub}, %p_msk;",
                    f"    max.f32 %f_mb0, %f_mb0, %s_{j}_{sub};",
                    # Row 1 (gid + 8)
                    f"    mul.f32 %s_{j}_{sub + 2}, %s_{j}_{sub + 2}, %f_l2scale;",
                ]
            )
            if causal:
                lines.extend(
                    [
                        "    setp.gt.s32 %p_cm, %r_kj, %s_qpos1;",
                        "    or.pred %p_msk, %p_koob, %p_cm;",
                        "    or.pred %p_msk, %p_msk, %p_q1_oob;",
                    ]
                )
            else:
                lines.append("    or.pred %p_msk, %p_koob, %p_q1_oob;")
            lines.extend(
                [
                    f"    selp.f32 %s_{j}_{sub + 2}, {_NEG_INF_HEX}, %s_{j}_{sub + 2}, %p_msk;",
                    f"    max.f32 %f_mb1, %f_mb1, %s_{j}_{sub + 2};",
                ]
            )

    # 4-lane quad butterfly max reduction
    for off in (2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %f_sh, %f_mb0, {off}, 31, 0xFFFFFFFF;",
                "    max.f32 %f_mb0, %f_mb0, %f_sh;",
                f"    shfl.sync.bfly.b32 %f_sh, %f_mb1, {off}, 31, 0xFFFFFFFF;",
                "    max.f32 %f_mb1, %f_mb1, %f_sh;",
            ]
        )

    # 4. Online max update & rescale running O accumulator + denom
    lines.extend(
        [
            "    max.f32 %f_mn0, %f_m0, %f_mb0;",
            f"    setp.eq.f32 %p_m_e, %f_m0, {_NEG_INF_HEX};",
            f"    setp.eq.f32 %p_mn_e, %f_mn0, {_NEG_INF_HEX};",
            "    sub.f32 %f_dm, %f_m0, %f_mn0;",
            "    ex2.approx.ftz.f32 %f_a0, %f_dm;",
            "    or.pred %p_noa, %p_m_e, %p_mn_e;",
            "    selp.f32 %f_a0, 0f00000000, %f_a0, %p_noa;",
            "    mul.f32 %f_d0, %f_d0, %f_a0;",
            "    mov.f32 %f_m0, %f_mn0;",
            "    max.f32 %f_mn1, %f_m1, %f_mb1;",
            f"    setp.eq.f32 %p_m_e, %f_m1, {_NEG_INF_HEX};",
            f"    setp.eq.f32 %p_mn_e, %f_mn1, {_NEG_INF_HEX};",
            "    sub.f32 %f_dm, %f_m1, %f_mn1;",
            "    ex2.approx.ftz.f32 %f_a1, %f_dm;",
            "    or.pred %p_noa, %p_m_e, %p_mn_e;",
            "    selp.f32 %f_a1, 0f00000000, %f_a1, %p_noa;",
            "    mul.f32 %f_d1, %f_d1, %f_a1;",
            "    mov.f32 %f_m1, %f_mn1;",
        ]
    )
    for n_i in range(n_out_tiles):
        lines.extend(
            [
                f"    mul.f32 %out_{n_i}_0, %out_{n_i}_0, %f_a0;",
                f"    mul.f32 %out_{n_i}_1, %out_{n_i}_1, %f_a0;",
                f"    mul.f32 %out_{n_i}_2, %out_{n_i}_2, %f_a1;",
                f"    mul.f32 %out_{n_i}_3, %out_{n_i}_3, %f_a1;",
            ]
        )

    # 5. Compute 2^8-biased probabilities p_scaled = exp2(s - m_new + 8.0) and quad row sum
    lines.extend(
        [
            "    mov.f32 %f_db0, 0f00000000;",
            "    mov.f32 %f_db1, 0f00000000;",
        ]
    )
    for j in range(8):
        for sub in (0, 1):
            lines.extend(
                [
                    f"    setp.eq.f32 %p_msk, %s_{j}_{sub}, {_NEG_INF_HEX};",
                    f"    sub.f32 %f_x, %s_{j}_{sub}, %f_m0;",
                    f"    add.f32 %f_x, %f_x, {_P_BIAS_HEX};",
                    "    ex2.approx.ftz.f32 %f_x, %f_x;",
                    f"    selp.f32 %s_{j}_{sub}, 0f00000000, %f_x, %p_msk;",
                    f"    add.f32 %f_db0, %f_db0, %s_{j}_{sub};",
                    f"    setp.eq.f32 %p_msk, %s_{j}_{sub + 2}, {_NEG_INF_HEX};",
                    f"    sub.f32 %f_x, %s_{j}_{sub + 2}, %f_m1;",
                    f"    add.f32 %f_x, %f_x, {_P_BIAS_HEX};",
                    "    ex2.approx.ftz.f32 %f_x, %f_x;",
                    f"    selp.f32 %s_{j}_{sub + 2}, 0f00000000, %f_x, %p_msk;",
                    f"    add.f32 %f_db1, %f_db1, %s_{j}_{sub + 2};",
                ]
            )
    for off in (2, 1):
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %f_sh, %f_db0, {off}, 31, 0xFFFFFFFF;",
                "    add.f32 %f_db0, %f_db0, %f_sh;",
                f"    shfl.sync.bfly.b32 %f_sh, %f_db1, {off}, 31, 0xFFFFFFFF;",
                "    add.f32 %f_db1, %f_db1, %f_sh;",
            ]
        )
    lines.extend(
        [
            "    add.f32 %f_d0, %f_d0, %f_db0;",
            "    add.f32 %f_d1, %f_d1, %f_db1;",
        ]
    )

    # 6. Optional BF16 diagonal-band branch (when causal and k_start + 64 > q_start_pos)
    diag_lbl = f"DIAG_PV_{stage_idx}_{tag}"
    done_pv_lbl = f"DONE_PV_{stage_idx}_{tag}"
    if use_diag:
        lines.extend(
            [
                "    add.s32 %s_kend, %r_k_start, 64;",
                "    setp.gt.s32 %p_diag, %s_kend, %s_q_start_pos;",
                f"    @%p_diag bra {diag_lbl};",
            ]
        )

    # 7. Fast FP8 PV path: quantize P -> E4M3x2 + quad-shuffle into 8 m16n8k32 operand-A regs (ZERO SMEM!)
    #    Compute quad-shuffle params & sV lane offset locally so they stay dead during QK/softmax/DIAG_PV (-4 live regs).
    lines.extend(
        [
            "    and.b32 %r_tmp, %r_lane, 0xFFFFFFFC;",
            "    and.b32 %r_off_tmp, %r_tig, 1;",
            "    shl.b32 %r_off_tmp, %r_off_tmp, 1;",
            "    or.b32 %r_qsrc0, %r_tmp, %r_off_tmp;",
            "    or.b32 %r_qsrc1, %r_qsrc0, 1;",
            "    setp.lt.u32 %p_tig_lt2, %r_tig, 2;",
            "    selp.u32 %r_qprmt, 0x5410, 0x7632, %p_tig_lt2;",
            "    shl.b32 %r_tmp, %r_tig, 2;",
            f"    shl.b32 %r_tmp, %r_tmp, {row_shift};",
            "    add.u32 %r_sv_lane_off, %r_tmp, %r_gid;",
        ]
    )
    #    For g in 0..3 (each 16 cols):
    #      ks = g >> 1 (0 for K=0..31, 1 for K=32..63)
    #      a_top = pa_{ks}_{0 if (g&1)==0 else 2}, a_bot = pa_{ks}_{1 if (g&1)==0 else 3}
    for g in range(4):
        je, jo = 2 * g, 2 * g + 1
        ks = g >> 1
        reg_top = f"%pa_{ks}_{0 if (g & 1) == 0 else 2}"
        reg_bot = f"%pa_{ks}_{1 if (g & 1) == 0 else 3}"
        lines.extend(
            [
                f"    cvt.rn.satfinite.e4m3x2.f32 %h0, %s_{je}_1, %s_{je}_0;",
                f"    cvt.rn.satfinite.e4m3x2.f32 %h1, %s_{jo}_1, %s_{jo}_0;",
                "    mov.b32 %r_pk, {%h0, %h1};",
                "    shfl.sync.idx.b32 %r_qa, %r_pk, %r_qsrc0, 31, 0xFFFFFFFF;",
                "    shfl.sync.idx.b32 %r_qb, %r_pk, %r_qsrc1, 31, 0xFFFFFFFF;",
                f"    prmt.b32 {reg_top}, %r_qa, %r_qb, %r_qprmt;",
                f"    cvt.rn.satfinite.e4m3x2.f32 %h0, %s_{je}_3, %s_{je}_2;",
                f"    cvt.rn.satfinite.e4m3x2.f32 %h1, %s_{jo}_3, %s_{jo}_2;",
                "    mov.b32 %r_pk, {%h0, %h1};",
                "    shfl.sync.idx.b32 %r_qa, %r_pk, %r_qsrc0, 31, 0xFFFFFFFF;",
                "    shfl.sync.idx.b32 %r_qb, %r_pk, %r_qsrc1, 31, 0xFFFFFFFF;",
                f"    prmt.b32 {reg_bot}, %r_qa, %r_qb, %r_qprmt;",
            ]
        )

    # 8. PV MMA: P[16, 64] @ sV[64, D] via mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
    if per_tile_vscale:
        if v_scale_granularity == "per_block":
            lines.extend(
                [
                    "    mov.f32 %f_vsc_blk, %f_vsc_scalar;",
                    "    setp.ne.u64 %p_has_vs, %rd_vs_row, 0;",
                    f"    @!%p_has_vs bra GOT_VSB_{stage_idx}_{tag};",
                    f"    mul.wide.u32 %rd_tmp, {kb_reg}, 4;",
                    "    add.u64 %rd_tmp, %rd_vs_row, %rd_tmp;",
                    "    ld.global.f32 %f_vsc_blk, [%rd_tmp];",
                    f"GOT_VSB_{stage_idx}_{tag}:",
                ]
            )
        elif v_scale_granularity in ("per_head", "per_tensor"):
            lines.append("    mov.f32 %f_vsc_blk, %f_vsc_head;")

        # Process 1 N-tile (8 cols) at a time using just 4 inner regs %pv0..%pv3 (saves 12 regs -> 0 B spills!)
        for n_i in range(n_out_tiles):
            lines.extend(
                [
                    "    mov.f32 %pv0, 0f00000000;",
                    "    mov.f32 %pv1, 0f00000000;",
                    "    mov.f32 %pv2, 0f00000000;",
                    "    mov.f32 %pv3, 0f00000000;",
                ]
            )
            for ks in range(2):
                k_byte_off = ks * 32 * bd
                sv_ptr = f"%r_lv_{stage_idx}_{tag}_{ks}_{n_i}"
                tot_off = k_byte_off + n_i * 8
                lines.append(
                    f"    add.u32 {sv_ptr}, %r_base_v{stage_idx}, %r_sv_lane_off;"
                    if tot_off == 0
                    else f"    add.u32 %r_off_tmp, %r_sv_lane_off, {tot_off};\n    add.u32 {sv_ptr}, %r_base_v{stage_idx}, %r_off_tmp;"
                )
                for bi, k_sub_off in ((0, 0), (1, 16 * bd)):
                    a0 = f"[{sv_ptr}+{k_sub_off}]" if k_sub_off else f"[{sv_ptr}]"
                    a1 = f"[{sv_ptr}+{k_sub_off + bd}]"
                    a2 = f"[{sv_ptr}+{k_sub_off + 2 * bd}]"
                    a3 = f"[{sv_ptr}+{k_sub_off + 3 * bd}]"
                    lines.extend(
                        [
                            f"    ld.shared.u8 %r_b0, {a0};",
                            f"    ld.shared.u8 %r_b1, {a1};",
                            f"    ld.shared.u8 %r_b2, {a2};",
                            f"    ld.shared.u8 %r_b3, {a3};",
                            "    prmt.b32 %r_lo, %r_b0, %r_b1, 0x0040;",
                            "    prmt.b32 %r_hi, %r_b2, %r_b3, 0x0040;",
                            f"    prmt.b32 %rb{bi}, %r_lo, %r_hi, 0x5410;",
                        ]
                    )
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%pv0, %pv1, %pv2, %pv3}}, "
                    f"{{%pa_{ks}_0, %pa_{ks}_1, %pa_{ks}_2, %pa_{ks}_3}}, {{%rb0, %rb1}}, "
                    f"{{%pv0, %pv1, %pv2, %pv3}};"
                )
            if v_scale_granularity == "per_channel":
                lines.extend(
                    [
                        "    mov.f32 %f_vs0, %f_vsc_scalar;",
                        "    mov.f32 %f_vs1, %f_vsc_scalar;",
                        "    setp.ne.u64 %p_has_vs, %rd_vs_row, 0;",
                        f"    @!%p_has_vs bra GOT_VSC_{stage_idx}_{tag}_{n_i};",
                        f"    add.u32 %r_tmp, %r_tig2, {n_i * 8};",
                        "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
                        "    add.u64 %rd_tmp, %rd_vs_row, %rd_tmp;",
                        "    ld.global.v2.f32 {%f_vs0, %f_vs1}, [%rd_tmp];",
                        f"GOT_VSC_{stage_idx}_{tag}_{n_i}:",
                        f"    fma.rn.f32 %out_{n_i}_0, %pv0, %f_vs0, %out_{n_i}_0;",
                        f"    fma.rn.f32 %out_{n_i}_1, %pv1, %f_vs1, %out_{n_i}_1;",
                        f"    fma.rn.f32 %out_{n_i}_2, %pv2, %f_vs0, %out_{n_i}_2;",
                        f"    fma.rn.f32 %out_{n_i}_3, %pv3, %f_vs1, %out_{n_i}_3;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"    fma.rn.f32 %out_{n_i}_0, %pv0, %f_vsc_blk, %out_{n_i}_0;",
                        f"    fma.rn.f32 %out_{n_i}_1, %pv1, %f_vsc_blk, %out_{n_i}_1;",
                        f"    fma.rn.f32 %out_{n_i}_2, %pv2, %f_vsc_blk, %out_{n_i}_2;",
                        f"    fma.rn.f32 %out_{n_i}_3, %pv3, %f_vsc_blk, %out_{n_i}_3;",
                    ]
                )
    else:
        # Direct in-place FP8 PV accumulation into %out_{0..n_out_tiles-1}_{0..3} (v_scale applied in epilogue!)
        for ks in range(2):
            k_byte_off = ks * 32 * bd
            for n_i in range(n_out_tiles):
                sv_ptr = f"%r_lv_{stage_idx}_{tag}_{ks}_{n_i}"
                col_byte = n_i * 8
                tot_off = k_byte_off + col_byte
                lines.append(
                    f"    add.u32 {sv_ptr}, %r_base_v{stage_idx}, %r_sv_lane_off;"
                    if tot_off == 0
                    else f"    add.u32 %r_off_tmp, %r_sv_lane_off, {tot_off};\n    add.u32 {sv_ptr}, %r_base_v{stage_idx}, %r_off_tmp;"
                )
                for bi, k_sub_off in ((0, 0), (1, 16 * bd)):
                    a0 = f"[{sv_ptr}+{k_sub_off}]" if k_sub_off else f"[{sv_ptr}]"
                    a1 = f"[{sv_ptr}+{k_sub_off + bd}]"
                    a2 = f"[{sv_ptr}+{k_sub_off + 2 * bd}]"
                    a3 = f"[{sv_ptr}+{k_sub_off + 3 * bd}]"
                    lines.extend(
                        [
                            f"    ld.shared.u8 %r_b0, {a0};",
                            f"    ld.shared.u8 %r_b1, {a1};",
                            f"    ld.shared.u8 %r_b2, {a2};",
                            f"    ld.shared.u8 %r_b3, {a3};",
                            "    prmt.b32 %r_lo, %r_b0, %r_b1, 0x0040;",
                            "    prmt.b32 %r_hi, %r_b2, %r_b3, 0x0040;",
                            f"    prmt.b32 %rb{bi}, %r_lo, %r_hi, 0x5410;",
                        ]
                    )
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%out_{n_i}_0, %out_{n_i}_1, %out_{n_i}_2, %out_{n_i}_3}}, "
                    f"{{%pa_{ks}_0, %pa_{ks}_1, %pa_{ks}_2, %pa_{ks}_3}}, {{%rb0, %rb1}}, "
                    f"{{%out_{n_i}_0, %out_{n_i}_1, %out_{n_i}_2, %out_{n_i}_3}};"
                )

    # 9. BF16 Diagonal-Band PV path (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32; ZERO v_fp8/v_scale!)
    if use_diag:
        lines.append(f"    bra {done_pv_lbl};")
        lines.append(f"{diag_lbl}:")
        # Pack all 32 FP32 P scores into 16 BF16x2 regs immediately (kills all 32 %s_* regs -> -16 regs!)
        for g in range(4):
            je, jo = 2 * g, 2 * g + 1
            lines.extend(
                [
                    f"    cvt.rn.bf16x2.f32 %pb_{g}_0, %s_{je}_1, %s_{je}_0;",
                    f"    cvt.rn.bf16x2.f32 %pb_{g}_1, %s_{je}_3, %s_{je}_2;",
                    f"    cvt.rn.bf16x2.f32 %pb_{g}_2, %s_{jo}_1, %s_{jo}_0;",
                    f"    cvt.rn.bf16x2.f32 %pb_{g}_3, %s_{jo}_3, %s_{jo}_2;",
                ]
            )
        # Single base pointer %rd_v0 at V_bf16[k_start + 2*tig, gid] (0 SMEM, 0 extra ptr regs!)
        lines.append("    ld.param.u64 %rd_v0, [p_v_bf16];")
        lines.append("    add.u32 %r_rsub, %r_k_start, %r_tig2;")
        if batched:
            lines.extend(
                [
                    "    mad.lo.u32 %r_tmp, %r_bh_kv, %r_TKV, %r_rsub;",
                    f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd * 2};",
                    "    add.u64 %rd_v0, %rd_v0, %rd_tmp;",
                ]
            )
        else:
            lines.extend(
                [
                    "    shl.b32 %r_vbf_rstride, %r_kv_rstride, 1;",
                    f"    mul.wide.u32 %rd_tmp, %r_hkv, {bd * 2};",
                    "    add.u64 %rd_v0, %rd_v0, %rd_tmp;",
                    "    mul.wide.u32 %rd_tmp, %r_rsub, %r_vbf_rstride;",
                    "    add.u64 %rd_v0, %rd_v0, %rd_tmp;",
                ]
            )
        lines.extend(
            [
                "    shl.b32 %r_tmp, %r_gid, 1;",
                "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                "    add.u64 %rd_v0, %rd_v0, %rd_tmp;",
            ]
        )
        row_stride_bf = bd * 2
        diag_loop_lbl = f"DIAG_LOOP_{stage_idx}_{tag}"
        lines.extend(
            [
                "    mov.u32 %r_c8, 0;",
                f"{diag_loop_lbl}:",
                # Select quad g in {0, 1, 2, 3} into (%ra0..%ra3) via 3-way selp tree
                "    and.b32 %r_tmp, %r_c8, 1;",
                "    setp.eq.u32 %p_vk0, %r_tmp, 0;",
                "    setp.lt.u32 %p_vk1, %r_c8, 2;",
                "    selp.b32 %ra0, %pb_0_0, %pb_1_0, %p_vk0;",
                "    selp.b32 %rb0, %pb_2_0, %pb_3_0, %p_vk0;",
                "    selp.b32 %ra0, %ra0, %rb0, %p_vk1;",
                "    selp.b32 %ra1, %pb_0_1, %pb_1_1, %p_vk0;",
                "    selp.b32 %rb0, %pb_2_1, %pb_3_1, %p_vk0;",
                "    selp.b32 %ra1, %ra1, %rb0, %p_vk1;",
                "    selp.b32 %ra2, %pb_0_2, %pb_1_2, %p_vk0;",
                "    selp.b32 %rb0, %pb_2_2, %pb_3_2, %p_vk0;",
                "    selp.b32 %ra2, %ra2, %rb0, %p_vk1;",
                "    selp.b32 %ra3, %pb_0_3, %pb_1_3, %p_vk0;",
                "    selp.b32 %rb0, %pb_2_3, %pb_3_3, %p_vk0;",
                "    selp.b32 %ra3, %ra3, %rb0, %p_vk1;",
                "    setp.lt.u32 %p_vk0, %r_rsub, %r_TKV;",
                "    add.u32 %r_kr, %r_rsub, 1;",
                "    setp.lt.u32 %p_vk1, %r_kr, %r_TKV;",
                "    add.u32 %r_kr, %r_rsub, 8;",
                "    setp.lt.u32 %p_vk8, %r_kr, %r_TKV;",
                "    add.u32 %r_kr, %r_rsub, 9;",
                "    setp.lt.u32 %p_vk9, %r_kr, %r_TKV;",
            ]
        )
        for n_i in range(n_out_tiles):
            col_off_bf = n_i * 16
            if batched:
                o0 = col_off_bf
                o1 = col_off_bf + row_stride_bf
                o8 = col_off_bf + 8 * row_stride_bf
                o9 = col_off_bf + 9 * row_stride_bf
                a0 = f"[%rd_v0+{o0}]" if o0 else "[%rd_v0]"
                lines.extend(
                    [
                        "    mov.b16 %h0, 0;",
                        "    mov.b16 %h1, 0;",
                        f"    @%p_vk0 ld.global.u16 %h0, {a0};",
                        f"    @%p_vk1 ld.global.u16 %h1, [%rd_v0+{o1}];",
                        "    mov.b32 %rb0, {%h0, %h1};",
                        "    mov.b16 %h0, 0;",
                        "    mov.b16 %h1, 0;",
                        f"    @%p_vk8 ld.global.u16 %h0, [%rd_v0+{o8}];",
                        f"    @%p_vk9 ld.global.u16 %h1, [%rd_v0+{o9}];",
                        "    mov.b32 %rb1, {%h0, %h1};",
                    ]
                )
            else:
                a0 = f"[%rd_v0+{col_off_bf}]" if col_off_bf else "[%rd_v0]"
                a_s = f"[%rd_src+{col_off_bf}]" if col_off_bf else "[%rd_src]"
                lines.extend(
                    [
                        "    mov.b16 %h0, 0;",
                        "    mov.b16 %h1, 0;",
                        f"    @%p_vk0 ld.global.u16 %h0, {a0};",
                        "    cvt.u64.u32 %rd_tmp, %r_vbf_rstride;",
                        "    add.u64 %rd_src, %rd_v0, %rd_tmp;",
                        f"    @%p_vk1 ld.global.u16 %h1, {a_s};",
                        "    mov.b32 %rb0, {%h0, %h1};",
                        "    mov.b16 %h0, 0;",
                        "    mov.b16 %h1, 0;",
                        "    shl.b32 %r_tmp, %r_vbf_rstride, 3;",
                        "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                        "    add.u64 %rd_src, %rd_v0, %rd_tmp;",
                        f"    @%p_vk8 ld.global.u16 %h0, {a_s};",
                        "    cvt.u64.u32 %rd_tmp, %r_vbf_rstride;",
                        "    add.u64 %rd_src, %rd_src, %rd_tmp;",
                        f"    @%p_vk9 ld.global.u16 %h1, {a_s};",
                        "    mov.b32 %rb1, {%h0, %h1};",
                    ]
                )
            lines.append(
                f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                f"{{%out_{n_i}_0, %out_{n_i}_1, %out_{n_i}_2, %out_{n_i}_3}}, "
                f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                f"{{%out_{n_i}_0, %out_{n_i}_1, %out_{n_i}_2, %out_{n_i}_3}};"
            )
        lines.append("    add.u32 %r_rsub, %r_rsub, 16;")
        if batched:
            lines.append(f"    add.u64 %rd_v0, %rd_v0, {16 * row_stride_bf};")
        else:
            lines.extend(
                [
                    "    shl.b32 %r_tmp, %r_vbf_rstride, 4;",
                    "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                    "    add.u64 %rd_v0, %rd_v0, %rd_tmp;",
                ]
            )
        lines.extend(
            [
                "    add.u32 %r_c8, %r_c8, 1;",
                "    setp.lt.u32 %p_vk0, %r_c8, 4;",
                f"    @%p_vk0 bra {diag_loop_lbl};",
                f"{done_pv_lbl}:",
            ]
        )

    return lines


def fp8_attn_sm12x_ptx(
    target: str = "sm_120a",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Emit pure-PTX 8.8 ``sm_120a``/``sm_121a`` FP8 (``E4M3``) warp-MMA attention forward kernel."""
    bd = int(head_dim)
    if bd not in (64, 128):
        raise EmitError("E-ATTN-VARIANT", f"fp8_attn_sm12x_ptx: head_dim={bd} not in (64, 128)", Where.here())
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError("E-ATTN-VARIANT", f"unsupported v_scale_granularity={v_scale_granularity!r}", Where.here())

    use_diag = bool(bf16_diagonal_band and causal)
    per_tile_vscale = (v_scale_granularity == "per_block") or use_diag
    n_out_tiles = bd // 8  # 16 for D=128, 8 for D=64
    k_slices = bd // 32  # 4 for D=128, 2 for D=64
    q_bytes = 64 * bd
    kv_bytes = 64 * bd
    row_shift = 7 if bd == 128 else 6  # log2(D)
    swz_mask = 7 if bd == 128 else 3   # chunks per row - 1 (8 chunks for D=128, 4 for D=64)
    trow_shift = 3 if bd == 128 else 2  # tid >> 3 (16 rows/pass) for D=128; tid >> 2 (32 rows/pass) for D=64
    q_row_offsets = (0, 16, 32, 48) if bd == 128 else (0, 32)

    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    tag_r = "_racy" if allow_racy else ""
    entry_name = f"sleek_fp8_attn_sm12x_{tag_c}_{tag_b}_d{bd}_{v_scale_granularity}{tag_d}{tag_r}"

    # Register declarations
    out_decl = ", ".join(f"%out_{n}_{c}" for n in range(n_out_tiles) for c in range(4))
    s_decl = ", ".join(f"%s_{j}_{c}" for j in range(8) for c in range(4))
    pv_decl = "%pv0, %pv1, %pv2, %pv3" if per_tile_vscale else ""
    pa_decl = ", ".join(f"%pa_{ks}_{i}" for ks in range(2) for i in range(4))

    # SSA SMEM pointer registers so sleek_ptx._forms tracks every stage cleanly
    smem_ssa_regs = [
        "%r_base_q", "%r_base_k0", "%r_base_v0", "%r_base_k1", "%r_base_v1",
        "%r_smem_swz_t0", "%r_smem_lin_t0", "%r_dq_init",
        "%r_dk_0_i0", "%r_dv_0_i0", "%r_dk_1_n1", "%r_dv_1_n1", "%r_dk_0_n0", "%r_dv_0_n0",
    ]
    for st, cid in ((0, "m0"), (1, "m1"), (0, "l0"), (1, "l1")):
        for ks in range(k_slices):
            smem_ssa_regs.append(f"%r_lq_{st}_{cid}_{ks}")
            smem_ssa_regs.append(f"%r_lk_{st}_{cid}_{ks}")
        for ks in range(2):
            for n_i in range(n_out_tiles):
                smem_ssa_regs.append(f"%r_lv_{st}_{cid}_{ks}_{n_i}")

    # Q initial cp.async.cg load
    q_load_lines: list[str] = ["    add.u32 %r_dq_init, %r_base_q, %r_smem_swz_t0;"]
    for r_off in q_row_offsets:
        smem_off = r_off * bd
        addr_q = f"[%r_dq_init+{smem_off}]" if smem_off else "[%r_dq_init]"
        q_load_lines.append(
            "    add.u32 %r_qr, %r_q_start, %r_trow;"
            if r_off == 0
            else f"    add.u32 %r_qr, %r_q_start, %r_trow;\n    add.u32 %r_qr, %r_qr, {r_off};"
        )
        q_load_lines.extend(
            [
                "    setp.lt.u32 %p_inb, %r_qr, %r_T;",
                "    selp.u32 %r_sz, 16, 0, %p_inb;",
                "    min.u32 %r_qr_s, %r_qr, %r_t_last;",
                f"    mul.wide.u32 %rd_tmp, %r_qr_s, {bd};" if batched else "    mul.wide.u32 %rd_tmp, %r_qr_s, %r_q_rstride;",
                "    add.u64 %rd_src, %rd_Q_head, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_tc_bytes;",
                f"    cp.async.cg.shared.global {addr_q}, [%rd_src], 16, %r_sz;",
            ]
        )
    q_load_lines.append("    cp.async.commit_group;")

    # Stage load & compute blocks
    load_s0_init = "\n".join(_emit_cp_async_kv_stage(0, "%r_kb", head_dim=bd, batched=batched, tag="i0"))
    load_s1_next = "\n".join(_emit_cp_async_kv_stage(1, "%r_kb_next", head_dim=bd, batched=batched, tag="n1"))
    load_s0_next = "\n".join(_emit_cp_async_kv_stage(0, "%r_kb_next", head_dim=bd, batched=batched, tag="n0"))

    comp_kw = dict(
        head_dim=bd,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        use_diag=use_diag,
        per_tile_vscale=per_tile_vscale,
    )
    comp_s0 = "\n".join(_emit_tile_compute(0, "%r_kb", tag="m0", **comp_kw))
    comp_s1 = "\n".join(_emit_tile_compute(1, "%r_kb", tag="m1", **comp_kw))
    comp_s0_last = "\n".join(_emit_tile_compute(0, "%r_kb", tag="l0", **comp_kw))
    comp_s1_last = "\n".join(_emit_tile_compute(1, "%r_kb", tag="l1", **comp_kw))

    bar_after_wait = "" if allow_racy else "    bar.sync 0;"
    bar_before_refill = "" if allow_racy else "    bar.sync 0;"

    zero_out = "\n".join(f"    mov.f32 %out_{n}_{c}, 0f00000000;" for n in range(n_out_tiles) for c in range(4))

    # Head base pointers for Q, K, V (O, LSE, row0, row1 computed late in epilogue to cut live regs!)
    row_recompute = [
        "    mov.u32 %r_q_tile, %ctaid.x;",
        "    shl.b32 %r_q_start, %r_q_tile, 6;",
        "    shl.b32 %r_tmp, %r_warp, 4;",
        "    add.u32 %r_row0, %r_q_start, %r_tmp;",
        "    add.u32 %r_row0, %r_row0, %r_gid;",
        "    add.u32 %r_row1, %r_row0, 8;",
    ]
    if batched:
        head_ptr_lines = [
            "    mul.lo.u32 %r_tmp, %r_bh_q, %r_T;",
            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd};",
            "    add.u64 %rd_Q_head, %rd_Q, %rd_tmp;",
            "    mul.lo.u32 %r_tmp, %r_bh_kv, %r_TKV;",
            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd};",
            "    add.u64 %rd_K_head, %rd_K, %rd_tmp;",
            "    add.u64 %rd_V_head, %rd_V, %rd_tmp;",
        ]
        out_row_ptr_lines = [
            *row_recompute,
            "    ld.param.u64 %rd_O, [p_o];",
            "    ld.param.u64 %rd_LSE, [p_lse];",
            "    mov.u32 %r_hq, %ctaid.y;",
            "    mov.u32 %r_b, %ctaid.z;",
            "    ld.param.u32 %r_Hq, [p_Hq];",
            "    mad.lo.u32 %r_bh_q, %r_b, %r_Hq, %r_hq;",
            "    mul.lo.u32 %r_tmp, %r_bh_q, %r_T;",
            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd * 2};",
            "    add.u64 %rd_O_head, %rd_O, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
            "    add.u64 %rd_LSE_head, %rd_LSE, %rd_tmp;",
            f"    mul.wide.u32 %rd_tmp, %r_row0, {bd * 2};",
            "    add.u64 %rd_o0, %rd_O_head, %rd_tmp;",
            "    shl.b32 %r_tmp, %r_tig2, 1;",
            "    cvt.u64.u32 %rd_tmp, %r_tmp;",
            "    add.u64 %rd_o0, %rd_o0, %rd_tmp;",
            f"    mul.wide.u32 %rd_tmp, %r_row1, {bd * 2};",
            "    add.u64 %rd_o1, %rd_O_head, %rd_tmp;",
            "    cvt.u64.u32 %rd_tmp, %r_tmp;",
            "    add.u64 %rd_o1, %rd_o1, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_row0, 4;",
            "    add.u64 %rd_lse0, %rd_LSE_head, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_row1, 4;",
            "    add.u64 %rd_lse1, %rd_LSE_head, %rd_tmp;",
        ]
    else:
        head_ptr_lines = [
            f"    mul.lo.u32 %r_q_rstride, %r_Hq, {bd};",
            f"    mul.lo.u32 %r_kv_rstride, %r_Hkv, {bd};",
            f"    mul.wide.u32 %rd_tmp, %r_hq, {bd};",
            "    add.u64 %rd_Q_head, %rd_Q, %rd_tmp;",
            f"    mul.wide.u32 %rd_tmp, %r_hkv, {bd};",
            "    add.u64 %rd_K_head, %rd_K, %rd_tmp;",
            "    add.u64 %rd_V_head, %rd_V, %rd_tmp;",
        ]
        out_row_ptr_lines = [
            *row_recompute,
            "    ld.param.u64 %rd_O, [p_o];",
            "    ld.param.u64 %rd_LSE, [p_lse];",
            "    mov.u32 %r_hq, %ctaid.y;",
            "    ld.param.u32 %r_Hq, [p_Hq];",
            f"    mul.lo.u32 %r_q_rstride, %r_Hq, {bd};",
            f"    mul.wide.u32 %rd_tmp, %r_hq, {bd * 2};",
            "    add.u64 %rd_O_head, %rd_O, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_hq, 4;",
            "    add.u64 %rd_LSE_head, %rd_LSE, %rd_tmp;",
            "    shl.b32 %r_tmp, %r_q_rstride, 1;",
            "    mul.wide.u32 %rd_tmp, %r_row0, %r_tmp;",
            "    add.u64 %rd_o0, %rd_O_head, %rd_tmp;",
            "    shl.b32 %r_off_tmp, %r_tig2, 1;",
            "    cvt.u64.u32 %rd_tmp, %r_off_tmp;",
            "    add.u64 %rd_o0, %rd_o0, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_row1, %r_tmp;",
            "    add.u64 %rd_o1, %rd_O_head, %rd_tmp;",
            "    cvt.u64.u32 %rd_tmp, %r_off_tmp;",
            "    add.u64 %rd_o1, %rd_o1, %rd_tmp;",
            "    mul.lo.u32 %r_tmp, %r_Hq, 4;",
            "    mul.wide.u32 %rd_tmp, %r_row0, %r_tmp;",
            "    add.u64 %rd_lse0, %rd_LSE_head, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_row1, %r_tmp;",
            "    add.u64 %rd_lse1, %rd_LSE_head, %rd_tmp;",
        ]

    # Causal vs bidirectional n_it
    if causal:
        nit_lines = [
            "    add.u32 %r_q_end, %r_q_start, 63;",
            "    min.u32 %r_q_end, %r_q_end, %r_t_last;",
            "    add.s32 %s_max_qpos, %r_q_end, %s_q_off;",
            "    setp.lt.s32 %p_empty_tile, %s_max_qpos, 0;",
            "    setp.eq.u32 %p_tkv0, %r_TKV, 0;",
            "    or.pred %p_empty_tile, %p_empty_tile, %p_tkv0;",
            "    mov.u32 %r_n_it, 0;",
            "    @%p_empty_tile bra GOT_NIT;",
            "    add.u32 %r_tmp, %s_max_qpos, 64;",
            "    shr.u32 %r_tmp, %r_tmp, 6;",
            "    min.u32 %r_n_it, %r_n_kv_blk, %r_tmp;",
            "GOT_NIT:",
        ]
    else:
        nit_lines = [
            "    mov.u32 %r_n_it, %r_n_kv_blk;",
        ]

    # Epilogue normalization & BF16x2 stores
    epi_lines: list[str] = [
        "    setp.gt.f32 %p_d0_pos, %f_d0, 0f00000000;",
        "    selp.f32 %f_sd0, %f_d0, 0f3F800000, %p_d0_pos;",
        "    div.rn.f32 %f_inv0, 0f3F800000, %f_sd0;",
        "    selp.f32 %f_inv0, %f_inv0, 0f00000000, %p_d0_pos;",
        "    setp.gt.f32 %p_d1_pos, %f_d1, 0f00000000;",
        "    selp.f32 %f_sd1, %f_d1, 0f3F800000, %p_d1_pos;",
        "    div.rn.f32 %f_inv1, 0f3F800000, %f_sd1;",
        "    selp.f32 %f_inv1, %f_inv1, 0f00000000, %p_d1_pos;",
    ]
    if not per_tile_vscale and v_scale_granularity in ("per_head", "per_tensor"):
        epi_lines.extend(
            [
                "    mul.f32 %f_inv0, %f_inv0, %f_vsc_head;",
                "    mul.f32 %f_inv1, %f_inv1, %f_vsc_head;",
            ]
        )
    for n_i in range(n_out_tiles):
        off_b = n_i * 16
        a0 = f"[%rd_o0+{off_b}]" if off_b else "[%rd_o0]"
        a1 = f"[%rd_o1+{off_b}]" if off_b else "[%rd_o1]"
        if not per_tile_vscale and v_scale_granularity == "per_channel":
            epi_lines.extend(
                [
                    "    mov.f32 %f_vs0, %f_vsc_scalar;",
                    "    mov.f32 %f_vs1, %f_vsc_scalar;",
                    "    setp.ne.u64 %p_has_vs, %rd_vs_row, 0;",
                    f"    @!%p_has_vs bra EPI_VS_{n_i};",
                    f"    add.u32 %r_tmp, %r_tig2, {n_i * 8};",
                    "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
                    "    add.u64 %rd_tmp, %rd_vs_row, %rd_tmp;",
                    "    ld.global.v2.f32 {%f_vs0, %f_vs1}, [%rd_tmp];",
                    f"EPI_VS_{n_i}:",
                    "    mul.f32 %f_x, %f_inv0, %f_vs0;",
                    f"    mul.f32 %out_{n_i}_0, %out_{n_i}_0, %f_x;",
                    "    mul.f32 %f_x, %f_inv0, %f_vs1;",
                    f"    mul.f32 %out_{n_i}_1, %out_{n_i}_1, %f_x;",
                    "    mul.f32 %f_x, %f_inv1, %f_vs0;",
                    f"    mul.f32 %out_{n_i}_2, %out_{n_i}_2, %f_x;",
                    "    mul.f32 %f_x, %f_inv1, %f_vs1;",
                    f"    mul.f32 %out_{n_i}_3, %out_{n_i}_3, %f_x;",
                ]
            )
        else:
            epi_lines.extend(
                [
                    f"    mul.f32 %out_{n_i}_0, %out_{n_i}_0, %f_inv0;",
                    f"    mul.f32 %out_{n_i}_1, %out_{n_i}_1, %f_inv0;",
                    f"    mul.f32 %out_{n_i}_2, %out_{n_i}_2, %f_inv1;",
                    f"    mul.f32 %out_{n_i}_3, %out_{n_i}_3, %f_inv1;",
                ]
            )
        epi_lines.extend(
            [
                f"    cvt.rn.bf16x2.f32 %r_pk, %out_{n_i}_1, %out_{n_i}_0;",
                f"    @!%p_q0_oob st.global.b32 {a0}, %r_pk;",
                f"    cvt.rn.bf16x2.f32 %r_pk, %out_{n_i}_3, %out_{n_i}_2;",
                f"    @!%p_q1_oob st.global.b32 {a1}, %r_pk;",
            ]
        )

    # Empty-tile zero store
    empty_lines: list[str] = ["    mov.b32 %r_pk, 0;"]
    for n_i in range(n_out_tiles):
        off_b = n_i * 16
        a0 = f"[%rd_o0+{off_b}]" if off_b else "[%rd_o0]"
        a1 = f"[%rd_o1+{off_b}]" if off_b else "[%rd_o1]"
        empty_lines.append(f"    @!%p_q0_oob st.global.b32 {a0}, %r_pk;")
        empty_lines.append(f"    @!%p_q1_oob st.global.b32 {a1}, %r_pk;")

    vdiag_smem_decl = ""
    vdiag_base_init = ""
    pv_reg_decl = f"    .reg .f32 {pv_decl};" if per_tile_vscale else ""
    pb_reg_decl = (
        "    .reg .b32 " + ", ".join(f"%pb_{g}_{i}" for g in range(4) for i in range(4)) + ";"
        if use_diag
        else ""
    )
    vk_pred_decl = "    .reg .pred %p_vk0, %p_vk1, %p_vk8, %p_vk9;" if use_diag else ""
    vk_ptr_decl = "    .reg .u64 %rd_v0;" if use_diag else ""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_o,
    .param .u64 p_lse,
    .param .u64 p_q_scale,
    .param .u64 p_k_scale,
    .param .u64 p_v_scale,
    .param .u64 p_v_bf16,
    .param .u32 p_T,
    .param .u32 p_TKV,
    .param .u32 p_Hq,
    .param .u32 p_Hkv,
    .param .u32 p_gqa_group,
    .param .s32 p_q_offset,
    .param .f32 p_sm_scale,
    .param .f32 p_v_scale_scalar,
    .param .u32 p_qs_bs,
    .param .u32 p_qs_hs,
    .param .u32 p_ks_bs,
    .param .u32 p_ks_hs,
    .param .u32 p_vs_bs,
    .param .u32 p_vs_hs
)
.maxntid 128, 1, 1
.minnctapersm 2
{{
    .shared .align 16 .b8 sQ[{q_bytes}];
    .shared .align 16 .b8 sK0[{kv_bytes}];
    .shared .align 16 .b8 sV0[{kv_bytes}];
    .shared .align 16 .b8 sK1[{kv_bytes}];
    .shared .align 16 .b8 sV1[{kv_bytes}];
{vdiag_smem_decl}

    .reg .pred %p_inb, %p_empty_tile, %p_tkv0, %p_nit0, %p_has_next, %p_q0_oob, %p_q1_oob;
    .reg .pred %p_koob, %p_cm, %p_msk, %p_m_e, %p_mn_e, %p_noa, %p_tig_lt2, %p_tig0;
    .reg .pred %p_has_qs, %p_has_ks, %p_has_vs, %p_d0_pos, %p_d1_pos, %p_lse_ok, %p_diag;
{vk_pred_decl}
    .reg .b16 %h0, %h1;
    .reg .s32 %s_q_off, %s_max_qpos, %s_qpos0, %s_qpos1, %s_q_start_pos, %s_kend;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_gid, %r_tig, %r_tig2;
    .reg .u32 %r_q_tile, %r_hq, %r_b, %r_hkv, %r_bh_q, %r_bh_kv;
    .reg .u32 %r_T, %r_TKV, %r_Hq, %r_Hkv, %r_gqa, %r_t_last, %r_tkv_last;
    .reg .u32 %r_q_rstride, %r_kv_rstride, %r_vbf_rstride;
    .reg .u32 %r_q_start, %r_q_end, %r_row0, %r_row1, %r_n_kv_blk, %r_n_it;
    .reg .u32 %r_trow, %r_tchunk, %r_tc_bytes, %r_swz, %r_qr, %r_qr_s, %r_kr, %r_kr_s, %r_sz;
    .reg .u32 %r_row_q_off, %r_swz_q, %r_row_k_off, %r_swz_k, %r_sv_lane_off;
    .reg .u32 %r_qsrc0, %r_qsrc1, %r_qprmt, %r_kb, %r_kb_next, %r_kbase, %r_k_start, %r_kj;
    .reg .u32 %r_off_tmp, %r_tmp, %r_rsub, %r_c8;
    .reg .u32 %r_qs_bs, %r_qs_hs, %r_ks_bs, %r_ks_hs, %r_vs_bs, %r_vs_hs;
    .reg .u32 {", ".join(smem_ssa_regs)};
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1, %rb2, %rb3;
    .reg .b32 %r_pk, %r_qa, %r_qb, %r_b0, %r_b1, %r_b2, %r_b3, %r_lo, %r_hi;
    .reg .b32 {pa_decl};
{pb_reg_decl}
    .reg .u64 %rd_Q, %rd_K, %rd_V, %rd_O, %rd_LSE, %rd_qs, %rd_ks, %rd_vs;
    .reg .u64 %rd_Q_head, %rd_K_head, %rd_V_head, %rd_O_head, %rd_LSE_head, %rd_VBF_head;
{vk_ptr_decl}
    .reg .u64 %rd_o0, %rd_o1, %rd_lse0, %rd_lse1, %rd_vs_row, %rd_tc_bytes, %rd_src, %rd_tmp;
    .reg .f32 %f_sm_scale, %f_vsc_scalar, %f_qs, %f_ks, %f_l2scale, %f_vsc_head, %f_vsc_blk, %f_vs0, %f_vs1;
    .reg .f32 %f_m0, %f_m1, %f_d0, %f_d1, %f_mb0, %f_mb1, %f_mn0, %f_mn1, %f_dm, %f_a0, %f_a1;
    .reg .f32 %f_db0, %f_db1, %f_sh, %f_x, %f_sd0, %f_sd1, %f_inv0, %f_inv1, %f_lse;
    .reg .f32 {out_decl};
    .reg .f32 {s_decl};
{pv_reg_decl}

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;
    shl.b32 %r_tig2, %r_tig, 1;

    mov.u32 %r_q_tile, %ctaid.x;
    mov.u32 %r_hq, %ctaid.y;
    mov.u32 %r_b, %ctaid.z;

    ld.param.u64 %rd_Q, [p_q];
    ld.param.u64 %rd_K, [p_k];
    ld.param.u64 %rd_V, [p_v];
    ld.param.u64 %rd_qs, [p_q_scale];
    ld.param.u64 %rd_ks, [p_k_scale];
    ld.param.u64 %rd_vs, [p_v_scale];
    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_TKV, [p_TKV];
    ld.param.u32 %r_Hq, [p_Hq];
    ld.param.u32 %r_Hkv, [p_Hkv];
    ld.param.u32 %r_gqa, [p_gqa_group];
    ld.param.s32 %s_q_off, [p_q_offset];
    ld.param.f32 %f_sm_scale, [p_sm_scale];
    ld.param.f32 %f_vsc_scalar, [p_v_scale_scalar];
    ld.param.u32 %r_qs_bs, [p_qs_bs];
    ld.param.u32 %r_qs_hs, [p_qs_hs];
    ld.param.u32 %r_ks_bs, [p_ks_bs];
    ld.param.u32 %r_ks_hs, [p_ks_hs];
    ld.param.u32 %r_vs_bs, [p_vs_bs];
    ld.param.u32 %r_vs_hs, [p_vs_hs];

    div.u32 %r_hkv, %r_hq, %r_gqa;
    mad.lo.u32 %r_bh_q, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_bh_kv, %r_b, %r_Hkv, %r_hkv;
    shl.b32 %r_q_start, %r_q_tile, 6;
    add.s32 %s_q_start_pos, %r_q_start, %s_q_off;

    // This thread's two M rows in the 64-row Q tile
    shl.b32 %r_tmp, %r_warp, 4;
    add.u32 %r_row0, %r_q_start, %r_tmp;
    add.u32 %r_row0, %r_row0, %r_gid;
    add.u32 %r_row1, %r_row0, 8;
    setp.ge.u32 %p_q0_oob, %r_row0, %r_T;
    setp.ge.u32 %p_q1_oob, %r_row1, %r_T;
    add.s32 %s_qpos0, %r_row0, %s_q_off;
    add.s32 %s_qpos1, %r_row1, %s_q_off;

    max.u32 %r_tmp, %r_T, 1;
    sub.u32 %r_t_last, %r_tmp, 1;
    max.u32 %r_tmp, %r_TKV, 1;
    sub.u32 %r_tkv_last, %r_tmp, 1;

{chr(10).join(head_ptr_lines)}

    add.u32 %r_n_kv_blk, %r_TKV, 63;
    shr.u32 %r_n_kv_blk, %r_n_kv_blk, 6;
{chr(10).join(nit_lines)}
    setp.eq.u32 %p_nit0, %r_n_it, 0;
    @%p_nit0 bra HANDLE_EMPTY;

    // Load per-head / broadcast q_scale, k_scale, v_scale
    mov.f32 %f_qs, 0f3F800000;
    setp.ne.u64 %p_has_qs, %rd_qs, 0;
    @!%p_has_qs bra GOT_QS;
    mul.lo.u32 %r_tmp, %r_b, %r_qs_bs;
    mad.lo.u32 %r_tmp, %r_hq, %r_qs_hs, %r_tmp;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_tmp, %rd_qs, %rd_tmp;
    ld.global.f32 %f_qs, [%rd_tmp];
GOT_QS:
    mov.f32 %f_ks, 0f3F800000;
    setp.ne.u64 %p_has_ks, %rd_ks, 0;
    @!%p_has_ks bra GOT_KS;
    mul.lo.u32 %r_tmp, %r_b, %r_ks_bs;
    mad.lo.u32 %r_tmp, %r_hkv, %r_ks_hs, %r_tmp;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_tmp, %rd_ks, %rd_tmp;
    ld.global.f32 %f_ks, [%rd_tmp];
GOT_KS:
    mul.f32 %f_l2scale, %f_sm_scale, %f_qs;
    mul.f32 %f_l2scale, %f_l2scale, %f_ks;
    mul.f32 %f_l2scale, %f_l2scale, {_LOG2E_HEX};

    mov.f32 %f_vsc_head, %f_vsc_scalar;
    mov.u64 %rd_vs_row, 0;
    setp.ne.u64 %p_has_vs, %rd_vs, 0;
    @!%p_has_vs bra GOT_VS_INIT;
    {"mul.lo.u32 %r_tmp, %r_b, %r_vs_bs; mad.lo.u32 %r_tmp, %r_hkv, %r_vs_hs, %r_tmp; mul.wide.u32 %rd_tmp, %r_tmp, 4; add.u64 %rd_vs_row, %rd_vs, %rd_tmp;" if v_scale_granularity in ("per_channel", "per_block") else ("mul.lo.u32 %r_tmp, %r_b, %r_vs_bs; mad.lo.u32 %r_tmp, %r_hkv, %r_vs_hs, %r_tmp; mul.wide.u32 %rd_tmp, %r_tmp, 4; add.u64 %rd_tmp, %rd_vs, %rd_tmp; ld.global.f32 %f_vsc_head, [%rd_tmp];" if v_scale_granularity == "per_head" else "ld.global.f32 %f_vsc_head, [%rd_vs];")}
GOT_VS_INIT:

    // Precompute SMEM bases & XOR-swizzled offsets (rows +16/+32/+48 preserve row & swz_mask!)
    mov.u32 %r_base_q, sQ;
    mov.u32 %r_base_k0, sK0;
    mov.u32 %r_base_v0, sV0;
    mov.u32 %r_base_k1, sK1;
    mov.u32 %r_base_v1, sV1;
{vdiag_base_init}

    shr.u32 %r_trow, %r_tid, {trow_shift};
    and.b32 %r_tchunk, %r_tid, {swz_mask};
    shl.b32 %r_tc_bytes, %r_tchunk, 4;
    cvt.u64.u32 %rd_tc_bytes, %r_tc_bytes;
    and.b32 %r_swz, %r_trow, {swz_mask};
    xor.b32 %r_swz, %r_tchunk, %r_swz;
    shl.b32 %r_swz, %r_swz, 4;
    shl.b32 %r_tmp, %r_trow, {row_shift};
    add.u32 %r_smem_swz_t0, %r_tmp, %r_swz;
    add.u32 %r_smem_lin_t0, %r_tmp, %r_tc_bytes;

    // Load Q once + prefetch KV stage 0 (kb = 0)
{chr(10).join(q_load_lines)}
    mov.u32 %r_kb, 0;
{load_s0_init}

    // Initialize online softmax state & output accumulator
    mov.f32 %f_m0, {_NEG_INF_HEX};
    mov.f32 %f_m1, {_NEG_INF_HEX};
    mov.f32 %f_d0, 0f00000000;
    mov.f32 %f_d1, 0f00000000;
{zero_out}

    // 2-stage double-buffered KV mainloop
LOOP_S0:
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_n_it;
    @!%p_has_next bra LAST_S0;

    // Prefetch KV stage 1 while computing stage 0
{load_s1_next}
    cp.async.wait_group 1;
{bar_after_wait}
{comp_s0}
{bar_before_refill}

    mov.u32 %r_kb, %r_kb_next;
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_n_it;
    @!%p_has_next bra LAST_S1;

    // Prefetch KV stage 0 while computing stage 1
{load_s0_next}
    cp.async.wait_group 1;
{bar_after_wait}
{comp_s1}
{bar_before_refill}

    mov.u32 %r_kb, %r_kb_next;
    bra LOOP_S0;

LAST_S0:
    cp.async.wait_group 0;
{bar_after_wait}
{comp_s0_last}
    bra EPILOGUE;

LAST_S1:
    cp.async.wait_group 0;
{bar_after_wait}
{comp_s1_last}

EPILOGUE:
{chr(10).join(out_row_ptr_lines)}
{chr(10).join(epi_lines)}
    setp.eq.u32 %p_tig0, %r_tig, 0;
    setp.ne.u64 %p_lse_ok, %rd_LSE, 0;
    and.pred %p_lse_ok, %p_lse_ok, %p_tig0;
    @!%p_lse_ok bra EXIT;

    lg2.approx.ftz.f32 %f_lse, %f_sd0;
    add.f32 %f_lse, %f_m0, %f_lse;
    sub.f32 %f_lse, %f_lse, {_P_BIAS_HEX};
    mul.f32 %f_lse, %f_lse, {_LN2_HEX};
    selp.f32 %f_lse, %f_lse, {_NEG_INF_HEX}, %p_d0_pos;
    @!%p_q0_oob st.global.f32 [%rd_lse0], %f_lse;

    lg2.approx.ftz.f32 %f_lse, %f_sd1;
    add.f32 %f_lse, %f_m1, %f_lse;
    sub.f32 %f_lse, %f_lse, {_P_BIAS_HEX};
    mul.f32 %f_lse, %f_lse, {_LN2_HEX};
    selp.f32 %f_lse, %f_lse, {_NEG_INF_HEX}, %p_d1_pos;
    @!%p_q1_oob st.global.f32 [%rd_lse1], %f_lse;
    bra EXIT;

HANDLE_EMPTY:
{chr(10).join(out_row_ptr_lines)}
{chr(10).join(empty_lines)}
    setp.eq.u32 %p_tig0, %r_tig, 0;
    setp.ne.u64 %p_lse_ok, %rd_LSE, 0;
    and.pred %p_lse_ok, %p_lse_ok, %p_tig0;
    @!%p_lse_ok bra EXIT;
    mov.f32 %f_lse, {_NEG_INF_HEX};
    @!%p_q0_oob st.global.f32 [%rd_lse0], %f_lse;
    @!%p_q1_oob st.global.f32 [%rd_lse1], %f_lse;
EXIT:
    ret;
}}
"""
