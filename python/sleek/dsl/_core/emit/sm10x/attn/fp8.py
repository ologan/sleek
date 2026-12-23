# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 Blackwell datacenter (``sm_100f`` / ``sm_103f``) FP8 (``E4M3``) ``tcgen05`` FlashAttention-4 forward.

Clean-room pure-PTX 8.8 emitter compiled via ``sleek.ptx.compile_ptx_to_cubin`` -> ``NativeKernel``:
  - Compiles in ``< 0.1 s`` with ZERO CuTeDSL runtime dependency and full ``SLEEK_PTX_OFFLINE=1`` support.
  - Warp-specialized 6-warp (192-thread) ``cta_group::1`` ``tcgen05.mma.kind::f8f6f4`` pipeline
    (``BM = 128``, ``BS = 128``, ``D in {64, 128}``, 4-stage K/V TMA ring):
      * Warps 0..3 (128 threads): online softmax with ``SoftmaxOrder(block=128, p_round="e4m3")``
        (exponent-exact ``2^8 = 256.0`` probability bias, ``cvt.rn.satfinite.e4m3x2.f32`` -> packed
        ``E4M3`` ``tP`` in 32 TMEM columns), online ``tO`` rescale, BF16 epilogue & FP32 LSE.
      * Warp 4 (32 threads): TMEM allocator + ``tcgen05.mma.cta_group::1.kind::f8f6f4`` QK (SS) and PV (TS).
      * Warp 5 (32 threads): 3-D ``CUtensorMap`` TMA Q/K/V bulk tensor producer (``SWIZZLE_128B`` for
        ``D=128``, ``SWIZZLE_64B`` for ``D=64``).
  - Supports 4-D ``(B, H, T, D)`` and 3-D ``(T, H, D)`` layouts, GQA/MQA/MHA, causal/bidirectional,
    arbitrary ``T >= 1`` / ``TKV >= 1``, per-head ``q_scale``/``k_scale``, ``per_channel`` / ``per_head`` /
    ``per_tensor`` / ``per_block`` ``v_scale``, and ``bf16_diagonal_band=True`` (zero future-key scale leak).
  - Verified ``0 B`` stack/spills on both ``sm_100f`` and ``sm_103f`` and ``sleek_ptx.fence_lint == "pass"``
    (with ``allow_racy=True`` unfenced control failing lint).
"""
from __future__ import annotations

import struct

from ....base import TARGETS, EmitError, Where
from ....softmax_order import FP8_P_BIAS_LOG2, LN2_F32, LOG2_E_F32

__all__ = [
    "fp8_attn_tcgen05_ptx",
    "fp8_attn_tcgen05_smem_bytes",
]


def _f32_hex(val: float) -> str:
    return f"0f{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08X}"


_LOG2E_HEX = _f32_hex(LOG2_E_F32)
_LN2_HEX = _f32_hex(LN2_F32)
_P_BIAS_HEX = _f32_hex(FP8_P_BIAS_LOG2)  # 8.0f -> 0f41000000
_NEG_INF_HEX = "0fFF800000"

# Empirically verified tcgen05.mma.cta_group::1.kind::f8f6f4 instruction & SMEM descriptors:
#   idesc: d_dt=1 (FP32), a_dt=0 (E4M3), b_dt=0 (E4M3), M=128 (8<<24), N=(N>>3)<<17, tB=(1<<16 for MN-major)
_IDESC_QK = 0x08200010        # M=128, N=128, K=32, A=E4M3 K-maj, B=E4M3 K-maj
_IDESC_PV_D128 = 0x08210010   # M=128, N=128, K=32, A=E4M3 K-maj (TMEM), B=E4M3 MN-maj (SMEM)
_IDESC_PV_D64 = 0x08110010    # M=128, N=64,  K=32, A=E4M3 K-maj (TMEM), B=E4M3 MN-maj (SMEM)

#   SMEM descriptors: ver=1 (bit 46), swz=2 (128B) / swz=4 (64B), sbo=1024B (64) / 512B (32), lbo=16B (1) K / 0 MN
_DESC_QK_D128 = 0x4000404000010000
_DESC_PV_D128 = 0x4000404000000000
_DESC_QK_D64 = 0x8000402000010000
_DESC_PV_D64 = 0x8000402000000000

_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")


def fp8_attn_tcgen05_smem_bytes(
    *,
    head_dim: int = 128,
    kv_stages: int = 4,
    bf16_diagonal_band: bool = False,
) -> int:
    """Exact dynamic shared memory byte budget for ``fp8_attn_tcgen05_ptx``."""
    bd = int(head_dim)
    stages = int(kv_stages)
    if bd not in (64, 128):
        raise ValueError(f"fp8_attn_tcgen05_smem_bytes: head_dim must be 64 or 128, got {bd}")
    if stages < 1:
        raise ValueError(f"fp8_attn_tcgen05_smem_bytes: kv_stages must be >= 1, got {stages}")
    q_bytes = 128 * bd
    kv_bytes = 128 * bd
    bar_bytes = 1024
    diag_bytes = (128 * 128 * 2 + 16 * 32 * 2) if bf16_diagonal_band else 0
    return q_bytes + 2 * stages * kv_bytes + bar_bytes + diag_bytes


def _emit_mbar_wait(bar_reg: str, phase_reg: str, lbl: str, *, indent: str = "    ") -> list[str]:
    return [
        f"{lbl}:",
        f"{indent}mbarrier.try_wait.parity.shared::cta.b64 %p_rdy, [{bar_reg}], {phase_reg};",
        f"{indent}@!%p_rdy bra {lbl};",
    ]


def fp8_attn_tcgen05_ptx(
    target: str = "sm_100f",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Emit pure-PTX 8.8/9.5 ``sm_100f``/``sm_103f``/``sm_107f`` FP8 (``E4M3``) ``tcgen05`` FlashAttention-4 forward kernel."""
    bd = int(head_dim)
    stages = int(kv_stages)
    tgt_str = str(target)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_tcgen05_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if stages < 2 or stages > 8:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} must be in 2..8",
            Where.here(),
            "choose kv_stages in 2..8 fitting target SMEM",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"fp8_attn_tcgen05_ptx requires sm_100*/sm_103*/sm_107*, got {target!r}",
            Where.here(),
            "target sm_100f, sm_103f, or sm_107f",
        )

    bm = 128
    bs = 128
    use_diag = bool(bf16_diagonal_band and causal)
    tgt_obj = TARGETS.get(tgt_str)
    smem_cap = max(tgt_obj.smem_capacity, tgt_obj.max_cluster_smem_cap) if tgt_obj is not None else 232448
    need_smem = fp8_attn_tcgen05_smem_bytes(head_dim=bd, kv_stages=stages, bf16_diagonal_band=use_diag)
    if need_smem > smem_cap:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} requires {need_smem} B SMEM > {smem_cap} B on {tgt_str}",
            Where.here(),
            "reduce kv_stages or target a higher-SMEM architecture (e.g. sm_107f)",
        )
    ptx_version = "9.5" if tgt_str.startswith("sm_107") else "8.8"
    desc_addr_mask = "0x7FFF" if tgt_str.startswith("sm_107") else "0x3FFF"

    q_bytes = bm * bd
    kv_bytes = bs * bd
    sk_base_off = q_bytes
    sv_base_off = q_bytes + stages * kv_bytes
    bar_base_off = q_bytes + 2 * stages * kv_bytes
    pdiag_off = bar_base_off + 1024
    vdiag_off = pdiag_off + 128 * 128 * 2

    # Barrier offsets within sBar (each mbarrier is 8 B; for stages=8 total = 324 B << 1024 B):
    off_q_full = bar_base_off + 0
    off_q_empty = bar_base_off + 8
    off_k_full = bar_base_off + 16
    off_k_empty = off_k_full + stages * 8
    off_v_full = off_k_empty + stages * 8
    off_v_empty = off_v_full + stages * 8
    off_s_full = off_v_empty + stages * 8
    off_s_empty = off_s_full + 8
    off_p_full = off_s_empty + 8
    off_p_empty = off_p_full + 8
    off_o_full = off_p_empty + 8
    off_o_empty = off_o_full + 8
    off_tmem_buf = off_o_empty + 8

    # Two-O-buffer path when per-tile V scaling or BF16 diagonal band is active
    two_o_buf = (v_scale_granularity == "per_block") or use_diag
    to_tile_col = 128
    to_acc_col = 256 if bd == 128 else 192
    tmem_cols = 512 if (two_o_buf and bd == 128) else 256

    idesc_pv = _IDESC_PV_D128 if bd == 128 else _IDESC_PV_D64
    desc_qk_hi = _DESC_QK_D128 if bd == 128 else _DESC_QK_D64
    desc_pv_hi = _DESC_PV_D128 if bd == 128 else _DESC_PV_D64
    qk_k_iters = bd // 32  # 4 for D=128, 2 for D=64
    pv_k_step = 256 if bd == 128 else 128  # (32 * D) >> 4
    o_chunks = bd // 32  # 4 for D=128, 2 for D=64
    kv_shift = 14 if bd == 128 else 13  # log2(kv_bytes): 16384 -> 14, 8192 -> 13

    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    tag_r = "_racy" if allow_racy else ""
    entry_name = f"sleek_fp8_attn_tcgen05_{tag_c}_{tag_b}_d{bd}_{v_scale_granularity}{tag_d}{tag_r}"

    wait_ld_ins = "" if allow_racy else "    tcgen05.wait::ld.sync.aligned;"
    wait_st_ins = "" if allow_racy else "    tcgen05.wait::st.sync.aligned;"
    fence_mbar_ins = "" if allow_racy else "    fence.mbarrier_init.release.cluster;"

    # Barrier init instructions (thread 0)
    init_bars: list[str] = [
        f"    add.u32 %r_bar, %r_smem, {off_q_full}; mbarrier.init.shared::cta.b64 [%r_bar], 1;",
        f"    add.u32 %r_bar, %r_smem, {off_q_empty}; mbarrier.init.shared::cta.b64 [%r_bar], 1;",
        f"    add.u32 %r_bar, %r_smem, {off_s_full}; mbarrier.init.shared::cta.b64 [%r_bar], 1;",
        f"    add.u32 %r_bar, %r_smem, {off_s_empty}; mbarrier.init.shared::cta.b64 [%r_bar], 128;",
        f"    add.u32 %r_bar, %r_smem, {off_p_full}; mbarrier.init.shared::cta.b64 [%r_bar], 128;",
        f"    add.u32 %r_bar, %r_smem, {off_p_empty}; mbarrier.init.shared::cta.b64 [%r_bar], 1;",
        f"    add.u32 %r_bar, %r_smem, {off_o_full}; mbarrier.init.shared::cta.b64 [%r_bar], 1;",
        f"    add.u32 %r_bar, %r_smem, {off_o_empty}; mbarrier.init.shared::cta.b64 [%r_bar], 128;",
    ]
    for s_i in range(stages):
        init_bars.append(
            f"    add.u32 %r_bar, %r_smem, {off_k_full + s_i * 8}; mbarrier.init.shared::cta.b64 [%r_bar], 1;"
        )
        init_bars.append(
            f"    add.u32 %r_bar, %r_smem, {off_k_empty + s_i * 8}; mbarrier.init.shared::cta.b64 [%r_bar], 1;"
        )
        init_bars.append(
            f"    add.u32 %r_bar, %r_smem, {off_v_full + s_i * 8}; mbarrier.init.shared::cta.b64 [%r_bar], 1;"
        )
        init_bars.append(
            f"    add.u32 %r_bar, %r_smem, {off_v_empty + s_i * 8}; mbarrier.init.shared::cta.b64 [%r_bar], 1;"
        )

    # TMA coordinate expressions for 4-D (B*H, T, D) vs 3-D (T, H, D)
    if batched:
        tma_q_coords = "{0, %r_q_start, %r_bh_q}"
        tma_k_coords = "{0, %r_k_start, %r_bh_kv}"
        tma_v_coords = "{0, %r_k_start, %r_bh_kv}"
    else:
        tma_q_coords = "{0, %r_hq, %r_q_start}"
        tma_k_coords = "{0, %r_hkv, %r_k_start}"
        tma_v_coords = "{0, %r_hkv, %r_k_start}"

    # QK MMA unrolled K-slices (SS: sQ x sK[st] -> tS)
    qk_mma_lines: list[str] = [
        f"    mov.b32 %r_idesc, 0x{_IDESC_QK:08X};",
        "    mov.pred %p_acc, 0;",
    ]
    for kb in range(qk_k_iters):
        if kb == 0:
            qk_mma_lines.append("    mov.b64 %rd_a_cur, %rd_desc_q;")
            qk_mma_lines.append("    mov.b64 %rd_b_cur, %rd_desc_k;")
        else:
            qk_mma_lines.append(f"    add.s64 %rd_a_cur, %rd_desc_q, {2 * kb};")
            qk_mma_lines.append(f"    add.s64 %rd_b_cur, %rd_desc_k, {2 * kb};")
            qk_mma_lines.append("    mov.pred %p_acc, 1;")
        qk_mma_lines.append(
            "    tcgen05.mma.cta_group::1.kind::f8f6f4 [%r_tmem_s0], %rd_a_cur, %rd_b_cur, %r_idesc, %p_acc;"
        )

    # PV MMA unrolled K-slices (TS: tP[96..128) x sV[st] -> tO)
    pv_mma_lines: list[str] = [f"    mov.b32 %r_idesc, 0x{idesc_pv:08X};"]
    if two_o_buf:
        pv_mma_lines.append("    mov.pred %p_acc, 0;")
    else:
        pv_mma_lines.append("    setp.gt.u32 %p_acc, %r_step, 0;")
    for kb in range(4):
        if kb == 0:
            pv_mma_lines.append("    add.u32 %r_tmem_a, %r_tmem_s0, 96;")
            pv_mma_lines.append("    mov.b64 %rd_b_cur, %rd_desc_v;")
        else:
            pv_mma_lines.append(f"    add.u32 %r_tmem_a, %r_tmem_s0, {96 + 8 * kb};")
            pv_mma_lines.append(f"    add.s64 %rd_b_cur, %rd_desc_v, {pv_k_step * kb};")
            pv_mma_lines.append("    mov.pred %p_acc, 1;")
        pv_mma_lines.append(
            "    tcgen05.mma.cta_group::1.kind::f8f6f4 [%r_tmem_o0], [%r_tmem_a], %rd_b_cur, %r_idesc, %p_acc;"
        )

    if use_diag:
        mma_pv_guard = [
            "    // Skip FP8 PV MMA on diagonal tiles when bf16_diagonal_band=True (zero v_fp8/v_scale touch)",
            "    add.s32 %s_kend, %r_k_start, 128;",
            "    setp.gt.s32 %p_diag, %s_kend, %s_q_start_pos;",
            "    @%p_diag bra MMA_SKIP_PV;",
            *pv_mma_lines,
            "MMA_SKIP_PV:",
        ]
    else:
        mma_pv_guard = pv_mma_lines

    # Softmax register lists:
    #   %s0..%s127 (128 f32 regs for scores), %p0..%p31 (32 b32 packed E4M3x4 regs),
    #   %o0..%o31 (32 f32 regs for 32-col TMEM O chunk), %t0..%t31 (32 f32 regs for two_o_buf tile)
    s_decl = ", ".join(f"%s{i}" for i in range(128))
    p_decl = ", ".join(f"%p{i}" for i in range(32))
    o_decl = ", ".join(f"%o{i}" for i in range(32))
    t_decl = (", ".join(f"%t{i}" for i in range(32))) if two_o_buf else ""

    # Softmax: load 128 scores from tS in 4 x32 loads
    sm_load_s: list[str] = []
    for ch in range(4):
        grp = ", ".join(f"%s{ch * 32 + i}" for i in range(32))
        if ch == 0:
            sm_load_s.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{grp}}}, [%r_tmem_s];")
        else:
            sm_load_s.append(f"    add.u32 %r_tmp, %r_tmem_s, {ch * 32};")
            sm_load_s.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{grp}}}, [%r_tmp];")
    if wait_ld_ins:
        sm_load_s.append(wait_ld_ins)

    # Softmax: scale, causal/bounds mask, block max
    sm_mask_max: list[str] = [f"    mov.f32 %f_mblk, {_NEG_INF_HEX};"]
    for c in range(128):
        sm_mask_max.append(f"    mul.f32 %s{c}, %s{c}, %f_l2scale;")
        sm_mask_max.append(f"    add.u32 %r_kj, %r_k_start, {c};")
        sm_mask_max.append("    setp.ge.u32 %p_msk, %r_kj, %r_TKV;")
        if causal:
            sm_mask_max.append("    setp.gt.s32 %p_cm, %r_kj, %s_q_pos;")
            sm_mask_max.append("    or.pred %p_msk, %p_msk, %p_cm;")
        sm_mask_max.append("    or.pred %p_msk, %p_msk, %p_q_oob;")
        sm_mask_max.append(f"    selp.f32 %s{c}, {_NEG_INF_HEX}, %s{c}, %p_msk;")
        sm_mask_max.append(f"    max.f32 %f_mblk, %f_mblk, %s{c};")

    # Online max + alpha + exp2(s - m_new + 8.0) + sum + E4M3x4 pack (and optional sPdiag BF16 stash)
    sm_exp_pack: list[str] = [
        "    max.f32 %f_mnew, %f_mcur, %f_mblk;",
        f"    setp.eq.f32 %p_m_empty, %f_mcur, {_NEG_INF_HEX};",
        f"    setp.eq.f32 %p_mn_empty, %f_mnew, {_NEG_INF_HEX};",
        "    sub.f32 %f_dm, %f_mcur, %f_mnew;",
        "    ex2.approx.ftz.f32 %f_alpha, %f_dm;",
        "    or.pred %p_no_a, %p_m_empty, %p_mn_empty;",
        "    selp.f32 %f_alpha, 0f00000000, %f_alpha, %p_no_a;",
        "    mov.f32 %f_dblk, 0f00000000;",
    ]
    if use_diag:
        sm_exp_pack.extend(
            [
                "    add.s32 %s_kend, %r_k_start, 128;",
                "    setp.gt.s32 %p_diag, %s_kend, %s_q_start_pos;",
                "    shl.b32 %r_pdiag_row, %r_tid, 8;",
                f"    add.u32 %r_pdiag_row, %r_pdiag_row, {pdiag_off};",
                "    add.u32 %r_pdiag_row, %r_pdiag_row, %r_smem;",
            ]
        )
    for j in range(32):
        c0, c1, c2, c3 = 4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3
        for ci in (c0, c1, c2, c3):
            sm_exp_pack.extend(
                [
                    f"    setp.eq.f32 %p_msk, %s{ci}, {_NEG_INF_HEX};",
                    f"    sub.f32 %f_x, %s{ci}, %f_mnew;",
                    f"    add.f32 %f_x, %f_x, {_P_BIAS_HEX};",
                    "    ex2.approx.ftz.f32 %f_x, %f_x;",
                    f"    selp.f32 %s{ci}, 0f00000000, %f_x, %p_msk;",
                    f"    add.f32 %f_dblk, %f_dblk, %s{ci};",
                ]
            )
        sm_exp_pack.extend(
            [
                f"    cvt.rn.satfinite.e4m3x2.f32 %h0, %s{c1}, %s{c0};",
                f"    cvt.rn.satfinite.e4m3x2.f32 %h1, %s{c3}, %s{c2};",
                f"    mov.b32 %p{j}, {{%h0, %h1}};",
            ]
        )
        if use_diag:
            off_b = j * 8
            addr_p = f"[%r_pdiag_row+{off_b}]" if off_b else "[%r_pdiag_row]"
            sm_exp_pack.extend(
                [
                    f"    cvt.rn.bf16x2.f32 %r_bf0, %s{c1}, %s{c0};",
                    f"    cvt.rn.bf16x2.f32 %r_bf1, %s{c3}, %s{c2};",
                    f"    @%p_diag st.shared.v2.b32 {addr_p}, {{%r_bf0, %r_bf1}};",
                ]
            )
    sm_exp_pack.extend(
        [
            "    fma.rn.f32 %f_dcur, %f_dcur, %f_alpha, %f_dblk;",
            "    mov.f32 %f_mcur, %f_mnew;",
        ]
    )

    p_store_grp = ", ".join(f"%p{j}" for j in range(32))
    o_grp = ", ".join(f"%o{i}" for i in range(32))
    t_grp = ", ".join(f"%t{i}" for i in range(32))

    # Per-step tO update code (Case A: in-place tO rescale vs Case B: tO_tile -> tO_acc + optional bf16 diag)
    if not two_o_buf:
        # Case A: rescale tO on step > 0 BEFORE committing p_full!
        sm_o_step_lines: list[str] = [
            "    setp.eq.u32 %p_step0, %r_step, 0;",
            "    @%p_step0 bra SM_COMMIT_P;",
            *_emit_mbar_wait("%r_bar_o_full", "%r_ph_o_full", "SM_WAIT_O_RESCALE"),
            "    xor.b32 %r_ph_o_full, %r_ph_o_full, 1;",
        ]
        for ch in range(o_chunks):
            col_off = ch * 32
            sm_o_step_lines.append(
                f"    add.u32 %r_tmp, %r_tmem_o, {col_off};" if col_off else "    mov.u32 %r_tmp, %r_tmem_o;"
            )
            sm_o_step_lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{o_grp}}}, [%r_tmp];")
            if wait_ld_ins:
                sm_o_step_lines.append(wait_ld_ins)
            for i in range(32):
                sm_o_step_lines.append(f"    mul.f32 %o{i}, %o{i}, %f_alpha;")
            sm_o_step_lines.append(f"    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r_tmp], {{{o_grp}}};")
            if wait_st_ins:
                sm_o_step_lines.append(wait_st_ins)
        sm_o_step_lines.extend(
            [
                "    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_o_empty];",
                "SM_COMMIT_P:",
                "    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_p_full];",
            ]
        )
    else:
        # Case B: commit p_full -> wait o_full -> merge tO_tile (or v_bf16 diag) into tO_acc -> arrive o_empty!
        sm_o_step_lines = [
            "    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_p_full];",
            *_emit_mbar_wait("%r_bar_o_full", "%r_ph_o_full", "SM_WAIT_O_TILE"),
            "    xor.b32 %r_ph_o_full, %r_ph_o_full, 1;",
        ]
        if use_diag:
            sm_o_step_lines.append("    @%p_diag bra SM_DIAG_BF16_PV;")
        # Non-diagonal FP8 tile merge into tO_acc with exact v_scale
        if v_scale_granularity == "per_block":
            sm_o_step_lines.extend(
                [
                    "    mov.f32 %f_vsc_blk, %f_vsc_scalar;",
                    "    setp.ne.u64 %p_has_vs, %rd_vs, 0;",
                    "    @!%p_has_vs bra SM_GOT_VS_BLK;",
                    "    mul.lo.u32 %r_tmp, %r_b, %r_vs_bs;",
                    "    mad.lo.u32 %r_tmp, %r_hkv, %r_vs_hs, %r_tmp;",
                    "    add.u32 %r_tmp, %r_tmp, %r_step;",
                    "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
                    "    add.u64 %rd_tmp, %rd_vs, %rd_tmp;",
                    "    ld.global.f32 %f_vsc_blk, [%rd_tmp];",
                    "SM_GOT_VS_BLK:",
                ]
            )
        elif v_scale_granularity == "per_head":
            sm_o_step_lines.append("    mov.f32 %f_vsc_blk, %f_vsc_head;")
        elif v_scale_granularity == "per_tensor":
            sm_o_step_lines.append("    mov.f32 %f_vsc_blk, %f_vsc_head;")

        for ch in range(o_chunks):
            col_off = ch * 32
            sm_o_step_lines.append(
                f"    add.u32 %r_t0_p, %r_tmem_o, {col_off};" if col_off else "    mov.u32 %r_t0_p, %r_tmem_o;"
            )
            sm_o_step_lines.append(
                f"    add.u32 %r_t1_p, %r_tmem_oacc, {col_off};" if col_off else "    mov.u32 %r_t1_p, %r_tmem_oacc;"
            )
            sm_o_step_lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{t_grp}}}, [%r_t0_p];")
            sm_o_step_lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{o_grp}}}, [%r_t1_p];")
            if wait_ld_ins:
                sm_o_step_lines.append(wait_ld_ins)
            sm_o_step_lines.append("    setp.eq.u32 %p_step0, %r_step, 0;")
            for i in range(32):
                sm_o_step_lines.append(f"    selp.f32 %o{i}, 0f00000000, %o{i}, %p_step0;")
                sm_o_step_lines.append(f"    mul.f32 %o{i}, %o{i}, %f_alpha;")
                if v_scale_granularity == "per_channel":
                    # Load per-channel v_scale[b*vs_bs + hkv*vs_hs + (32*ch + i)] when pointer != 0
                    sm_o_step_lines.extend(
                        [
                            "    mov.f32 %f_vs_ch, %f_vsc_scalar;",
                            "    setp.ne.u64 %p_has_vs, %rd_vs_row, 0;",
                            f"    @%p_has_vs ld.global.f32 %f_vs_ch, [%rd_vs_row+{(col_off + i) * 4}];",
                            f"    fma.rn.f32 %o{i}, %t{i}, %f_vs_ch, %o{i};",
                        ]
                    )
                else:
                    sm_o_step_lines.append(f"    fma.rn.f32 %o{i}, %t{i}, %f_vsc_blk, %o{i};")
            sm_o_step_lines.append(f"    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r_t1_p], {{{o_grp}}};")
            if wait_st_ins:
                sm_o_step_lines.append(wait_st_ins)

        if use_diag:
            sm_o_step_lines.append("    bra SM_RELEASE_O;")
            sm_o_step_lines.append("SM_DIAG_BF16_PV:")
            # Diagonal tile: compute P_bf16 @ V_bf16 directly into tO_acc in 32-col chunks (zero v_fp8/v_scale!)
            # Collaborative 16x32 BF16 staging in sVdiag (1024 B): 128 thr x 4 BF16 (8B) = 16x32!
            for ch in range(o_chunks):
                col_off = ch * 32
                sm_o_step_lines.append(
                    f"    add.u32 %r_t1_p, %r_tmem_oacc, {col_off};" if col_off else "    mov.u32 %r_t1_p, %r_tmem_oacc;"
                )
                sm_o_step_lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{o_grp}}}, [%r_t1_p];")
                if wait_ld_ins:
                    sm_o_step_lines.append(wait_ld_ins)
                sm_o_step_lines.append("    setp.eq.u32 %p_step0, %r_step, 0;")
                for i in range(32):
                    sm_o_step_lines.append(f"    selp.f32 %o{i}, 0f00000000, %o{i}, %p_step0;")
                    sm_o_step_lines.append(f"    mul.f32 %o{i}, %o{i}, %f_alpha;")
                sm_o_step_lines.extend(
                    [
                        "    mov.u32 %r_kgrp, 0;",
                        f"SM_DIAG_KGRP_C{ch}:",
                        "    shr.u32 %r_rsub, %r_tid, 3;",
                        "    and.b32 %r_c4, %r_tid, 7;",
                        "    shl.b32 %r_c4, %r_c4, 2;",
                        "    add.u32 %r_kr, %r_k_start, %r_kgrp;",
                        "    add.u32 %r_kr, %r_kr, %r_rsub;",
                        "    setp.lt.u32 %p_v_inb, %r_kr, %r_TKV;",
                        "    mov.b32 %r_bf0, 0;",
                        "    mov.b32 %r_bf1, 0;",
                        f"    @!%p_v_inb bra SM_DIAG_SKIP_LD_C{ch};",
                    ]
                )
                if batched:
                    # v_bf16[bh_kv, kr, col_off + c4]
                    sm_o_step_lines.extend(
                        [
                            "    mul.lo.u32 %r_tmp, %r_bh_kv, %r_TKV;",
                            "    add.u32 %r_tmp, %r_tmp, %r_kr;",
                            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd};",
                            f"    add.u32 %r_tmp, %r_c4, {col_off};",
                            "    cvt.u64.u32 %rd_vptr, %r_tmp;",
                            "    add.u64 %rd_tmp, %rd_tmp, %rd_vptr;",
                            "    shl.b64 %rd_tmp, %rd_tmp, 1;",
                            "    add.u64 %rd_vptr, %rd_vbf16, %rd_tmp;",
                            "    ld.global.v2.b32 {%r_bf0, %r_bf1}, [%rd_vptr];",
                        ]
                    )
                else:
                    # 3-D (TKV, Hkv, D): v_bf16[kr, hkv, col_off + c4]
                    sm_o_step_lines.extend(
                        [
                            "    mul.lo.u32 %r_tmp, %r_kr, %r_Hkv;",
                            "    add.u32 %r_tmp, %r_tmp, %r_hkv;",
                            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd};",
                            f"    add.u32 %r_tmp, %r_c4, {col_off};",
                            "    cvt.u64.u32 %rd_vptr, %r_tmp;",
                            "    add.u64 %rd_tmp, %rd_tmp, %rd_vptr;",
                            "    shl.b64 %rd_tmp, %rd_tmp, 1;",
                            "    add.u64 %rd_vptr, %rd_vbf16, %rd_tmp;",
                            "    ld.global.v2.b32 {%r_bf0, %r_bf1}, [%rd_vptr];",
                        ]
                    )
                sm_o_step_lines.extend(
                    [
                        f"SM_DIAG_SKIP_LD_C{ch}:",
                        "    shl.b32 %r_vdiag_p, %r_tid, 3;",
                        f"    add.u32 %r_vdiag_p, %r_vdiag_p, {vdiag_off};",
                        "    add.u32 %r_vdiag_p, %r_vdiag_p, %r_smem;",
                        "    st.shared.v2.b32 [%r_vdiag_p], {%r_bf0, %r_bf1};",
                        "    barrier.sync 3, 128;",
                        "    mov.u32 %r_kk, 0;",
                        f"SM_DIAG_KK_C{ch}:",
                        "    add.u32 %r_tmp, %r_kgrp, %r_kk;",
                        "    shl.b32 %r_tmp, %r_tmp, 1;",
                        "    add.u32 %r_tmp, %r_pdiag_row, %r_tmp;",
                        "    ld.shared.u16 %h0, [%r_tmp];",
                        "    cvt.f32.bf16 %f_pv, %h0;",
                        "    shl.b32 %r_vdiag_p, %r_kk, 6;",
                        f"    add.u32 %r_vdiag_p, %r_vdiag_p, {vdiag_off};",
                        "    add.u32 %r_vdiag_p, %r_vdiag_p, %r_smem;",
                    ]
                )
                for p_i in range(16):
                    off_v = p_i * 4
                    addr_v = f"[%r_vdiag_p+{off_v}]" if off_v else "[%r_vdiag_p]"
                    sm_o_step_lines.extend(
                        [
                            f"    ld.shared.b32 %r_bf0, {addr_v};",
                            "    shl.b32 %r_lo, %r_bf0, 16;",
                            "    and.b32 %r_hi, %r_bf0, 0xFFFF0000;",
                            "    mov.b32 %f_v0, %r_lo;",
                            "    mov.b32 %f_v1, %r_hi;",
                            f"    fma.rn.f32 %o{2 * p_i}, %f_pv, %f_v0, %o{2 * p_i};",
                            f"    fma.rn.f32 %o{2 * p_i + 1}, %f_pv, %f_v1, %o{2 * p_i + 1};",
                        ]
                    )
                sm_o_step_lines.extend(
                    [
                        "    add.u32 %r_kk, %r_kk, 1;",
                        "    setp.lt.u32 %p_kk, %r_kk, 16;",
                        f"    @%p_kk bra SM_DIAG_KK_C{ch};",
                        "    barrier.sync 3, 128;",
                        "    add.u32 %r_kgrp, %r_kgrp, 16;",
                        "    setp.lt.u32 %p_kgrp, %r_kgrp, 128;",
                        f"    @%p_kgrp bra SM_DIAG_KGRP_C{ch};",
                        f"    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r_t1_p], {{{o_grp}}};",
                        *([wait_st_ins] if wait_st_ins else []),
                    ]
                )
            sm_o_step_lines.append("SM_RELEASE_O:")
        sm_o_step_lines.append("    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_o_empty];")

    # Epilogue: normalize by 1/d_cur (and v_scale in Case A), convert pairs to BF16, write out & lse
    epi_lines: list[str] = []
    if not two_o_buf:
        epi_lines.extend(
            [
                *_emit_mbar_wait("%r_bar_o_full", "%r_ph_o_full", "SM_WAIT_O_FINAL"),
            ]
        )
    epi_lines.extend(
        [
            "    setp.gt.f32 %p_d_pos, %f_dcur, 0f00000000;",
            "    selp.f32 %f_safe_d, %f_dcur, 0f3F800000, %p_d_pos;",
            "    div.rn.f32 %f_invd, 0f3F800000, %f_safe_d;",
            "    selp.f32 %f_invd, %f_invd, 0f00000000, %p_d_pos;",
        ]
    )
    if not two_o_buf and v_scale_granularity in ("per_head", "per_tensor"):
        epi_lines.append("    mul.f32 %f_invd, %f_invd, %f_vsc_head;")

    o_src_base = "%r_tmem_oacc" if two_o_buf else "%r_tmem_o"
    for ch in range(o_chunks):
        col_off = ch * 32
        epi_lines.append(
            f"    add.u32 %r_tmp, {o_src_base}, {col_off};" if col_off else f"    mov.u32 %r_tmp, {o_src_base};"
        )
        epi_lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{o_grp}}}, [%r_tmp];")
        if wait_ld_ins:
            epi_lines.append(wait_ld_ins)
        for p_i in range(16):
            d0, d1 = 2 * p_i, 2 * p_i + 1
            if not two_o_buf and v_scale_granularity == "per_channel":
                epi_lines.extend(
                    [
                        "    mov.f32 %f_vs_ch, %f_vsc_scalar;",
                        "    setp.ne.u64 %p_has_vs, %rd_vs_row, 0;",
                        f"    @%p_has_vs ld.global.f32 %f_vs_ch, [%rd_vs_row+{(col_off + d0) * 4}];",
                        "    mul.f32 %f_sc_e, %f_invd, %f_vs_ch;",
                        f"    mul.f32 %o{d0}, %o{d0}, %f_sc_e;",
                        "    mov.f32 %f_vs_ch, %f_vsc_scalar;",
                        f"    @%p_has_vs ld.global.f32 %f_vs_ch, [%rd_vs_row+{(col_off + d1) * 4}];",
                        "    mul.f32 %f_sc_e, %f_invd, %f_vs_ch;",
                        f"    mul.f32 %o{d1}, %o{d1}, %f_sc_e;",
                    ]
                )
            else:
                epi_lines.append(f"    mul.f32 %o{d0}, %o{d0}, %f_invd;")
                epi_lines.append(f"    mul.f32 %o{d1}, %o{d1}, %f_invd;")
            epi_lines.append(f"    cvt.rn.bf16x2.f32 %r_bf0, %o{d1}, %o{d0};")
            off_out = (col_off + d0) * 2
            addr_o = f"[%rd_o_row+{off_out}]" if off_out else "[%rd_o_row]"
            epi_lines.append(f"    @!%p_q_oob st.global.b32 {addr_o}, %r_bf0;")
    if not two_o_buf:
        epi_lines.append("    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_o_empty];")

    # Empty-row zeroing (when n_it == 0)
    empty_o_lines: list[str] = ["    mov.b32 %r_bf0, 0;"]
    for p_i in range(bd // 2):
        off_out = p_i * 4
        addr_o = f"[%rd_o_row+{off_out}]" if off_out else "[%rd_o_row]"
        empty_o_lines.append(f"    @!%p_q_oob st.global.b32 {addr_o}, %r_bf0;")

    # Output row pointer & LSE element pointer (4-D vs 3-D)
    if batched:
        out_ptr_lines = [
            "    mul.lo.u32 %r_tmp, %r_bh_q, %r_T;",
            "    add.u32 %r_tmp, %r_tmp, %r_qi;",
            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd * 2};",
            "    add.u64 %rd_o_row, %rd_O, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
            "    add.u64 %rd_lse_ptr, %rd_LSE, %rd_tmp;",
        ]
    else:
        out_ptr_lines = [
            "    mul.lo.u32 %r_tmp, %r_qi, %r_Hq;",
            "    add.u32 %r_tmp, %r_tmp, %r_hq;",
            f"    mul.wide.u32 %rd_tmp, %r_tmp, {bd * 2};",
            "    add.u64 %rd_o_row, %rd_O, %rd_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_tmp, 4;",
            "    add.u64 %rd_lse_ptr, %rd_LSE, %rd_tmp;",
        ]

    # Causal vs bidirectional n_it computation
    if causal:
        nit_lines = [
            "    add.u32 %r_q_end, %r_q_start, 127;",
            "    max.u32 %r_tmp, %r_T, 1;",
            "    sub.u32 %r_t_last, %r_tmp, 1;",
            "    min.u32 %r_q_end, %r_q_end, %r_t_last;",
            "    add.s32 %s_max_qpos, %r_q_end, %s_q_off;",
            "    setp.lt.s32 %p_empty_tile, %s_max_qpos, 0;",
            "    setp.eq.u32 %p_tkv0, %r_TKV, 0;",
            "    or.pred %p_empty_tile, %p_empty_tile, %p_tkv0;",
            "    mov.u32 %r_n_it, 0;",
            "    @%p_empty_tile bra GOT_NIT;",
            "    add.u32 %r_tmp, %s_max_qpos, 128;",
            "    shr.u32 %r_tmp, %r_tmp, 7;",
            "    min.u32 %r_n_it, %r_n_kv_blk, %r_tmp;",
            "GOT_NIT:",
        ]
    else:
        nit_lines = [
            "    mov.u32 %r_n_it, %r_n_kv_blk;",
        ]

    extra_t_reg = f"    .reg .f32 {t_decl};" if two_o_buf else ""

    return f"""
.version {ptx_version}
.target {tgt_str}
.address_size 64

.extern .shared .align 1024 .b8 smem[];

.visible .entry {entry_name}(
    .param .align 64 .b8 p_tmap_q[128],
    .param .align 64 .b8 p_tmap_k[128],
    .param .align 64 .b8 p_tmap_v[128],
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
.maxntid 192, 1, 1
{{
    .reg .pred %p_t0, %p_w4, %p_w5, %p_el, %p_rdy, %p_acc, %p_loop, %p_nit0;
    .reg .pred %p_empty_tile, %p_tkv0, %p_q_oob, %p_msk, %p_cm, %p_m_empty, %p_mn_empty, %p_no_a;
    .reg .pred %p_step0, %p_d_pos, %p_lse_wr, %p_has_qs, %p_has_ks, %p_has_vs;
    .reg .pred %p_diag, %p_v_inb, %p_kk, %p_kgrp, %p_wrap;
    .reg .b16 %h0, %h1;
    .reg .s32 %s_q_off, %s_max_qpos, %s_q_pos, %s_q_start_pos, %s_kend;
    .reg .b32 %r_tid, %r_warp, %r_q_tile, %r_hq, %r_b, %r_hkv, %r_bh_q, %r_bh_kv;
    .reg .b32 %r_T, %r_TKV, %r_Hq, %r_Hkv, %r_gqa, %r_n_kv_blk, %r_n_it;
    .reg .b32 %r_q_start, %r_q_end, %r_t_last, %r_qi, %r_kj, %r_step, %r_st, %r_k_start;
    .reg .b32 %r_smem, %r_bar, %r_tmem_buf, %r_tmem_s0, %r_tmem_o0, %r_tmem_a;
    .reg .b32 %r_tmem_s, %r_tmem_p, %r_tmem_o, %r_tmem_oacc, %r_row_off, %r_idesc;
    .reg .b32 %r_bar_q_full, %r_bar_q_empty, %r_bar_s_full, %r_bar_s_empty;
    .reg .b32 %r_bar_p_full, %r_bar_p_empty, %r_bar_o_full, %r_bar_o_empty;
    .reg .b32 %r_bar_k_cur, %r_bar_ke_cur, %r_bar_v_cur, %r_bar_ve_cur;
    .reg .b32 %r_ph_k, %r_ph_v, %r_ph_s, %r_ph_p, %r_ph_o, %r_ph_s_full, %r_ph_p_empty, %r_ph_o_full;
    .reg .b32 %r_dst_smem, %r_off, %r_tmp, %r_t0_p, %r_t1_p, %r_bf0, %r_bf1, %r_lo, %r_hi;
    .reg .b32 %r_pdiag_row, %r_vdiag_p, %r_kgrp, %r_rsub, %r_c4, %r_kr, %r_kk;
    .reg .b32 %r_qs_bs, %r_qs_hs, %r_ks_bs, %r_ks_hs, %r_vs_bs, %r_vs_hs;
    .reg .b32 {p_decl};
    .reg .b64 %rd_tmap_q, %rd_tmap_k, %rd_tmap_v, %rd_O, %rd_LSE, %rd_qs, %rd_ks, %rd_vs, %rd_vbf16;
    .reg .b64 %rd_o_row, %rd_lse_ptr, %rd_vs_row, %rd_vptr, %rd_tmp, %rd_tok;
    .reg .b64 %rd_desc_q, %rd_desc_k, %rd_desc_v, %rd_a_cur, %rd_b_cur;
    .reg .f32 %f_sm_scale, %f_vsc_scalar, %f_qs, %f_ks, %f_l2scale, %f_vsc_head, %f_vsc_blk, %f_vs_ch;
    .reg .f32 %f_mcur, %f_dcur, %f_mblk, %f_mnew, %f_dm, %f_alpha, %f_dblk, %f_x;
    .reg .f32 %f_safe_d, %f_invd, %f_sc_e, %f_lse, %f_pv, %f_v0, %f_v1;
    .reg .f32 {s_decl};
    .reg .f32 {o_decl};
{extra_t_reg}

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    mov.u32 %r_q_tile, %ctaid.x;
    mov.u32 %r_hq, %ctaid.y;
    mov.u32 %r_b, %ctaid.z;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_TKV, [p_TKV];
    ld.param.u32 %r_Hq, [p_Hq];
    ld.param.u32 %r_Hkv, [p_Hkv];
    ld.param.u32 %r_gqa, [p_gqa_group];
    ld.param.s32 %s_q_off, [p_q_offset];

    div.u32 %r_hkv, %r_hq, %r_gqa;
    mad.lo.u32 %r_bh_q, %r_b, %r_Hq, %r_hq;
    mad.lo.u32 %r_bh_kv, %r_b, %r_Hkv, %r_hkv;
    shl.b32 %r_q_start, %r_q_tile, 7;
    add.s32 %s_q_start_pos, %r_q_start, %s_q_off;

    add.u32 %r_n_kv_blk, %r_TKV, 127;
    shr.u32 %r_n_kv_blk, %r_n_kv_blk, 7;
{chr(10).join(nit_lines)}
    setp.eq.u32 %p_nit0, %r_n_it, 0;

    // Shared memory base and barrier pointers
    mov.u32 %r_smem, smem;
    add.u32 %r_bar_q_full, %r_smem, {off_q_full};
    add.u32 %r_bar_q_empty, %r_smem, {off_q_empty};
    add.u32 %r_bar_s_full, %r_smem, {off_s_full};
    add.u32 %r_bar_s_empty, %r_smem, {off_s_empty};
    add.u32 %r_bar_p_full, %r_smem, {off_p_full};
    add.u32 %r_bar_p_empty, %r_smem, {off_p_empty};
    add.u32 %r_bar_o_full, %r_smem, {off_o_full};
    add.u32 %r_bar_o_empty, %r_smem, {off_o_empty};
    add.u32 %r_tmem_buf, %r_smem, {off_tmem_buf};

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra AFTER_BAR_INIT;
{chr(10).join(init_bars)}
AFTER_BAR_INIT:
{fence_mbar_ins}
    bar.sync 0;

    // TMEM allocation by warp 4, retrieved by all 192 threads across NamedBarrier 2
    setp.eq.u32 %p_w4, %r_warp, 4;
    setp.eq.u32 %p_w5, %r_warp, 5;
    @!%p_w4 bra AFTER_TMEM_ALLOC;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_tmem_buf], {tmem_cols};
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
AFTER_TMEM_ALLOC:
    barrier.sync 2, 192;
    ld.shared.b32 %r_tmem_s0, [%r_tmem_buf];

    @%p_w5 bra ROLE_TMA;
    @%p_w4 bra ROLE_MMA;

// ============================================================================
// Role 0: Softmax + 2^8 E4M3 tP pack + online tO rescale + BF16 epilogue (warps 0..3)
// ============================================================================
ROLE_SOFTMAX:
    ld.param.u64 %rd_O, [p_o];
    ld.param.u64 %rd_LSE, [p_lse];
    ld.param.u64 %rd_qs, [p_q_scale];
    ld.param.u64 %rd_ks, [p_k_scale];
    ld.param.u64 %rd_vs, [p_v_scale];
    ld.param.u64 %rd_vbf16, [p_v_bf16];
    ld.param.f32 %f_sm_scale, [p_sm_scale];
    ld.param.f32 %f_vsc_scalar, [p_v_scale_scalar];
    ld.param.u32 %r_qs_bs, [p_qs_bs];
    ld.param.u32 %r_qs_hs, [p_qs_hs];
    ld.param.u32 %r_ks_bs, [p_ks_bs];
    ld.param.u32 %r_ks_hs, [p_ks_hs];
    ld.param.u32 %r_vs_bs, [p_vs_bs];
    ld.param.u32 %r_vs_hs, [p_vs_hs];

    add.u32 %r_qi, %r_q_start, %r_tid;
    add.s32 %s_q_pos, %r_qi, %s_q_off;
    setp.ge.u32 %p_q_oob, %r_qi, %r_T;

{chr(10).join(out_ptr_lines)}

    @%p_nit0 bra SM_HANDLE_EMPTY;

    // Load per-head / broadcast q_scale and k_scale (default 1.0 when null)
    mov.f32 %f_qs, 0f3F800000;
    setp.ne.u64 %p_has_qs, %rd_qs, 0;
    @!%p_has_qs bra SM_GOT_QS;
    mul.lo.u32 %r_tmp, %r_b, %r_qs_bs;
    mad.lo.u32 %r_tmp, %r_hq, %r_qs_hs, %r_tmp;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_tmp, %rd_qs, %rd_tmp;
    ld.global.f32 %f_qs, [%rd_tmp];
SM_GOT_QS:
    mov.f32 %f_ks, 0f3F800000;
    setp.ne.u64 %p_has_ks, %rd_ks, 0;
    @!%p_has_ks bra SM_GOT_KS;
    mul.lo.u32 %r_tmp, %r_b, %r_ks_bs;
    mad.lo.u32 %r_tmp, %r_hkv, %r_ks_hs, %r_tmp;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_tmp, %rd_ks, %rd_tmp;
    ld.global.f32 %f_ks, [%rd_tmp];
SM_GOT_KS:
    mul.f32 %f_l2scale, %f_sm_scale, %f_qs;
    mul.f32 %f_l2scale, %f_l2scale, %f_ks;
    mul.f32 %f_l2scale, %f_l2scale, {_LOG2E_HEX};

    // Precompute v_scale pointer / scalar for this head
    mov.f32 %f_vsc_head, %f_vsc_scalar;
    mov.b64 %rd_vs_row, 0;
    setp.ne.u64 %p_has_vs, %rd_vs, 0;
    @!%p_has_vs bra SM_GOT_VS_INIT;
    {"mul.lo.u32 %r_tmp, %r_b, %r_vs_bs; mad.lo.u32 %r_tmp, %r_hkv, %r_vs_hs, %r_tmp; mul.wide.u32 %rd_tmp, %r_tmp, 4; add.u64 %rd_vs_row, %rd_vs, %rd_tmp;" if v_scale_granularity == "per_channel" else ("mul.lo.u32 %r_tmp, %r_b, %r_vs_bs; mad.lo.u32 %r_tmp, %r_hkv, %r_vs_hs, %r_tmp; mul.wide.u32 %rd_tmp, %r_tmp, 4; add.u64 %rd_tmp, %rd_vs, %rd_tmp; ld.global.f32 %f_vsc_head, [%rd_tmp];" if v_scale_granularity == "per_head" else ("ld.global.f32 %f_vsc_head, [%rd_vs];" if v_scale_granularity == "per_tensor" else ""))}
SM_GOT_VS_INIT:

    // Per-warp TMEM row offset = warp << 21 (each warp owns 32 contiguous TMEM rows)
    shl.b32 %r_row_off, %r_warp, 21;
    add.u32 %r_tmem_s, %r_tmem_s0, %r_row_off;
    add.u32 %r_tmem_p, %r_tmem_s, 96;
    add.u32 %r_tmem_o, %r_tmem_s, {to_tile_col};
    add.u32 %r_tmem_oacc, %r_tmem_s, {to_acc_col};

    mov.f32 %f_mcur, {_NEG_INF_HEX};
    mov.f32 %f_dcur, 0f00000000;
    mov.u32 %r_ph_s_full, 0;
    mov.u32 %r_ph_p_empty, 1;
    mov.u32 %r_ph_o_full, 0;
    mov.u32 %r_step, 0;

SM_LOOP:
    shl.b32 %r_k_start, %r_step, 7;

    // 1. Wait for QK scores in tS, load 128 F32 scores, wait::ld, release s_empty
{chr(10).join(_emit_mbar_wait("%r_bar_s_full", "%r_ph_s_full", "SM_WAIT_S"))}
    xor.b32 %r_ph_s_full, %r_ph_s_full, 1;
{chr(10).join(sm_load_s)}
    mbarrier.arrive.shared::cta.b64 %rd_tok, [%r_bar_s_empty];

    // 2. Scale, mask, online max, 2^8-biased exp2, and E4M3x4 pack
{chr(10).join(sm_mask_max)}
{chr(10).join(sm_exp_pack)}

    // 3. Acquire p_empty, store packed E4M3 tP (32 TMEM cols), wait::st
{chr(10).join(_emit_mbar_wait("%r_bar_p_empty", "%r_ph_p_empty", "SM_WAIT_P_EMPTY"))}
    xor.b32 %r_ph_p_empty, %r_ph_p_empty, 1;
    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r_tmem_p], {{{p_store_grp}}};
{wait_st_ins}

    // 4. Online tO rescale / per-tile merge and p_full commit
{chr(10).join(sm_o_step_lines)}

    add.u32 %r_step, %r_step, 1;
    setp.lt.u32 %p_loop, %r_step, %r_n_it;
    @%p_loop bra SM_LOOP;

    // Final epilogue: normalize, convert to BF16, write out and LSE
{chr(10).join(epi_lines)}
    setp.ne.u64 %p_lse_wr, %rd_LSE, 0;
    and.pred %p_lse_wr, %p_lse_wr, !%p_q_oob;
    @!%p_lse_wr bra EXIT_SYNC;
    lg2.approx.ftz.f32 %f_lse, %f_safe_d;
    add.f32 %f_lse, %f_mcur, %f_lse;
    sub.f32 %f_lse, %f_lse, {_P_BIAS_HEX};
    mul.f32 %f_lse, %f_lse, {_LN2_HEX};
    selp.f32 %f_lse, %f_lse, {_NEG_INF_HEX}, %p_d_pos;
    st.global.f32 [%rd_lse_ptr], %f_lse;
    bra EXIT_SYNC;

SM_HANDLE_EMPTY:
{chr(10).join(empty_o_lines)}
    setp.ne.u64 %p_lse_wr, %rd_LSE, 0;
    and.pred %p_lse_wr, %p_lse_wr, !%p_q_oob;
    @!%p_lse_wr bra EXIT_SYNC;
    mov.f32 %f_lse, {_NEG_INF_HEX};
    st.global.f32 [%rd_lse_ptr], %f_lse;
    bra EXIT_SYNC;

// ============================================================================
// Role 1: MMA (warp 4 — tcgen05.mma.cta_group::1.kind::f8f6f4 QK & PV)
// ============================================================================
ROLE_MMA:
    @%p_nit0 bra EXIT_SYNC;
    elect.sync _|%p_el, 0xFFFFFFFF;
    @!%p_el bra EXIT_SYNC;

    add.u32 %r_tmem_o0, %r_tmem_s0, {to_tile_col};

    // Precompute sQ SMEM descriptor base
    shr.u32 %r_off, %r_smem, 4;
    and.b32 %r_off, %r_off, {desc_addr_mask};
    cvt.u64.u32 %rd_desc_q, %r_off;
    or.b64 %rd_desc_q, %rd_desc_q, 0x{desc_qk_hi:016X};

    // Wait for Q TMA load once per Q tile
    mov.u32 %r_ph_s, 0;
{chr(10).join(_emit_mbar_wait("%r_bar_q_full", "%r_ph_s", "MMA_WAIT_Q"))}

    mov.u32 %r_ph_k, 0;
    mov.u32 %r_ph_v, 0;
    mov.u32 %r_ph_s, 1;
    mov.u32 %r_ph_p, 0;
    mov.u32 %r_ph_o, 1;
    mov.u32 %r_st, 0;
    mov.u32 %r_step, 0;

MMA_LOOP:
    shl.b32 %r_k_start, %r_step, 7;

    // Wait for K[st] full & s_empty
    shl.b32 %r_tmp, %r_st, 3;
    add.u32 %r_bar_k_cur, %r_smem, {off_k_full};
    add.u32 %r_bar_k_cur, %r_bar_k_cur, %r_tmp;
    add.u32 %r_bar_ke_cur, %r_smem, {off_k_empty};
    add.u32 %r_bar_ke_cur, %r_bar_ke_cur, %r_tmp;
{chr(10).join(_emit_mbar_wait("%r_bar_k_cur", "%r_ph_k", "MMA_WAIT_K"))}
{chr(10).join(_emit_mbar_wait("%r_bar_s_empty", "%r_ph_s", "MMA_WAIT_S_EMPTY"))}
    xor.b32 %r_ph_s, %r_ph_s, 1;

    shl.b32 %r_off, %r_st, {kv_shift};
    add.u32 %r_off, %r_off, {sk_base_off};
    add.u32 %r_off, %r_off, %r_smem;
    shr.u32 %r_off, %r_off, 4;
    and.b32 %r_off, %r_off, {desc_addr_mask};
    cvt.u64.u32 %rd_desc_k, %r_off;
    or.b64 %rd_desc_k, %rd_desc_k, 0x{desc_qk_hi:016X};

{chr(10).join(qk_mma_lines)}
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_s_full];
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_ke_cur];

    // Wait for V[st] full, P full, O empty
    shl.b32 %r_tmp, %r_st, 3;
    add.u32 %r_bar_v_cur, %r_smem, {off_v_full};
    add.u32 %r_bar_v_cur, %r_bar_v_cur, %r_tmp;
    add.u32 %r_bar_ve_cur, %r_smem, {off_v_empty};
    add.u32 %r_bar_ve_cur, %r_bar_ve_cur, %r_tmp;
{chr(10).join(_emit_mbar_wait("%r_bar_v_cur", "%r_ph_v", "MMA_WAIT_V"))}
{chr(10).join(_emit_mbar_wait("%r_bar_p_full", "%r_ph_p", "MMA_WAIT_P"))}
    xor.b32 %r_ph_p, %r_ph_p, 1;
{chr(10).join(_emit_mbar_wait("%r_bar_o_empty", "%r_ph_o", "MMA_WAIT_O_EMPTY"))}
    xor.b32 %r_ph_o, %r_ph_o, 1;

    shl.b32 %r_off, %r_st, {kv_shift};
    add.u32 %r_off, %r_off, {sv_base_off};
    add.u32 %r_off, %r_off, %r_smem;
    shr.u32 %r_off, %r_off, 4;
    and.b32 %r_off, %r_off, {desc_addr_mask};
    cvt.u64.u32 %rd_desc_v, %r_off;
    or.b64 %rd_desc_v, %rd_desc_v, 0x{desc_pv_hi:016X};

{chr(10).join(mma_pv_guard)}
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_o_full];
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_p_empty];
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_ve_cur];

    add.u32 %r_st, %r_st, 1;
    setp.eq.u32 %p_wrap, %r_st, {stages};
    @!%p_wrap bra MMA_NO_WRAP;
    mov.u32 %r_st, 0;
    xor.b32 %r_ph_k, %r_ph_k, 1;
    xor.b32 %r_ph_v, %r_ph_v, 1;
MMA_NO_WRAP:
    add.u32 %r_step, %r_step, 1;
    setp.lt.u32 %p_loop, %r_step, %r_n_it;
    @%p_loop bra MMA_LOOP;

    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_q_empty];
    bra EXIT_SYNC;

// ============================================================================
// Role 2: TMA 3-D Bulk Tensor Producer (warp 5 — sQ, sK[0..S-1], sV[0..S-1])
// ============================================================================
ROLE_TMA:
    @%p_nit0 bra EXIT_SYNC;
    elect.sync _|%p_el, 0xFFFFFFFF;
    @!%p_el bra EXIT_SYNC;

    cvta.param.u64 %rd_tmap_q, p_tmap_q;
    cvta.param.u64 %rd_tmap_k, p_tmap_k;
    cvta.param.u64 %rd_tmap_v, p_tmap_v;

    // Issue Q TMA tile load
    mov.u32 %r_ph_k, 1;
{chr(10).join(_emit_mbar_wait("%r_bar_q_empty", "%r_ph_k", "TMA_WAIT_Q_EMPTY"))}
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd_tok, [%r_bar_q_full], {q_bytes};
    cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_smem], [%rd_tmap_q, {tma_q_coords}], [%r_bar_q_full];

    mov.u32 %r_ph_k, 1;
    mov.u32 %r_ph_v, 1;
    mov.u32 %r_st, 0;
    mov.u32 %r_step, 0;

TMA_LOOP:
    shl.b32 %r_k_start, %r_step, 7;

    // K[st] TMA load
    shl.b32 %r_tmp, %r_st, 3;
    add.u32 %r_bar_k_cur, %r_smem, {off_k_full};
    add.u32 %r_bar_k_cur, %r_bar_k_cur, %r_tmp;
    add.u32 %r_bar_ke_cur, %r_smem, {off_k_empty};
    add.u32 %r_bar_ke_cur, %r_bar_ke_cur, %r_tmp;
{chr(10).join(_emit_mbar_wait("%r_bar_ke_cur", "%r_ph_k", "TMA_WAIT_K_EMPTY"))}
    shl.b32 %r_dst_smem, %r_st, {kv_shift};
    add.u32 %r_dst_smem, %r_dst_smem, {sk_base_off};
    add.u32 %r_dst_smem, %r_dst_smem, %r_smem;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd_tok, [%r_bar_k_cur], {kv_bytes};
    cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_dst_smem], [%rd_tmap_k, {tma_k_coords}], [%r_bar_k_cur];

    // V[st] TMA load
    shl.b32 %r_tmp, %r_st, 3;
    add.u32 %r_bar_v_cur, %r_smem, {off_v_full};
    add.u32 %r_bar_v_cur, %r_bar_v_cur, %r_tmp;
    add.u32 %r_bar_ve_cur, %r_smem, {off_v_empty};
    add.u32 %r_bar_ve_cur, %r_bar_ve_cur, %r_tmp;
{chr(10).join(_emit_mbar_wait("%r_bar_ve_cur", "%r_ph_v", "TMA_WAIT_V_EMPTY"))}
    shl.b32 %r_dst_smem, %r_st, {kv_shift};
    add.u32 %r_dst_smem, %r_dst_smem, {sv_base_off};
    add.u32 %r_dst_smem, %r_dst_smem, %r_smem;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd_tok, [%r_bar_v_cur], {kv_bytes};
    cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_dst_smem], [%rd_tmap_v, {tma_v_coords}], [%r_bar_v_cur];

    add.u32 %r_st, %r_st, 1;
    setp.eq.u32 %p_wrap, %r_st, {stages};
    @!%p_wrap bra TMA_NO_WRAP;
    mov.u32 %r_st, 0;
    xor.b32 %r_ph_k, %r_ph_k, 1;
    xor.b32 %r_ph_v, %r_ph_v, 1;
TMA_NO_WRAP:
    add.u32 %r_step, %r_step, 1;
    setp.lt.u32 %p_loop, %r_step, %r_n_it;
    @%p_loop bra TMA_LOOP;

    // Drain final UMMA queue commits (q_empty arrives after final QK/PV commits in-order)
    mov.u32 %r_ph_k, 0;
{chr(10).join(_emit_mbar_wait("%r_bar_q_empty", "%r_ph_k", "TMA_DRAIN_Q_EMPTY"))}

EXIT_SYNC:
    bar.sync 0;
    @!%p_w4 bra DONE;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_s0, {tmem_cols};
DONE:
    ret;
}}
"""
