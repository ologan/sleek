# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 2-CTA ``tcgen05`` DeepSeek ``1x128`` x ``128x128`` FP8 Blockwise GEMM Emitter (SM100/SM103).

Emits zero-spill, warp-specialized, 2-CTA (``cta_group::2``, ``cluster=(2, 1, 1)``) PTX 8.8 kernels
for both dense ``[M, K] @ [N, K]^T`` and ragged MoE grouped ``[M_total, K] @ [E, N, K]^T`` FP8 E4M3FN
blockwise matrix multiplication:

  - Hardware TMA 2-D/3-D ``cp.async.bulk.tensor.*.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2``
    with 128B swizzle into a 6-stage SMEM ring (``16 KiB A + 8 KiB B = 24 KiB/CTA``, ``48 KiB/cluster``).
  - Blackwell datacenter 2-CTA ``tcgen05.mma.cta_group::2.kind::f8f6f4`` (``BM_CL=256, BN=128, K=32`` x 4 -> ``BK=128``),
    using empirically verified SMEM descriptor ``0x40004040_00010000`` (128B swizzle, version=1, SBO=1024B, LBO=1)
    and instruction descriptor ``0x10200010`` (E4M3 x E4M3 -> FP32, M=256, N=128, K-major A & B).
  - 4-stage TMEM accumulator ring (``512`` cols = ``4 x 128``) decoupling per-K-block FP32 scale promotion
    (``acc_outer += (scale_a[row, kb] * scale_b[nb, kb]) * acc_inner``) in 4 epilogue warps (``232`` regs/thr)
    from MMA/TMA producer warps (``40`` regs/thr).
  - Zero-bank-conflict ``sC`` staging (``18,432 B``, 144 B stride) for 100% coalesced 128-byte ``STG.128`` stores
    with arbitrary ``M >= 1`` and ragged expert boundary predication (zero host syncs, ``CUDAGraph``-safe).
  - Strictly standard-library Python: zero ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from ...base import TARGETS, EmitError
from ...ws.spec import (
    TCGEN05_VALID_TMEM_COLS,
    tmem_alloc_chunks,
    tmem_needs_exclusive,
    tmem_round_up_cols,
)
from ...ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_A_BYTES,
    BLOCKWISE_B_BYTES,
    BLOCKWISE_CLUSTER_TX_BYTES,
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
    BLOCKWISE_EPI_SC_BYTES,
    BLOCKWISE_MAX_EXPERTS,
    BLOCKWISE_STAGE_BYTES,
)

# Empirically verified SM100/SM103 tcgen05.mma.cta_group::2.kind::f8f6f4 ISA constants:
# - IDESC: M=256 (16<<24 = 0x10000000), N=128 (16<<17 = 0x00200000), D=FP32 (1<<4 = 0x10),
#          A=E4M3 (0), B=E4M3 (0), A/B K-major (0), no negation (0) -> 0x10200010.
# - SMEM DESC: 0x40004040_00010000 -> desc_hi = 0x40004040 (128B swizzle 2<<29, version=1 1<<14, SBO=1024B 64),
#              desc_lo = ((smem_addr >> 4) & 0x3FFF) | 0x00010000 (LBO=1 -> 16B).
_TCGEN05_IDESC_E4M3_256X128 = 0x10200010
_TCGEN05_SMEM_DESC_HI_128B = 0x40004040
_TCGEN05_SMEM_DESC_LO_LBO1 = 0x00010000

# Fixed 1024B-aligned SMEM layout offsets inside .extern .shared smem[]:
_OFF_AB_FULL = 0       # stages * 8 B (max 8 stages = 64 B)
_OFF_AB_EMPTY = 64     # stages * 8 B (max 8 stages = 64 B)
_OFF_ACC_FULL = 128    # acc_stages * 8 B (max 4 stages = 32 B)
_OFF_ACC_EMPTY = 192   # acc_stages * 8 B (max 4 stages = 32 B)
_OFF_TMEM_BUF = 256    # 4 B TMEM column base address
_OFF_TOTAL_TILES = 264  # 4 B grouped total_tiles
_OFF_TOTAL_MT = 268    # 4 B grouped total_m_tiles
_OFF_SOFF = 1024       # grouped: int32 sOff[BLOCKWISE_MAX_EXPERTS + 1] (2052 B)
_OFF_STILE_OFF = 3584  # grouped: int32 sTileOff[BLOCKWISE_MAX_EXPERTS + 1] (2052 B)
_HEADER_DENSE = 1024
_HEADER_GROUPED = 6144
_EPI_SC_ROW_STRIDE = 144  # bytes/row (72 BF16 or 36 FP32): 0 bank conflicts for 128-bit STS/LDS

__all__ = [
    "tcgen05_blockwise_fp8_entry_name",
    "tcgen05_blockwise_fp8_ptx",
    "tcgen05_blockwise_fp8_smem_bytes",
]


def _normalize_out_dtype(out_dtype: str) -> str:
    s = str(out_dtype).strip().lower()
    if s in ("bfloat16", "bf16"):
        return "bfloat16"
    if s in ("float32", "f32"):
        return "float32"
    raise ValueError(f"tcgen05_blockwise_fp8_ptx: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")


def tcgen05_blockwise_fp8_entry_name(*, out_dtype: str = "bfloat16", grouped: bool = False) -> str:
    """Canonical PTX entry symbol name for the 2-CTA ``tcgen05`` FP8 blockwise GEMM kernel."""
    norm = _normalize_out_dtype(out_dtype)
    mode = "grouped" if grouped else "dense"
    return f"sleek_tcgen05_fp8_blockwise_{mode}_{norm}"


def tcgen05_blockwise_fp8_smem_bytes(
    *,
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
) -> int:
    """Exact dynamic shared-memory bytes required at launch for ``(grouped, stages)``."""
    st = int(stages)
    if st < 2 or st > 8:
        raise ValueError(f"tcgen05_blockwise_fp8_smem_bytes: stages must be in 2..8, got {st}")
    header = _HEADER_GROUPED if grouped else _HEADER_DENSE
    return header + st * BLOCKWISE_STAGE_BYTES + BLOCKWISE_EPI_SC_BYTES


def _emit_tile_decode(prefix: str, *, grouped: bool) -> list[str]:
    """Emit persistent ``tile_id -> (m_base, m_end, nb, n_base[, exp_e])`` with 8-row L2 N-swizzle."""
    lines: list[str] = [
        # L2-friendly 8-M-tile swizzle along N (bijection over [0, total_m_tiles) x [0, n_tiles))
        "    shl.b32 %r_grp_sz, %r_ntiles, 3;",
        "    div.u32 %r_gid, %r_tid_tile, %r_grp_sz;",
        "    shl.b32 %r_fm, %r_gid, 3;",
        "    sub.u32 %r_gm, %r_total_mt, %r_fm;",
        "    min.u32 %r_gm, %r_gm, 8;",
        "    mul.lo.u32 %r_tmp, %r_gid, %r_grp_sz;",
        "    sub.u32 %r_ig, %r_tid_tile, %r_tmp;",
        "    rem.u32 %r_tmp, %r_ig, %r_gm;",
        "    add.u32 %r_gmt, %r_fm, %r_tmp;",
        "    div.u32 %r_nb, %r_ig, %r_gm;",
        "    shl.b32 %r_n_base, %r_nb, 7;",
    ]
    if not grouped:
        lines.extend(
            [
                "    shl.b32 %r_m_base, %r_gmt, 8;",
                "    mov.u32 %r_m_end, %r_M;",
            ]
        )
        return lines

    # Binary search sTileOff[0..E] for largest e with sTileOff[e] <= gmt < sTileOff[e+1]
    lines.extend(
        [
            "    mov.u32 %r_lo, 0;",
            "    mov.u32 %r_hi, %r_E;",
            f"{prefix}_BSEARCH:",
            "    add.u32 %r_tmp, %r_lo, 1;",
            "    setp.ge.u32 %p_tmp, %r_tmp, %r_hi;",
            f"    @%p_tmp bra {prefix}_BSEARCH_DONE;",
            "    add.u32 %r_mid, %r_lo, %r_hi;",
            "    shr.u32 %r_mid, %r_mid, 1;",
            "    shl.b32 %r_tmp, %r_mid, 2;",
            f"    add.u32 %r_sptr, %r_smem, {_OFF_STILE_OFF};",
            "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
            "    ld.shared.u32 %r_val, [%r_sptr];",
            "    setp.le.u32 %p_tmp, %r_val, %r_gmt;",
            "    selp.u32 %r_lo, %r_mid, %r_lo, %p_tmp;",
            "    selp.u32 %r_hi, %r_hi, %r_mid, %p_tmp;",
            f"    bra {prefix}_BSEARCH;",
            f"{prefix}_BSEARCH_DONE:",
            "    mov.u32 %r_exp, %r_lo;",
            "    shl.b32 %r_tmp, %r_exp, 2;",
            f"    add.u32 %r_sptr, %r_smem, {_OFF_STILE_OFF};",
            "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
            "    ld.shared.u32 %r_val, [%r_sptr];",
            "    sub.u32 %r_loc_mt, %r_gmt, %r_val;",
            f"    add.u32 %r_sptr, %r_smem, {_OFF_SOFF};",
            "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
            "    ld.shared.u32 %r_e0, [%r_sptr];",
            "    ld.shared.u32 %r_m_end, [%r_sptr+4];",
            "    shl.b32 %r_tmp, %r_loc_mt, 8;",
            "    add.u32 %r_m_base, %r_e0, %r_tmp;",
        ]
    )
    return lines


def _emit_epilogue_tmem_accumulate(*, allow_racy: bool) -> list[str]:
    """Emit 2x64 double-buffered ``tcgen05.ld.sync.aligned.32x32b.x32.b32`` + FP32 scale-promoted FMA."""
    lines: list[str] = []
    # Two halves: half=0 loads cols [0..31] into %in0..31 & cols [32..63] into %in32..63;
    # half=1 loads cols [64..95] into %in0..31 & cols [96..127] into %in32..63, then releases acc_empty.
    for half in (0, 1):
        c0 = half * 64
        c1 = c0 + 32
        in_lo = ", ".join(f"%in{j}" for j in range(32))
        in_hi = ", ".join(f"%in{j}" for j in range(32, 64))
        if c0 == 0:
            lines.append("    mov.b32 %b_tmem_c, %b_tmem_st;")
        else:
            lines.append(f"    add.u32 %b_tmem_c, %b_tmem_st, {c0};")
        lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{in_lo}}}, [%b_tmem_c];")
        lines.append(f"    add.u32 %b_tmem_c, %b_tmem_st, {c1};")
        lines.append(f"    tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{in_hi}}}, [%b_tmem_c];")
        if not allow_racy:
            lines.append("    tcgen05.wait::ld.sync.aligned;")
        if half == 1:
            # All 128 cols are now in registers; release acc_empty[acc_stage] on CTA 0 immediately!
            lines.append("    mbarrier.arrive.shared::cluster.b64 _, [%r_acc_empty_cl], 1;")
        for j in range(64):
            acc_idx = half * 64 + j
            lines.append(f"    fma.rn.f32 %acc{acc_idx}, %in{j}, %f_scale, %acc{acc_idx};")
    return lines


def _emit_epilogue_sc_store(*, out_dtype: str, sc_base: int) -> list[str]:
    """Emit zero-bank-conflict ``sC`` staged coalesced ``STG.128`` global stores."""
    lines: list[str] = [
        # row_lim = (cta_m_base < m_end) ? (m_end - cta_m_base) : 0
        "    setp.lt.u32 %p_tmp, %r_cta_m_base, %r_m_end;",
        "    sub.u32 %r_tmp, %r_m_end, %r_cta_m_base;",
        "    selp.u32 %r_row_lim, %r_tmp, 0, %p_tmp;",
        f"    add.u32 %r_sc_base, %r_smem, {sc_base};",
        f"    mul.lo.u32 %r_tmp, %r_tid, {_EPI_SC_ROW_STRIDE};",
        "    add.u32 %r_sc_wrow, %r_sc_base, %r_tmp;",
        "    and.b32 %r_cvec, %r_tid, 7;",
        "    shr.u32 %r_rbase, %r_tid, 3;",
        f"    mul.lo.u32 %r_tmp, %r_rbase, {_EPI_SC_ROW_STRIDE};",
        "    shl.b32 %r_val, %r_cvec, 4;",
        "    add.u32 %r_sc_rbase, %r_sc_base, %r_tmp;",
        "    add.u32 %r_sc_rbase, %r_sc_rbase, %r_val;",
    ]

    if out_dtype == "bfloat16":
        # 2 chunks of 64 BF16 columns = 128 bytes/row per chunk
        for ch in (0, 1):
            if ch > 0:
                lines.append("    bar.sync 1, 128;")
            col_off = ch * 64
            for v in range(8):
                base_j = col_off + v * 8
                lines.append(f"    cvt.rn.bf16x2.f32 %r_pk0, %acc{base_j + 1}, %acc{base_j};")
                lines.append(f"    cvt.rn.bf16x2.f32 %r_pk1, %acc{base_j + 3}, %acc{base_j + 2};")
                lines.append(f"    cvt.rn.bf16x2.f32 %r_pk2, %acc{base_j + 5}, %acc{base_j + 4};")
                lines.append(f"    cvt.rn.bf16x2.f32 %r_pk3, %acc{base_j + 7}, %acc{base_j + 6};")
                off_b = v * 16
                addr = f"[%r_sc_wrow+{off_b}]" if off_b else "[%r_sc_wrow]"
                lines.append(f"    st.shared.v4.b32 {addr}, {{%r_pk0, %r_pk1, %r_pk2, %r_pk3}};")
            lines.append("    bar.sync 1, 128;")
            lines.append("    shl.b32 %r_tmp, %r_cvec, 3;")
            lines.append(f"    add.u32 %r_col, %r_n_base, {col_off};" if col_off else "    mov.u32 %r_col, %r_n_base;")
            lines.append("    add.u32 %r_col, %r_col, %r_tmp;")
            lines.append("    cvt.u64.u32 %rd_col, %r_col;")
            for it in range(8):
                r_add = it * 16
                s_off = r_add * _EPI_SC_ROW_STRIDE
                s_addr = f"[%r_sc_rbase+{s_off}]" if s_off else "[%r_sc_rbase]"
                lines.append(f"    add.u32 %r_rr, %r_rbase, {r_add};" if r_add else "    mov.u32 %r_rr, %r_rbase;")
                lines.append("    setp.lt.u32 %p_st, %r_rr, %r_row_lim;")
                lines.append(f"    @!%p_st bra EPI_SKIP_BF_{ch}_{it};")
                lines.append(f"    ld.shared.v4.b32 {{%r_pk0, %r_pk1, %r_pk2, %r_pk3}}, {s_addr};")
                lines.append("    add.u32 %r_gr, %r_cta_m_base, %r_rr;")
                lines.append("    mul.wide.u32 %rd_tmp, %r_gr, %r_N;")
                lines.append("    add.u64 %rd_tmp, %rd_tmp, %rd_col;")
                lines.append("    shl.b64 %rd_tmp, %rd_tmp, 1;")
                lines.append("    add.u64 %rd_c, %rd_C, %rd_tmp;")
                lines.append("    st.global.v4.b32 [%rd_c], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};")
                lines.append(f"EPI_SKIP_BF_{ch}_{it}:")
    else:
        # 4 chunks of 32 FP32 columns = 128 bytes/row per chunk
        for ch in range(4):
            if ch > 0:
                lines.append("    bar.sync 1, 128;")
            col_off = ch * 32
            for v in range(8):
                base_j = col_off + v * 4
                off_b = v * 16
                addr = f"[%r_sc_wrow+{off_b}]" if off_b else "[%r_sc_wrow]"
                lines.append(
                    f"    st.shared.v4.f32 {addr}, "
                    f"{{%acc{base_j}, %acc{base_j + 1}, %acc{base_j + 2}, %acc{base_j + 3}}};"
                )
            lines.append("    bar.sync 1, 128;")
            lines.append("    shl.b32 %r_tmp, %r_cvec, 2;")
            lines.append(f"    add.u32 %r_col, %r_n_base, {col_off};" if col_off else "    mov.u32 %r_col, %r_n_base;")
            lines.append("    add.u32 %r_col, %r_col, %r_tmp;")
            lines.append("    cvt.u64.u32 %rd_col, %r_col;")
            for it in range(8):
                r_add = it * 16
                s_off = r_add * _EPI_SC_ROW_STRIDE
                s_addr = f"[%r_sc_rbase+{s_off}]" if s_off else "[%r_sc_rbase]"
                lines.append(f"    add.u32 %r_rr, %r_rbase, {r_add};" if r_add else "    mov.u32 %r_rr, %r_rbase;")
                lines.append("    setp.lt.u32 %p_st, %r_rr, %r_row_lim;")
                lines.append(f"    @!%p_st bra EPI_SKIP_F32_{ch}_{it};")
                lines.append(f"    ld.shared.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, {s_addr};")
                lines.append("    add.u32 %r_gr, %r_cta_m_base, %r_rr;")
                lines.append("    mul.wide.u32 %rd_tmp, %r_gr, %r_N;")
                lines.append("    add.u64 %rd_tmp, %rd_tmp, %rd_col;")
                lines.append("    shl.b64 %rd_tmp, %rd_tmp, 2;")
                lines.append("    add.u64 %rd_c, %rd_C, %rd_tmp;")
                lines.append("    st.global.v4.f32 [%rd_c], {%fv0, %fv1, %fv2, %fv3};")
                lines.append(f"EPI_SKIP_F32_{ch}_{it}:")
    # Ensure all 4 epilogue warps finish reading sC before any warp begins the next tile's sC write
    lines.append("    bar.sync 1, 128;")
    return lines


def tcgen05_blockwise_fp8_ptx(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
    allow_racy: bool = False,
) -> str:
    """Emit pure-PTX 8.8/9.5 zero-spill 2-CTA ``tcgen05`` DeepSeek FP8 Blockwise GEMM kernel.

    Parameters
    ----------
    target:
        Blackwell / Vera Rubin datacenter target (``"sm_100f"``, ``"sm_100a"``, ``"sm_103f"``,
        ``"sm_103a"``, ``"sm_107f"``, ``"sm_107a"``).
    out_dtype:
        Output element dtype: ``"bfloat16"`` or ``"float32"``.
    grouped:
        ``False`` for dense 2-D ``[M, K] @ [N, K]^T``; ``True`` for ragged MoE grouped
        ``[M_total, K] @ [E, N, K]^T`` with CSR ``expert_offsets[E + 1]`` and 3-D TMA for ``B``.
    stages:
        SMEM A/B pipeline stages in ``2..8`` (default ``6`` -> ``144 KiB`` SMEM ring).
    acc_stages:
        TMEM accumulator pipeline stages (default ``4`` -> ``512`` TMEM cols).
    rubin_aux_tmem_cols:
        Optional auxiliary TMEM columns reserved on Vera Rubin ``sm_107*`` (``0`` default;
        ``64`` with ``acc_stages=4`` emits a single PTX 9.5 ``.exclusive`` 576-col allocation).
    allow_racy:
        If ``True``, omits ``tcgen05.wait::ld.sync.aligned`` as a deliberate negative control
        for ``sleek_ptx`` ``SLK-TCGEN05-005`` verification. NEVER enable in production.
    """
    tgt_str = str(target)
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"tcgen05_blockwise_fp8_ptx requires sm_100*/sm_103*/sm_107*, got {tgt_str!r}",
            None,
            "target sm_100f, sm_103f, or sm_107f",
        )
    norm_out = _normalize_out_dtype(out_dtype)
    st = int(stages)
    ast = int(acc_stages)
    aux_cols = int(rubin_aux_tmem_cols)
    if st < 2 or st > 8:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: stages must be in 2..8, got {st}")
    if ast not in (1, 2, 4):
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: acc_stages must be in (1, 2, 4), got {ast}")
    if aux_cols < 0:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols must be >= 0, got {aux_cols}")

    tgt_obj = TARGETS.get(tgt_str)
    smem_cap = max(tgt_obj.smem_capacity, tgt_obj.max_cluster_smem_cap) if tgt_obj is not None else 232448
    need_smem = tcgen05_blockwise_fp8_smem_bytes(grouped=grouped, stages=st)
    if need_smem > smem_cap:
        raise EmitError(
            "E-WS",
            f"tcgen05_blockwise_fp8_ptx: stages={st} requires {need_smem} B SMEM > {smem_cap} B on {tgt_str}",
            None,
            "reduce stages or target sm_107f/sm_107a",
        )

    primary_tmem_cols = ast * 128
    tmem_max = tgt_obj.tmem_cols if tgt_obj is not None and tgt_obj.tmem_cols > 0 else 512
    if aux_cols > 0:
        if not tgt_str.startswith("sm_107"):
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} requires sm_107*, got {tgt_str!r}",
                None,
                "set rubin_aux_tmem_cols=0 or target sm_107f/sm_107a",
            )
        if aux_cols not in TCGEN05_VALID_TMEM_COLS:
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} must be in {sorted(TCGEN05_VALID_TMEM_COLS)}",
                None,
                "use rubin_aux_tmem_cols=64 (or 32)",
            )
    total_tmem_cols = tmem_round_up_cols(primary_tmem_cols + aux_cols, max_cols=tmem_max)
    tmem_alloc_chunks(total_tmem_cols, max_cols=tmem_max)
    use_exclusive_tmem = tmem_needs_exclusive(total_tmem_cols, max_cols=tmem_max)

    ptx_version = "9.5" if tgt_str.startswith("sm_107") else "8.8"
    desc_addr_mask = "0x7FFF" if tgt_str.startswith("sm_107") else "0x3FFF"

    entry_name = tcgen05_blockwise_fp8_entry_name(out_dtype=norm_out, grouped=grouped)
    header = _HEADER_GROUPED if grouped else _HEADER_DENSE
    sa_base = header
    sb_base = sa_base + st * BLOCKWISE_A_BYTES
    sc_base = sb_base + st * BLOCKWISE_B_BYTES
    acc_mask = ast - 1

    # Mbarrier initialization lines (thread 0 of each CTA)
    mbar_init_lines: list[str] = []
    for s_i in range(st):
        off_f = _OFF_AB_FULL + s_i * 8
        off_e = _OFF_AB_EMPTY + s_i * 8
        mbar_init_lines.append(
            f"    mbarrier.init.shared::cta.b64 [%r_smem+{off_f}], 1;"
            if off_f
            else "    mbarrier.init.shared::cta.b64 [%r_smem], 1;"
        )
        mbar_init_lines.append(f"    mbarrier.init.shared::cta.b64 [%r_smem+{off_e}], 1;")
    for a_i in range(ast):
        off_f = _OFF_ACC_FULL + a_i * 8
        off_e = _OFF_ACC_EMPTY + a_i * 8
        mbar_init_lines.append(f"    mbarrier.init.shared::cta.b64 [%r_smem+{off_f}], 1;")
        mbar_init_lines.append(f"    mbarrier.init.shared::cta.b64 [%r_smem+{off_e}], 256;")

    # Grouped CSR offsets -> SMEM prefix table setup (runs once in prologue before cluster sync)
    if grouped:
        extra_params = """    .param .u64 p_offsets,
    .param .u32 p_num_experts,"""
        grouped_prologue = f"""    // Load expert_offsets[0..E] into SMEM and build cumulative 256-row M-tile prefix table
    ld.param.u64 %rd_off, [p_offsets];
    ld.param.u32 %r_E, [p_num_experts];
    mov.u32 %r_i, %r_tid;
GRP_LD_OFF:
    setp.gt.u32 %p_tmp, %r_i, %r_E;
    @%p_tmp bra GRP_LD_OFF_DONE;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_tmp, %rd_off, %rd_tmp;
    ld.global.s32 %s_val, [%rd_tmp];
    max.s32 %s_val, %s_val, 0;
    mov.b32 %r_val, %s_val;
    min.u32 %r_val, %r_val, %r_M;
    shl.b32 %r_tmp, %r_i, 2;
    add.u32 %r_sptr, %r_smem, {_OFF_SOFF};
    add.u32 %r_sptr, %r_sptr, %r_tmp;
    st.shared.u32 [%r_sptr], %r_val;
    add.u32 %r_i, %r_i, 256;
    bra GRP_LD_OFF;
GRP_LD_OFF_DONE:
    bar.sync 0;

    setp.ne.u32 %p_tmp, %r_tid, 0;
    @%p_tmp bra GRP_PREFIX_DONE;
    st.shared.u32 [%r_smem+{_OFF_STILE_OFF}], 0;
    mov.u32 %r_acc_mt, 0;
    mov.u32 %r_i, 0;
GRP_PREFIX_LOOP:
    setp.ge.u32 %p_tmp, %r_i, %r_E;
    @%p_tmp bra GRP_PREFIX_STORE;
    shl.b32 %r_tmp, %r_i, 2;
    add.u32 %r_sptr, %r_smem, {_OFF_SOFF};
    add.u32 %r_sptr, %r_sptr, %r_tmp;
    ld.shared.u32 %r_e0, [%r_sptr];
    ld.shared.u32 %r_val, [%r_sptr+4];
    setp.gt.u32 %p_tmp, %r_val, %r_e0;
    sub.u32 %r_val, %r_val, %r_e0;
    selp.u32 %r_val, %r_val, 0, %p_tmp;
    add.u32 %r_val, %r_val, 255;
    shr.u32 %r_val, %r_val, 8;
    add.u32 %r_acc_mt, %r_acc_mt, %r_val;
    add.u32 %r_sptr, %r_smem, {_OFF_STILE_OFF + 4};
    add.u32 %r_sptr, %r_sptr, %r_tmp;
    st.shared.u32 [%r_sptr], %r_acc_mt;
    add.u32 %r_i, %r_i, 1;
    bra GRP_PREFIX_LOOP;
GRP_PREFIX_STORE:
    st.shared.u32 [%r_smem+{_OFF_TOTAL_MT}], %r_acc_mt;
    mul.lo.u32 %r_val, %r_acc_mt, %r_ntiles;
    st.shared.u32 [%r_smem+{_OFF_TOTAL_TILES}], %r_val;
GRP_PREFIX_DONE:
    bar.sync 0;
    ld.shared.u32 %r_total_mt, [%r_smem+{_OFF_TOTAL_MT}];
    ld.shared.u32 %r_total_tiles, [%r_smem+{_OFF_TOTAL_TILES}];"""
        tma_b_copy = (
            "    cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2 "
            "[%r_dst_b_cl], [%rd_tmap_b, {%r_k_col, %r_b_row_cta, %r_exp}], [%r_ab_full_ldr];"
        )
        sb_row_setup = """    mad.lo.u32 %r_tmp, %r_exp, %r_ntiles, %r_nb;
    mul.lo.u32 %r_tmp, %r_tmp, %r_kbn;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_sb_row, %rd_SB, %rd_tmp;"""
        grouped_regs = """    .reg .s32 %s_val;
    .reg .u32 %r_E, %r_i, %r_acc_mt, %r_lo, %r_hi, %r_mid, %r_exp, %r_loc_mt, %r_e0, %r_sptr;
    .reg .u64 %rd_off;"""
    else:
        extra_params = ""
        grouped_prologue = """    add.u32 %r_total_mt, %r_M, 255;
    shr.u32 %r_total_mt, %r_total_mt, 8;
    mul.lo.u32 %r_total_tiles, %r_total_mt, %r_ntiles;"""
        tma_b_copy = (
            "    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2 "
            "[%r_dst_b_cl], [%rd_tmap_b, {%r_k_col, %r_b_row_cta}], [%r_ab_full_ldr];"
        )
        sb_row_setup = """    mul.lo.u32 %r_tmp, %r_nb, %r_kbn;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    add.u64 %rd_sb_row, %rd_SB, %rd_tmp;"""
        grouped_regs = ""

    # 4 unrolled K=32 tcgen05.mma.cta_group::2.kind::f8f6f4 instructions per K=128 block
    mma_k_lines: list[str] = []
    for ks in range(4):
        k_off = ks * 2  # 32 bytes >> 4 = 2 in 16-byte descriptor units
        en_d = 0 if ks == 0 else 1
        if k_off == 0:
            mma_k_lines.append("    mov.b64 %bd_da, {%r_da_st, %b_desc_hi};")
            mma_k_lines.append("    mov.b64 %bd_db, {%r_db_st, %b_desc_hi};")
        else:
            mma_k_lines.append(f"    add.u32 %r_da_k, %r_da_st, {k_off};")
            mma_k_lines.append(f"    add.u32 %r_db_k, %r_db_st, {k_off};")
            mma_k_lines.append("    mov.b64 %bd_da, {%r_da_k, %b_desc_hi};")
            mma_k_lines.append("    mov.b64 %bd_db, {%r_db_k, %b_desc_hi};")
        mma_k_lines.append(f"    mov.pred %p_en_d, {en_d};")
        mma_k_lines.append(
            "    tcgen05.mma.cta_group::2.kind::f8f6f4 [%b_tmem_st], %bd_da, %bd_db, %b_idesc, %p_en_d;"
        )

    zero_outer = "\n".join(f"    mov.f32 %acc{j}, 0f00000000;" for j in range(128))
    tma_decode = "\n".join(_emit_tile_decode("TMA", grouped=grouped))
    epi_decode = "\n".join(_emit_tile_decode("EPI", grouped=grouped))
    epi_tmem_accum = "\n".join(_emit_epilogue_tmem_accumulate(allow_racy=allow_racy))
    epi_sc_store = "\n".join(_emit_epilogue_sc_store(out_dtype=norm_out, sc_base=sc_base))
    epi_extra_regs = (
        "    .reg .b32 %r_pk0, %r_pk1, %r_pk2, %r_pk3;"
        if norm_out == "bfloat16"
        else "    .reg .f32 %fv0, %fv1, %fv2, %fv3;"
    )
    if use_exclusive_tmem:
        tmem_alloc_block = (
            f"    tcgen05.alloc.cta_group::2.sync.aligned.exclusive.shared::cta.b32 [%r_smem+{_OFF_TMEM_BUF}], {total_tmem_cols};\n"
            "    tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;"
        )
        tmem_dealloc_block = (
            f"    tcgen05.dealloc.cta_group::2.sync.aligned.exclusive.b32 %b_tmem, {total_tmem_cols};"
        )
    else:
        tmem_alloc_block = (
            f"    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r_smem+{_OFF_TMEM_BUF}], {total_tmem_cols};\n"
            "    tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;"
        )
        tmem_dealloc_block = (
            f"    tcgen05.dealloc.cta_group::2.sync.aligned.b32 %b_tmem, {total_tmem_cols};"
        )

    return f"""
.version {ptx_version}
.target {tgt_str}
.address_size 64

.extern .shared .align 1024 .b8 smem[];

.visible .entry {entry_name}(
    .param .align 64 .b8 p_tmap_a[128],
    .param .align 64 .b8 p_tmap_b[128],
    .param .u64 p_sa,
    .param .u64 p_sb,
    .param .u64 p_c,
{extra_params}
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_kb_num
)
.reqntid 256, 1, 1
.reqnctapercluster 2, 1, 1
.minnctapersm 1
{{
    .reg .pred %p_tmp, %p_epi, %p_t0, %p_w4, %p_ldr, %p_el, %p_arm, %p_done, %p_en_d, %p_row_inb, %p_st;
    .reg .b16 %h_mcast;
    .reg .b32 %b_tmem, %b_tmem_row, %b_tmem_st, %b_tmem_c, %b_idesc, %b_desc_hi;
    .reg .u32 %r_tid, %r_warp, %r_rank, %r_bidx, %r_gdim, %r_cid, %r_nc, %r_smem;
    .reg .u32 %r_M, %r_N, %r_K, %r_kbn, %r_ntiles, %r_total_mt, %r_total_tiles;
    .reg .u32 %r_tid_tile, %r_grp_sz, %r_gid, %r_fm, %r_gm, %r_ig, %r_gmt, %r_nb, %r_m_base, %r_m_end, %r_n_base;
    .reg .u32 %r_kb, %r_ab_st, %r_ab_ph, %r_acc_st, %r_acc_ph, %r_tail_i, %r_el, %r_tmp, %r_val;
    .reg .u32 %r_smem_cl_this, %r_smem_cl_ldr, %r_ab_empty, %r_ab_full_cta, %r_ab_full_ldr;
    .reg .u32 %r_dst_a_cl, %r_dst_b_cl, %r_a_row_cta, %r_b_row_cta, %r_k_col;
    .reg .u32 %r_da0_lo, %r_db0_lo, %r_da_st, %r_db_st, %r_da_k, %r_db_k, %r_mbar_c;
    .reg .u32 %r_acc_full, %r_acc_empty_ldr0, %r_acc_empty_cl, %r_cta_m_base, %r_my_row, %r_row_lim;
    .reg .u32 %r_sc_base, %r_sc_wrow, %r_cvec, %r_rbase, %r_sc_rbase, %r_col, %r_rr, %r_gr;
    .reg .u64 %rd_tmap_a, %rd_tmap_b, %rd_SA, %rd_SB, %rd_C, %rd_sa_row, %rd_sb_row, %rd_c, %rd_col, %rd_tmp;
    .reg .b64 %bd_da, %bd_db;
    .reg .f32 %f_sa, %f_sb, %f_scale;
    .reg .f32 %in<64>;
    .reg .f32 %acc<128>;
{epi_extra_regs}
{grouped_regs}

    // ---- Common Prologue (all 256 threads in both CTAs of cluster) ----
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    mov.u32 %r_rank, %cluster_ctarank;
    mov.u32 %r_bidx, %ctaid.x;
    mov.u32 %r_gdim, %nctaid.x;
    shr.u32 %r_cid, %r_bidx, 1;
    shr.u32 %r_nc, %r_gdim, 1;
    mov.u32 %r_smem, smem;

    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_K, [p_k];
    ld.param.u32 %r_kbn, [p_kb_num];
    shr.u32 %r_ntiles, %r_N, 7;

    // Initialize SMEM mbarriers once on thread 0
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra AFTER_MBAR_INIT;
{chr(10).join(mbar_init_lines)}
AFTER_MBAR_INIT:

{grouped_prologue}

    // Publish mbarrier initializations cluster-wide before any CTA accesses peer mbarriers
    fence.mbarrier_init.release.cluster;
    barrier.cluster.arrive.relaxed.aligned;
    barrier.cluster.wait.acquire.aligned;

    // Cooperatively allocate TMEM columns from warp 4 on BOTH CTAs
    setp.eq.u32 %p_w4, %r_warp, 4;
    @!%p_w4 bra AFTER_TMEM_ALLOC;
{tmem_alloc_block}
AFTER_TMEM_ALLOC:
    bar.sync 2, 256;
    ld.shared.b32 %b_tmem, [%r_smem+{_OFF_TMEM_BUF}];

    // ---- Warp-Specialized Dispatch (no reconvergence between WG0@232r and WG1@40r) ----
    setp.lt.u32 %p_epi, %r_warp, 4;
    @%p_epi bra ROLE_EPILOGUE;

    // Warpgroup 1 (warps 4..7): donate registers down to 40/thread
    setmaxnreg.dec.sync.aligned.u32 40;
    setp.eq.u32 %p_tmp, %r_warp, 5;
    @%p_tmp bra ROLE_TMA;
    setp.eq.u32 %p_ldr, %r_rank, 0;
    and.pred %p_tmp, %p_w4, %p_ldr;
    @%p_tmp bra ROLE_MMA;
    bra ROLE_WG1_EXIT;

    // =========================================================================
    // ROLE 1: Hardware 2-CTA TMA Loader (Warp 5 on BOTH CTAs, 40 regs/thr)
    // =========================================================================
ROLE_TMA:
    cvta.param.u64 %rd_tmap_a, p_tmap_a;
    cvta.param.u64 %rd_tmap_b, p_tmap_b;
    mapa.shared::cluster.u32 %r_smem_cl_this, %r_smem, %r_rank;
    mapa.shared::cluster.u32 %r_smem_cl_ldr, %r_smem, 0;
    setp.eq.u32 %p_ldr, %r_rank, 0;

    mov.u32 %r_ab_st, 0;
    mov.u32 %r_ab_ph, 1;
    mov.u32 %r_tid_tile, %r_cid;

TMA_TILE_LOOP:
    setp.ge.u32 %p_tmp, %r_tid_tile, %r_total_tiles;
    @%p_tmp bra TMA_TAIL_DRAIN;

{tma_decode}
    shl.b32 %r_tmp, %r_rank, 7;
    add.u32 %r_a_row_cta, %r_m_base, %r_tmp;
    shl.b32 %r_tmp, %r_rank, 6;
    add.u32 %r_b_row_cta, %r_n_base, %r_tmp;

    mov.u32 %r_kb, 0;
TMA_K_LOOP:
    setp.ge.u32 %p_tmp, %r_kb, %r_kbn;
    @%p_tmp bra TMA_NEXT_TILE;

    shl.b32 %r_tmp, %r_ab_st, 3;
    add.u32 %r_ab_empty, %r_smem, {_OFF_AB_EMPTY};
    add.u32 %r_ab_empty, %r_ab_empty, %r_tmp;
TMA_WAIT_EMPTY:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_ab_empty], %r_ab_ph;
    @!%p_done bra TMA_WAIT_EMPTY;

    elect.sync %r_el|%p_el, 0xFFFFFFFF;
    and.pred %p_arm, %p_el, %p_ldr;
    @!%p_arm bra TMA_AFTER_ARM;
    add.u32 %r_ab_full_cta, %r_smem, %r_tmp;
    mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%r_ab_full_cta], {BLOCKWISE_CLUSTER_TX_BYTES};
TMA_AFTER_ARM:
    @!%p_el bra TMA_AFTER_ISSUE;
    add.u32 %r_ab_full_ldr, %r_smem_cl_ldr, %r_tmp;
    shl.b32 %r_val, %r_ab_st, 14;
    add.u32 %r_dst_a_cl, %r_smem_cl_this, {sa_base};
    add.u32 %r_dst_a_cl, %r_dst_a_cl, %r_val;
    shl.b32 %r_val, %r_ab_st, 13;
    add.u32 %r_dst_b_cl, %r_smem_cl_this, {sb_base};
    add.u32 %r_dst_b_cl, %r_dst_b_cl, %r_val;
    shl.b32 %r_k_col, %r_kb, 7;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2 [%r_dst_a_cl], [%rd_tmap_a, {{%r_k_col, %r_a_row_cta}}], [%r_ab_full_ldr];
{tma_b_copy}
TMA_AFTER_ISSUE:

    add.u32 %r_ab_st, %r_ab_st, 1;
    setp.eq.u32 %p_tmp, %r_ab_st, {st};
    selp.u32 %r_ab_st, 0, %r_ab_st, %p_tmp;
    xor.b32 %r_val, %r_ab_ph, 1;
    selp.u32 %r_ab_ph, %r_val, %r_ab_ph, %p_tmp;

    add.u32 %r_kb, %r_kb, 1;
    bra TMA_K_LOOP;

TMA_NEXT_TILE:
    add.u32 %r_tid_tile, %r_tid_tile, %r_nc;
    bra TMA_TILE_LOOP;

TMA_TAIL_DRAIN:
    mov.u32 %r_tail_i, 0;
TMA_TAIL_LOOP:
    setp.ge.u32 %p_tmp, %r_tail_i, {st};
    @%p_tmp bra ROLE_WG1_EXIT;
    shl.b32 %r_tmp, %r_ab_st, 3;
    add.u32 %r_ab_empty, %r_smem, {_OFF_AB_EMPTY};
    add.u32 %r_ab_empty, %r_ab_empty, %r_tmp;
TMA_TAIL_WAIT:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_ab_empty], %r_ab_ph;
    @!%p_done bra TMA_TAIL_WAIT;
    add.u32 %r_ab_st, %r_ab_st, 1;
    setp.eq.u32 %p_tmp, %r_ab_st, {st};
    selp.u32 %r_ab_st, 0, %r_ab_st, %p_tmp;
    xor.b32 %r_val, %r_ab_ph, 1;
    selp.u32 %r_ab_ph, %r_val, %r_ab_ph, %p_tmp;
    add.u32 %r_tail_i, %r_tail_i, 1;
    bra TMA_TAIL_LOOP;

    // =========================================================================
    // ROLE 2: 2-CTA tcgen05 MMA Issuer (Warp 4 on CTA 0 ONLY, 40 regs/thr)
    // =========================================================================
ROLE_MMA:
    mov.b32 %b_idesc, {_TCGEN05_IDESC_E4M3_256X128:#010x};
    mov.b32 %b_desc_hi, {_TCGEN05_SMEM_DESC_HI_128B:#010x};
    mov.b16 %h_mcast, 3;

    add.u32 %r_tmp, %r_smem, {sa_base};
    shr.u32 %r_da0_lo, %r_tmp, 4;
    and.b32 %r_da0_lo, %r_da0_lo, {desc_addr_mask};
    or.b32 %r_da0_lo, %r_da0_lo, {_TCGEN05_SMEM_DESC_LO_LBO1:#010x};
    add.u32 %r_tmp, %r_smem, {sb_base};
    shr.u32 %r_db0_lo, %r_tmp, 4;
    and.b32 %r_db0_lo, %r_db0_lo, {desc_addr_mask};
    or.b32 %r_db0_lo, %r_db0_lo, {_TCGEN05_SMEM_DESC_LO_LBO1:#010x};

    mov.u32 %r_ab_st, 0;
    mov.u32 %r_ab_ph, 0;
    mov.u32 %r_acc_st, 0;
    mov.u32 %r_acc_ph, 1;
    mov.u32 %r_tid_tile, %r_cid;

MMA_TILE_LOOP:
    setp.ge.u32 %p_tmp, %r_tid_tile, %r_total_tiles;
    @%p_tmp bra MMA_TAIL_DRAIN;

    mov.u32 %r_kb, 0;
MMA_K_LOOP:
    setp.ge.u32 %p_tmp, %r_kb, %r_kbn;
    @%p_tmp bra MMA_NEXT_TILE;

    // Wait for TMEM acc stage empty (released by both CTAs' 128 epilogue threads)
    shl.b32 %r_tmp, %r_acc_st, 3;
    add.u32 %r_mbar_c, %r_smem, {_OFF_ACC_EMPTY};
    add.u32 %r_mbar_c, %r_mbar_c, %r_tmp;
MMA_WAIT_ACC_EMPTY:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_mbar_c], %r_acc_ph;
    @!%p_done bra MMA_WAIT_ACC_EMPTY;
    tcgen05.fence::after_thread_sync;

    // Wait for 2-CTA TMA stage full (48 KiB cluster tx completed on CTA 0)
    shl.b32 %r_val, %r_ab_st, 3;
    add.u32 %r_mbar_c, %r_smem, %r_val;
MMA_WAIT_AB_FULL:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_mbar_c], %r_ab_ph;
    @!%p_done bra MMA_WAIT_AB_FULL;

    elect.sync %r_el|%p_el, 0xFFFFFFFF;
    @!%p_el bra MMA_AFTER_ISSUE;

    shl.b32 %r_tmp, %r_acc_st, 7;
    add.u32 %b_tmem_st, %b_tmem, %r_tmp;
    shl.b32 %r_tmp, %r_ab_st, 10;
    add.u32 %r_da_st, %r_da0_lo, %r_tmp;
    shl.b32 %r_tmp, %r_ab_st, 9;
    add.u32 %r_db_st, %r_db0_lo, %r_tmp;

{chr(10).join(mma_k_lines)}

    // Multicast-commit ab_empty[ab_st] and acc_full[acc_st] to BOTH CTAs (mask=3)
    add.u32 %r_mbar_c, %r_smem, {_OFF_AB_EMPTY};
    add.u32 %r_mbar_c, %r_mbar_c, %r_val;
    tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mbar_c], %h_mcast;

    shl.b32 %r_tmp, %r_acc_st, 3;
    add.u32 %r_mbar_c, %r_smem, {_OFF_ACC_FULL};
    add.u32 %r_mbar_c, %r_mbar_c, %r_tmp;
    tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_mbar_c], %h_mcast;
MMA_AFTER_ISSUE:

    // Advance ab_stage (mod {st}) and acc_stage (mod {ast})
    add.u32 %r_ab_st, %r_ab_st, 1;
    setp.eq.u32 %p_tmp, %r_ab_st, {st};
    selp.u32 %r_ab_st, 0, %r_ab_st, %p_tmp;
    xor.b32 %r_val, %r_ab_ph, 1;
    selp.u32 %r_ab_ph, %r_val, %r_ab_ph, %p_tmp;

    add.u32 %r_acc_st, %r_acc_st, 1;
    and.b32 %r_acc_st, %r_acc_st, {acc_mask};
    setp.eq.u32 %p_tmp, %r_acc_st, 0;
    xor.b32 %r_val, %r_acc_ph, 1;
    selp.u32 %r_acc_ph, %r_val, %r_acc_ph, %p_tmp;

    add.u32 %r_kb, %r_kb, 1;
    bra MMA_K_LOOP;

MMA_NEXT_TILE:
    add.u32 %r_tid_tile, %r_tid_tile, %r_nc;
    bra MMA_TILE_LOOP;

MMA_TAIL_DRAIN:
    mov.u32 %r_tail_i, 0;
MMA_TAIL_LOOP:
    setp.ge.u32 %p_tmp, %r_tail_i, {ast};
    @%p_tmp bra ROLE_WG1_EXIT;
    shl.b32 %r_tmp, %r_acc_st, 3;
    add.u32 %r_mbar_c, %r_smem, {_OFF_ACC_EMPTY};
    add.u32 %r_mbar_c, %r_mbar_c, %r_tmp;
MMA_TAIL_WAIT:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_mbar_c], %r_acc_ph;
    @!%p_done bra MMA_TAIL_WAIT;
    add.u32 %r_acc_st, %r_acc_st, 1;
    and.b32 %r_acc_st, %r_acc_st, {acc_mask};
    setp.eq.u32 %p_tmp, %r_acc_st, 0;
    xor.b32 %r_val, %r_acc_ph, 1;
    selp.u32 %r_acc_ph, %r_val, %r_acc_ph, %p_tmp;
    add.u32 %r_tail_i, %r_tail_i, 1;
    bra MMA_TAIL_LOOP;

    // ---- Warpgroup 1 Exit (40 regs/thr): cluster sync -> warp 4 TMEM dealloc -> cluster sync ----
ROLE_WG1_EXIT:
    barrier.cluster.arrive.relaxed.aligned;
    barrier.cluster.wait.acquire.aligned;
    @!%p_w4 bra WG1_AFTER_DEALLOC;
{tmem_dealloc_block}
WG1_AFTER_DEALLOC:
    barrier.cluster.arrive.relaxed.aligned;
    barrier.cluster.wait.acquire.aligned;
    ret;

    // =========================================================================
    // ROLE 3: FP32 Blockwise Scale-Promoting Epilogue (Warps 0..3, 232 regs/thr)
    // =========================================================================
ROLE_EPILOGUE:
    setmaxnreg.inc.sync.aligned.u32 232;
    ld.param.u64 %rd_SA, [p_sa];
    ld.param.u64 %rd_SB, [p_sb];
    ld.param.u64 %rd_C, [p_c];

    shl.b32 %r_tmp, %r_warp, 21;
    add.u32 %b_tmem_row, %b_tmem, %r_tmp;
    add.u32 %r_tmp, %r_smem, {_OFF_ACC_EMPTY};
    mapa.shared::cluster.u32 %r_acc_empty_ldr0, %r_tmp, 0;

    mov.u32 %r_acc_st, 0;
    mov.u32 %r_acc_ph, 0;
    mov.u32 %r_tid_tile, %r_cid;

EPI_TILE_LOOP:
    setp.ge.u32 %p_tmp, %r_tid_tile, %r_total_tiles;
    @%p_tmp bra ROLE_EPI_EXIT;

{epi_decode}
    shl.b32 %r_tmp, %r_rank, 7;
    add.u32 %r_cta_m_base, %r_m_base, %r_tmp;
    add.u32 %r_my_row, %r_cta_m_base, %r_tid;
    setp.lt.u32 %p_row_inb, %r_my_row, %r_m_end;

    mul.wide.u32 %rd_tmp, %r_my_row, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_row, %rd_SA, %rd_tmp;
{sb_row_setup}

{zero_outer}

    mov.u32 %r_kb, 0;
EPI_K_LOOP:
    setp.ge.u32 %p_tmp, %r_kb, %r_kbn;
    @%p_tmp bra EPI_STORE;

    shl.b32 %r_tmp, %r_acc_st, 3;
    add.u32 %r_acc_full, %r_smem, {_OFF_ACC_FULL};
    add.u32 %r_acc_full, %r_acc_full, %r_tmp;
    add.u32 %r_acc_empty_cl, %r_acc_empty_ldr0, %r_tmp;
EPI_WAIT_ACC_FULL:
    mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_acc_full], %r_acc_ph;
    @!%p_done bra EPI_WAIT_ACC_FULL;
    tcgen05.fence::after_thread_sync;

    // Load 1x128 activation scale (predicated) & 128x128 weight scale for this K-block
    ld.global.f32 %f_sb, [%rd_sb_row];
    mov.f32 %f_sa, 0f00000000;
    @%p_row_inb ld.global.f32 %f_sa, [%rd_sa_row];
    mul.f32 %f_scale, %f_sa, %f_sb;

    shl.b32 %r_tmp, %r_acc_st, 7;
    add.u32 %b_tmem_st, %b_tmem_row, %r_tmp;
{epi_tmem_accum}

    add.u64 %rd_sa_row, %rd_sa_row, 4;
    add.u64 %rd_sb_row, %rd_sb_row, 4;

    add.u32 %r_acc_st, %r_acc_st, 1;
    and.b32 %r_acc_st, %r_acc_st, {acc_mask};
    setp.eq.u32 %p_tmp, %r_acc_st, 0;
    xor.b32 %r_val, %r_acc_ph, 1;
    selp.u32 %r_acc_ph, %r_val, %r_acc_ph, %p_tmp;

    add.u32 %r_kb, %r_kb, 1;
    bra EPI_K_LOOP;

EPI_STORE:
{epi_sc_store}

    add.u32 %r_tid_tile, %r_tid_tile, %r_nc;
    bra EPI_TILE_LOOP;

ROLE_EPI_EXIT:
    barrier.cluster.arrive.relaxed.aligned;
    barrier.cluster.wait.acquire.aligned;
    barrier.cluster.arrive.relaxed.aligned;
    barrier.cluster.wait.acquire.aligned;
    ret;
}}
"""
