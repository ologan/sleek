# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX emitters and NumPy CPU oracle for GPU-side dynamic CSR ``BlockMask`` construction.

Standard-library only at import time (NumPy is imported lazily inside oracle helpers so
``sleek.dsl`` / ``sleek.dsl.block_mask`` stay pure-stdlib). Device-side allocation, kernel
caching, and CUDA launching live in :mod:`sleek.dsl._device.block_mask_gpu`.

Architecture (4-kernel pure-PTX 8.8/9.5 pipeline, zero host sync, zero allocations, ``0 B`` spills):
  1. ``doc_block_state``      : 128-thread CTA per tile ``(b, qb, kb)`` classifies every tile in
                                ``{0=EMPTY, 1=PARTIAL, 2=FULL}`` for arbitrary (even non-monotonic)
                                ``doc_id[B, L]`` with ``doc_id < 0`` padded/inactive slots.
  2. ``doc_block_csr_fwd``    : 1 thread per ``(b, qb)`` packs ``kv_num_blocks`` & bit-31-tagged
                                ``kv_indices`` and zero-fills unused trailing slots.
  3. ``doc_block_csr_bwd_rank``: 1 thread per ``(b, qb)`` computes exact exclusive prefix ranks
                                ``rank_grid[b, 0, qb, kb] = count(kb' < kb : state[b, 0, qb, kb'] > 0)``.
  4. ``doc_block_csr_bwd_pack``: 1 thread per ``(b, kb)`` packs ``q_num_blocks``, bit-31-tagged
                                ``q_indices``, and deterministic backward semaphore ranks ``q_sem_ranks``,
                                zero-filling unused trailing slots.

Negative ``doc_id`` semantics:
  - Positions with ``doc_id[b, pos] < 0`` (e.g. ``-1`` padded tails in dynamic packed sequences)
    are treated as unconditionally masked (never match any query or key, including other ``-1``
    slots), so tiles consisting solely of ``doc_id < 0`` slots are classified ``0 (EMPTY)`` and
    skipped in ``O(1)``.
  - For non-negative ``doc_id >= 0``, tile states and CSR buffers match CPU
    :func:`sleek.dsl.block_mask.document_block_mask` / :func:`create_block_mask` bit-for-bit
    (including boundary partial tiles when ``L % q_block_size != 0`` or ``L % kv_block_size != 0``
    being marked ``1 (PARTIAL)`` rather than ``2 (FULL)``). Note that CPU ``create_block_mask``
    checks ``doc_id[q] == doc_id[k]`` directly without excluding negative IDs unless combined
    with a ``mask_mod``; :func:`document_block_mask_state_numpy` provides the exact CPU reference
    matching GPU ``doc_id < 0`` masking semantics.
"""
from __future__ import annotations

from typing import Any

from .block_mask import _build_csr_from_state

DOC_BLOCK_MASK_PTX_ENTRIES: tuple[str, ...] = (
    "doc_block_state",
    "doc_block_csr_fwd",
    "doc_block_csr_bwd_rank",
    "doc_block_csr_bwd_pack",
)


def _ptx_version(target: str) -> str:
    tgt = str(target).strip().lower()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _normalize_target(target: str) -> str:
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"target must be a non-empty SM architecture string, got {target!r}")
    return target.strip()


def _make_doc_mask_mod(causal: bool, window: int) -> Any:
    """Build symbolic ``ScoreCond`` matching :func:`document_block_mask` for ``causal`` & ``window``."""
    w = int(window)
    if not causal and w <= 0:
        return None
    from .._core.score_mod import K_POS, Q_POS

    if causal and w > 0:
        return (K_POS <= Q_POS) & ((Q_POS - K_POS) < w)
    if causal:
        return K_POS <= Q_POS
    return abs(Q_POS - K_POS) < w


# ---------------------------------------------------------------------------
# Pure-PTX 8.8 / 9.5 Kernels (0 B stack/spills across sm_120a/100f/103f/107f)
# ---------------------------------------------------------------------------


def emit_doc_block_state_ptx(target: str) -> str:
    """Emit pure-PTX ``doc_block_state`` tile classifier (128-thread CTA per ``(b, qb, kb)``)."""
    tgt = _normalize_target(target)
    ver = _ptx_version(tgt)
    return f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry doc_block_state(
    .param .u64 p_doc_id,
    .param .u64 p_state,
    .param .s32 p_L,
    .param .s32 p_BQ,
    .param .s32 p_BKV,
    .param .s32 p_NQ,
    .param .s32 p_NKV,
    .param .s32 p_causal,
    .param .s32 p_window
)
.maxntid 128, 1, 1
{{
    .shared .align 4 .u32 s_any[4];
    .shared .align 4 .u32 s_all[4];

    .reg .pred %p<12>;
    .reg .s32 %r<24>;
    .reg .u32 %u<14>;
    .reg .u64 %rd<10>;

    mov.u32 %u0, %tid.x;
    mov.u32 %u1, %ctaid.x;
    mov.u32 %u2, %ctaid.y;
    mov.u32 %u3, %ctaid.z;

    ld.param.u64 %rd0, [p_doc_id];
    ld.param.u64 %rd1, [p_state];
    ld.param.s32 %r0, [p_L];
    ld.param.s32 %r1, [p_BQ];
    ld.param.s32 %r2, [p_BKV];
    ld.param.s32 %r3, [p_NQ];
    ld.param.s32 %r4, [p_NKV];
    ld.param.s32 %r5, [p_causal];
    ld.param.s32 %r6, [p_window];

    mov.b32 %r7, %u1;
    mov.b32 %r8, %u2;
    mov.b32 %r9, %u3;

    // Tile bounds [q_lo, q_hi) x [k_lo, k_hi) (uniform across the CTA)
    mul.lo.s32 %r10, %r8, %r1;
    add.s32 %r11, %r10, %r1;
    min.s32 %r11, %r11, %r0;

    mul.lo.s32 %r12, %r7, %r2;
    add.s32 %r13, %r12, %r2;
    min.s32 %r13, %r13, %r0;

    // Output cell pointer: &state[(b * NQ + qb) * NKV + kb]
    mul.lo.s32 %r14, %r9, %r3;
    add.s32 %r14, %r14, %r8;
    mul.wide.s32 %rd2, %r14, %r4;
    cvt.s64.s32 %rd3, %r7;
    add.u64 %rd2, %rd2, %rd3;
    add.u64 %rd2, %rd1, %rd2;

    // Guard degenerate bounds (uniform)
    setp.ge.s32 %p0, %r10, %r11;
    @%p0 bra FAST_EMPTY;
    setp.ge.s32 %p0, %r12, %r13;
    @%p0 bra FAST_EMPTY;

    // Uniform O(1) causal fast-reject: k_lo >= q_hi => every (q, k) has k > q
    setp.ne.s32 %p1, %r5, 0;
    setp.ge.s32 %p2, %r12, %r11;
    and.pred %p0, %p1, %p2;
    @%p0 bra FAST_EMPTY;

    // Uniform O(1) window fast-reject: abs(q - k) >= window for all (q, k) in tile
    setp.gt.s32 %p3, %r6, 0;
    @!%p3 bra SKIP_WIN_FAST;
    sub.s32 %r15, %r10, %r13;
    add.s32 %r15, %r15, 1;
    setp.ge.s32 %p0, %r15, %r6;
    @%p0 bra FAST_EMPTY;
    @%p1 bra SKIP_WIN_FAST;
    sub.s32 %r15, %r12, %r11;
    add.s32 %r15, %r15, 1;
    setp.ge.s32 %p0, %r15, %r6;
    @%p0 bra FAST_EMPTY;
SKIP_WIN_FAST:

    // Base pointer to doc_id[b, 0]
    mul.wide.s32 %rd4, %r9, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.u32 %u4, 0;
    mov.u32 %u5, 1;
    mov.b32 %r16, %u0;
    add.s32 %r16, %r10, %r16;

Q_LOOP:
    setp.ge.s32 %p0, %r16, %r11;
    @%p0 bra Q_DONE;

    cvt.s64.s32 %rd5, %r16;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.s32 %r17, [%rd5];

    // Negative doc_id marks an inactive/padded slot: entire row q is masked
    setp.lt.s32 %p0, %r17, 0;
    @!%p0 bra Q_VALID;
    mov.u32 %u5, 0;
    bra Q_NEXT;

Q_VALID:
    mov.s32 %r18, %r12;
    cvt.s64.s32 %rd6, %r12;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd4, %rd6;

K_LOOP:
    setp.ge.s32 %p0, %r18, %r13;
    @%p0 bra Q_NEXT;

    ld.global.s32 %r19, [%rd6];
    // Since dq >= 0 here, (dk == dq) implies (dk >= 0 && dq == dk)
    setp.eq.s32 %p4, %r19, %r17;

    // Causal condition: (!causal) || (k <= q)
    setp.le.s32 %p5, %r18, %r16;
    not.pred %p6, %p1;
    or.pred %p5, %p5, %p6;
    and.pred %p4, %p4, %p5;

    // Window condition: (window <= 0) || (abs(q - k) < window)
    sub.s32 %r20, %r16, %r18;
    abs.s32 %r20, %r20;
    setp.lt.s32 %p7, %r20, %r6;
    not.pred %p8, %p3;
    or.pred %p7, %p7, %p8;
    and.pred %p4, %p4, %p7;

    selp.u32 %u6, 1, %u4, %p4;
    mov.u32 %u4, %u6;
    selp.u32 %u7, %u5, 0, %p4;
    mov.u32 %u5, %u7;

    // Once a thread observes both an active and a masked pair, the tile is guaranteed PARTIAL
    setp.ne.u32 %p9, %u4, 0;
    setp.eq.u32 %p10, %u5, 0;
    and.pred %p11, %p9, %p10;
    @%p11 bra Q_DONE;

    add.s32 %r18, %r18, 1;
    add.u64 %rd6, %rd6, 4;
    bra K_LOOP;

Q_NEXT:
    add.s32 %r16, %r16, 128;
    bra Q_LOOP;

Q_DONE:
    // Full-warp vote across all 4 warps (all 128 threads converge here)
    setp.ne.u32 %p4, %u4, 0;
    vote.sync.any.pred %p5, %p4, 0xffffffff;
    selp.u32 %u8, 1, 0, %p5;

    setp.ne.u32 %p6, %u5, 0;
    vote.sync.all.pred %p7, %p6, 0xffffffff;
    selp.u32 %u9, 1, 0, %p7;

    and.b32 %u10, %u0, 31;
    shr.u32 %u11, %u0, 5;
    setp.eq.u32 %p0, %u10, 0;
    @!%p0 bra SKIP_SH_ST;
    mul.wide.u32 %rd7, %u11, 4;
    mov.u64 %rd8, s_any;
    add.u64 %rd8, %rd8, %rd7;
    st.shared.u32 [%rd8], %u8;
    mov.u64 %rd9, s_all;
    add.u64 %rd9, %rd9, %rd7;
    st.shared.u32 [%rd9], %u9;
SKIP_SH_ST:
    bar.sync 0;

    setp.eq.u32 %p0, %u0, 0;
    @!%p0 bra DONE;

    ld.shared.u32 %u4, [s_any+0];
    ld.shared.u32 %u6, [s_any+4];
    or.b32 %u4, %u4, %u6;
    ld.shared.u32 %u6, [s_any+8];
    or.b32 %u4, %u4, %u6;
    ld.shared.u32 %u6, [s_any+12];
    or.b32 %u4, %u4, %u6;

    ld.shared.u32 %u5, [s_all+0];
    ld.shared.u32 %u6, [s_all+4];
    and.b32 %u5, %u5, %u6;
    ld.shared.u32 %u6, [s_all+8];
    and.b32 %u5, %u5, %u6;
    ld.shared.u32 %u6, [s_all+12];
    and.b32 %u5, %u5, %u6;

    // Boundary partial tiles (q_hi - q_lo < BQ || k_hi - k_lo < BKV) stay PARTIAL (1), matching CPU BlockMask
    sub.s32 %r21, %r11, %r10;
    sub.s32 %r22, %r13, %r12;
    setp.eq.s32 %p4, %r21, %r1;
    setp.eq.s32 %p5, %r22, %r2;
    and.pred %p4, %p4, %p5;
    setp.ne.u32 %p6, %u5, 0;
    and.pred %p4, %p4, %p6;
    setp.ne.u32 %p7, %u4, 0;
    selp.u32 %u12, 2, 1, %p4;
    selp.u32 %u12, %u12, 0, %p7;
    st.global.u8 [%rd2], %u12;
    bra DONE;

FAST_EMPTY:
    setp.eq.u32 %p0, %u0, 0;
    @!%p0 bra DONE;
    mov.u32 %u12, 0;
    st.global.u8 [%rd2], %u12;

DONE:
    ret;
}}
"""


def emit_doc_block_csr_fwd_ptx(target: str) -> str:
    """Emit pure-PTX ``doc_block_csr_fwd`` forward CSR packer (1 thread per ``(b, qb)``)."""
    tgt = _normalize_target(target)
    ver = _ptx_version(tgt)
    return f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry doc_block_csr_fwd(
    .param .u64 p_state,
    .param .u64 p_kv_num,
    .param .u64 p_kv_idx,
    .param .s32 p_NQ,
    .param .s32 p_NKV
)
.maxntid 128, 1, 1
{{
    .reg .pred %p<4>;
    .reg .s32 %r<8>;
    .reg .u32 %u<8>;
    .reg .u64 %rd<10>;

    mov.u32 %u0, %tid.x;
    mov.u32 %u1, %ctaid.x;
    mov.u32 %u2, %ctaid.y;

    ld.param.u64 %rd0, [p_state];
    ld.param.u64 %rd1, [p_kv_num];
    ld.param.u64 %rd2, [p_kv_idx];
    ld.param.s32 %r0, [p_NQ];
    ld.param.s32 %r1, [p_NKV];

    mad.lo.u32 %u3, %u1, 128, %u0;
    mov.b32 %r2, %u3;
    setp.ge.s32 %p0, %r2, %r0;
    @%p0 bra EXIT_FWD;

    mov.b32 %r3, %u2;
    mul.wide.s32 %rd3, %r3, %r0;
    cvt.s64.s32 %rd4, %r2;
    add.u64 %rd3, %rd3, %rd4;          // row = b * NQ + qb
    cvt.s64.s32 %rd5, %r1;
    mul.lo.u64 %rd6, %rd3, %rd5;       // row_off = row * NKV

    add.u64 %rd7, %rd0, %rd6;          // st_ptr = p_state + row_off
    shl.b64 %rd8, %rd6, 2;
    add.u64 %rd8, %rd2, %rd8;          // out_ptr = p_kv_idx + row_off * 4

    mov.s32 %r4, 0;                    // cnt = 0
    mov.s32 %r5, 0;                    // kb = 0

LOOP_KB:
    setp.ge.s32 %p0, %r5, %r1;
    @%p0 bra STORE_NUM;

    ld.global.u8 %u4, [%rd7];
    setp.eq.u32 %p1, %u4, 0;
    @%p1 bra NEXT_KB;

    mov.b32 %u5, %r5;
    setp.eq.u32 %p2, %u4, 2;
    or.b32 %u6, %u5, 0x80000000;
    selp.u32 %u5, %u6, %u5, %p2;
    st.global.u32 [%rd8], %u5;
    add.u64 %rd8, %rd8, 4;
    add.s32 %r4, %r4, 1;

NEXT_KB:
    add.u64 %rd7, %rd7, 1;
    add.s32 %r5, %r5, 1;
    bra LOOP_KB;

STORE_NUM:
    shl.b64 %rd9, %rd3, 2;
    add.u64 %rd9, %rd1, %rd9;
    st.global.s32 [%rd9], %r4;

    // Zero-fill unused trailing slots [cnt .. NKV) so reused buffers carry no stale entries
    mov.u32 %u7, 0;
ZERO_TAIL_FWD:
    setp.ge.s32 %p0, %r4, %r1;
    @%p0 bra EXIT_FWD;
    st.global.u32 [%rd8], %u7;
    add.u64 %rd8, %rd8, 4;
    add.s32 %r4, %r4, 1;
    bra ZERO_TAIL_FWD;

EXIT_FWD:
    ret;
}}
"""


def emit_doc_block_csr_bwd_rank_ptx(target: str) -> str:
    """Emit pure-PTX ``doc_block_csr_bwd_rank`` exclusive prefix-rank pass (1 thread per ``(b, qb)``)."""
    tgt = _normalize_target(target)
    ver = _ptx_version(tgt)
    return f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry doc_block_csr_bwd_rank(
    .param .u64 p_state,
    .param .u64 p_rank_grid,
    .param .s32 p_NQ,
    .param .s32 p_NKV
)
.maxntid 128, 1, 1
{{
    .reg .pred %p<3>;
    .reg .s32 %r<8>;
    .reg .u32 %u<6>;
    .reg .u64 %rd<9>;

    mov.u32 %u0, %tid.x;
    mov.u32 %u1, %ctaid.x;
    mov.u32 %u2, %ctaid.y;

    ld.param.u64 %rd0, [p_state];
    ld.param.u64 %rd1, [p_rank_grid];
    ld.param.s32 %r0, [p_NQ];
    ld.param.s32 %r1, [p_NKV];

    mad.lo.u32 %u3, %u1, 128, %u0;
    mov.b32 %r2, %u3;
    setp.ge.s32 %p0, %r2, %r0;
    @%p0 bra EXIT_RANK;

    mov.b32 %r3, %u2;
    mul.wide.s32 %rd2, %r3, %r0;
    cvt.s64.s32 %rd3, %r2;
    add.u64 %rd2, %rd2, %rd3;          // row = b * NQ + qb
    cvt.s64.s32 %rd4, %r1;
    mul.lo.u64 %rd5, %rd2, %rd4;       // row_off = row * NKV

    add.u64 %rd6, %rd0, %rd5;          // st_ptr = p_state + row_off
    shl.b64 %rd7, %rd5, 2;
    add.u64 %rd7, %rd1, %rd7;          // rk_ptr = p_rank_grid + row_off * 4

    mov.s32 %r4, 0;                    // rank = 0
    mov.s32 %r5, 0;                    // kb = 0

LOOP_RK:
    setp.ge.s32 %p0, %r5, %r1;
    @%p0 bra EXIT_RANK;

    ld.global.u8 %u4, [%rd6];
    st.global.s32 [%rd7], %r4;
    setp.ne.u32 %p1, %u4, 0;
    selp.s32 %r6, 1, 0, %p1;
    add.s32 %r4, %r4, %r6;

    add.u64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd7, 4;
    add.s32 %r5, %r5, 1;
    bra LOOP_RK;

EXIT_RANK:
    ret;
}}
"""


def emit_doc_block_csr_bwd_pack_ptx(target: str) -> str:
    """Emit pure-PTX ``doc_block_csr_bwd_pack`` backward CSR + rank packer (1 thread per ``(b, kb)``)."""
    tgt = _normalize_target(target)
    ver = _ptx_version(tgt)
    return f"""
.version {ver}
.target {tgt}
.address_size 64

.visible .entry doc_block_csr_bwd_pack(
    .param .u64 p_state,
    .param .u64 p_rank_grid,
    .param .u64 p_q_num,
    .param .u64 p_q_idx,
    .param .u64 p_q_sem,
    .param .s32 p_NQ,
    .param .s32 p_NKV
)
.maxntid 128, 1, 1
{{
    .reg .pred %p<4>;
    .reg .s32 %r<9>;
    .reg .u32 %u<8>;
    .reg .u64 %rd<16>;

    mov.u32 %u0, %tid.x;
    mov.u32 %u1, %ctaid.x;
    mov.u32 %u2, %ctaid.y;

    ld.param.u64 %rd0, [p_state];
    ld.param.u64 %rd1, [p_rank_grid];
    ld.param.u64 %rd2, [p_q_num];
    ld.param.u64 %rd3, [p_q_idx];
    ld.param.u64 %rd4, [p_q_sem];
    ld.param.s32 %r0, [p_NQ];
    ld.param.s32 %r1, [p_NKV];

    mad.lo.u32 %u3, %u1, 128, %u0;
    mov.b32 %r2, %u3;
    setp.ge.s32 %p0, %r2, %r1;
    @%p0 bra EXIT_BWD;

    mov.b32 %r3, %u2;
    cvt.s64.s32 %rd5, %r0;             // nq_u64
    cvt.s64.s32 %rd6, %r1;             // nkv_u64
    shl.b64 %rd7, %rd6, 2;             // nkv_bytes = nkv * 4

    // col_idx = b * NKV + kb
    mul.wide.s32 %rd8, %r3, %r1;
    cvt.s64.s32 %rd9, %r2;
    add.u64 %rd8, %rd8, %rd9;

    // state_base = (b * NQ) * NKV + kb
    mul.wide.s32 %rd10, %r3, %r0;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd10, %rd10, %rd9;

    add.u64 %rd11, %rd0, %rd10;        // st_ptr = p_state + state_base
    shl.b64 %rd12, %rd10, 2;
    add.u64 %rd12, %rd1, %rd12;        // rk_ptr = p_rank_grid + state_base * 4

    // out_base_bytes = (col_idx * NQ) * 4
    mul.lo.u64 %rd13, %rd8, %rd5;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd3, %rd13;        // q_idx_ptr
    add.u64 %rd15, %rd4, %rd13;        // q_sem_ptr

    mov.s32 %r4, 0;                    // cnt = 0
    mov.s32 %r5, 0;                    // qb = 0

LOOP_QB:
    setp.ge.s32 %p0, %r5, %r0;
    @%p0 bra STORE_QNUM;

    ld.global.u8 %u4, [%rd11];
    setp.eq.u32 %p1, %u4, 0;
    @%p1 bra NEXT_QB;

    mov.b32 %u5, %r5;
    setp.eq.u32 %p2, %u4, 2;
    or.b32 %u6, %u5, 0x80000000;
    selp.u32 %u5, %u6, %u5, %p2;
    ld.global.s32 %r6, [%rd12];

    st.global.u32 [%rd14], %u5;
    st.global.s32 [%rd15], %r6;
    add.u64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd15, 4;
    add.s32 %r4, %r4, 1;

NEXT_QB:
    add.u64 %rd11, %rd11, %rd6;
    add.u64 %rd12, %rd12, %rd7;
    add.s32 %r5, %r5, 1;
    bra LOOP_QB;

STORE_QNUM:
    shl.b64 %rd13, %rd8, 2;
    add.u64 %rd13, %rd2, %rd13;
    st.global.s32 [%rd13], %r4;

    mov.u32 %u7, 0;
ZERO_TAIL_BWD:
    setp.ge.s32 %p0, %r4, %r0;
    @%p0 bra EXIT_BWD;
    st.global.u32 [%rd14], %u7;
    st.global.u32 [%rd15], %u7;
    add.u64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd15, 4;
    add.s32 %r4, %r4, 1;
    bra ZERO_TAIL_BWD;

EXIT_BWD:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Pure-CPU Reference (NumPy, lazily imported) matching GPU doc_id < 0 rules
# ---------------------------------------------------------------------------


def document_block_mask_state_numpy(
    doc_id: Any,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
):
    """Exact CPU reference for GPU ``doc_block_state`` returning ``int8[B, 1, NQ, NKV]`` in ``{0, 1, 2}``.

    Element ``(q, k)`` is unmasked iff:
      1. ``doc_id[b, q] >= 0`` and ``doc_id[b, k] >= 0`` and ``doc_id[b, q] == doc_id[b, k]``
      2. ``(not causal) or (k <= q)``
      3. ``(window <= 0) or (abs(q - k) < window)`` (equivalent to ``(q - k) < window`` when causal)

    Boundary partial tiles (``q_hi - q_lo < q_block_size`` or ``k_hi - k_lo < kv_block_size``)
    are classified as ``1 (PARTIAL)`` when non-empty, matching :func:`create_block_mask` bit-for-bit.
    """
    import numpy as np

    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    if qb <= 0 or kb <= 0:
        raise ValueError(f"q_block_size and kv_block_size must be positive, got ({qb}, {kb})")
    if win < 0:
        raise ValueError(f"window must be >= 0, got {win}")

    arr = np.asarray(doc_id, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"doc_id must be 1-D (L,) or 2-D (B, L), got shape {arr.shape}")
    B, L = int(arr.shape[0]), int(arr.shape[1])
    if B <= 0 or L <= 0:
        raise ValueError(f"doc_id batch_size and seq_len must be positive, got shape {arr.shape}")

    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    state = np.zeros((B, 1, nq, nkv), dtype=np.int8)
    pos = np.arange(L, dtype=np.int32)

    for b in range(B):
        did_b = arr[b]
        valid_b = did_b >= 0
        for qi in range(nq):
            q0 = qi * qb
            q1 = min(L, q0 + qb)
            dq = did_b[q0:q1, None]
            vq = valid_b[q0:q1, None]
            qq = pos[q0:q1, None]
            q_full = (q1 - q0) == qb
            for ki in range(nkv):
                k0 = ki * kb
                k1 = min(L, k0 + kb)
                if causal and k0 >= q1:
                    continue
                if win > 0:
                    if (q0 - (k1 - 1)) >= win:
                        continue
                    if (not causal) and (k0 - (q1 - 1)) >= win:
                        continue
                dk = did_b[None, k0:k1]
                vk = valid_b[None, k0:k1]
                kk = pos[None, k0:k1]
                ok = vq & vk & (dq == dk)
                if causal:
                    ok = ok & (kk <= qq)
                if win > 0:
                    ok = ok & (np.abs(qq - kk) < win)
                if not ok.any():
                    state[b, 0, qi, ki] = 0
                elif ok.all() and q_full and ((k1 - k0) == kb):
                    state[b, 0, qi, ki] = 2
                else:
                    state[b, 0, qi, ki] = 1
    return state


def document_block_mask_csr_numpy(
    doc_id: Any,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
    pad_to_full: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Exact CPU reference returning ``(block_state, kv_num, kv_idx, q_num, q_idx, q_sem)``.

    When ``pad_to_full=True``, pads ``kv_indices`` to trailing dim ``NKV`` and ``q_indices`` /
    ``q_sem_ranks`` to trailing dim ``NQ`` with zeros, matching the static GPU workspace shapes
    element-for-element.
    """
    import numpy as np

    state = document_block_mask_state_numpy(
        doc_id,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        causal=causal,
        window=window,
    )
    kv_num, kv_idx, q_num, q_idx, q_sem = _build_csr_from_state(state)
    if pad_to_full:
        B, H, nq, nkv = state.shape
        if kv_idx.shape[3] < nkv:
            pad = np.zeros((B, H, nq, nkv), dtype=np.int32)
            pad[:, :, :, : kv_idx.shape[3]] = kv_idx
            kv_idx = pad
        if q_idx.shape[3] < nq:
            pad_qi = np.zeros((B, H, nkv, nq), dtype=np.int32)
            pad_qi[:, :, :, : q_idx.shape[3]] = q_idx
            q_idx = pad_qi
            pad_qs = np.zeros((B, H, nkv, nq), dtype=np.int32)
            pad_qs[:, :, :, : q_sem.shape[3]] = q_sem
            q_sem = pad_qs
    return state, kv_num, kv_idx, q_num, q_idx, q_sem


# ---------------------------------------------------------------------------
# Pre-Allocated CUDAGraph-Capturable GPU Document BlockMask Workspace
# ---------------------------------------------------------------------------


def _to_host_numpy(t: Any):
    """Copy a GPU or host tensor/array to a contiguous host NumPy array."""
    import numpy as np

    if hasattr(t, "cpu"):
        arr = t.cpu()
        if hasattr(arr, "numpy"):
            return np.ascontiguousarray(arr.numpy())
    if hasattr(t, "numpy"):
        return np.ascontiguousarray(t.numpy())
    return np.ascontiguousarray(t)


__all__ = [
    "DOC_BLOCK_MASK_PTX_ENTRIES",
    "document_block_mask_csr_numpy",
    "document_block_mask_state_numpy",
    "emit_doc_block_csr_bwd_pack_ptx",
    "emit_doc_block_csr_bwd_rank_ptx",
    "emit_doc_block_csr_fwd_ptx",
    "emit_doc_block_state_ptx",
]
