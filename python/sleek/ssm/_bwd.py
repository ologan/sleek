# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 SSD Pure-PTX Analytic Backward Engine.

Implements exact reverse-mode analytic differentiation for ``mamba2_ssd_chunk_scan`` in pure
PTX 8.8/9.5 with ``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` compliance across
``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 100% 0-bit determinism (zero float
atomics anywhere), and zero-allocation ``sleek.cuda.CUDAGraph`` capture and replay:

  - ``SSDBwdWorkspace``: pre-allocated backward intermediates and gradient output buffers
    enabling 0-allocation, 0-host-sync ``CUDAGraph`` capture and mutated-input replay.
  - ``mamba2_ssd_chunk_scan_bwd(...)``: exact analytic backward producing all 9 gradients
    (``dx``, ``ddt``, ``dA``, ``dB``, ``dC``, and optional ``dD``, ``dz``, ``ddt_bias``,
    ``dinitial_states``) with full support for arbitrary ``B >= 1``, arbitrary non-multiple
    ``T >= 1``, ``chunk_size in {32, 64}``, ``P in {32, 64, 128}``, ``N in {16, 32, 64, 128}``,
    ``H % G == 0``, FP32/BF16 ``dt``/``D``/``dt_bias``, numerically stable ``dt_softplus``,
    ``dt_limit`` (PyTorch clamp subgradient + NaN propagation), optional ``D``, optional ``z``,
    optional ``initial_states``, and optional ``dfinal_states``.
  - ``mamba2_ssd_bwd_reference_f64(...)``: independent pure-NumPy ``float64`` unchunked
    sequential reverse-mode oracle verified against central finite differences.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .. import _capture
from .._errors import CaptureError
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    emit_cta_reduce_sum_256,
    get_native_kernel,
    resolve_target,
)
from ._fwd import (
    _FP32_OR_BF16,
    _LOG2E_HEX,
    SSDWorkspace,
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _elem_shift,
    _emit_load_scalar_f32,
    _emit_softplus_f32,
    _get_chunk_scan_out_kernel,
    _launch_fwd_intermediates,
    _pick_stream_ref,
    _ptx_version,
    _ranges_overlap,
    _record_foreign_stream,
    _require_int_dim,
    _resolve_consistent_stream,
    _validate_chunk_size,
    _validate_dstate,
    _validate_dt_limit,
    _validate_f32_or_bf16,
    _validate_grid_x,
    _validate_headdim,
    _validate_ssd_dims,
    _validate_target,
)

__all__ = [
    "SSDBwdWorkspace",
    "mamba2_ssd_bwd_reference_f64",
    "mamba2_ssd_chunk_scan_bwd",
    "ssd_bwd_db_ptx",
    "ssd_bwd_dc_ptx",
    "ssd_bwd_dcb_ptx",
    "ssd_bwd_ddt_dA_ptx",
    "ssd_bwd_dh_local_ptx",
    "ssd_bwd_dx_ptx",
    "ssd_bwd_reduce_head_ptx",
    "ssd_bwd_state_passing_ptx",
    "ssd_bwd_z_gate_ptx",
]


def _emit_sigmoid_f32(dst_reg: str, x_reg: str, *, oms_reg: str | None = None) -> list[str]:
    """Emit branchless, overflow-free, NaN-preserving FP32 ``sigmoid(x)`` (and optional ``1 - sigmoid(x)``).

    Computes ``e = exp(-|x|) in [0, 1]`` so ``ex2`` never overflows for any finite/infinite ``x``:
      - ``x >= 0``: ``sig = 1 / (1 + e)``, ``1 - sig = e / (1 + e)`` (zero cancellation)
      - ``x < 0``:  ``sig = e / (1 + e)``, ``1 - sig = 1 / (1 + e)``
      - ``NaN``:    propagates ``NaN`` cleanly through both outputs.
    Clobbers ``%f_sg0``, ``%f_sg1``, ``%f_sg2``, ``%f_sg3``, ``%p_sg``.
    """
    lines = [
        f"    abs.f32 %f_sg0, {x_reg};",
        "    neg.f32 %f_sg0, %f_sg0;",
        f"    mul.f32 %f_sg0, %f_sg0, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_sg0, %f_sg0;",
        "    add.f32 %f_sg1, %f_sg0, 0f3F800000;",
        "    div.rn.f32 %f_sg2, 0f3F800000, %f_sg1;",  # 1 / (1 + e)
        "    mul.f32 %f_sg3, %f_sg0, %f_sg2;",  # e / (1 + e)
        f"    setp.ge.f32 %p_sg, {x_reg}, 0f00000000;",
        f"    selp.f32 {dst_reg}, %f_sg2, %f_sg3, %p_sg;",
    ]
    if oms_reg is not None:
        lines.append(f"    selp.f32 {oms_reg}, %f_sg3, %f_sg2, %p_sg;")
    return lines


def _emit_store_scalar_f32(src_reg: str, ptr_reg: str, dt: str, h_reg: str = "%h_tmp") -> list[str]:
    if dt == "float32":
        return [f"    st.global.f32 [{ptr_reg}], {src_reg};"]
    return [
        f"    cvt.rn.bf16.f32 {h_reg}, {src_reg};",
        f"    st.global.u16 [{ptr_reg}], {h_reg};",
    ]


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.8 / 9.5 Zero-Spill Deterministic Backward Kernel Emitters
# ---------------------------------------------------------------------------


def ssd_bwd_z_gate_ptx(target: str) -> str:
    """Emit pure-PTX zero-spill fused SiLU gate backward kernel.

    Given BF16 ``dout``, ``y_pre``, and ``z`` (all ``[B, T, H, P]``, 4-byte aligned, even numel),
    writes BF16 ``dy_pre = dout * silu(z)`` and ``dz = dout * y_pre * dsilu(z)`` in one coalesced
    BF16x2 pass using overflow-free, NaN-preserving ``abs(z)`` sigmoid arithmetic.
    """
    tgt = _validate_target(target)
    entry_name = "sleek_ssd_bwd_z_gate_bf16"
    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dout,
    .param .u64 p_ypre,
    .param .u64 p_z,
    .param .u64 p_dypre,
    .param .u64 p_dz,
    .param .u64 p_npairs
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_inb, %p_sg, %p_ninf;
    .reg .u32 %r_cta, %r_tid;
    .reg .b32 %r_do, %r_yp, %r_z, %r_lo, %r_hi, %r_out;
    .reg .u64 %rd_idx, %rd_n, %rd_off, %rd_ptr;
    .reg .f32 %f_do0, %f_do1, %f_yp0, %f_yp1, %f_z0, %f_z1, %f_zc;
    .reg .f32 %f_sg0, %f_sg1, %f_sg2, %f_sg3, %f_sig, %f_oms, %f_silu, %f_dsilu;
    .reg .f32 %f_dy0, %f_dy1, %f_dz0, %f_dz1;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mul.wide.u32 %rd_idx, %r_cta, 256;
    cvt.u64.u32 %rd_off, %r_tid;
    add.u64 %rd_idx, %rd_idx, %rd_off;
    ld.param.u64 %rd_n, [p_npairs];
    setp.lt.u64 %p_inb, %rd_idx, %rd_n;
    @!%p_inb bra DONE;

    shl.b64 %rd_off, %rd_idx, 2;
    ld.param.u64 %rd_ptr, [p_dout];
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.b32 %r_do, [%rd_ptr];

    ld.param.u64 %rd_ptr, [p_ypre];
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.b32 %r_yp, [%rd_ptr];

    ld.param.u64 %rd_ptr, [p_z];
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.b32 %r_z, [%rd_ptr];

    shl.b32 %r_lo, %r_do, 16;
    and.b32 %r_hi, %r_do, 0xFFFF0000;
    mov.b32 %f_do0, %r_lo;
    mov.b32 %f_do1, %r_hi;

    shl.b32 %r_lo, %r_yp, 16;
    and.b32 %r_hi, %r_yp, 0xFFFF0000;
    mov.b32 %f_yp0, %r_lo;
    mov.b32 %f_yp1, %r_hi;

    shl.b32 %r_lo, %r_z, 16;
    and.b32 %r_hi, %r_z, 0xFFFF0000;
    mov.b32 %f_z0, %r_lo;
    mov.b32 %f_z1, %r_hi;

    // Element 0
{chr(10).join(_emit_sigmoid_f32("%f_sig", "%f_z0", oms_reg="%f_oms"))}
    mul.f32 %f_silu, %f_z0, %f_sig;
    setp.eq.f32 %p_ninf, %f_z0, 0fFF800000;
    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;
    max.NaN.f32 %f_zc, %f_z0, 0fC2C80000;
    min.NaN.f32 %f_zc, %f_zc, 0f42C80000;
    fma.rn.f32 %f_dsilu, %f_zc, %f_oms, 0f3F800000;
    mul.f32 %f_dsilu, %f_sig, %f_dsilu;
    mul.f32 %f_dy0, %f_do0, %f_silu;
    mul.f32 %f_dz0, %f_do0, %f_yp0;
    mul.f32 %f_dz0, %f_dz0, %f_dsilu;

    // Element 1
{chr(10).join(_emit_sigmoid_f32("%f_sig", "%f_z1", oms_reg="%f_oms"))}
    mul.f32 %f_silu, %f_z1, %f_sig;
    setp.eq.f32 %p_ninf, %f_z1, 0fFF800000;
    selp.f32 %f_silu, 0f00000000, %f_silu, %p_ninf;
    max.NaN.f32 %f_zc, %f_z1, 0fC2C80000;
    min.NaN.f32 %f_zc, %f_zc, 0f42C80000;
    fma.rn.f32 %f_dsilu, %f_zc, %f_oms, 0f3F800000;
    mul.f32 %f_dsilu, %f_sig, %f_dsilu;
    mul.f32 %f_dy1, %f_do1, %f_silu;
    mul.f32 %f_dz1, %f_do1, %f_yp1;
    mul.f32 %f_dz1, %f_dz1, %f_dsilu;

    cvt.rn.bf16x2.f32 %r_out, %f_dy1, %f_dy0;
    ld.param.u64 %rd_ptr, [p_dypre];
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    st.global.b32 [%rd_ptr], %r_out;

    cvt.rn.bf16x2.f32 %r_out, %f_dz1, %f_dz0;
    ld.param.u64 %rd_ptr, [p_dz];
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    st.global.b32 [%rd_ptr], %r_out;

DONE:
    ret;
}}
"""


def ssd_bwd_dh_local_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core backward Stage-B1 ``dH_local`` kernel.

    Computes ``dH_from_out[B, nchunks, H, P, N] = sum_{l=0}^{Q-1} (dy_pre[l, p] * exp(dA_cs[l])) * C[l, n]``
    using ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` with bank-conflict-free SMEM.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_bwd_dh_local_ptx")
    P = _validate_headdim(headdim, "ssd_bwd_dh_local_ptx")
    N = _validate_dstate(dstate, "ssd_bwd_dh_local_ptx")
    entry_name = f"sleek_ssd_bwd_dh_local_q{Q}_p{P}_n{N}"

    BM = min(P, 64)
    BN = min(N, 64)
    P_tiles = P // BM
    N_tiles = N // BN
    Q_stride = Q + 8
    Q_stride_bytes = Q_stride * 2
    q_shift = 5 if Q == 32 else 6

    M_rep = (BM // 2) // 16
    N_rep = (BN // 2) // 8
    K_steps = Q // 16

    sdy_bytes = BM * Q_stride_bytes
    sc_bytes = BN * Q_stride_bytes

    decode_lines: list[str] = ["    mov.u32 %r_bch, %ctaid.x;"]
    if N_tiles == 2:
        decode_lines.extend(["    and.b32 %r_nt, %r_bch, 1;", "    shr.u32 %r_bch, %r_bch, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_nt, 0;")
    if P_tiles == 2:
        decode_lines.extend(["    and.b32 %r_pt, %r_bch, 1;", "    shr.u32 %r_bch, %r_bch, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_pt, 0;")

    dy_step_l = 128 // BM
    dy_n_iters = Q // dy_step_l
    dy_p_mask = BM - 1
    dy_p_shift = 5 if BM == 32 else 6
    load_dy_lines: list[str] = [
        f"    and.b32 %r_ploc, %r_tid, {dy_p_mask};",
        f"    shr.u32 %r_l0, %r_tid, {dy_p_shift};",
        "    add.u32 %r_pabs, %r_p0, %r_ploc;",
        f"    mul.lo.u32 %r_sdy_row, %r_ploc, {Q_stride_bytes};",
        "    add.u32 %r_sdy_row, %r_base_sdy, %r_sdy_row;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_h;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {P};",
        "    cvt.u64.u32 %rd_p, %r_pabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_dy_base, [p_dypre];",
        "    add.u64 %rd_dy_base, %rd_dy_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_dy_lstr, %r_H, {P * 2};",
    ]
    for it in range(dy_n_iters):
        l_off = it * dy_step_l
        load_dy_lines.extend(
            [
                f"    add.u32 %r_l, %r_l0, {l_off};" if l_off else "    mov.u32 %r_l, %r_l0;",
                "    add.u32 %r_t, %r_t0, %r_l;",
                "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                "    mov.b16 %h_v, 0;",
                f"    @!%p_inb bra SKIP_DY_{it};",
                "    cvt.u64.u32 %rd_tmp, %r_l;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_dy_lstr;",
                "    add.u64 %rd_ptr, %rd_dy_base, %rd_tmp;",
                "    ld.global.u16 %h_v, [%rd_ptr];",
                "    cvt.f32.bf16 %f_v, %h_v;",
                "    shl.b32 %r_tmp, %r_l, 2;",
                "    add.u32 %r_sptr, %r_base_sw, %r_tmp;",
                "    ld.shared.f32 %f_w, [%r_sptr];",
                "    mul.f32 %f_v, %f_v, %f_w;",
                "    cvt.rn.bf16.f32 %h_v, %f_v;",
                f"SKIP_DY_{it}:",
                "    shl.b32 %r_tmp, %r_l, 1;",
                "    add.u32 %r_sptr, %r_sdy_row, %r_tmp;",
                "    st.shared.u16 [%r_sptr], %h_v;",
            ]
        )

    c_step_l = 128 // BN
    c_n_iters = Q // c_step_l
    c_n_mask = BN - 1
    c_n_shift = 4 if BN == 16 else (5 if BN == 32 else 6)
    load_c_lines: list[str] = [
        f"    and.b32 %r_nloc, %r_tid, {c_n_mask};",
        f"    shr.u32 %r_l0, %r_tid, {c_n_shift};",
        "    add.u32 %r_nabs, %r_n0, %r_nloc;",
        f"    mul.lo.u32 %r_sc_row, %r_nloc, {Q_stride_bytes};",
        "    add.u32 %r_sc_row, %r_base_sc, %r_sc_row;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_g, %r_g;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_g;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {N};",
        "    cvt.u64.u32 %rd_p, %r_nabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_c_base, [p_C];",
        "    add.u64 %rd_c_base, %rd_c_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_c_lstr, %r_G, {N * 2};",
    ]
    for it in range(c_n_iters):
        l_off = it * c_step_l
        load_c_lines.extend(
            [
                f"    add.u32 %r_l, %r_l0, {l_off};" if l_off else "    mov.u32 %r_l, %r_l0;",
                "    add.u32 %r_t, %r_t0, %r_l;",
                "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                "    mov.b16 %h_v, 0;",
                f"    @!%p_inb bra SKIP_C_{it};",
                "    cvt.u64.u32 %rd_tmp, %r_l;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_c_lstr;",
                "    add.u64 %rd_ptr, %rd_c_base, %rd_tmp;",
                "    ld.global.u16 %h_v, [%rd_ptr];",
                f"SKIP_C_{it}:",
                "    shl.b32 %r_tmp, %r_l, 1;",
                "    add.u32 %r_sptr, %r_sc_row, %r_tmp;",
                "    st.shared.u16 [%r_sptr], %h_v;",
            ]
        )

    acc_regs = ", ".join(
        f"%acc_{mi}_{ni}_{c}" for mi in range(M_rep) for ni in range(N_rep) for c in range(4)
    )
    zero_acc = "\n".join(
        f"    mov.f32 %acc_{mi}_{ni}_{c}, 0f00000000;"
        for mi in range(M_rep)
        for ni in range(N_rep)
        for c in range(4)
    )

    mma_lines: list[str] = [
        f"    mul.lo.u32 %r_tmp, %r_wm, {BM // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {Q_stride_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sdy, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {Q_stride_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sc, %r_sb_lane;",
    ]
    for ks in range(K_steps):
        kb = ks * 32
        for mi in range(M_rep):
            m_off = mi * 16 * Q_stride_bytes
            o0 = m_off + kb
            o1 = m_off + 8 * Q_stride_bytes + kb
            o2 = o0 + 16
            o3 = o1 + 16
            mma_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            mma_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            mma_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            mma_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                n_off = ni * 8 * Q_stride_bytes
                bo0 = n_off + kb
                bo1 = bo0 + 16
                mma_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                mma_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                mma_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1, %acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1, %acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}};"
                )

    epi_lines: list[str] = [
        "    ld.param.u64 %rd_out, [p_dstates];",
        f"    mul.wide.u32 %rd_tmp, %r_bch, {P * N};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_tmp;",
        f"    mul.lo.u32 %r_tmp, %r_wm, {BM // 2};",
        "    add.u32 %r_row0, %r_p0, %r_tmp;",
        "    add.u32 %r_row0, %r_row0, %r_gid;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_col0, %r_n0, %r_tmp;",
        "    shl.b32 %r_tmp, %r_tig, 1;",
        "    add.u32 %r_col0, %r_col0, %r_tmp;",
        f"    mul.wide.u32 %rd_tmp, %r_row0, {N};",
        "    cvt.u64.u32 %rd_p, %r_col0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_tmp;",
    ]
    for mi in range(M_rep):
        for ni in range(N_rep):
            off0 = (mi * 16 * N + ni * 8) * 4
            off1 = ((mi * 16 + 8) * N + ni * 8) * 4
            a0 = f"[%rd_out+{off0}]" if off0 else "[%rd_out]"
            epi_lines.append(f"    st.global.v2.f32 {a0}, {{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1}};")
            epi_lines.append(f"    st.global.v2.f32 [%rd_out+{off1}], {{%acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}};")

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dypre,
    .param .u64 p_C,
    .param .u64 p_dA_cs,
    .param .u64 p_dstates,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sW[{Q}];
    .shared .align 16 .b8 sDY[{sdy_bytes}];
    .shared .align 16 .b8 sC[{sc_bytes}];

    .reg .pred %p_w, %p_inb;
    .reg .b16 %h_v;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_bch, %r_pt, %r_nt, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_h, %r_bc, %r_c, %r_b, %r_g, %r_t0, %r_p0, %r_n0;
    .reg .u32 %r_ploc, %r_nloc, %r_l0, %r_l, %r_t, %r_pabs, %r_nabs;
    .reg .u32 %r_base_sw, %r_base_sdy, %r_base_sc, %r_sdy_row, %r_sc_row, %r_sptr;
    .reg .u32 %r_sa_lane, %r_sb_lane, %r_row0, %r_col0, %r_tmp;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_dy_base, %rd_c_base, %rd_dy_lstr, %rd_c_lstr, %rd_da, %rd_out;
    .reg .u64 %rd_ptr, %rd_tmp, %rd_h, %rd_g, %rd_p;
    .reg .f32 %f_da_l, %f_w, %f_v;
    .reg .f32 {acc_regs};

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{chr(10).join(decode_lines)}
    rem.u32 %r_h, %r_bch, %r_H;
    div.u32 %r_bc, %r_bch, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;
    div.u32 %r_g, %r_h, %r_gsz;

    shl.b32 %r_t0, %r_c, {q_shift};
    mul.lo.u32 %r_p0, %r_pt, {BM};
    mul.lo.u32 %r_n0, %r_nt, {BN};

    mov.u32 %r_base_sw, sW;
    mov.u32 %r_base_sdy, sDY;
    mov.u32 %r_base_sc, sC;

    // Precompute sW[l] = exp(dA_cs[bch, l]) for l in 0..Q-1
    setp.lt.u32 %p_w, %r_tid, {Q};
    @!%p_w bra SKIP_W;
    cvt.u64.u32 %rd_tmp, %r_bch;
    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};
    shl.b32 %r_tmp, %r_tid, 2;
    cvt.u64.u32 %rd_p, %r_tmp;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    ld.param.u64 %rd_da, [p_dA_cs];
    add.u64 %rd_ptr, %rd_da, %rd_tmp;
    ld.global.f32 %f_da_l, [%rd_ptr];
    mul.f32 %f_w, %f_da_l, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_w, %f_w;
    add.u32 %r_sptr, %r_base_sw, %r_tmp;
    st.shared.f32 [%r_sptr], %f_w;
SKIP_W:
    bar.sync 0;

{chr(10).join(load_dy_lines)}
{chr(10).join(load_c_lines)}
    bar.sync 0;

{zero_acc}
{chr(10).join(mma_lines)}

{chr(10).join(epi_lines)}
    ret;
}}
"""


def ssd_bwd_state_passing_ptx(target: str) -> str:
    """Emit pure-PTX zero-spill reverse FP32 inter-chunk state passing kernel (0 float atomics).

    Scans chunks ``c = nchunks - 1 .. 0`` in reverse, updating ``dstates[B, nchunks, H, P, N]``
    in-place from ``dH_from_out`` to ``dH_out``, optionally writing ``dinitial_states[B, H, P, N]``,
    and writing deterministic per-CTA partial sums ``ddA_sp_partials[B, nchunks, H, pn_blocks]``
    for ``sum_{p, n} dH_out * (exp(dA_cs[Q-1]) * H_in)``.
    """
    tgt = _validate_target(target)
    entry_name = "sleek_ssd_bwd_state_passing_f32"
    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dstates,
    .param .u64 p_h_in,
    .param .u64 p_dA_cs,
    .param .u64 p_dfinal,
    .param .u64 p_dinit,
    .param .u64 p_ddA_sp,
    .param .u32 p_nchunks,
    .param .u32 p_H,
    .param .u32 p_PN,
    .param .u32 p_Q,
    .param .u32 p_pn_blocks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 s_red[4];

    .reg .pred %p_nz, %p_loop, %p_l0, %p_t0;
    .reg .u32 %r_cta, %r_tid, %r_warp, %r_lane, %r_nc, %r_H, %r_PN, %r_Q, %r_pnb;
    .reg .u32 %r_pn_blk, %r_bh, %r_h, %r_b, %r_pn_idx, %r_rem, %r_qm1, %r_sptr, %r_tmp;
    .reg .u64 %rd_dst, %rd_hin, %rd_da, %rd_dfin, %rd_dinit, %rd_dda;
    .reg .u64 %rd_st_str, %rd_da_str, %rd_dda_str, %rd_bch_last, %rd_tmp, %rd_off;
    .reg .f32 %dh0, %dh1, %dh2, %dh3, %l0, %l1, %l2, %l3, %hi0, %hi1, %hi2, %hi3;
    .reg .f32 %f_da, %f_sc, %f_dot, %f_shf, %f_t0, %f_t1, %f_t2, %f_t3;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u32 %r_nc, [p_nchunks];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_PN, [p_PN];
    ld.param.u32 %r_Q, [p_Q];
    ld.param.u32 %r_pnb, [p_pn_blocks];

    rem.u32 %r_pn_blk, %r_cta, %r_pnb;
    div.u32 %r_bh, %r_cta, %r_pnb;
    rem.u32 %r_h, %r_bh, %r_H;
    div.u32 %r_b, %r_bh, %r_H;

    shl.b32 %r_pn_idx, %r_pn_blk, 9;
    shl.b32 %r_tmp, %r_tid, 2;
    add.u32 %r_pn_idx, %r_pn_idx, %r_tmp;

    // Initialize carry from optional dfinal_states[bh, pn_idx..pn_idx+3] (scalar loads -> no 16B req)
    mov.f32 %dh0, 0f00000000;
    mov.f32 %dh1, 0f00000000;
    mov.f32 %dh2, 0f00000000;
    mov.f32 %dh3, 0f00000000;
    ld.param.u64 %rd_dfin, [p_dfinal];
    setp.ne.u64 %p_nz, %rd_dfin, 0;
    @!%p_nz bra SKIP_DFIN;
    mul.wide.u32 %rd_off, %r_bh, %r_PN;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_dfin, %rd_dfin, %rd_off;
    ld.global.f32 %dh0, [%rd_dfin];
    ld.global.f32 %dh1, [%rd_dfin+4];
    ld.global.f32 %dh2, [%rd_dfin+8];
    ld.global.f32 %dh3, [%rd_dfin+12];
SKIP_DFIN:

    // Last chunk index: bch_last = (b * nchunks + (nchunks - 1)) * H + h
    mul.wide.u32 %rd_bch_last, %r_b, %r_nc;
    sub.u32 %r_tmp, %r_nc, 1;
    cvt.u64.u32 %rd_tmp, %r_tmp;
    add.u64 %rd_bch_last, %rd_bch_last, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_H;
    mul.lo.u64 %rd_bch_last, %rd_bch_last, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_h;
    add.u64 %rd_bch_last, %rd_bch_last, %rd_tmp;

    // dstates & h_in base at last chunk, chunk stride = H * PN * 4
    cvt.u64.u32 %rd_tmp, %r_PN;
    mul.lo.u64 %rd_off, %rd_bch_last, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    ld.param.u64 %rd_dst, [p_dstates];
    add.u64 %rd_dst, %rd_dst, %rd_off;
    ld.param.u64 %rd_hin, [p_h_in];
    add.u64 %rd_hin, %rd_hin, %rd_off;
    mul.wide.u32 %rd_st_str, %r_H, %r_PN;
    shl.b64 %rd_st_str, %rd_st_str, 2;

    // dA_cs[bch_last, Q - 1] base & stride = H * Q * 4
    cvt.u64.u32 %rd_tmp, %r_Q;
    mul.lo.u64 %rd_off, %rd_bch_last, %rd_tmp;
    sub.u32 %r_qm1, %r_Q, 1;
    cvt.u64.u32 %rd_tmp, %r_qm1;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    ld.param.u64 %rd_da, [p_dA_cs];
    add.u64 %rd_da, %rd_da, %rd_off;
    mul.wide.u32 %rd_da_str, %r_H, %r_Q;
    shl.b64 %rd_da_str, %rd_da_str, 2;

    // ddA_sp_partials[bch_last, pn_blk] base & stride = H * pn_blocks * 4
    cvt.u64.u32 %rd_tmp, %r_pnb;
    mul.lo.u64 %rd_off, %rd_bch_last, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_pn_blk;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    ld.param.u64 %rd_dda, [p_ddA_sp];
    add.u64 %rd_dda, %rd_dda, %rd_off;
    mul.wide.u32 %rd_dda_str, %r_H, %r_pnb;
    shl.b64 %rd_dda_str, %rd_dda_str, 2;

    setp.eq.u32 %p_l0, %r_lane, 0;
    setp.eq.u32 %p_t0, %r_tid, 0;
    mov.u32 %r_sptr, s_red;
    shl.b32 %r_tmp, %r_warp, 2;
    add.u32 %r_sptr, %r_sptr, %r_tmp;

    mov.u32 %r_rem, %r_nc;

REV_LOOP:
    ld.global.v4.f32 {{%l0, %l1, %l2, %l3}}, [%rd_dst];
    ld.global.v4.f32 {{%hi0, %hi1, %hi2, %hi3}}, [%rd_hin];
    ld.global.f32 %f_da, [%rd_da];
    st.global.v4.f32 [%rd_dst], {{%dh0, %dh1, %dh2, %dh3}};

    mul.f32 %f_da, %f_da, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_sc, %f_da;

    // Local partial dot product: sum_k dh_k * (f_sc * hi_k)
    mul.f32 %f_t0, %f_sc, %hi0;
    mul.f32 %f_t1, %f_sc, %hi1;
    mul.f32 %f_t2, %f_sc, %hi2;
    mul.f32 %f_t3, %f_sc, %hi3;
    mul.f32 %f_dot, %dh0, %f_t0;
    fma.rn.f32 %f_dot, %dh1, %f_t1, %f_dot;
    fma.rn.f32 %f_dot, %dh2, %f_t2, %f_dot;
    fma.rn.f32 %f_dot, %dh3, %f_t3, %f_dot;

    // Deterministic 128-thread CTA reduction (butterfly + fixed warp order 0..3)
    shfl.sync.bfly.b32 %f_shf, %f_dot, 16, 31, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 8, 31, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 4, 31, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 2, 31, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    shfl.sync.bfly.b32 %f_shf, %f_dot, 1, 31, 0xFFFFFFFF;
    add.f32 %f_dot, %f_dot, %f_shf;
    @%p_l0 st.shared.f32 [%r_sptr], %f_dot;
    bar.sync 0;
    @!%p_t0 bra SKIP_ST_DDA;
    ld.shared.f32 %f_t0, [s_red+0];
    ld.shared.f32 %f_t1, [s_red+4];
    ld.shared.f32 %f_t2, [s_red+8];
    ld.shared.f32 %f_t3, [s_red+12];
    add.f32 %f_t0, %f_t0, %f_t1;
    add.f32 %f_t2, %f_t2, %f_t3;
    add.f32 %f_t0, %f_t0, %f_t2;
    st.global.f32 [%rd_dda], %f_t0;
SKIP_ST_DDA:
    bar.sync 0;

    // Advance carry: dH_in[c] = f_sc * dH_out[c] + dH_from_out[c]
    fma.rn.f32 %dh0, %f_sc, %dh0, %l0;
    fma.rn.f32 %dh1, %f_sc, %dh1, %l1;
    fma.rn.f32 %dh2, %f_sc, %dh2, %l2;
    fma.rn.f32 %dh3, %f_sc, %dh3, %l3;

    sub.u64 %rd_dst, %rd_dst, %rd_st_str;
    sub.u64 %rd_hin, %rd_hin, %rd_st_str;
    sub.u64 %rd_da, %rd_da, %rd_da_str;
    sub.u64 %rd_dda, %rd_dda, %rd_dda_str;
    sub.u32 %r_rem, %r_rem, 1;
    setp.gt.u32 %p_loop, %r_rem, 0;
    @%p_loop bra REV_LOOP;

    // Optional dinitial_states[bh, pn_idx..pn_idx+3] store
    ld.param.u64 %rd_dinit, [p_dinit];
    setp.ne.u64 %p_nz, %rd_dinit, 0;
    @!%p_nz bra DONE;
    mul.wide.u32 %rd_off, %r_bh, %r_PN;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_dinit, %rd_dinit, %rd_off;
    st.global.f32 [%rd_dinit], %dh0;
    st.global.f32 [%rd_dinit+4], %dh1;
    st.global.f32 [%rd_dinit+8], %dh2;
    st.global.f32 [%rd_dinit+12], %dh3;
DONE:
    ret;
}}
"""


def ssd_bwd_dcb_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core backward ``dCB`` + intra-chunk ``ddA``/``ddt`` kernel.

    Loops deterministically over all heads ``h`` in group ``g`` to accumulate group-summed
    ``dCB_G[B, nchunks, G, Q, Q] = sum_{h in g} L * dt * (dy_pre @ x^T)`` (strictly skipping the
    upper-right tile when ``Q == 64``), while emitting disjoint per-tile intra-chunk ``ddA`` and
    ``ddt`` arrays with zero float atomics.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_bwd_dcb_ptx")
    P = _validate_headdim(headdim, "ssd_bwd_dcb_ptx")
    entry_name = f"sleek_ssd_bwd_dcb_q{Q}_p{P}"

    BK = min(P, 64)  # 32 or 64
    K_iters = P // BK  # 1 or 2
    K_steps = BK // 16  # 2 or 4
    BK_stride = BK + 8  # 40 or 72 BF16 -> 0 bank conflicts
    BK_stride_bytes = BK_stride * 2
    smem_mat_bytes = 32 * BK_stride_bytes
    q_shift = 5 if Q == 32 else 6

    words_per_row = BK // 2  # 16 or 32
    rows_per_step = 128 // words_per_row  # 8 or 4
    load_iters = 32 // rows_per_step  # 4 or 8
    w_mask = words_per_row - 1
    w_shift = 4 if words_per_row == 16 else 5

    if Q == 64:
        tile_decode = """    // 3 lower-triangular 32x32 tiles per (b, c, g): 0->(0,0), 1->(32,0), 2->(32,32)
    rem.u32 %r_tile, %r_cta, 3;
    div.u32 %r_bcg, %r_cta, 3;
    setp.ne.u32 %p_inb, %r_tile, 0;
    selp.u32 %r_i0, 32, 0, %p_inb;
    setp.eq.u32 %p_inb, %r_tile, 2;
    selp.u32 %r_j0, 32, 0, %p_inb;"""
    else:
        tile_decode = """    mov.u32 %r_tile, 0;
    mov.u32 %r_bcg, %r_cta;
    mov.u32 %r_i0, 0;
    mov.u32 %r_j0, 0;"""

    # Preload this thread's 8 causal elements of CB[bcg, row, col] (only when col <= row!)
    cb_elems = [
        ("0_0", "%r_or0", "%r_oc0"),
        ("0_1", "%r_or0", "%r_oc1"),
        ("1_0", "%r_or0", "%r_oc2"),
        ("1_1", "%r_or0", "%r_oc3"),
        ("0_2", "%r_or1", "%r_oc0"),
        ("0_3", "%r_or1", "%r_oc1"),
        ("1_2", "%r_or1", "%r_oc2"),
        ("1_3", "%r_or1", "%r_oc3"),
    ]
    preload_cb_lines: list[str] = [
        "    ld.param.u64 %rd_cb_base, [p_CB];",
        f"    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    add.u64 %rd_cb_base, %rd_cb_base, %rd_tmp;",
    ]
    for tag, rreg, creg in cb_elems:
        preload_cb_lines.extend(
            [
                f"    mov.f32 %cb_{tag}, 0f00000000;",
                f"    setp.le.u32 %p_le, {creg}, {rreg};",
                f"    @!%p_le bra SKIP_CB_{tag};",
                f"    shl.b32 %r_tmp, {rreg}, {q_shift};",
                f"    add.u32 %r_tmp, %r_tmp, {creg};",
                "    shl.b32 %r_tmp, %r_tmp, 2;",
                "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                "    add.u64 %rd_ptr, %rd_cb_base, %rd_tmp;",
                f"    ld.global.f32 %cb_{tag}, [%rd_ptr];",
                f"SKIP_CB_{tag}:",
            ]
        )

    def _emit_load_tile(tag: str, ptr_base: str, tbase_reg: str, smem_base: str, kb_idx: int) -> list[str]:
        p_byte_off = kb_idx * BK * 2
        lines: list[str] = []
        for it in range(load_iters):
            r_off = it * rows_per_step
            lines.extend(
                [
                    f"    add.u32 %r_row, %r_row0, {r_off};" if r_off else "    mov.u32 %r_row, %r_row0;",
                    f"    add.u32 %r_t, {tbase_reg}, %r_row;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra SKIP_{tag}_{kb_idx}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_row;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tstr;",
                    f"    add.u64 %rd_ptr, {ptr_base}, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_wbyte;",
                    f"    ld.global.b32 %r_val, [%rd_ptr+{p_byte_off}];"
                    if p_byte_off
                    else "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"SKIP_{tag}_{kb_idx}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_row, {BK_stride_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    f"    add.u32 %r_sptr, {smem_base}, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        return lines

    k_loop_lines: list[str] = []
    for kb in range(K_iters):
        if kb > 0:
            k_loop_lines.append("    bar.sync 0;")
        k_loop_lines.extend(_emit_load_tile("DY", "%rd_dy_base", "%r_ti0", "%r_base_sa", kb))
        k_loop_lines.extend(_emit_load_tile("X", "%rd_x_base", "%r_tj0", "%r_base_sb", kb))
        k_loop_lines.append("    bar.sync 0;")
        for ks in range(K_steps):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * BK_stride_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            k_loop_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            k_loop_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            k_loop_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            k_loop_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in (0, 1):
                bo0 = ni * 8 * BK_stride_bytes + kbyte
                bo1 = bo0 + 16
                k_loop_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                k_loop_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                k_loop_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )

    # Combine G_raw (%acc) with L, dt, CB -> update %dcb, %f_wr0/1, %f_wc0..3, %f_dt_c0..3
    elem_specs = [
        ("0_0", "%r_or0", "%r_oc0", "%f_dar0", "%f_dac0", "%f_dtc0", "%f_wr0", "%f_wc0", "%f_dt_c0"),
        ("0_1", "%r_or0", "%r_oc1", "%f_dar0", "%f_dac1", "%f_dtc1", "%f_wr0", "%f_wc1", "%f_dt_c1"),
        ("1_0", "%r_or0", "%r_oc2", "%f_dar0", "%f_dac2", "%f_dtc2", "%f_wr0", "%f_wc2", "%f_dt_c2"),
        ("1_1", "%r_or0", "%r_oc3", "%f_dar0", "%f_dac3", "%f_dtc3", "%f_wr0", "%f_wc3", "%f_dt_c3"),
        ("0_2", "%r_or1", "%r_oc0", "%f_dar1", "%f_dac0", "%f_dtc0", "%f_wr1", "%f_wc0", "%f_dt_c0"),
        ("0_3", "%r_or1", "%r_oc1", "%f_dar1", "%f_dac1", "%f_dtc1", "%f_wr1", "%f_wc1", "%f_dt_c1"),
        ("1_2", "%r_or1", "%r_oc2", "%f_dar1", "%f_dac2", "%f_dtc2", "%f_wr1", "%f_wc2", "%f_dt_c2"),
        ("1_3", "%r_or1", "%r_oc3", "%f_dar1", "%f_dac3", "%f_dtc3", "%f_wr1", "%f_wc3", "%f_dt_c3"),
    ]
    combine_lines: list[str] = [
        "    mov.f32 %f_wr0, 0f00000000;",
        "    mov.f32 %f_wr1, 0f00000000;",
        "    mov.f32 %f_wc0, 0f00000000;",
        "    mov.f32 %f_wc1, 0f00000000;",
        "    mov.f32 %f_wc2, 0f00000000;",
        "    mov.f32 %f_wc3, 0f00000000;",
        "    mov.f32 %f_dt_c0, 0f00000000;",
        "    mov.f32 %f_dt_c1, 0f00000000;",
        "    mov.f32 %f_dt_c2, 0f00000000;",
        "    mov.f32 %f_dt_c3, 0f00000000;",
    ]
    for tag, rreg, creg, dar, dac, dtc, wr, wc, dtr in elem_specs:
        combine_lines.extend(
            [
                f"    setp.le.u32 %p_le, {creg}, {rreg};",
                f"    setp.lt.u32 %p_lt, {creg}, {rreg};",
                f"    sub.f32 %f_t0, {dar}, {dac};",
                "    selp.f32 %f_t0, %f_t0, 0f00000000, %p_le;",
                f"    mul.f32 %f_t0, %f_t0, {_LOG2E_HEX};",
                "    ex2.approx.ftz.f32 %f_t0, %f_t0;",
                "    selp.f32 %f_t0, %f_t0, 0f00000000, %p_le;",
                f"    mul.f32 %f_t1, %f_t0, %acc_{tag};",
                "    selp.f32 %f_t1, %f_t1, 0f00000000, %p_le;",
                f"    fma.rn.f32 %dcb_{tag}, %f_t1, {dtc}, %dcb_{tag};",
                f"    mul.f32 %f_t1, %f_t1, %cb_{tag};",
                f"    add.f32 {dtr}, {dtr}, %f_t1;",
                f"    mul.f32 %f_t0, %f_t1, {dtc};",
                "    selp.f32 %f_t0, %f_t0, 0f00000000, %p_lt;",
                f"    add.f32 {wr}, {wr}, %f_t0;",
                f"    add.f32 {wc}, {wc}, %f_t0;",
            ]
        )

    # Row/col warp reductions + SMEM store -> threads 0..31 write per-head intra partials
    red_lines: list[str] = [
        # Reduce %f_wr0 and %f_wr1 across tig (offsets 1, 2)
        "    shfl.sync.bfly.b32 %f_t0, %f_wr0, 1, 31, 0xFFFFFFFF;",
        "    add.f32 %f_wr0, %f_wr0, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_wr0, 2, 31, 0xFFFFFFFF;",
        "    add.f32 %f_wr0, %f_wr0, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_wr1, 1, 31, 0xFFFFFFFF;",
        "    add.f32 %f_wr1, %f_wr1, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_wr1, 2, 31, 0xFFFFFFFF;",
        "    add.f32 %f_wr1, %f_wr1, %f_t0;",
        # Reduce %f_wc0..3 and %f_dt_c0..3 across gid (offsets 4, 8, 16)
    ]
    for reg in ("%f_wc0", "%f_wc1", "%f_wc2", "%f_wc3", "%f_dt_c0", "%f_dt_c1", "%f_dt_c2", "%f_dt_c3"):
        for off in (4, 8, 16):
            red_lines.append(f"    shfl.sync.bfly.b32 %f_t0, {reg}, {off}, 31, 0xFFFFFFFF;")
            red_lines.append(f"    add.f32 {reg}, {reg}, %f_t0;")

    red_lines.extend(
        [
            # tig == 0 stores row partials to sRedRow[wn*32 + wm*16 + gid/{+8}]
            "    setp.eq.u32 %p_le, %r_tig, 0;",
            "    @!%p_le bra SKIP_ST_RROW;",
            "    shl.b32 %r_tmp, %r_wn, 5;",
            "    shl.b32 %r_sptr, %r_wm, 4;",
            "    add.u32 %r_tmp, %r_tmp, %r_sptr;",
            "    add.u32 %r_tmp, %r_tmp, %r_gid;",
            "    shl.b32 %r_tmp, %r_tmp, 2;",
            "    add.u32 %r_sptr, %r_base_rr, %r_tmp;",
            "    st.shared.f32 [%r_sptr], %f_wr0;",
            "    st.shared.f32 [%r_sptr+32], %f_wr1;",
            "SKIP_ST_RROW:",
            # gid == 0 stores col partials to sRedColA & sRedColT [wm*32 + wn*16 + 2*tig/{+1,+8,+9}]
            "    setp.eq.u32 %p_le, %r_gid, 0;",
            "    @!%p_le bra SKIP_ST_RCOL;",
            "    shl.b32 %r_tmp, %r_wm, 5;",
            "    shl.b32 %r_sptr, %r_wn, 4;",
            "    add.u32 %r_tmp, %r_tmp, %r_sptr;",
            "    shl.b32 %r_sptr, %r_tig, 1;",
            "    add.u32 %r_tmp, %r_tmp, %r_sptr;",
            "    shl.b32 %r_tmp, %r_tmp, 2;",
            "    add.u32 %r_sptr, %r_base_rca, %r_tmp;",
            "    st.shared.f32 [%r_sptr], %f_wc0;",
            "    st.shared.f32 [%r_sptr+4], %f_wc1;",
            "    st.shared.f32 [%r_sptr+32], %f_wc2;",
            "    st.shared.f32 [%r_sptr+36], %f_wc3;",
            "    add.u32 %r_sptr, %r_base_rct, %r_tmp;",
            "    st.shared.f32 [%r_sptr], %f_dt_c0;",
            "    st.shared.f32 [%r_sptr+4], %f_dt_c1;",
            "    st.shared.f32 [%r_sptr+32], %f_dt_c2;",
            "    st.shared.f32 [%r_sptr+36], %f_dt_c3;",
            "SKIP_ST_RCOL:",
            "    bar.sync 0;",
            # Threads 0..31 combine warps and store disjoint per-tile partials
            "    setp.lt.u32 %p_le, %r_tid, 32;",
            "    @!%p_le bra SKIP_WR_INTRA;",
            "    shl.b32 %r_tmp, %r_tid, 2;",
            "    add.u32 %r_sptr, %r_base_rr, %r_tmp;",
            "    ld.shared.f32 %f_t0, [%r_sptr];",
            "    ld.shared.f32 %f_t1, [%r_sptr+128];",
            "    add.f32 %f_wr0, %f_t0, %f_t1;",  # row_sum[tid]
            "    add.u32 %r_sptr, %r_base_rca, %r_tmp;",
            "    ld.shared.f32 %f_t0, [%r_sptr];",
            "    ld.shared.f32 %f_t1, [%r_sptr+128];",
            "    add.f32 %f_wc0, %f_t0, %f_t1;",  # col_sum[tid]
            "    add.u32 %r_sptr, %r_base_rct, %r_tmp;",
            "    ld.shared.f32 %f_t0, [%r_sptr];",
            "    ld.shared.f32 %f_t1, [%r_sptr+128];",
            "    add.f32 %f_dt_c0, %f_t0, %f_t1;",  # ddt_sum[tid]
        ]
    )

    if Q == 32:
        red_lines.extend(
            [
                "    sub.f32 %f_t0, %f_wr0, %f_wc0;",
                "    cvt.u64.u32 %rd_tmp, %r_bch;",
                "    shl.b64 %rd_tmp, %rd_tmp, 7;",  # * 32 * 4
                "    cvt.u64.u32 %rd_ptr, %r_tid;",
                "    shl.b64 %rd_ptr, %rd_ptr, 2;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    ld.param.u64 %rd_ptr, [p_ddA0];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_t0;",
                "    ld.param.u64 %rd_ptr, [p_ddt0];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_dt_c0;",
                "SKIP_WR_INTRA:",
            ]
        )
    else:
        red_lines.extend(
            [
                "    cvt.u64.u32 %rd_tmp, %r_bch;",
                "    shl.b64 %rd_tmp, %rd_tmp, 8;",  # * 64 * 4
                "    cvt.u64.u32 %rd_ptr, %r_tid;",
                "    shl.b64 %rd_ptr, %rd_ptr, 2;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    setp.eq.u32 %p_lt, %r_tile, 1;",
                "    @%p_lt bra WR_TILE1;",
                # Tile 0 (offset 0) or Tile 2 (offset +128 bytes) -> ddA0, ddt0
                "    setp.eq.u32 %p_le, %r_tile, 2;",
                "    selp.u64 %rd_ptr, 128, 0, %p_le;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    sub.f32 %f_t0, %f_wr0, %f_wc0;",
                "    ld.param.u64 %rd_ptr, [p_ddA0];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_t0;",
                "    ld.param.u64 %rd_ptr, [p_ddt0];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_dt_c0;",
                "    bra SKIP_WR_INTRA;",
                "WR_TILE1:",
                # Tile 1: ddA1[bch, tid] = -col_sum, ddA1[bch, 32+tid] = +row_sum, ddt1[bch, tid] = ddt_sum
                "    neg.f32 %f_t0, %f_wc0;",
                "    ld.param.u64 %rd_ptr, [p_ddA1];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_t0;",
                "    st.global.f32 [%rd_ptr+128], %f_wr0;",
                "    cvt.u64.u32 %rd_tmp, %r_bch;",
                "    shl.b64 %rd_tmp, %rd_tmp, 7;",  # * 32 * 4
                "    cvt.u64.u32 %rd_ptr, %r_tid;",
                "    shl.b64 %rd_ptr, %rd_ptr, 2;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    ld.param.u64 %rd_ptr, [p_ddt1];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_dt_c0;",
                "SKIP_WR_INTRA:",
            ]
        )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dypre,
    .param .u64 p_x,
    .param .u64 p_dt_eff,
    .param .u64 p_dA_cs,
    .param .u64 p_CB,
    .param .u64 p_dCB,
    .param .u64 p_ddA0,
    .param .u64 p_ddA1,
    .param .u64 p_ddt0,
    .param .u64 p_ddt1,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sDA[{Q}];
    .shared .align 16 .f32 sDT[{Q}];
    .shared .align 16 .f32 sRedRow[64];
    .shared .align 16 .f32 sRedColA[64];
    .shared .align 16 .f32 sRedColT[64];
    .shared .align 16 .b8 sA[{smem_mat_bytes}];
    .shared .align 16 .b8 sB[{smem_mat_bytes}];

    .reg .pred %p_inb, %p_w, %p_le, %p_lt, %p_hloop;
    .reg .u32 %r_cta, %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_tile, %r_bcg, %r_i0, %r_j0, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_g, %r_bc, %r_c, %r_b, %r_h0, %r_hoff, %r_h, %r_bch;
    .reg .u32 %r_t0, %r_ti0, %r_tj0, %r_row0, %r_row, %r_t, %r_wloc, %r_wbyte;
    .reg .u32 %r_or0, %r_or1, %r_oc0, %r_oc1, %r_oc2, %r_oc3;
    .reg .u32 %r_base_da, %r_base_dt, %r_base_rr, %r_base_rca, %r_base_rct, %r_base_sa, %r_base_sb;
    .reg .u32 %r_sptr, %r_sa_lane, %r_sb_lane, %r_tmp;
    .reg .b32 %r_val, %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_cb_base, %rd_dcb, %rd_dy_base, %rd_x_base, %rd_tstr, %rd_wbyte;
    .reg .u64 %rd_dy_row_base, %rd_x_row_base, %rd_ptr, %rd_tmp, %rd_h;
    .reg .f32 %cb_0_0, %cb_0_1, %cb_0_2, %cb_0_3, %cb_1_0, %cb_1_1, %cb_1_2, %cb_1_3;
    .reg .f32 %dcb_0_0, %dcb_0_1, %dcb_0_2, %dcb_0_3, %dcb_1_0, %dcb_1_1, %dcb_1_2, %dcb_1_3;
    .reg .f32 %acc_0_0, %acc_0_1, %acc_0_2, %acc_0_3, %acc_1_0, %acc_1_1, %acc_1_2, %acc_1_3;
    .reg .f32 %f_dar0, %f_dar1, %f_dac0, %f_dac1, %f_dac2, %f_dac3;
    .reg .f32 %f_dtc0, %f_dtc1, %f_dtc2, %f_dtc3;
    .reg .f32 %f_wr0, %f_wr1, %f_wc0, %f_wc1, %f_wc2, %f_wc3;
    .reg .f32 %f_dt_c0, %f_dt_c1, %f_dt_c2, %f_dt_c3, %f_t0, %f_t1;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{tile_decode}
    rem.u32 %r_g, %r_bcg, %r_G;
    div.u32 %r_bc, %r_bcg, %r_G;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;
    mul.lo.u32 %r_h0, %r_g, %r_gsz;

    shl.b32 %r_t0, %r_c, {q_shift};
    add.u32 %r_ti0, %r_t0, %r_i0;
    add.u32 %r_tj0, %r_t0, %r_j0;

    mov.u32 %r_base_da, sDA;
    mov.u32 %r_base_dt, sDT;
    mov.u32 %r_base_rr, sRedRow;
    mov.u32 %r_base_rca, sRedColA;
    mov.u32 %r_base_rct, sRedColT;
    mov.u32 %r_base_sa, sA;
    mov.u32 %r_base_sb, sB;

    // Output (row, col) coordinates for this thread's 8 elements
    shl.b32 %r_tmp, %r_wm, 4;
    add.u32 %r_or0, %r_i0, %r_tmp;
    add.u32 %r_or0, %r_or0, %r_gid;
    add.u32 %r_or1, %r_or0, 8;
    shl.b32 %r_tmp, %r_wn, 4;
    add.u32 %r_oc0, %r_j0, %r_tmp;
    shl.b32 %r_tmp, %r_tig, 1;
    add.u32 %r_oc0, %r_oc0, %r_tmp;
    add.u32 %r_oc1, %r_oc0, 1;
    add.u32 %r_oc2, %r_oc0, 8;
    add.u32 %r_oc3, %r_oc0, 9;

    // Preload causal CB[bcg, or, oc] once into registers
{chr(10).join(preload_cb_lines)}

    // Loader thread coords & base row offsets (for h=0) in dy_pre & x
    and.b32 %r_wloc, %r_tid, {w_mask};
    shr.u32 %r_row0, %r_tid, {w_shift};
    shl.b32 %r_wbyte, %r_wloc, 2;
    cvt.u64.u32 %rd_wbyte, %r_wbyte;
    mul.wide.u32 %rd_tstr, %r_H, {P * 2};

    mul.wide.u32 %rd_tmp, %r_b, %r_T;
    cvt.u64.u32 %rd_ptr, %r_ti0;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    cvt.u64.u32 %rd_ptr, %r_H;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    mul.lo.u64 %rd_tmp, %rd_tmp, {P * 2};
    ld.param.u64 %rd_dy_row_base, [p_dypre];
    add.u64 %rd_dy_row_base, %rd_dy_row_base, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_b, %r_T;
    cvt.u64.u32 %rd_ptr, %r_tj0;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    cvt.u64.u32 %rd_ptr, %r_H;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    mul.lo.u64 %rd_tmp, %rd_tmp, {P * 2};
    ld.param.u64 %rd_x_row_base, [p_x];
    add.u64 %rd_x_row_base, %rd_x_row_base, %rd_tmp;

    // MMA per-lane SMEM base addresses
    shl.b32 %r_tmp, %r_wm, 4;
    add.u32 %r_tmp, %r_tmp, %r_gid;
    mul.lo.u32 %r_sa_lane, %r_tmp, {BK_stride_bytes};
    shl.b32 %r_tmp, %r_tig, 2;
    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;
    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;

    shl.b32 %r_tmp, %r_wn, 4;
    add.u32 %r_tmp, %r_tmp, %r_gid;
    mul.lo.u32 %r_sb_lane, %r_tmp, {BK_stride_bytes};
    shl.b32 %r_tmp, %r_tig, 2;
    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;
    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;

    mov.f32 %dcb_0_0, 0f00000000;
    mov.f32 %dcb_0_1, 0f00000000;
    mov.f32 %dcb_0_2, 0f00000000;
    mov.f32 %dcb_0_3, 0f00000000;
    mov.f32 %dcb_1_0, 0f00000000;
    mov.f32 %dcb_1_1, 0f00000000;
    mov.f32 %dcb_1_2, 0f00000000;
    mov.f32 %dcb_1_3, 0f00000000;

    mov.u32 %r_hoff, 0;
HEAD_LOOP:
    bar.sync 0;
    add.u32 %r_h, %r_h0, %r_hoff;
    mad.lo.u32 %r_bch, %r_bc, %r_H, %r_h;

    // Load sDA[0..Q-1] and sDT[0..Q-1] for head h
    setp.lt.u32 %p_w, %r_tid, {Q};
    @!%p_w bra SKIP_META_H;
    cvt.u64.u32 %rd_tmp, %r_bch;
    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};
    shl.b32 %r_tmp, %r_tid, 2;
    cvt.u64.u32 %rd_ptr, %r_tmp;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    ld.param.u64 %rd_ptr, [p_dA_cs];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t0, [%rd_ptr];
    add.u32 %r_sptr, %r_base_da, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t0;
    ld.param.u64 %rd_ptr, [p_dt_eff];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t1, [%rd_ptr];
    add.u32 %r_sptr, %r_base_dt, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t1;
SKIP_META_H:

    // Head-offset base pointers for dy_pre and x
    cvt.u64.u32 %rd_h, %r_h;
    mul.lo.u64 %rd_tmp, %rd_h, {P * 2};
    add.u64 %rd_dy_base, %rd_dy_row_base, %rd_tmp;
    add.u64 %rd_x_base, %rd_x_row_base, %rd_tmp;

    mov.f32 %acc_0_0, 0f00000000;
    mov.f32 %acc_0_1, 0f00000000;
    mov.f32 %acc_0_2, 0f00000000;
    mov.f32 %acc_0_3, 0f00000000;
    mov.f32 %acc_1_0, 0f00000000;
    mov.f32 %acc_1_1, 0f00000000;
    mov.f32 %acc_1_2, 0f00000000;
    mov.f32 %acc_1_3, 0f00000000;

{chr(10).join(k_loop_lines)}

    // Load thread's dA_cs & dt_eff from SMEM (synced by K-loop bar.sync!)
    shl.b32 %r_tmp, %r_or0, 2;
    add.u32 %r_sptr, %r_base_da, %r_tmp;
    ld.shared.f32 %f_dar0, [%r_sptr];
    ld.shared.f32 %f_dar1, [%r_sptr+32];

    shl.b32 %r_tmp, %r_oc0, 2;
    add.u32 %r_sptr, %r_base_da, %r_tmp;
    ld.shared.f32 %f_dac0, [%r_sptr];
    ld.shared.f32 %f_dac1, [%r_sptr+4];
    ld.shared.f32 %f_dac2, [%r_sptr+32];
    ld.shared.f32 %f_dac3, [%r_sptr+36];

    add.u32 %r_sptr, %r_base_dt, %r_tmp;
    ld.shared.f32 %f_dtc0, [%r_sptr];
    ld.shared.f32 %f_dtc1, [%r_sptr+4];
    ld.shared.f32 %f_dtc2, [%r_sptr+32];
    ld.shared.f32 %f_dtc3, [%r_sptr+36];

{chr(10).join(combine_lines)}

{chr(10).join(red_lines)}

    add.u32 %r_hoff, %r_hoff, 1;
    setp.lt.u32 %p_hloop, %r_hoff, %r_gsz;
    @%p_hloop bra HEAD_LOOP;

    // Store group-summed 32x32 FP32 tile to dCB_G[bcg, or, oc]
    ld.param.u64 %rd_dcb, [p_dCB];
    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_dcb, %rd_dcb, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_or0, {Q};
    cvt.u64.u32 %rd_ptr, %r_oc0;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_dcb, %rd_dcb, %rd_tmp;

    st.global.v2.f32 [%rd_dcb], {{%dcb_0_0, %dcb_0_1}};
    st.global.v2.f32 [%rd_dcb+{8 * Q * 4}], {{%dcb_0_2, %dcb_0_3}};
    st.global.v2.f32 [%rd_dcb+32], {{%dcb_1_0, %dcb_1_1}};
    st.global.v2.f32 [%rd_dcb+{8 * Q * 4 + 32}], {{%dcb_1_2, %dcb_1_3}};
    ret;
}}
"""


def ssd_bwd_dx_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
) -> str:
    """Emit pure-PTX zero-spill fused Blackwell Tensor-Core backward ``dx`` (+ partial ``dD``) kernel.

    Fuses:
      1. Local chunk state term: ``exp(dA_cs[Q-1] - dA_cs[s]) * dt[s] * (B[s, :] @ dH_out[p, :]^T)``
      2. Intra-chunk upper-triangular term: ``((exp(dA_cs[l] - dA_cs[s]) * dt[s] * CB[l, s]) @ dy_pre[l, p])``
         (strictly skipping ``l < s`` so uninitialized upper-right ``CB`` is never read)
      3. Optional skip connection ``+ D[h] * dy_pre[s, p]`` (reusing ``dy_pre`` already staged in SMEM)
         and deterministic CTA-reduced ``dD_partials[B, nchunks, H, M_tiles * P_tiles]``.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_bwd_dx_ptx")
    P = _validate_headdim(headdim, "ssd_bwd_dx_ptx")
    N = _validate_dstate(dstate, "ssd_bwd_dx_ptx")
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", "ssd_bwd_dx_ptx")
    d_tag = f"_d{d_norm[0]}" if has_D else ""
    entry_name = f"sleek_ssd_bwd_dx_q{Q}_p{P}_n{N}{d_tag}"

    BM = 32
    BN = min(P, 64)
    M_tiles = Q // 32
    P_tiles = P // BN
    N_rep = (BN // 2) // 8
    q_shift = 5 if Q == 32 else 6

    BK_n = min(N, 64)
    N_iters = N // BK_n
    K1_steps = BK_n // 16
    S1 = BK_n + 8
    S1_bytes = S1 * 2

    S2 = 32 + 8
    S2_bytes = S2 * 2

    sA_bytes = max(BM * S1_bytes, BM * S2_bytes)
    sB_bytes = max(BN * S1_bytes, BN * S2_bytes)

    decode_lines: list[str] = ["    mov.u32 %r_bch, %ctaid.x;"]
    if P_tiles == 2:
        decode_lines.extend(["    and.b32 %r_pt, %r_bch, 1;", "    shr.u32 %r_bch, %r_bch, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_pt, 0;")
    if M_tiles == 2:
        decode_lines.extend(["    and.b32 %r_mt, %r_bch, 1;", "    shr.u32 %r_bch, %r_bch, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_mt, 0;")

    acc_regs = ", ".join(f"%acc_{ni}_{c}" for ni in range(N_rep) for c in range(4))
    zero_acc = "\n".join(f"    mov.f32 %acc_{ni}_{c}, 0f00000000;" for ni in range(N_rep) for c in range(4))

    # --- Phase 1: B[32, N] @ dH_out[BN, N]^T ---
    p1_wpr = BK_n // 2
    p1_w_mask = p1_wpr - 1
    p1_w_shift = 3 if p1_wpr == 8 else (4 if p1_wpr == 16 else 5)
    p1_rps = 128 // p1_wpr
    p1_b_iters = BM // p1_rps
    p1_h_iters = BN // p1_rps

    phase1_lines: list[str] = [
        f"    and.b32 %r_wloc, %r_tid, {p1_w_mask};",
        f"    shr.u32 %r_r0_ld, %r_tid, {p1_w_shift};",
        "    shl.b32 %r_wbyte, %r_wloc, 2;",
        "    cvt.u64.u32 %rd_wbyte, %r_wbyte;",
        "    shl.b32 %r_fbyte, %r_wloc, 3;",
        "    cvt.u64.u32 %rd_fbyte, %r_fbyte;",
        # B base at (b, cQ + s0, g, 0)
        "    add.u32 %r_ts0, %r_t0, %r_s0;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_ts0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_g, %r_g;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_g;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {N * 2};",
        "    ld.param.u64 %rd_b_base, [p_B];",
        "    add.u64 %rd_b_base, %rd_b_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_b_tstr, %r_G, {N * 2};",
        # dH_out base at [bch, p0, 0]
        f"    mul.wide.u32 %rd_tmp, %r_bch, {P * N};",
        f"    mul.wide.u32 %rd_p, %r_p0, {N};",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_dh_base, [p_dstates];",
        "    add.u64 %rd_dh_base, %rd_dh_base, %rd_tmp;",
        # Phase 1 MMA lane pointers
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    for kb in range(N_iters):
        b_noff = kb * BK_n * 2
        h_noff = kb * BK_n * 4
        if kb > 0:
            phase1_lines.append("    bar.sync 0;")
        for it in range(p1_b_iters):
            r_off = it * p1_rps
            phase1_lines.extend(
                [
                    f"    add.u32 %r_row, %r_r0_ld, {r_off};" if r_off else "    mov.u32 %r_row, %r_r0_ld;",
                    "    add.u32 %r_t, %r_ts0, %r_row;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra P1_SKIPB_{kb}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_row;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_b_tstr;",
                    "    add.u64 %rd_ptr, %rd_b_base, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_wbyte;",
                    f"    ld.global.b32 %r_val, [%rd_ptr+{b_noff}];"
                    if b_noff
                    else "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"P1_SKIPB_{kb}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_row, {S1_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        for it in range(p1_h_iters):
            r_off = it * p1_rps
            phase1_lines.extend(
                [
                    f"    add.u32 %r_row, %r_r0_ld, {r_off};" if r_off else "    mov.u32 %r_row, %r_r0_ld;",
                    f"    mul.wide.u32 %rd_tmp, %r_row, {N * 4};",
                    "    add.u64 %rd_ptr, %rd_dh_base, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_fbyte;",
                    f"    ld.global.v2.f32 {{%f_t0, %f_t1}}, [%rd_ptr+{h_noff}];"
                    if h_noff
                    else "    ld.global.v2.f32 {%f_t0, %f_t1}, [%rd_ptr];",
                    "    cvt.rn.bf16x2.f32 %r_val, %f_t1, %f_t0;",
                    f"    mul.lo.u32 %r_sptr, %r_row, {S1_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    "    add.u32 %r_sptr, %r_base_sb, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        phase1_lines.append("    bar.sync 0;")
        for ks in range(K1_steps):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S1_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            phase1_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            phase1_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            phase1_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            phase1_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S1_bytes + kbyte
                bo1 = bo0 + 16
                phase1_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                phase1_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                phase1_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )
    phase1_lines.append("    bar.sync 0;")

    # Scale Phase-1 accumulator by exp(dA_cs[Q-1] - dA_cs[r]) * dt_eff[r]
    scale_state_lines: list[str] = [
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_r0, %r_s0, %r_tmp;",
        "    add.u32 %r_r0, %r_r0, %r_gid;",
        "    add.u32 %r_r1, %r_r0, 8;",
        f"    ld.shared.f32 %f_da_end, [sDA+{(Q - 1) * 4}];",
        "    shl.b32 %r_tmp, %r_r0, 2;",
        "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
        "    ld.shared.f32 %f_t0, [%r_sptr];",
        "    sub.f32 %f_t0, %f_da_end, %f_t0;",
        f"    mul.f32 %f_t0, %f_t0, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_t0, %f_t0;",
        "    add.u32 %r_sptr, %r_base_dt, %r_tmp;",
        "    ld.shared.f32 %f_dts, [%r_sptr];",
        "    mul.f32 %f_t0, %f_t0, %f_dts;",
        "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
        "    ld.shared.f32 %f_t1, [%r_sptr+32];",
        "    sub.f32 %f_t1, %f_da_end, %f_t1;",
        f"    mul.f32 %f_t1, %f_t1, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_t1, %f_t1;",
        "    add.u32 %r_sptr, %r_base_dt, %r_tmp;",
        "    ld.shared.f32 %f_dts, [%r_sptr+32];",
        "    mul.f32 %f_t1, %f_t1, %f_dts;",
    ]
    for ni in range(N_rep):
        scale_state_lines.extend(
            [
                f"    mul.f32 %acc_{ni}_0, %acc_{ni}_0, %f_t0;",
                f"    mul.f32 %acc_{ni}_1, %acc_{ni}_1, %f_t0;",
                f"    mul.f32 %acc_{ni}_2, %acc_{ni}_2, %f_t1;",
                f"    mul.f32 %acc_{ni}_3, %acc_{ni}_3, %f_t1;",
            ]
        )

    # --- Phase 2: Intra-chunk upper-triangular M^T[s, l] @ dy_pre[l, p] ---
    dy_p_mask = BN - 1
    dy_p_shift = 5 if BN == 32 else 6
    dy_l_step = 128 // BN
    dy_l_iters = 32 // dy_l_step

    def _emit_intra_stage(tag: str, l_base_reg_or_imm: str, check_causal: bool) -> list[str]:
        lines: list[str] = [
            "    and.b32 %r_lloc, %r_tid, 31;",
            "    shr.u32 %r_sloc0, %r_tid, 5;",
            f"    add.u32 %r_labs, %r_lloc, {l_base_reg_or_imm};",
            "    shl.b32 %r_tmp, %r_labs, 2;",
            "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
            "    ld.shared.f32 %f_dal, [%r_sptr];",
        ]
        for it in range(8):
            r_off = it * 4
            lines.extend(
                [
                    f"    add.u32 %r_sloc, %r_sloc0, {r_off};" if r_off else "    mov.u32 %r_sloc, %r_sloc0;",
                    "    add.u32 %r_sabs, %r_s0, %r_sloc;",
                ]
            )
            if check_causal:
                lines.extend(
                    [
                        "    setp.ge.u32 %p_inb, %r_labs, %r_sabs;",
                        "    mov.b16 %h_v, 0;",
                        f"    @!%p_inb bra P2_SKIPM_{tag}_{it};",
                    ]
                )
            lines.extend(
                [
                    # Load lower-triangular CB[bcg, l_abs, s_abs] (since l_abs >= s_abs!)
                    f"    shl.b32 %r_tmp, %r_labs, {q_shift};",
                    "    add.u32 %r_tmp, %r_tmp, %r_sabs;",
                    "    shl.b32 %r_tmp, %r_tmp, 2;",
                    "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                    "    add.u64 %rd_ptr, %rd_cb_base, %rd_tmp;",
                    "    ld.global.f32 %f_cb, [%rd_ptr];",
                    "    shl.b32 %r_tmp, %r_sabs, 2;",
                    "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
                    "    ld.shared.f32 %f_das, [%r_sptr];",
                    "    add.u32 %r_sptr, %r_base_dt, %r_tmp;",
                    "    ld.shared.f32 %f_dts, [%r_sptr];",
                    "    sub.f32 %f_t0, %f_dal, %f_das;",
                    f"    mul.f32 %f_t0, %f_t0, {_LOG2E_HEX};",
                    "    ex2.approx.ftz.f32 %f_t0, %f_t0;",
                    "    mul.f32 %f_t0, %f_t0, %f_dts;",
                    "    mul.f32 %f_t0, %f_t0, %f_cb;",
                    "    cvt.rn.bf16.f32 %h_v, %f_t0;",
                ]
            )
            if check_causal:
                lines.append(f"P2_SKIPM_{tag}_{it}:")
            lines.extend(
                [
                    f"    mul.lo.u32 %r_sptr, %r_sloc, {S2_bytes};",
                    "    shl.b32 %r_tmp, %r_lloc, 1;",
                    "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.u16 [%r_sptr], %h_v;",
                ]
            )
        # Load dy_pre[b, cQ + l_base + l_loc, h, p0 + ploc] -> sB[ploc, l_loc]
        lines.extend(
            [
                f"    and.b32 %r_ploc, %r_tid, {dy_p_mask};",
                f"    shr.u32 %r_l0_ld, %r_tid, {dy_p_shift};",
                f"    mul.lo.u32 %r_sb_row, %r_ploc, {S2_bytes};",
                "    add.u32 %r_sb_row, %r_base_sb, %r_sb_row;",
            ]
        )
        for it in range(dy_l_iters):
            l_off = it * dy_l_step
            lines.extend(
                [
                    f"    add.u32 %r_lloc, %r_l0_ld, {l_off};" if l_off else "    mov.u32 %r_lloc, %r_l0_ld;",
                    f"    add.u32 %r_labs, %r_lloc, {l_base_reg_or_imm};",
                    "    add.u32 %r_t, %r_t0, %r_labs;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b16 %h_v, 0;",
                    f"    @!%p_inb bra P2_SKIPDY_{tag}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_labs;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_dy_tstr;",
                    "    add.u64 %rd_ptr, %rd_dy_ploc, %rd_tmp;",
                    "    ld.global.u16 %h_v, [%rd_ptr];",
                    f"P2_SKIPDY_{tag}_{it}:",
                    "    shl.b32 %r_tmp, %r_lloc, 1;",
                    "    add.u32 %r_sptr, %r_sb_row, %r_tmp;",
                    "    st.shared.u16 [%r_sptr], %h_v;",
                ]
            )
        lines.append("    bar.sync 0;")
        for ks in (0, 1):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S2_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S2_bytes + kbyte
                bo1 = bo0 + 16
                lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )
        return lines

    phase2_setup: list[str] = [
        f"    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_cb_base, [p_CB];",
        "    add.u64 %rd_cb_base, %rd_cb_base, %rd_tmp;",
        f"    and.b32 %r_ploc, %r_tid, {dy_p_mask};",
        "    add.u32 %r_pabs, %r_p0, %r_ploc;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_h;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {P};",
        "    cvt.u64.u32 %rd_p, %r_pabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_dy_ploc, [p_dypre];",
        "    add.u64 %rd_dy_ploc, %rd_dy_ploc, %rd_tmp;",
        f"    mul.wide.u32 %rd_dy_tstr, %r_H, {P * 2};",
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    phase2_lines = list(phase2_setup)
    if Q == 64:
        # When mt == 0, run off-diagonal l_base=32 first so diagonal l_base=s0 leaves dy_pre[s0..+31] in sB!
        phase2_lines.extend(
            [
                "    setp.ne.u32 %p_inb, %r_mt, 0;",
                "    @%p_inb bra P2_DIAG;",
                *_emit_intra_stage("OFF", "32", check_causal=False),
                "    bar.sync 0;",
                "P2_DIAG:",
            ]
        )
    phase2_lines.extend(_emit_intra_stage("DIAG", "%r_s0", check_causal=True))

    epi_lines: list[str] = [
        "    add.u32 %r_t0_out, %r_t0, %r_r0;",
        "    add.u32 %r_t1_out, %r_t0, %r_r1;",
        "    setp.lt.u32 %p_t0, %r_t0_out, %r_T;",
        "    setp.lt.u32 %p_t1, %r_t1_out, %r_T;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_pcol_loc, %r_tmp, %r_tig;",
        "    add.u32 %r_pcol_loc, %r_pcol_loc, %r_tig;",
        "    add.u32 %r_pcol_abs, %r_p0, %r_pcol_loc;",
        "    mul.wide.u32 %rd_off0, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0_out;",
        "    add.u64 %rd_off0, %rd_off0, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_off0, %rd_off0, %rd_p;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_off0, %rd_off0, %rd_h;",
        f"    mul.lo.u64 %rd_off0, %rd_off0, {P};",
        "    cvt.u64.u32 %rd_p, %r_pcol_abs;",
        "    add.u64 %rd_off0, %rd_off0, %rd_p;",
        "    shl.b64 %rd_off0, %rd_off0, 1;",
        f"    mul.wide.u32 %rd_tmp, %r_H, {8 * P * 2};",
        "    add.u64 %rd_off1, %rd_off0, %rd_tmp;",
    ]

    if has_D:
        d_tiles = M_tiles * P_tiles
        epi_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_D];",
                f"    shl.b64 %rd_tmp, %rd_h, {_elem_shift(d_norm)};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_load_scalar_f32("%f_D", "%rd_ptr", d_norm, "%h_v"),
                "    ld.param.u64 %rd_x0, [p_x];",
                "    add.u64 %rd_x1, %rd_x0, %rd_off1;",
                "    add.u64 %rd_x0, %rd_x0, %rd_off0;",
                # sB[p_loc, s_loc] holds dy_pre for THIS tile's exact rows s0..s0+31
                "    shl.b32 %r_tmp, %r_wm, 4;",
                "    add.u32 %r_sloc, %r_tmp, %r_gid;",
                "    shl.b32 %r_sloc, %r_sloc, 1;",
                f"    mul.lo.u32 %r_sb_d, %r_pcol_loc, {S2_bytes};",
                "    add.u32 %r_sb_d, %r_sb_d, %r_sloc;",
                "    add.u32 %r_sb_d, %r_base_sb, %r_sb_d;",
                "    mov.f32 %f_dd_acc, 0f00000000;",
            ]
        )
        for ni in range(N_rep):
            o00 = ni * 8 * S2_bytes
            o01 = (ni * 8 + 1) * S2_bytes
            o10 = o00 + 16
            o11 = o01 + 16
            col_b = ni * 16
            a00 = f"[%r_sb_d+{o00}]" if o00 else "[%r_sb_d]"
            ax0 = f"[%rd_x0+{col_b}]" if col_b else "[%rd_x0]"
            ax1 = f"[%rd_x1+{col_b}]" if col_b else "[%rd_x1]"
            epi_lines.extend(
                [
                    "    mov.b32 %r_val, 0;",
                    f"    @%p_t0 ld.global.b32 %r_val, {ax0};",
                    "    shl.b32 %r_lo, %r_val, 16;",
                    "    and.b32 %r_hi, %r_val, 0xFFFF0000;",
                    "    mov.b32 %f_x0, %r_lo;",
                    "    mov.b32 %f_x1, %r_hi;",
                    f"    ld.shared.u16 %h_v, {a00};",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_0, %f_D, %f_t0, %acc_{ni}_0;",
                    "    fma.rn.f32 %f_dd_acc, %f_t0, %f_x0, %f_dd_acc;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o01}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_1, %f_D, %f_t0, %acc_{ni}_1;",
                    "    fma.rn.f32 %f_dd_acc, %f_t0, %f_x1, %f_dd_acc;",
                    "    mov.b32 %r_val, 0;",
                    f"    @%p_t1 ld.global.b32 %r_val, {ax1};",
                    "    shl.b32 %r_lo, %r_val, 16;",
                    "    and.b32 %r_hi, %r_val, 0xFFFF0000;",
                    "    mov.b32 %f_x0, %r_lo;",
                    "    mov.b32 %f_x1, %r_hi;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o10}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_2, %f_D, %f_t0, %acc_{ni}_2;",
                    "    fma.rn.f32 %f_dd_acc, %f_t0, %f_x0, %f_dd_acc;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o11}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_3, %f_D, %f_t0, %acc_{ni}_3;",
                    "    fma.rn.f32 %f_dd_acc, %f_t0, %f_x1, %f_dd_acc;",
                ]
            )
        epi_lines.extend(
            [
                # Deterministic 128-thread CTA reduction of %f_dd_acc -> p_dD_part[bch * d_tiles + mt*P_tiles + pt]
                "    shfl.sync.bfly.b32 %f_t0, %f_dd_acc, 16, 31, 0xFFFFFFFF;",
                "    add.f32 %f_dd_acc, %f_dd_acc, %f_t0;",
                "    shfl.sync.bfly.b32 %f_t0, %f_dd_acc, 8, 31, 0xFFFFFFFF;",
                "    add.f32 %f_dd_acc, %f_dd_acc, %f_t0;",
                "    shfl.sync.bfly.b32 %f_t0, %f_dd_acc, 4, 31, 0xFFFFFFFF;",
                "    add.f32 %f_dd_acc, %f_dd_acc, %f_t0;",
                "    shfl.sync.bfly.b32 %f_t0, %f_dd_acc, 2, 31, 0xFFFFFFFF;",
                "    add.f32 %f_dd_acc, %f_dd_acc, %f_t0;",
                "    shfl.sync.bfly.b32 %f_t0, %f_dd_acc, 1, 31, 0xFFFFFFFF;",
                "    add.f32 %f_dd_acc, %f_dd_acc, %f_t0;",
                "    setp.eq.u32 %p_inb, %r_lane, 0;",
                "    mov.u32 %r_sptr, sDD;",
                "    shl.b32 %r_tmp, %r_warp, 2;",
                "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
                "    @%p_inb st.shared.f32 [%r_sptr], %f_dd_acc;",
                "    bar.sync 0;",
                "    setp.eq.u32 %p_inb, %r_tid, 0;",
                "    @!%p_inb bra SKIP_DD_ST;",
                "    ld.shared.f32 %f_t0, [sDD+0];",
                "    ld.shared.f32 %f_t1, [sDD+4];",
                "    ld.shared.f32 %f_x0, [sDD+8];",
                "    ld.shared.f32 %f_x1, [sDD+12];",
                "    add.f32 %f_t0, %f_t0, %f_t1;",
                "    add.f32 %f_x0, %f_x0, %f_x1;",
                "    add.f32 %f_t0, %f_t0, %f_x0;",
                f"    mul.wide.u32 %rd_tmp, %r_bch, {d_tiles};",
                f"    mul.lo.u32 %r_tmp, %r_mt, {P_tiles};",
                "    add.u32 %r_tmp, %r_tmp, %r_pt;",
                "    cvt.u64.u32 %rd_ptr, %r_tmp;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    ld.param.u64 %rd_ptr, [p_dD_part];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_t0;",
                "SKIP_DD_ST:",
            ]
        )

    epi_lines.extend(
        [
            "    ld.param.u64 %rd_o0, [p_dx];",
            "    add.u64 %rd_o1, %rd_o0, %rd_off1;",
            "    add.u64 %rd_o0, %rd_o0, %rd_off0;",
        ]
    )
    for ni in range(N_rep):
        col_b = ni * 16
        ao0 = f"[%rd_o0+{col_b}]" if col_b else "[%rd_o0]"
        ao1 = f"[%rd_o1+{col_b}]" if col_b else "[%rd_o1]"
        epi_lines.extend(
            [
                f"    cvt.rn.bf16x2.f32 %r_val, %acc_{ni}_1, %acc_{ni}_0;",
                f"    @%p_t0 st.global.b32 {ao0}, %r_val;",
                f"    cvt.rn.bf16x2.f32 %r_val, %acc_{ni}_3, %acc_{ni}_2;",
                f"    @%p_t1 st.global.b32 {ao1}, %r_val;",
            ]
        )

    d_smem = "    .shared .align 16 .f32 sDD[4];" if has_D else ""
    d_decls = (
        "    .reg .u32 %r_sb_d;\n"
        "    .reg .b32 %r_lo, %r_hi;\n"
        "    .reg .u64 %rd_x0, %rd_x1;\n"
        "    .reg .f32 %f_D, %f_x0, %f_x1, %f_dd_acc;"
        if has_D
        else ""
    )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dypre,
    .param .u64 p_B,
    .param .u64 p_dt_eff,
    .param .u64 p_dA_cs,
    .param .u64 p_dstates,
    .param .u64 p_CB,
    .param .u64 p_D,
    .param .u64 p_x,
    .param .u64 p_dx,
    .param .u64 p_dD_part,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sDA[{Q}];
    .shared .align 16 .f32 sDT[{Q}];
{d_smem}
    .shared .align 16 .b8 sA[{sA_bytes}];
    .shared .align 16 .b8 sB[{sB_bytes}];

    .reg .pred %p_w, %p_inb, %p_t0, %p_t1;
    .reg .b16 %h_v;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_bch, %r_mt, %r_pt, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_h, %r_bc, %r_c, %r_b, %r_g, %r_bcg, %r_t0, %r_ts0, %r_s0, %r_p0;
    .reg .u32 %r_base_da, %r_base_dt, %r_base_sa, %r_base_sb, %r_sptr, %r_sa_lane, %r_sb_lane;
    .reg .u32 %r_wloc, %r_r0_ld, %r_wbyte, %r_fbyte, %r_row, %r_t, %r_r0, %r_r1;
    .reg .u32 %r_lloc, %r_sloc0, %r_sloc, %r_sabs, %r_labs, %r_ploc, %r_pabs, %r_l0_ld, %r_sb_row;
    .reg .u32 %r_t0_out, %r_t1_out, %r_pcol_loc, %r_pcol_abs, %r_tmp;
    .reg .b32 %r_val, %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_b_base, %rd_b_tstr, %rd_dh_base, %rd_cb_base, %rd_dy_ploc, %rd_dy_tstr;
    .reg .u64 %rd_wbyte, %rd_fbyte, %rd_ptr, %rd_tmp, %rd_g, %rd_h, %rd_p, %rd_off0, %rd_off1, %rd_o0, %rd_o1;
    .reg .f32 %f_t0, %f_t1, %f_da_end, %f_dal, %f_das, %f_dts, %f_cb;
    .reg .f32 {acc_regs};
{d_decls}

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{chr(10).join(decode_lines)}
    rem.u32 %r_h, %r_bch, %r_H;
    div.u32 %r_bc, %r_bch, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;
    div.u32 %r_g, %r_h, %r_gsz;
    mad.lo.u32 %r_bcg, %r_bc, %r_G, %r_g;

    shl.b32 %r_t0, %r_c, {q_shift};
    shl.b32 %r_s0, %r_mt, 5;
    mul.lo.u32 %r_p0, %r_pt, {BN};

    mov.u32 %r_base_da, sDA;
    mov.u32 %r_base_dt, sDT;
    mov.u32 %r_base_sa, sA;
    mov.u32 %r_base_sb, sB;

    setp.lt.u32 %p_w, %r_tid, {Q};
    @!%p_w bra SKIP_META;
    cvt.u64.u32 %rd_tmp, %r_bch;
    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};
    shl.b32 %r_tmp, %r_tid, 2;
    cvt.u64.u32 %rd_p, %r_tmp;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    ld.param.u64 %rd_ptr, [p_dA_cs];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t0, [%rd_ptr];
    add.u32 %r_sptr, %r_base_da, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t0;
    ld.param.u64 %rd_ptr, [p_dt_eff];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t1, [%rd_ptr];
    add.u32 %r_sptr, %r_base_dt, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t1;
SKIP_META:

{zero_acc}
{chr(10).join(phase1_lines)}

{chr(10).join(scale_state_lines)}

{chr(10).join(phase2_lines)}

{chr(10).join(epi_lines)}
    ret;
}}
"""


def _emit_bwd_dc_or_db_ptx(
    target: str,
    *,
    is_db: bool,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
) -> str:
    """Shared generator for ``ssd_bwd_dc_ptx`` and ``ssd_bwd_db_ptx`` (0 B spills, 0 float atomics)."""
    fn_name = "ssd_bwd_db_ptx" if is_db else "ssd_bwd_dc_ptx"
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    entry_name = f"sleek_ssd_bwd_{'db' if is_db else 'dc'}_q{Q}_p{P}_n{N}"

    BM = 32
    BN = min(N, 64)  # 16, 32, or 64
    M_tiles = Q // 32  # 1 or 2
    N_tiles = N // BN  # 1 or 2
    N_rep = (BN // 2) // 8  # 1, 2, or 4
    q_shift = 5 if Q == 32 else 6

    # Phase 1 (Intra-chunk): [32, 32] @ [BN, 32]^T
    S1 = 32 + 8  # 40 BF16 = 80 B
    S1_bytes = S1 * 2

    # Phase 2 (Inter / State): [32, BK_p] @ [BN, BK_p]^T
    BK_p = min(P, 64)  # 32 or 64
    P_iters = P // BK_p  # 1 or 2
    K2_steps = BK_p // 16  # 2 or 4
    S2 = BK_p + 8  # 40 or 72 BF16
    S2_bytes = S2 * 2

    sA_bytes = max(BM * S1_bytes, BM * S2_bytes)
    sB_bytes = max(BN * S1_bytes, BN * S2_bytes)

    decode_lines: list[str] = ["    mov.u32 %r_bcg, %ctaid.x;"]
    if N_tiles == 2:
        decode_lines.extend(["    and.b32 %r_nt, %r_bcg, 1;", "    shr.u32 %r_bcg, %r_bcg, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_nt, 0;")
    if M_tiles == 2:
        decode_lines.extend(["    and.b32 %r_mt, %r_bcg, 1;", "    shr.u32 %r_bcg, %r_bcg, 1;"])
    else:
        decode_lines.append("    mov.u32 %r_mt, 0;")

    tot_regs = ", ".join(f"%tot_{ni}_{c}" for ni in range(N_rep) for c in range(4))
    hd_regs = ", ".join(f"%hd_{ni}_{c}" for ni in range(N_rep) for c in range(4))
    ref_regs = ", ".join(f"%r_ref0_{ni}, %r_ref1_{ni}" for ni in range(N_rep))
    zero_tot = "\n".join(f"    mov.f32 %tot_{ni}_{c}, 0f00000000;" for ni in range(N_rep) for c in range(4))
    zero_hd = "\n".join(f"    mov.f32 %hd_{ni}_{c}, 0f00000000;" for ni in range(N_rep) for c in range(4))

    # --- Phase 1: Intra-chunk (dCB_G @ B for dC; dCB_G^T @ C for dB) ---
    n_pairs = BN // 2  # 8, 16, or 32
    np_mask = n_pairs - 1
    np_shift = 3 if n_pairs == 8 else (4 if n_pairs == 16 else 5)
    bc_k_step = 128 // n_pairs  # 16, 8, or 4
    bc_k_iters = 32 // bc_k_step  # 2, 4, or 8

    def _emit_p1_stage(tag: str, k_base_expr: str, check_causal: bool) -> list[str]:
        lines: list[str] = [
            "    and.b32 %r_kloc, %r_tid, 31;",
            "    shr.u32 %r_mloc0, %r_tid, 5;",
            f"    add.u32 %r_kabs, %r_kloc, {k_base_expr};",
        ]
        for it in range(8):
            r_off = it * 4
            lines.extend(
                [
                    f"    add.u32 %r_mloc, %r_mloc0, {r_off};" if r_off else "    mov.u32 %r_mloc, %r_mloc0;",
                    "    add.u32 %r_mabs, %r_m0, %r_mloc;",
                ]
            )
            if check_causal:
                # dC: kabs <= mabs (s <= l); dB: kabs >= mabs (l >= s)
                cmp_op = "ge" if is_db else "le"
                lines.extend(
                    [
                        f"    setp.{cmp_op}.u32 %p_inb, %r_kabs, %r_mabs;",
                        "    mov.b16 %h_v, 0;",
                        f"    @!%p_inb bra P1_SKIPM_{tag}_{it};",
                    ]
                )
            # dCB index: [bcg, l, s] -> for dC: (mabs, kabs); for dB: (kabs, mabs) (always lower triangular!)
            row_idx = "%r_kabs" if is_db else "%r_mabs"
            col_idx = "%r_mabs" if is_db else "%r_kabs"
            lines.extend(
                [
                    f"    shl.b32 %r_tmp, {row_idx}, {q_shift};",
                    f"    add.u32 %r_tmp, %r_tmp, {col_idx};",
                    "    shl.b32 %r_tmp, %r_tmp, 2;",
                    "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                    "    add.u64 %rd_ptr, %rd_dcb_base, %rd_tmp;",
                    "    ld.global.f32 %f_t0, [%rd_ptr];",
                    "    cvt.rn.bf16.f32 %h_v, %f_t0;",
                ]
            )
            if check_causal:
                lines.append(f"P1_SKIPM_{tag}_{it}:")
            lines.extend(
                [
                    f"    mul.lo.u32 %r_sptr, %r_mloc, {S1_bytes};",
                    "    shl.b32 %r_tmp, %r_kloc, 1;",
                    "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.u16 [%r_sptr], %h_v;",
                ]
            )
        # Load partner tensor (B for dC, C for dB) at (b, t0 + k_abs, g, n0 + 2*np..+1) -> sB[2*np/+1, k_loc]
        lines.extend(
            [
                f"    and.b32 %r_np, %r_tid, {np_mask};",
                f"    shr.u32 %r_k0_ld, %r_tid, {np_shift};",
                "    shl.b32 %r_nloc, %r_np, 1;",
                f"    mul.lo.u32 %r_sb_row, %r_nloc, {S1_bytes};",
                "    add.u32 %r_sb_row, %r_base_sb, %r_sb_row;",
            ]
        )
        for it in range(bc_k_iters):
            k_off = it * bc_k_step
            lines.extend(
                [
                    f"    add.u32 %r_kloc, %r_k0_ld, {k_off};" if k_off else "    mov.u32 %r_kloc, %r_k0_ld;",
                    f"    add.u32 %r_kabs, %r_kloc, {k_base_expr};",
                    "    add.u32 %r_t, %r_t0, %r_kabs;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra P1_SKIPBC_{tag}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_kabs;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_g_tstr;",
                    "    add.u64 %rd_ptr, %rd_partner_np, %rd_tmp;",
                    "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"P1_SKIPBC_{tag}_{it}:",
                    "    mov.b32 {%h_v0, %h_v1}, %r_val;",
                    "    shl.b32 %r_tmp, %r_kloc, 1;",
                    "    add.u32 %r_sptr, %r_sb_row, %r_tmp;",
                    "    st.shared.u16 [%r_sptr], %h_v0;",
                    f"    st.shared.u16 [%r_sptr+{S1_bytes}], %h_v1;",
                ]
            )
        lines.append("    bar.sync 0;")
        for ks in (0, 1):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S1_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S1_bytes + kbyte
                bo1 = bo0 + 16
                lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%tot_{ni}_0, %tot_{ni}_1, %tot_{ni}_2, %tot_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%tot_{ni}_0, %tot_{ni}_1, %tot_{ni}_2, %tot_{ni}_3}};"
                )
        return lines

    phase1_lines: list[str] = [
        # dCB base at [bcg, 0, 0]
        f"    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_dcb_base, [p_dCB];",
        "    add.u64 %rd_dcb_base, %rd_dcb_base, %rd_tmp;",
        # Partner tensor base at (b, t0, g, n0 + 2*np)
        f"    and.b32 %r_np, %r_tid, {np_mask};",
        "    shl.b32 %r_nloc, %r_np, 1;",
        "    add.u32 %r_nabs, %r_n0, %r_nloc;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_g, %r_g;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_g;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {N};",
        "    cvt.u64.u32 %rd_p, %r_nabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        f"    ld.param.u64 %rd_partner_np, [{'p_C' if is_db else 'p_B'}];",
        "    add.u64 %rd_partner_np, %rd_partner_np, %rd_tmp;",
        f"    mul.wide.u32 %rd_g_tstr, %r_G, {N * 2};",
        # Phase 1 MMA lane pointers (stride S1_bytes)
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    if Q == 32:
        phase1_lines.extend(_emit_p1_stage("S0", "0", check_causal=True))
    elif not is_db:
        # dC: lower triangular -> s_base=0 (mt=0 causal, mt=1 all valid -> checking causal handles both cleanly!),
        # and if mt == 1 also s_base=32 (causal)
        phase1_lines.extend(_emit_p1_stage("S0", "0", check_causal=True))
        phase1_lines.extend(
            [
                "    setp.eq.u32 %p_inb, %r_mt, 0;",
                "    @%p_inb bra P1_DONE;",
                "    bar.sync 0;",
                *_emit_p1_stage("S1", "32", check_causal=True),
                "P1_DONE:",
            ]
        )
    else:
        # dB: upper triangular -> if mt == 0 run l_base=32 (all valid), then for both mt run l_base=m0 (causal)
        phase1_lines.extend(
            [
                "    setp.ne.u32 %p_inb, %r_mt, 0;",
                "    @%p_inb bra P1_DIAG;",
                *_emit_p1_stage("OFF", "32", check_causal=False),
                "    bar.sync 0;",
                "P1_DIAG:",
                *_emit_p1_stage("DIAG", "%r_m0", check_causal=True),
            ]
        )

    # Pre-cache self reference (C for dC, B for dB) in registers for dot product
    cache_ref_lines: list[str] = [
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_r0, %r_m0, %r_tmp;",
        "    add.u32 %r_r0, %r_r0, %r_gid;",
        "    add.u32 %r_r1, %r_r0, 8;",
        "    add.u32 %r_t0_out, %r_t0, %r_r0;",
        "    add.u32 %r_t1_out, %r_t0, %r_r1;",
        "    setp.lt.u32 %p_t0, %r_t0_out, %r_T;",
        "    setp.lt.u32 %p_t1, %r_t1_out, %r_T;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_ncol_loc, %r_tmp, %r_tig;",
        "    add.u32 %r_ncol_loc, %r_ncol_loc, %r_tig;",
        "    add.u32 %r_ncol_abs, %r_n0, %r_ncol_loc;",
        "    mul.wide.u32 %rd_off0, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0_out;",
        "    add.u64 %rd_off0, %rd_off0, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_off0, %rd_off0, %rd_p;",
        "    add.u64 %rd_off0, %rd_off0, %rd_g;",
        f"    mul.lo.u64 %rd_off0, %rd_off0, {N};",
        "    cvt.u64.u32 %rd_p, %r_ncol_abs;",
        "    add.u64 %rd_off0, %rd_off0, %rd_p;",
        "    shl.b64 %rd_off0, %rd_off0, 1;",
        f"    mul.wide.u32 %rd_tmp, %r_G, {8 * N * 2};",
        "    add.u64 %rd_off1, %rd_off0, %rd_tmp;",
        f"    ld.param.u64 %rd_ref0, [{'p_B' if is_db else 'p_C'}];",
        "    add.u64 %rd_ref1, %rd_ref0, %rd_off1;",
        "    add.u64 %rd_ref0, %rd_ref0, %rd_off0;",
    ]
    for ni in range(N_rep):
        col_b = ni * 16
        ar0 = f"[%rd_ref0+{col_b}]" if col_b else "[%rd_ref0]"
        ar1 = f"[%rd_ref1+{col_b}]" if col_b else "[%rd_ref1]"
        cache_ref_lines.extend(
            [
                f"    mov.b32 %r_ref0_{ni}, 0;",
                f"    @%p_t0 ld.global.b32 %r_ref0_{ni}, {ar0};",
                f"    mov.b32 %r_ref1_{ni}, 0;",
                f"    @%p_t1 ld.global.b32 %r_ref1_{ni}, {ar1};",
            ]
        )

    # --- Phase 2: Loop h_off = 0..group_size-1 ---
    p2_wpr = BK_p // 2  # 16 or 32
    p2_w_mask = p2_wpr - 1
    p2_w_shift = 4 if p2_wpr == 16 else 5
    p2_rps = 128 // p2_wpr  # 8 or 4
    p2_a_iters = BM // p2_rps  # 4 or 8

    h_p_step = 128 // n_pairs  # 16, 8, or 4
    h_p_iters = BK_p // h_p_step  # 2, 4, 8, or 16

    p2_setup: list[str] = [
        # MMA lane pointers for Phase 2 (stride S2_bytes)
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
        # Loader coords for A (dy_pre or x) [32, BK_p]
        f"    and.b32 %r_wloc, %r_tid, {p2_w_mask};",
        f"    shr.u32 %r_r0_ld, %r_tid, {p2_w_shift};",
        "    shl.b32 %r_wbyte, %r_wloc, 2;",
        "    cvt.u64.u32 %rd_wbyte, %r_wbyte;",
        "    add.u32 %r_tm0, %r_t0, %r_m0;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_tm0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {P * 2};",
        f"    ld.param.u64 %rd_a_row_base, [{'p_x' if is_db else 'p_dypre'}];",
        "    add.u64 %rd_a_row_base, %rd_a_row_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_h_tstr, %r_H, {P * 2};",
        # Loader coords for State (dH_out or H_in) [BK_p, BN] coalesced along n via v2.f32
        f"    and.b32 %r_np, %r_tid, {np_mask};",
        f"    shr.u32 %r_p0_ld, %r_tid, {np_shift};",
        "    shl.b32 %r_nloc, %r_np, 1;",
        "    add.u32 %r_nabs, %r_n0, %r_nloc;",
        f"    mul.lo.u32 %r_sb_row, %r_nloc, {S2_bytes};",
        "    add.u32 %r_sb_row, %r_base_sb, %r_sb_row;",
        "    mul.lo.u32 %r_h0, %r_g, %r_gsz;",
        "    mov.u32 %r_hoff, 0;",
    ]

    p2_k_lines: list[str] = []
    for kb in range(P_iters):
        a_poff = kb * BK_p * 2
        st_poff = kb * BK_p * N * 4
        p2_k_lines.append("    bar.sync 0;")
        for it in range(p2_a_iters):
            r_off = it * p2_rps
            p2_k_lines.extend(
                [
                    f"    add.u32 %r_row, %r_r0_ld, {r_off};" if r_off else "    mov.u32 %r_row, %r_r0_ld;",
                    "    add.u32 %r_t, %r_tm0, %r_row;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra P2_SKIPA_{kb}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_row;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_h_tstr;",
                    "    add.u64 %rd_ptr, %rd_a_base, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_wbyte;",
                    f"    ld.global.b32 %r_val, [%rd_ptr+{a_poff}];"
                    if a_poff
                    else "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"P2_SKIPA_{kb}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_row, {S2_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        for it in range(h_p_iters):
            p_off = it * h_p_step
            p2_k_lines.extend(
                [
                    f"    add.u32 %r_ploc, %r_p0_ld, {p_off};" if p_off else "    mov.u32 %r_ploc, %r_p0_ld;",
                    f"    mul.wide.u32 %rd_tmp, %r_ploc, {N * 4};",
                    "    add.u64 %rd_ptr, %rd_st_base, %rd_tmp;",
                    f"    ld.global.v2.f32 {{%f_t0, %f_t1}}, [%rd_ptr+{st_poff}];"
                    if st_poff
                    else "    ld.global.v2.f32 {%f_t0, %f_t1}, [%rd_ptr];",
                    "    cvt.rn.bf16.f32 %h_v0, %f_t0;",
                    "    cvt.rn.bf16.f32 %h_v1, %f_t1;",
                    "    shl.b32 %r_tmp, %r_ploc, 1;",
                    "    add.u32 %r_sptr, %r_sb_row, %r_tmp;",
                    "    st.shared.u16 [%r_sptr], %h_v0;",
                    f"    st.shared.u16 [%r_sptr+{S2_bytes}], %h_v1;",
                ]
            )
        p2_k_lines.append("    bar.sync 0;")
        for ks in range(K2_steps):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S2_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            p2_k_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            p2_k_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            p2_k_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            p2_k_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S2_bytes + kbyte
                bo1 = bo0 + 16
                p2_k_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                p2_k_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                p2_k_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%hd_{ni}_0, %hd_{ni}_1, %hd_{ni}_2, %hd_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%hd_{ni}_0, %hd_{ni}_1, %hd_{ni}_2, %hd_{ni}_3}};"
                )

    # Scale per-head %hd, dot with cached C/B, accumulate into %tot
    if not is_db:
        scale_and_dot: list[str] = [
            "    cvt.u64.u32 %rd_tmp, %r_bch;",
            f"    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};",
            "    ld.param.u64 %rd_da, [p_dA_cs];",
            "    add.u64 %rd_da, %rd_da, %rd_tmp;",
            "    cvt.u64.u32 %rd_ptr, %r_r0;",
            "    shl.b64 %rd_ptr, %rd_ptr, 2;",
            "    add.u64 %rd_ptr, %rd_da, %rd_ptr;",
            "    ld.global.f32 %f_e0, [%rd_ptr];",
            "    ld.global.f32 %f_e1, [%rd_ptr+32];",
            f"    mul.f32 %f_e0, %f_e0, {_LOG2E_HEX};",
            "    ex2.approx.ftz.f32 %f_e0, %f_e0;",
            f"    mul.f32 %f_e1, %f_e1, {_LOG2E_HEX};",
            "    ex2.approx.ftz.f32 %f_e1, %f_e1;",
            "    mov.f32 %f_dot0, 0f00000000;",
            "    mov.f32 %f_dot1, 0f00000000;",
        ]
        for ni in range(N_rep):
            scale_and_dot.extend(
                [
                    f"    mul.f32 %hd_{ni}_0, %hd_{ni}_0, %f_e0;",
                    f"    mul.f32 %hd_{ni}_1, %hd_{ni}_1, %f_e0;",
                    f"    mul.f32 %hd_{ni}_2, %hd_{ni}_2, %f_e1;",
                    f"    mul.f32 %hd_{ni}_3, %hd_{ni}_3, %f_e1;",
                    f"    add.f32 %tot_{ni}_0, %tot_{ni}_0, %hd_{ni}_0;",
                    f"    add.f32 %tot_{ni}_1, %tot_{ni}_1, %hd_{ni}_1;",
                    f"    add.f32 %tot_{ni}_2, %tot_{ni}_2, %hd_{ni}_2;",
                    f"    add.f32 %tot_{ni}_3, %tot_{ni}_3, %hd_{ni}_3;",
                    f"    shl.b32 %r_lo, %r_ref0_{ni}, 16;",
                    f"    and.b32 %r_hi, %r_ref0_{ni}, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    f"    fma.rn.f32 %f_dot0, %hd_{ni}_0, %f_t0, %f_dot0;",
                    f"    fma.rn.f32 %f_dot0, %hd_{ni}_1, %f_t1, %f_dot0;",
                    f"    shl.b32 %r_lo, %r_ref1_{ni}, 16;",
                    f"    and.b32 %r_hi, %r_ref1_{ni}, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    f"    fma.rn.f32 %f_dot1, %hd_{ni}_2, %f_t0, %f_dot1;",
                    f"    fma.rn.f32 %f_dot1, %hd_{ni}_3, %f_t1, %f_dot1;",
                ]
            )
    else:
        scale_and_dot = [
            "    cvt.u64.u32 %rd_tmp, %r_bch;",
            f"    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};",
            "    ld.param.u64 %rd_da, [p_dA_cs];",
            "    add.u64 %rd_da, %rd_da, %rd_tmp;",
            f"    ld.global.f32 %f_da_end, [%rd_da+{(Q - 1) * 4}];",
            "    cvt.u64.u32 %rd_ptr, %r_r0;",
            "    shl.b64 %rd_ptr, %rd_ptr, 2;",
            "    add.u64 %rd_da, %rd_da, %rd_ptr;",
            "    ld.global.f32 %f_e0, [%rd_da];",
            "    ld.global.f32 %f_e1, [%rd_da+32];",
            "    sub.f32 %f_e0, %f_da_end, %f_e0;",
            "    sub.f32 %f_e1, %f_da_end, %f_e1;",
            f"    mul.f32 %f_e0, %f_e0, {_LOG2E_HEX};",
            "    ex2.approx.ftz.f32 %f_e0, %f_e0;",
            f"    mul.f32 %f_e1, %f_e1, {_LOG2E_HEX};",
            "    ex2.approx.ftz.f32 %f_e1, %f_e1;",
            "    ld.param.u64 %rd_da, [p_dt_eff];",
            "    add.u64 %rd_da, %rd_da, %rd_tmp;",
            "    add.u64 %rd_da, %rd_da, %rd_ptr;",
            "    ld.global.f32 %f_dt0, [%rd_da];",
            "    ld.global.f32 %f_dt1, [%rd_da+32];",
            "    mov.f32 %f_dot0, 0f00000000;",
            "    mov.f32 %f_dot1, 0f00000000;",
        ]
        for ni in range(N_rep):
            scale_and_dot.extend(
                [
                    # Unscaled by dt_eff for dDelta_state dot product!
                    f"    mul.f32 %hd_{ni}_0, %hd_{ni}_0, %f_e0;",
                    f"    mul.f32 %hd_{ni}_1, %hd_{ni}_1, %f_e0;",
                    f"    mul.f32 %hd_{ni}_2, %hd_{ni}_2, %f_e1;",
                    f"    mul.f32 %hd_{ni}_3, %hd_{ni}_3, %f_e1;",
                    f"    shl.b32 %r_lo, %r_ref0_{ni}, 16;",
                    f"    and.b32 %r_hi, %r_ref0_{ni}, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    f"    fma.rn.f32 %f_dot0, %hd_{ni}_0, %f_t0, %f_dot0;",
                    f"    fma.rn.f32 %f_dot0, %hd_{ni}_1, %f_t1, %f_dot0;",
                    f"    shl.b32 %r_lo, %r_ref1_{ni}, 16;",
                    f"    and.b32 %r_hi, %r_ref1_{ni}, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    f"    fma.rn.f32 %f_dot1, %hd_{ni}_2, %f_t0, %f_dot1;",
                    f"    fma.rn.f32 %f_dot1, %hd_{ni}_3, %f_t1, %f_dot1;",
                    # Now scale by dt_eff and accumulate into %tot (dB_state)
                    f"    fma.rn.f32 %tot_{ni}_0, %hd_{ni}_0, %f_dt0, %tot_{ni}_0;",
                    f"    fma.rn.f32 %tot_{ni}_1, %hd_{ni}_1, %f_dt0, %tot_{ni}_1;",
                    f"    fma.rn.f32 %tot_{ni}_2, %hd_{ni}_2, %f_dt1, %tot_{ni}_2;",
                    f"    fma.rn.f32 %tot_{ni}_3, %hd_{ni}_3, %f_dt1, %tot_{ni}_3;",
                ]
            )

    dot_red_lines: list[str] = [
        "    shfl.sync.bfly.b32 %f_t0, %f_dot0, 1, 31, 0xFFFFFFFF;",
        "    add.f32 %f_dot0, %f_dot0, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_dot0, 2, 31, 0xFFFFFFFF;",
        "    add.f32 %f_dot0, %f_dot0, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_dot1, 1, 31, 0xFFFFFFFF;",
        "    add.f32 %f_dot1, %f_dot1, %f_t0;",
        "    shfl.sync.bfly.b32 %f_t0, %f_dot1, 2, 31, 0xFFFFFFFF;",
        "    add.f32 %f_dot1, %f_dot1, %f_t0;",
        "    setp.eq.u32 %p_inb, %r_tig, 0;",
        "    @!%p_inb bra SKIP_DOT_SMEM;",
        "    shl.b32 %r_tmp, %r_wn, 5;",
        "    shl.b32 %r_sptr, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_sptr;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        "    shl.b32 %r_tmp, %r_tmp, 2;",
        "    add.u32 %r_sptr, %r_base_red, %r_tmp;",
        "    st.shared.f32 [%r_sptr], %f_dot0;",
        "    st.shared.f32 [%r_sptr+32], %f_dot1;",
        "SKIP_DOT_SMEM:",
        "    bar.sync 0;",
        "    setp.lt.u32 %p_inb, %r_tid, 32;",
        "    @!%p_inb bra SKIP_DOT_ST;",
        "    shl.b32 %r_tmp, %r_tid, 2;",
        "    add.u32 %r_sptr, %r_base_red, %r_tmp;",
        "    ld.shared.f32 %f_t0, [%r_sptr];",
        "    ld.shared.f32 %f_t1, [%r_sptr+128];",
        "    add.f32 %f_t0, %f_t0, %f_t1;",
        # Store to p_part[(bch * N_tiles + nt) * Q + m0 + tid]
        f"    mul.wide.u32 %rd_tmp, %r_bch, {N_tiles};",
        "    cvt.u64.u32 %rd_ptr, %r_nt;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
        f"    shl.b64 %rd_tmp, %rd_tmp, {q_shift};",
        "    add.u32 %r_tmp, %r_m0, %r_tid;",
        "    cvt.u64.u32 %rd_ptr, %r_tmp;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_ptr, [p_part];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        "    st.global.f32 [%rd_ptr], %f_t0;",
        "SKIP_DOT_ST:",
    ]

    epi_lines: list[str] = [
        "    ld.param.u64 %rd_o0, [p_out];",
        "    add.u64 %rd_o1, %rd_o0, %rd_off1;",
        "    add.u64 %rd_o0, %rd_o0, %rd_off0;",
    ]
    for ni in range(N_rep):
        col_b = ni * 16
        ao0 = f"[%rd_o0+{col_b}]" if col_b else "[%rd_o0]"
        ao1 = f"[%rd_o1+{col_b}]" if col_b else "[%rd_o1]"
        epi_lines.extend(
            [
                f"    cvt.rn.bf16x2.f32 %r_val, %tot_{ni}_1, %tot_{ni}_0;",
                f"    @%p_t0 st.global.b32 {ao0}, %r_val;",
                f"    cvt.rn.bf16x2.f32 %r_val, %tot_{ni}_3, %tot_{ni}_2;",
                f"    @%p_t1 st.global.b32 {ao1}, %r_val;",
            ]
        )

    dt_param = "    .param .u64 p_dt_eff,\n" if is_db else ""
    db_fregs = "    .reg .f32 %f_da_end, %f_dt0, %f_dt1;" if is_db else ""
    a_param = "p_x" if is_db else "p_dypre"
    st_param = "p_dstates" if is_db else "p_h_in"

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 {a_param},
    .param .u64 p_B,
    .param .u64 p_C,
{dt_param}    .param .u64 p_dA_cs,
    .param .u64 {st_param},
    .param .u64 p_dCB,
    .param .u64 p_out,
    .param .u64 p_part,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sRed[64];
    .shared .align 16 .b8 sA[{sA_bytes}];
    .shared .align 16 .b8 sB[{sB_bytes}];

    .reg .pred %p_inb, %p_t0, %p_t1, %p_hloop;
    .reg .b16 %h_v, %h_v0, %h_v1;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_bcg, %r_mt, %r_nt, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_g, %r_bc, %r_c, %r_b, %r_h0, %r_hoff, %r_h, %r_bch;
    .reg .u32 %r_t0, %r_tm0, %r_m0, %r_n0, %r_r0, %r_r1, %r_t0_out, %r_t1_out;
    .reg .u32 %r_kloc, %r_mloc0, %r_mloc, %r_mabs, %r_kabs, %r_np, %r_k0_ld, %r_nloc, %r_nabs;
    .reg .u32 %r_wloc, %r_r0_ld, %r_wbyte, %r_row, %r_t, %r_p0_ld, %r_ploc, %r_ncol_loc, %r_ncol_abs;
    .reg .u32 %r_base_red, %r_base_sa, %r_base_sb, %r_sb_row, %r_sptr, %r_sa_lane, %r_sb_lane, %r_tmp;
    .reg .b32 %r_val, %r_lo, %r_hi, %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .b32 {ref_regs};
    .reg .u64 %rd_dcb_base, %rd_partner_np, %rd_g_tstr, %rd_a_row_base, %rd_a_base, %rd_h_tstr;
    .reg .u64 %rd_st_base, %rd_da, %rd_wbyte, %rd_ptr, %rd_tmp, %rd_g, %rd_h, %rd_p;
    .reg .u64 %rd_off0, %rd_off1, %rd_ref0, %rd_ref1, %rd_o0, %rd_o1;
    .reg .f32 %f_t0, %f_t1, %f_e0, %f_e1, %f_dot0, %f_dot1;
{db_fregs}
    .reg .f32 {tot_regs};
    .reg .f32 {hd_regs};

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{chr(10).join(decode_lines)}
    rem.u32 %r_g, %r_bcg, %r_G;
    div.u32 %r_bc, %r_bcg, %r_G;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;

    shl.b32 %r_t0, %r_c, {q_shift};
    shl.b32 %r_m0, %r_mt, 5;
    mul.lo.u32 %r_n0, %r_nt, {BN};

    mov.u32 %r_base_red, sRed;
    mov.u32 %r_base_sa, sA;
    mov.u32 %r_base_sb, sB;

{zero_tot}
{chr(10).join(phase1_lines)}

{chr(10).join(cache_ref_lines)}

{chr(10).join(p2_setup)}

HEAD_LOOP:
    add.u32 %r_h, %r_h0, %r_hoff;
    mad.lo.u32 %r_bch, %r_bc, %r_H, %r_h;

    // Head-offset A base (dy_pre or x)
    cvt.u64.u32 %rd_h, %r_h;
    mul.lo.u64 %rd_tmp, %rd_h, {P * 2};
    add.u64 %rd_a_base, %rd_a_row_base, %rd_tmp;

    // Head-offset state base (H_in or dH_out) at [bch, 0, nabs]
    mul.wide.u32 %rd_tmp, %r_bch, {P * N};
    cvt.u64.u32 %rd_p, %r_nabs;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_st_base, [{st_param}];
    add.u64 %rd_st_base, %rd_st_base, %rd_tmp;

{zero_hd}
{chr(10).join(p2_k_lines)}

{chr(10).join(scale_and_dot)}

{chr(10).join(dot_red_lines)}

    add.u32 %r_hoff, %r_hoff, 1;
    setp.lt.u32 %p_hloop, %r_hoff, %r_gsz;
    @%p_hloop bra HEAD_LOOP;

{chr(10).join(epi_lines)}
    ret;
}}
"""


def ssd_bwd_dc_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core backward ``dC`` + ``ddA_inter`` kernel.

    Deterministically sums over ``H // G`` heads per group (0 float atomics) into ``dC[B, T, G, N]``
    while writing per-head ``ddA_inter_partials[B, nchunks, H, N_tiles, Q]``.
    """
    return _emit_bwd_dc_or_db_ptx(
        target, is_db=False, chunk_size=chunk_size, headdim=headdim, dstate=dstate
    )


def ssd_bwd_db_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core backward ``dB`` + ``ddt_state`` kernel.

    Deterministically sums over ``H // G`` heads per group (0 float atomics) into ``dB[B, T, G, N]``
    while writing per-head unscaled ``ddt_state_partials[B, nchunks, H, N_tiles, Q]``.
    """
    return _emit_bwd_dc_or_db_ptx(
        target, is_db=True, chunk_size=chunk_size, headdim=headdim, dstate=dstate
    )


def ssd_bwd_ddt_dA_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    n_tiles: int = 1,
) -> str:
    """Emit pure-PTX zero-spill reverse-suffix-sum ``ddt`` + per-chunk ``dA``/``ddt_bias`` partial kernel.

    Runs 1 CTA of ``Q`` threads per ``(b, c, h)``, performs the exact reverse suffix sum
    ``ddA[l] = sum_{m=l}^{Q-1} ddA_cs[m]`` (so ``ddA_cs[Q-1]`` flows cleanly into every valid
    position ``l < L_valid`` for arbitrary non-multiple ``T``), applies PyTorch ``clamp``
    subgradient & overflow-free ``sigmoid`` for ``dt_softplus`` (preserving ``NaN``), writes
    ``ddt[B, T, H]``, and writes deterministic chunk partials ``dA_part[B, nchunks, H]`` and
    optional ``dbias_part[B, nchunks, H]`` (0 float atomics).
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_bwd_ddt_dA_ptx")
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "ssd_bwd_ddt_dA_ptx")
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", "ssd_bwd_ddt_dA_ptx")
    nt = _require_int_dim(n_tiles, "n_tiles", "ssd_bwd_ddt_dA_ptx")
    if nt not in (1, 2):
        raise ValueError(f"ssd_bwd_ddt_dA_ptx: n_tiles must be 1 or 2, got {n_tiles!r}")

    b_tag = f"_b{bias_norm[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    entry_name = f"sleek_ssd_bwd_ddt_dA_q{Q}_{dt_norm}{b_tag}{sp_tag}{lim_tag}_nt{nt}"
    q_shift = 5 if Q == 32 else 6

    need_h_reg = (dt_norm == "bfloat16") or (has_dt_bias and bias_norm == "bfloat16")
    h_decl = "    .reg .b16 %h_tmp;" if need_h_reg else ""
    need_raw_dt = dt_softplus or has_dt_limit
    sp_decls = (
        "    .reg .pred %p_sp_hi, %p_sp_lo, %p_sg;\n"
        "    .reg .f32 %f_sp_c, %f_sp_e, %f_sp_t, %f_sp_l, %f_sg0, %f_sg1, %f_sg2, %f_sg3, %f_sig;"
        if dt_softplus
        else ""
    )
    lim_decls = (
        "    .reg .pred %p_ge, %p_le, %p_in, %p_nan;\n    .reg .f32 %f_dt_min, %f_dt_max, %f_v;"
        if has_dt_limit
        else ""
    )
    bias_decls = "    .reg .u64 %rd_bias;\n    .reg .f32 %f_bias;" if has_dt_bias else ""
    raw_decls = "    .reg .f32 %f_uraw;" if need_raw_dt else ""
    smem_decl = "    .shared .align 16 .f32 s_w[2];" if Q == 64 else ""

    def _emit_q_reduce(val_reg: str, out_reg: str, tag: str) -> list[str]:
        """Deterministic Q-thread reduction (Q in {32, 64}); result valid in all threads (and lane 0)."""
        lines = [f"    mov.f32 {out_reg}, {val_reg};"]
        for off in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %f_shf, {out_reg}, {off}, 31, 0xFFFFFFFF;")
            lines.append(f"    add.f32 {out_reg}, {out_reg}, %f_shf;")
        if Q == 64:
            lines.extend(
                [
                    "    bar.sync 0;",
                    "    setp.eq.u32 %p_ok, %r_l, 0;",
                    f"    @%p_ok st.shared.f32 [s_w+0], {out_reg};",
                    "    setp.eq.u32 %p_ok, %r_l, 32;",
                    f"    @%p_ok st.shared.f32 [s_w+4], {out_reg};",
                    "    bar.sync 0;",
                    f"    ld.shared.f32 {out_reg}, [s_w+0];",
                    "    ld.shared.f32 %f_shf, [s_w+4];",
                    f"    add.f32 {out_reg}, {out_reg}, %f_shf;",
                ]
            )
        return lines

    # Load intra + inter + state partials
    load_partials: list[str] = [
        # Chunk-element byte offset = (idx * Q + l) * 4
        "    cvt.u64.u32 %rd_idx, %r_idx;",
        f"    shl.b64 %rd_off, %rd_idx, {q_shift};",
        "    cvt.u64.u32 %rd_tmp, %r_l;",
        "    add.u64 %rd_off, %rd_off, %rd_tmp;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        # dt_eff[idx, l]
        "    ld.param.u64 %rd_ptr, [p_dt_eff];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.f32 %f_dt_eff, [%rd_ptr];",
        # ddA_intra = ddA_intra0 (+ ddA_intra1 if Q==64)
        "    ld.param.u64 %rd_ptr, [p_ddA_intra0];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.f32 %f_ddA_cs, [%rd_ptr];",
        # ddt_intra = ddt_intra0 (+ ddt_intra1 if Q==64 and l < 32)
        "    ld.param.u64 %rd_ptr, [p_ddt_intra0];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
        "    ld.global.f32 %f_ddt_dir, [%rd_ptr];",
    ]
    if Q == 64:
        load_partials.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_ddA_intra1];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
                "    ld.global.f32 %f_tmp, [%rd_ptr];",
                "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_tmp;",
                "    setp.lt.u32 %p_ok, %r_l, 32;",
                "    @!%p_ok bra SKIP_DDT1;",
                "    shl.b64 %rd_tmp, %rd_idx, 5;",
                "    cvt.u64.u32 %rd_ptr, %r_l;",
                "    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    ld.param.u64 %rd_ptr, [p_ddt_intra1];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    ld.global.f32 %f_tmp, [%rd_ptr];",
                "    add.f32 %f_ddt_dir, %f_ddt_dir, %f_tmp;",
                "SKIP_DDT1:",
            ]
        )

    # Inter & state partials: shape [B, nchunks, H, n_tiles, Q]
    if nt == 1:
        load_partials.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_ddA_inter];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
                "    ld.global.f32 %f_tmp, [%rd_ptr];",
                "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_tmp;",
                "    ld.param.u64 %rd_ptr, [p_ddt_state];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
                "    ld.global.f32 %f_ddt_st, [%rd_ptr];",
            ]
        )
    else:
        load_partials.extend(
            [
                # nt0 offset = (idx * 2 * Q + l) * 4, nt1 offset = nt0 + Q * 4
                f"    shl.b64 %rd_nt_off, %rd_idx, {q_shift + 1};",
                "    cvt.u64.u32 %rd_tmp, %r_l;",
                "    add.u64 %rd_nt_off, %rd_nt_off, %rd_tmp;",
                "    shl.b64 %rd_nt_off, %rd_nt_off, 2;",
                "    ld.param.u64 %rd_ptr, [p_ddA_inter];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_nt_off;",
                "    ld.global.f32 %f_tmp, [%rd_ptr];",
                "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_tmp;",
                f"    ld.global.f32 %f_tmp, [%rd_ptr+{Q * 4}];",
                "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_tmp;",
                "    ld.param.u64 %rd_ptr, [p_ddt_state];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_nt_off;",
                "    ld.global.f32 %f_ddt_st, [%rd_ptr];",
                f"    ld.global.f32 %f_tmp, [%rd_ptr+{Q * 4}];",
                "    add.f32 %f_ddt_st, %f_ddt_st, %f_tmp;",
            ]
        )

    # Combine u_l = dt_eff[l] * ddt_st[l] (masked to 0 for OOB l >= L_valid), sum u_l, add to Q-1
    combine_u: list[str] = [
        "    add.f32 %f_ddt_dir, %f_ddt_dir, %f_ddt_st;",
        "    mul.f32 %f_u, %f_dt_eff, %f_ddt_st;",
        "    selp.f32 %f_u, %f_u, 0f00000000, %p_inb;",
        "    sub.f32 %f_ddA_cs, %f_ddA_cs, %f_u;",
        *_emit_q_reduce("%f_u", "%f_u_sum", "U"),
        # Thread l == Q - 1 adds U_sum and deterministic sum_{pb=0..pn_blocks-1} ddA_sp[idx, pb]
        f"    setp.eq.u32 %p_ok, %r_l, {Q - 1};",
        "    @!%p_ok bra SKIP_SP_END;",
        "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_u_sum;",
        "    ld.param.u32 %r_pnb, [p_pn_blocks];",
        "    mul.wide.u32 %rd_tmp, %r_idx, %r_pnb;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_ptr, [p_ddA_sp];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        "    mov.f32 %f_sp_sum, 0f00000000;",
        "    mov.u32 %r_pb, 0;",
        "SP_LOOP:",
        "    ld.global.f32 %f_tmp, [%rd_ptr];",
        "    add.f32 %f_sp_sum, %f_sp_sum, %f_tmp;",
        "    add.u64 %rd_ptr, %rd_ptr, 4;",
        "    add.u32 %r_pb, %r_pb, 1;",
        "    setp.lt.u32 %p_ok, %r_pb, %r_pnb;",
        "    @%p_ok bra SP_LOOP;",
        "    add.f32 %f_ddA_cs, %f_ddA_cs, %f_sp_sum;",
        "SKIP_SP_END:",
    ]

    # Exact reverse suffix sum: ddA[l] = sum_{m=l}^{Q-1} ddA_cs[m]
    rev_scan: list[str] = []
    for off in (1, 2, 4, 8, 16):
        rev_scan.append(f"    shfl.sync.down.b32 %f_shf|%p_ok, %f_ddA_cs, {off}, 31, 0xFFFFFFFF;")
        rev_scan.append("    @%p_ok add.f32 %f_ddA_cs, %f_ddA_cs, %f_shf;")
    if Q == 64:
        rev_scan.extend(
            [
                "    bar.sync 0;",
                "    setp.eq.u32 %p_ok, %r_l, 32;",
                "    @%p_ok st.shared.f32 [s_w+0], %f_ddA_cs;",
                "    bar.sync 0;",
                "    setp.lt.u32 %p_ok, %r_l, 32;",
                "    @%p_ok ld.shared.f32 %f_shf, [s_w+0];",
                "    @%p_ok add.f32 %f_ddA_cs, %f_ddA_cs, %f_shf;",
            ]
        )

    # Chain rule through dA = dt_eff * A, dt_limit, dt_softplus, dt_bias (guarded by t < T!)
    chain_lines: list[str] = [
        "    mov.f32 %f_dA_c, 0f00000000;",
        "    mov.f32 %f_du, 0f00000000;",
        "    @!%p_inb bra CHAIN_DONE;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    shl.b64 %rd_tmp, %rd_h, 2;",
        "    ld.param.u64 %rd_ptr, [p_A];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        "    ld.global.f32 %f_A, [%rd_ptr];",
        "    mul.f32 %f_dA_c, %f_ddA_cs, %f_dt_eff;",
        "    fma.rn.f32 %f_du, %f_ddA_cs, %f_A, %f_ddt_dir;",
        # Compute global [b, t, h] element index for dt / ddt
        "    mul.wide.u32 %rd_dt_off, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_tmp, %r_t;",
        "    add.u64 %rd_dt_off, %rd_dt_off, %rd_tmp;",
        "    cvt.u64.u32 %rd_tmp, %r_H;",
        "    mul.lo.u64 %rd_dt_off, %rd_dt_off, %rd_tmp;",
        "    add.u64 %rd_dt_off, %rd_dt_off, %rd_h;",
        f"    shl.b64 %rd_dt_off, %rd_dt_off, {_elem_shift(dt_norm)};",
    ]
    if need_raw_dt:
        chain_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_dt];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_dt_off;",
                *_emit_load_scalar_f32("%f_uraw", "%rd_ptr", dt_norm),
            ]
        )
        if has_dt_bias:
            chain_lines.extend(
                [
                    "    ld.param.u64 %rd_bias, [p_dt_bias];",
                    f"    shl.b64 %rd_tmp, %rd_h, {_elem_shift(bias_norm)};",
                    "    add.u64 %rd_bias, %rd_bias, %rd_tmp;",
                    *_emit_load_scalar_f32("%f_bias", "%rd_bias", bias_norm),
                    "    add.f32 %f_uraw, %f_uraw, %f_bias;",
                ]
            )
    if has_dt_limit:
        chain_lines.append("    mov.f32 %f_v, %f_uraw;")
        if dt_softplus:
            chain_lines.extend(_emit_softplus_f32("%f_v"))
        chain_lines.extend(
            [
                "    ld.param.f32 %f_dt_min, [p_dt_min];",
                "    ld.param.f32 %f_dt_max, [p_dt_max];",
                "    setp.ge.f32 %p_ge, %f_v, %f_dt_min;",
                "    setp.le.f32 %p_le, %f_v, %f_dt_max;",
                "    and.pred %p_in, %p_ge, %p_le;",
                "    setp.nan.f32 %p_nan, %f_v, %f_v;",
                "    selp.f32 %f_du, %f_du, 0f00000000, %p_in;",
                "    selp.f32 %f_du, %f_v, %f_du, %p_nan;",
            ]
        )
    if dt_softplus:
        chain_lines.extend(_emit_sigmoid_f32("%f_sig", "%f_uraw"))
        chain_lines.append("    mul.f32 %f_du, %f_du, %f_sig;")

    chain_lines.extend(
        [
            "    ld.param.u64 %rd_ptr, [p_ddt_out];",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_dt_off;",
            *_emit_store_scalar_f32("%f_du", "%rd_ptr", dt_norm),
            "CHAIN_DONE:",
        ]
    )

    # Reduce chunk dA_part (and dbias_part if has_dt_bias) deterministically across Q threads
    chunk_red_lines: list[str] = [
        *_emit_q_reduce("%f_dA_c", "%f_tmp", "DA"),
        "    setp.eq.u32 %p_ok, %r_l, 0;",
        "    @!%p_ok bra SKIP_ST_DA;",
        "    shl.b64 %rd_tmp, %rd_idx, 2;",
        "    ld.param.u64 %rd_ptr, [p_dA_part];",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        "    st.global.f32 [%rd_ptr], %f_tmp;",
        "SKIP_ST_DA:",
    ]
    if has_dt_bias:
        chunk_red_lines.extend(
            [
                *_emit_q_reduce("%f_du", "%f_tmp", "DB"),
                "    setp.eq.u32 %p_ok, %r_l, 0;",
                "    @!%p_ok bra SKIP_ST_DB;",
                "    shl.b64 %rd_tmp, %rd_idx, 2;",
                "    ld.param.u64 %rd_ptr, [p_dbias_part];",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                "    st.global.f32 [%rd_ptr], %f_tmp;",
                "SKIP_ST_DB:",
            ]
        )

    nt_decl = "    .reg .u64 %rd_nt_off;" if nt == 2 else ""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dt,
    .param .u64 p_A,
    .param .u64 p_dt_bias,
    .param .u64 p_dt_eff,
    .param .u64 p_ddA_sp,
    .param .u64 p_ddA_intra0,
    .param .u64 p_ddA_intra1,
    .param .u64 p_ddt_intra0,
    .param .u64 p_ddt_intra1,
    .param .u64 p_ddA_inter,
    .param .u64 p_ddt_state,
    .param .u64 p_ddt_out,
    .param .u64 p_dA_part,
    .param .u64 p_dbias_part,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_nchunks,
    .param .u32 p_pn_blocks,
    .param .f32 p_dt_min,
    .param .f32 p_dt_max
)
.maxntid {Q}, 1, 1
{{
{smem_decl}
    .reg .pred %p_inb, %p_ok;
    .reg .u32 %r_idx, %r_l, %r_T, %r_H, %r_nc, %r_pnb, %r_pb;
    .reg .u32 %r_h, %r_bc, %r_c, %r_b, %r_t, %r_tmp;
    .reg .u64 %rd_idx, %rd_off, %rd_dt_off, %rd_h, %rd_ptr, %rd_tmp;
{nt_decl}
    .reg .f32 %f_dt_eff, %f_ddA_cs, %f_ddt_dir, %f_ddt_st, %f_u, %f_u_sum, %f_sp_sum;
    .reg .f32 %f_A, %f_dA_c, %f_du, %f_shf, %f_tmp;
{h_decl}
{bias_decls}
{raw_decls}
{sp_decls}
{lim_decls}

    mov.u32 %r_idx, %ctaid.x;
    mov.u32 %r_l, %tid.x;
    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_nc, [p_nchunks];

    rem.u32 %r_h, %r_idx, %r_H;
    div.u32 %r_bc, %r_idx, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;

    shl.b32 %r_t, %r_c, {q_shift};
    add.u32 %r_t, %r_t, %r_l;
    setp.lt.u32 %p_inb, %r_t, %r_T;

{chr(10).join(load_partials)}

{chr(10).join(combine_u)}

{chr(10).join(rev_scan)}

{chr(10).join(chain_lines)}

{chr(10).join(chunk_red_lines)}
    ret;
}}
"""


def ssd_bwd_reduce_head_ptx(
    target: str,
    *,
    has_dt_bias: bool = False,
    has_D: bool = False,
) -> str:
    """Emit pure-PTX zero-spill deterministic per-head reduction kernel for ``dA``, ``ddt_bias``, and ``dD``.

    Launches 1 CTA of 256 threads per head ``h`` (``grid = (H, 1, 1)``), accumulating chunk partials
    in strict ascending order with fixed warp-0..7 reduction (0 float atomics -> 0-bit deterministic).
    """
    tgt = _validate_target(target)
    b_tag = "_bias" if has_dt_bias else ""
    d_tag = "_D" if has_D else ""
    entry_name = f"sleek_ssd_bwd_reduce_head{b_tag}{d_tag}"

    cta_red_da = emit_cta_reduce_sum_256(
        "%f_acc",
        "s_red",
        lane_reg="%r_lane",
        warp_reg="%r_warp",
        tmp_f32="%f_shf",
        tmp_u64="%rd_tmp",
        ptr_u64="%rd_sptr",
        pred_reg="%p_ok",
        label="AFTER_RED_DA",
    )

    bias_block: list[str] = []
    if has_dt_bias:
        cta_red_db = emit_cta_reduce_sum_256(
            "%f_acc",
            "s_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_shf",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sptr",
            pred_reg="%p_ok",
            label="AFTER_RED_DB",
        )
        bias_block = [
            "    bar.sync 0;",
            "    mov.f32 %f_acc, 0f00000000;",
            "    mov.u32 %r_i, %r_tid;",
            "    setp.lt.u32 %p_loop, %r_i, %r_bnc;",
            "    @!%p_loop bra DB_LOOP_DONE;",
            "    ld.param.u64 %rd_base, [p_dbias_part];",
            "DB_LOOP:",
            "    mul.wide.u32 %rd_off, %r_i, %r_H;",
            "    add.u64 %rd_off, %rd_off, %rd_h;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            "    ld.global.f32 %f_val, [%rd_ptr];",
            "    add.f32 %f_acc, %f_acc, %f_val;",
            "    add.u32 %r_i, %r_i, 256;",
            "    setp.lt.u32 %p_loop, %r_i, %r_bnc;",
            "    @%p_loop bra DB_LOOP;",
            "DB_LOOP_DONE:",
            *cta_red_db,
            "    setp.eq.u32 %p_ok, %r_tid, 0;",
            "    @!%p_ok bra SKIP_ST_DBIAS;",
            "    ld.param.u64 %rd_ptr, [p_dbias_out];",
            "    shl.b64 %rd_off, %rd_h, 2;",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
            "    st.global.f32 [%rd_ptr], %f_acc;",
            "SKIP_ST_DBIAS:",
        ]

    d_block: list[str] = []
    if has_D:
        cta_red_dd = emit_cta_reduce_sum_256(
            "%f_acc",
            "s_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_shf",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sptr",
            pred_reg="%p_ok",
            label="AFTER_RED_DD",
        )
        d_block = [
            "    bar.sync 0;",
            "    mov.f32 %f_acc, 0f00000000;",
            "    ld.param.u32 %r_dtiles, [p_d_tiles];",
            "    mul.lo.u32 %r_md, %r_bnc, %r_dtiles;",
            "    mov.u32 %r_i, %r_tid;",
            "    setp.lt.u32 %p_loop, %r_i, %r_md;",
            "    @!%p_loop bra DD_LOOP_DONE;",
            "    ld.param.u64 %rd_base, [p_dD_part];",
            "DD_LOOP:",
            "    div.u32 %r_bc, %r_i, %r_dtiles;",
            "    rem.u32 %r_dt_i, %r_i, %r_dtiles;",
            "    mul.wide.u32 %rd_off, %r_bc, %r_H;",
            "    add.u64 %rd_off, %rd_off, %rd_h;",
            "    cvt.u64.u32 %rd_tmp, %r_dtiles;",
            "    mul.lo.u64 %rd_off, %rd_off, %rd_tmp;",
            "    cvt.u64.u32 %rd_tmp, %r_dt_i;",
            "    add.u64 %rd_off, %rd_off, %rd_tmp;",
            "    shl.b64 %rd_off, %rd_off, 2;",
            "    add.u64 %rd_ptr, %rd_base, %rd_off;",
            "    ld.global.f32 %f_val, [%rd_ptr];",
            "    add.f32 %f_acc, %f_acc, %f_val;",
            "    add.u32 %r_i, %r_i, 256;",
            "    setp.lt.u32 %p_loop, %r_i, %r_md;",
            "    @%p_loop bra DD_LOOP;",
            "DD_LOOP_DONE:",
            *cta_red_dd,
            "    setp.eq.u32 %p_ok, %r_tid, 0;",
            "    @!%p_ok bra SKIP_ST_DD;",
            "    ld.param.u64 %rd_ptr, [p_dD_out];",
            "    shl.b64 %rd_off, %rd_h, 2;",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_off;",
            "    st.global.f32 [%rd_ptr], %f_acc;",
            "SKIP_ST_DD:",
        ]

    d_regs = "    .reg .u32 %r_dtiles, %r_md, %r_bc, %r_dt_i;" if has_D else ""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dA_part,
    .param .u64 p_dbias_part,
    .param .u64 p_dD_part,
    .param .u64 p_dA_out,
    .param .u64 p_dbias_out,
    .param .u64 p_dD_out,
    .param .u32 p_H,
    .param .u32 p_Bnc,
    .param .u32 p_d_tiles
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .f32 s_red[8];

    .reg .pred %p_loop, %p_ok;
    .reg .u32 %r_h, %r_tid, %r_warp, %r_lane, %r_H, %r_bnc, %r_i;
{d_regs}
    .reg .u64 %rd_h, %rd_base, %rd_off, %rd_ptr, %rd_tmp, %rd_sptr;
    .reg .f32 %f_acc, %f_val, %f_shf;

    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_bnc, [p_Bnc];
    cvt.u64.u32 %rd_h, %r_h;

    // 1. Reduce dA[h]
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_i, %r_tid;
    setp.lt.u32 %p_loop, %r_i, %r_bnc;
    @!%p_loop bra DA_LOOP_DONE;
    ld.param.u64 %rd_base, [p_dA_part];
DA_LOOP:
    mul.wide.u32 %rd_off, %r_i, %r_H;
    add.u64 %rd_off, %rd_off, %rd_h;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_ptr, %rd_base, %rd_off;
    ld.global.f32 %f_val, [%rd_ptr];
    add.f32 %f_acc, %f_acc, %f_val;
    add.u32 %r_i, %r_i, 256;
    setp.lt.u32 %p_loop, %r_i, %r_bnc;
    @%p_loop bra DA_LOOP;
DA_LOOP_DONE:
{chr(10).join(cta_red_da)}
    setp.eq.u32 %p_ok, %r_tid, 0;
    @!%p_ok bra SKIP_ST_DA_OUT;
    ld.param.u64 %rd_ptr, [p_dA_out];
    shl.b64 %rd_off, %rd_h, 2;
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    st.global.f32 [%rd_ptr], %f_acc;
SKIP_ST_DA_OUT:

{chr(10).join(bias_block)}
{chr(10).join(d_block)}
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 2. Cached NativeKernel Compilation Helpers (0 B spills + fence_lint enforced)
# ---------------------------------------------------------------------------


def _get_bwd_z_gate_kernel(target: str) -> NativeKernel:
    kname = "sleek_ssd_bwd_z_gate_bf16"

    def _compile() -> bytes:
        ptx = ssd_bwd_z_gate_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("z_gate", target), kname, _compile)


def _get_bwd_dh_local_kernel(target: str, chunk_size: int, headdim: int, dstate: int) -> NativeKernel:
    kname = f"sleek_ssd_bwd_dh_local_q{chunk_size}_p{headdim}_n{dstate}"

    def _compile() -> bytes:
        ptx = ssd_bwd_dh_local_ptx(target, chunk_size=chunk_size, headdim=headdim, dstate=dstate)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("dh_local", target, chunk_size, headdim, dstate), kname, _compile)


def _get_bwd_state_passing_kernel(target: str) -> NativeKernel:
    kname = "sleek_ssd_bwd_state_passing_f32"

    def _compile() -> bytes:
        ptx = ssd_bwd_state_passing_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("state_passing", target), kname, _compile)


def _get_bwd_dcb_kernel(target: str, chunk_size: int, headdim: int) -> NativeKernel:
    kname = f"sleek_ssd_bwd_dcb_q{chunk_size}_p{headdim}"

    def _compile() -> bytes:
        ptx = ssd_bwd_dcb_ptx(target, chunk_size=chunk_size, headdim=headdim)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("dcb", target, chunk_size, headdim), kname, _compile)


def _get_bwd_dx_kernel(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_D: bool,
    d_dtype: str,
) -> NativeKernel:
    d_tag = f"_d{d_dtype[0]}" if has_D else ""
    kname = f"sleek_ssd_bwd_dx_q{chunk_size}_p{headdim}_n{dstate}{d_tag}"

    def _compile() -> bytes:
        ptx = ssd_bwd_dx_ptx(
            target, chunk_size=chunk_size, headdim=headdim, dstate=dstate, has_D=has_D, d_dtype=d_dtype
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_bwd", ("dx", target, chunk_size, headdim, dstate, has_D, d_dtype), kname, _compile
    )


def _get_bwd_dc_kernel(target: str, chunk_size: int, headdim: int, dstate: int) -> NativeKernel:
    kname = f"sleek_ssd_bwd_dc_q{chunk_size}_p{headdim}_n{dstate}"

    def _compile() -> bytes:
        ptx = ssd_bwd_dc_ptx(target, chunk_size=chunk_size, headdim=headdim, dstate=dstate)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("dc", target, chunk_size, headdim, dstate), kname, _compile)


def _get_bwd_db_kernel(target: str, chunk_size: int, headdim: int, dstate: int) -> NativeKernel:
    kname = f"sleek_ssd_bwd_db_q{chunk_size}_p{headdim}_n{dstate}"

    def _compile() -> bytes:
        ptx = ssd_bwd_db_ptx(target, chunk_size=chunk_size, headdim=headdim, dstate=dstate)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("db", target, chunk_size, headdim, dstate), kname, _compile)


def _get_bwd_ddt_dA_kernel(
    target: str,
    chunk_size: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
    n_tiles: int,
) -> NativeKernel:
    b_tag = f"_b{dt_bias_dtype[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    kname = f"sleek_ssd_bwd_ddt_dA_q{chunk_size}_{dt_dtype}{b_tag}{sp_tag}{lim_tag}_nt{n_tiles}"

    def _compile() -> bytes:
        ptx = ssd_bwd_ddt_dA_ptx(
            target,
            chunk_size=chunk_size,
            dt_dtype=dt_dtype,
            has_dt_bias=has_dt_bias,
            dt_bias_dtype=dt_bias_dtype,
            dt_softplus=dt_softplus,
            has_dt_limit=has_dt_limit,
            n_tiles=n_tiles,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm_bwd",
        ("ddt_dA", target, chunk_size, dt_dtype, has_dt_bias, dt_bias_dtype, dt_softplus, has_dt_limit, n_tiles),
        kname,
        _compile,
    )


def _get_bwd_reduce_head_kernel(target: str, has_dt_bias: bool, has_D: bool) -> NativeKernel:
    b_tag = "_bias" if has_dt_bias else ""
    d_tag = "_D" if has_D else ""
    kname = f"sleek_ssd_bwd_reduce_head{b_tag}{d_tag}"

    def _compile() -> bytes:
        ptx = ssd_bwd_reduce_head_ptx(target, has_dt_bias=has_dt_bias, has_D=has_D)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm_bwd", ("reduce_head", target, has_dt_bias, has_D), kname, _compile)


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe SSDBwdWorkspace
# ---------------------------------------------------------------------------


class SSDBwdWorkspace:
    """Pre-allocated intermediate and output-gradient workspace for 0-alloc ``mamba2_ssd_chunk_scan_bwd``.

    Holds all backward scratch buffers (``dstates``, ``dcb``, deterministic per-tile/per-chunk
    partials, and optional ``y_pre`` / ``dy_pre`` when ``has_z=True``) AND the gradient output
    buffers (``dx``, ``ddt``, ``dA``, ``dB``, ``dC``, ``ddt_bias``, ``dinitial_states``, and
    optional ``dD`` / ``dz``) so ``mamba2_ssd_chunk_scan_bwd(..., workspace=ws, bwd_workspace=bws)``
    executes with 0 dynamic allocations and 0 host syncs during ``CUDAGraph`` capture and replay.

    Note: when reusing a caller-supplied ``SSDBwdWorkspace`` across consecutive calls, the returned
    gradient dict references this workspace's gradient buffers in-place (enabling mutated-input
    ``CUDAGraph`` replay without reallocating).
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        chunk_size: int,
        dt_dtype: str = "float32",
        has_D: bool = False,
        has_z: bool = False,
        dstates: Any,
        dcb: Any,
        ddA_sp_partials: Any,
        ddA_intra_0: Any,
        ddA_intra_1: Any,
        ddt_intra_0: Any,
        ddt_intra_1: Any,
        ddA_inter_partials: Any,
        ddt_state_partials: Any,
        dA_chunk_partials: Any,
        ddt_bias_chunk_partials: Any,
        dx: Any,
        ddt: Any,
        dA: Any,
        dB: Any,
        dC: Any,
        ddt_bias: Any,
        dinitial_states: Any = None,
        dD_partials: Any = None,
        dD: Any = None,
        y_pre: Any = None,
        dy_pre: Any = None,
        dz: Any = None,
    ) -> None:
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDBwdWorkspace"
        )
        dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "SSDBwdWorkspace")
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.ngroups = G
        self.headdim = P
        self.dstate = N
        self.chunk_size = Q
        self.nchunks = nchunks
        self.dt_dtype = dt_norm
        self.has_D = bool(has_D)
        self.has_z = bool(has_z)

        self.dstates = dstates
        self.dcb = dcb
        self.ddA_sp_partials = ddA_sp_partials
        self.ddA_intra_0 = ddA_intra_0
        self.ddA_intra_1 = ddA_intra_1
        self.ddt_intra_0 = ddt_intra_0
        self.ddt_intra_1 = ddt_intra_1
        self.ddA_inter_partials = ddA_inter_partials
        self.ddt_state_partials = ddt_state_partials
        self.dA_chunk_partials = dA_chunk_partials
        self.ddt_bias_chunk_partials = ddt_bias_chunk_partials

        self.dx = dx
        self.ddt = ddt
        self.dA = dA
        self.dB = dB
        self.dC = dC
        self.ddt_bias = ddt_bias
        self.dinitial_states = dinitial_states
        self.dD_partials = dD_partials
        self.dD = dD
        self.y_pre = y_pre
        self.dy_pre = dy_pre
        self.dz = dz

        self.validate(
            B,
            T,
            H,
            G,
            P,
            N,
            chunk_size=Q,
            dt_dtype=dt_norm,
            has_D=self.has_D,
            has_z=self.has_z,
            has_initial_states=(dinitial_states is not None),
        )

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        has_D: bool = False,
        has_z: bool = False,
        chunk_size: int = 64,
        dt_dtype: str = "float32",
        has_initial_states: bool = True,
        ref: Any = None,
    ) -> "SSDBwdWorkspace":
        """Allocate a fresh ``SSDBwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SSDBwdWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SSDBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDBwdWorkspace.allocate"
        )
        dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "SSDBwdWorkspace.allocate")
        pn_blocks = (P * N) // 512
        n_tiles = N // min(N, 64)
        m_tiles = Q // 32
        p_tiles = P // min(P, 64)
        d_tiles = m_tiles * p_tiles

        if ref is None:
            from .._dtype import by_name as _dt_by_name
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...], dt: str = "float32") -> Any:
                return _empty(shape, dtype=_dt_by_name(dt), device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SSDBwdWorkspace.allocate: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], "SSDBwdWorkspace.allocate")
            _check_primary_cuda_device(ref_dev, "SSDBwdWorkspace.allocate")

            def _alloc(shape: tuple[int, ...], dt: str = "float32") -> Any:
                return alloc_like(ref, shape, dtype=dt)

        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_dtype=dt_norm,
            has_D=bool(has_D),
            has_z=bool(has_z),
            dstates=_alloc((B, nchunks, H, P, N), "float32"),
            dcb=_alloc((B, nchunks, G, Q, Q), "float32"),
            ddA_sp_partials=_alloc((B, nchunks, H, pn_blocks), "float32"),
            ddA_intra_0=_alloc((B, nchunks, H, Q), "float32"),
            ddA_intra_1=_alloc((B, nchunks, H, Q), "float32") if Q == 64 else None,
            ddt_intra_0=_alloc((B, nchunks, H, Q), "float32"),
            ddt_intra_1=_alloc((B, nchunks, H, 32), "float32") if Q == 64 else None,
            ddA_inter_partials=_alloc((B, nchunks, H, n_tiles, Q), "float32"),
            ddt_state_partials=_alloc((B, nchunks, H, n_tiles, Q), "float32"),
            dA_chunk_partials=_alloc((B, nchunks, H), "float32"),
            ddt_bias_chunk_partials=_alloc((B, nchunks, H), "float32"),
            dx=_alloc((B, T, H, P), "bfloat16"),
            ddt=_alloc((B, T, H), dt_norm),
            dA=_alloc((H,), "float32"),
            dB=_alloc((B, T, G, N), "bfloat16"),
            dC=_alloc((B, T, G, N), "bfloat16"),
            ddt_bias=_alloc((H,), "float32"),
            dinitial_states=_alloc((B, H, P, N), "float32") if has_initial_states else None,
            dD_partials=_alloc((B, nchunks, H, d_tiles), "float32") if has_D else None,
            dD=_alloc((H,), "float32") if has_D else None,
            y_pre=_alloc((B, T, H, P), "bfloat16") if has_z else None,
            dy_pre=_alloc((B, T, H, P), "bfloat16") if has_z else None,
            dz=_alloc((B, T, H, P), "bfloat16") if has_z else None,
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        fields = (
            ("dstates", self.dstates),
            ("dcb", self.dcb),
            ("ddA_sp_partials", self.ddA_sp_partials),
            ("ddA_intra_0", self.ddA_intra_0),
            ("ddA_intra_1", self.ddA_intra_1),
            ("ddt_intra_0", self.ddt_intra_0),
            ("ddt_intra_1", self.ddt_intra_1),
            ("ddA_inter_partials", self.ddA_inter_partials),
            ("ddt_state_partials", self.ddt_state_partials),
            ("dA_chunk_partials", self.dA_chunk_partials),
            ("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials),
            ("dx", self.dx),
            ("ddt", self.ddt),
            ("dA", self.dA),
            ("dB", self.dB),
            ("dC", self.dC),
            ("ddt_bias", self.ddt_bias),
            ("dinitial_states", self.dinitial_states),
            ("dD_partials", self.dD_partials),
            ("dD", self.dD),
            ("y_pre", self.y_pre),
            ("dy_pre", self.dy_pre),
            ("dz", self.dz),
        )
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def _active_written_buffers(
        self,
        *,
        chunk_size: int,
        has_D: bool,
        has_z: bool,
        has_dt_bias: bool,
        has_initial_states: bool,
    ) -> list[tuple[str, Any]]:
        """Return the exact subset of workspace buffers mutated for a backward call with these flags."""
        fields: list[tuple[str, Any]] = [
            ("dstates", self.dstates),
            ("dcb", self.dcb),
            ("ddA_sp_partials", self.ddA_sp_partials),
            ("ddA_intra_0", self.ddA_intra_0),
            ("ddt_intra_0", self.ddt_intra_0),
            ("ddA_inter_partials", self.ddA_inter_partials),
            ("ddt_state_partials", self.ddt_state_partials),
            ("dA_chunk_partials", self.dA_chunk_partials),
            ("dx", self.dx),
            ("ddt", self.ddt),
            ("dA", self.dA),
            ("dB", self.dB),
            ("dC", self.dC),
        ]
        if chunk_size == 64:
            fields.extend([("ddA_intra_1", self.ddA_intra_1), ("ddt_intra_1", self.ddt_intra_1)])
        if has_dt_bias:
            fields.extend(
                [("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials), ("ddt_bias", self.ddt_bias)]
            )
        if has_D:
            fields.extend([("dD_partials", self.dD_partials), ("dD", self.dD)])
        if has_z:
            fields.extend([("y_pre", self.y_pre), ("dy_pre", self.dy_pre), ("dz", self.dz)])
        if has_initial_states:
            fields.append(("dinitial_states", self.dinitial_states))
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
        dt_dtype: str | None = None,
        has_D: bool = False,
        has_z: bool = False,
        has_initial_states: bool = False,
    ) -> None:
        """Validate all backward workspace shapes, dtypes, CUDA residency, device, writability, aliasing, alignment."""
        fn = "SSDBwdWorkspace.validate"
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, fn
        )
        pn_blocks = (P * N) // 512
        n_tiles = N // min(N, 64)
        d_tiles = (Q // 32) * (P // min(P, 64))
        want_dt_dts = (
            (_validate_f32_or_bf16(dt_dtype, "dt_dtype", fn),) if dt_dtype is not None else _FP32_OR_BF16
        )

        required: list[tuple[str, Any, tuple[int, ...], tuple[str, ...], int]] = [
            ("dstates", self.dstates, (B, nchunks, H, P, N), ("float32",), 16),
            ("dcb", self.dcb, (B, nchunks, G, Q, Q), ("float32",), 8),
            ("ddA_sp_partials", self.ddA_sp_partials, (B, nchunks, H, pn_blocks), ("float32",), 4),
            ("ddA_intra_0", self.ddA_intra_0, (B, nchunks, H, Q), ("float32",), 4),
            ("ddt_intra_0", self.ddt_intra_0, (B, nchunks, H, Q), ("float32",), 4),
            ("ddA_inter_partials", self.ddA_inter_partials, (B, nchunks, H, n_tiles, Q), ("float32",), 4),
            ("ddt_state_partials", self.ddt_state_partials, (B, nchunks, H, n_tiles, Q), ("float32",), 4),
            ("dA_chunk_partials", self.dA_chunk_partials, (B, nchunks, H), ("float32",), 4),
            ("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials, (B, nchunks, H), ("float32",), 4),
            ("dx", self.dx, (B, T, H, P), ("bfloat16",), 4),
            ("ddt", self.ddt, (B, T, H), want_dt_dts, 2),
            ("dA", self.dA, (H,), ("float32",), 4),
            ("dB", self.dB, (B, T, G, N), ("bfloat16",), 4),
            ("dC", self.dC, (B, T, G, N), ("bfloat16",), 4),
            ("ddt_bias", self.ddt_bias, (H,), ("float32",), 4),
        ]
        if Q == 64 or self.ddA_intra_1 is not None or self.ddt_intra_1 is not None:
            if Q == 64 and (self.ddA_intra_1 is None or self.ddt_intra_1 is None):
                raise ValueError(
                    f"{fn}: chunk_size=64 requires bwd_workspace.ddA_intra_1 and bwd_workspace.ddt_intra_1"
                )
            if self.ddA_intra_1 is not None:
                required.append(("ddA_intra_1", self.ddA_intra_1, (B, nchunks, H, Q), ("float32",), 4))
            if self.ddt_intra_1 is not None:
                required.append(("ddt_intra_1", self.ddt_intra_1, (B, nchunks, H, 32), ("float32",), 4))

        if has_D or self.dD is not None or self.dD_partials is not None:
            if has_D and (self.dD is None or self.dD_partials is None):
                raise ValueError(
                    f"{fn}: D was provided but bwd_workspace was allocated with has_D=False "
                    "(allocate SSDBwdWorkspace with has_D=True)"
                )
            if self.dD_partials is not None:
                required.append(("dD_partials", self.dD_partials, (B, nchunks, H, d_tiles), ("float32",), 4))
            if self.dD is not None:
                required.append(("dD", self.dD, (H,), ("float32",), 4))

        if has_z or self.y_pre is not None or self.dy_pre is not None or self.dz is not None:
            if has_z and (self.y_pre is None or self.dy_pre is None or self.dz is None):
                raise ValueError(
                    f"{fn}: z was provided but bwd_workspace was allocated with has_z=False "
                    "(allocate SSDBwdWorkspace with has_z=True)"
                )
            if self.y_pre is not None:
                required.append(("y_pre", self.y_pre, (B, T, H, P), ("bfloat16",), 4))
            if self.dy_pre is not None:
                required.append(("dy_pre", self.dy_pre, (B, T, H, P), ("bfloat16",), 4))
            if self.dz is not None:
                required.append(("dz", self.dz, (B, T, H, P), ("bfloat16",), 4))

        if has_initial_states or self.dinitial_states is not None:
            if has_initial_states and self.dinitial_states is None:
                raise ValueError(
                    f"{fn}: initial_states was provided but bwd_workspace.dinitial_states is None "
                    "(allocate SSDBwdWorkspace with has_initial_states=True)"
                )
            if self.dinitial_states is not None:
                required.append(("dinitial_states", self.dinitial_states, (B, H, P, N), ("float32",), 4))

        checked_items: list[tuple[str, Any]] = []
        for name, buf, want_shape, want_dts, align in required:
            if buf is None:
                raise ValueError(f"{fn}: bwd_workspace.{name} is None (expected shape {want_shape})")
            got_dt = _check_cuda_tensor(f"bwd_workspace.{name}", buf, want_dts, fn)
            _check_writable(f"bwd_workspace.{name}", buf, fn)
            got_shape = tuple(int(v) for v in buf.shape)
            if got_shape != want_shape:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} shape {got_shape} != expected {want_shape}"
                )
            req_align = max(align, 4) if got_dt == "float32" else align
            if (int(buf.data_ptr()) % req_align) != 0:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} pointer must be {req_align}-byte aligned"
                )
            checked_items.append((f"bwd_workspace.{name}", buf))

        ws_dev = _check_same_cuda_device(checked_items, fn)
        _check_primary_cuda_device(ws_dev, fn)
        for i in range(len(checked_items)):
            n1, b1 = checked_items[i]
            for j in range(i + 1, len(checked_items)):
                n2, b2 = checked_items[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    @property
    def nbytes(self) -> int:
        total = 0
        for _, buf in self._named_buffers():
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"SSDBwdWorkspace(B={self.batch_size}, T={self.seq_len}, nchunks={self.nchunks}, "
            f"H={self.nheads}, G={self.ngroups}, P={self.headdim}, N={self.dstate}, "
            f"Q={self.chunk_size}, dt={self.dt_dtype}, has_D={self.has_D}, has_z={self.has_z}, "
            f"vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Point (Exact Analytic Backward)
# ---------------------------------------------------------------------------


def mamba2_ssd_chunk_scan_bwd(
    dout: Any,
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    *,
    chunk_size: int = 64,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: Any = None,
    dfinal_states: Any = None,
    workspace: SSDWorkspace | None = None,
    bwd_workspace: SSDBwdWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run exact pure-PTX Blackwell Tensor-Core analytic backward for ``mamba2_ssd_chunk_scan``.

    Returns a dictionary with exact gradients:
      - ``"dx"``: ``[B, T, H, P]`` (``bfloat16``)
      - ``"ddt"``: ``[B, T, H]`` (matching ``dt.dtype``: ``float32`` or ``bfloat16``)
      - ``"dA"``: ``[H]`` (``float32``)
      - ``"dB"``: ``[B, T, G, N]`` (``bfloat16``, deterministic sum across ``H // G`` heads)
      - ``"dC"``: ``[B, T, G, N]`` (``bfloat16``, deterministic sum across ``H // G`` heads)
      - ``"dD"``: ``[H]`` (``float32`` if ``D is not None`` else ``None``)
      - ``"dz"``: ``[B, T, H, P]`` (``bfloat16`` if ``z is not None`` else ``None``)
      - ``"ddt_bias"``: ``[H]`` (``float32`` if ``dt_bias is not None`` else ``None``)
      - ``"dinitial_states"``: ``[B, H, P, N]`` (``float32`` if ``initial_states is not None`` else ``None``)

    Provides 100% 0-bit determinism (zero float atomics) and 0-allocation ``CUDAGraph`` capture and
    mutated-input replay when both ``workspace`` and ``bwd_workspace`` are pre-allocated.
    """
    fn = "mamba2_ssd_chunk_scan_bwd"
    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = (int(v) for v in x.shape)
    if len(dout.shape) != 4 or tuple(int(v) for v in dout.shape) != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {tuple(dout.shape)}")
    if len(dt.shape) != 3 or tuple(int(v) for v in dt.shape) != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = (int(v) for v in B_ssm.shape)
    if (Bb, Tb) != (B, T) or tuple(int(v) for v in C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )

    B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, chunk_size, fn)
    group_size = H // G
    pn = P * N
    if (pn % 512) != 0:
        raise ValueError(f"{fn}: P * N ({pn}) must be divisible by 512")
    pn_blocks = pn // 512
    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    cb_tiles = 1 if Q == 32 else 3
    m_tiles = Q // 32
    p_tiles = P // min(P, 64)
    n_tiles = N // min(N, 64)
    d_tiles = m_tiles * p_tiles

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles
    grid_dx = B * nchunks * H * m_tiles * p_tiles
    grid_dbc = B * nchunks * G * m_tiles * n_tiles
    _validate_grid_x(grid_cumsum, "cumsum/ddt_dA", fn)
    _validate_grid_x(grid_cstate, "chunk_state/dh_local", fn)
    _validate_grid_x(grid_spass, "state_passing", fn)
    _validate_grid_x(grid_cb, "chunk_cb/dcb", fn)
    _validate_grid_x(grid_dx, "dx/y_pre", fn)
    _validate_grid_x(grid_dbc, "dB/dC", fn)
    _validate_grid_x(H, "reduce_head", fn)

    _check_cuda_tensor("dout", dout, ("bfloat16",), fn)
    _check_cuda_tensor("x", x, ("bfloat16",), fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, ("bfloat16",), fn)
    _check_cuda_tensor("C_ssm", C_ssm, ("bfloat16",), fn)
    for nm, buf in (("dout", dout), ("x", x), ("B_ssm", B_ssm), ("C_ssm", C_ssm)):
        if (int(buf.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    read_inputs: list[tuple[str, Any]] = [
        ("dout", dout),
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        read_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        read_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, ("bfloat16",), fn)
        if (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
        npairs_z = (B * T * H * P) // 2
        grid_z = (npairs_z + 255) // 256
        _validate_grid_x(grid_z, "z_gate", fn)
        read_inputs.append(("z", z))
    else:
        npairs_z = 0
        grid_z = 0

    has_init = initial_states is not None
    if has_init:
        if tuple(int(v) for v in initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        _check_cuda_tensor("initial_states", initial_states, ("float32",), fn)
        read_inputs.append(("initial_states", initial_states))

    has_dfinal = dfinal_states is not None
    if has_dfinal:
        if tuple(int(v) for v in dfinal_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {tuple(dfinal_states.shape)}"
            )
        _check_cuda_tensor("dfinal_states", dfinal_states, ("float32",), fn)
        read_inputs.append(("dfinal_states", dfinal_states))

    provided_written: list[tuple[str, Any]] = []
    if workspace is not None:
        if not isinstance(workspace, SSDWorkspace):
            raise TypeError(f"{fn}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, G, P, N, chunk_size=Q)
        provided_written.extend(
            [
                ("workspace.dt_eff", workspace.dt_eff),
                ("workspace.dA_cumsum", workspace.dA_cumsum),
                ("workspace.chunk_states", workspace.chunk_states),
                ("workspace.cb", workspace.cb),
            ]
        )

    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, SSDBwdWorkspace):
            raise TypeError(f"{fn}: bwd_workspace must be an SSDBwdWorkspace, got {type(bwd_workspace).__name__}")
        bwd_workspace.validate(
            B,
            T,
            H,
            G,
            P,
            N,
            chunk_size=Q,
            dt_dtype=dt_dt,
            has_D=has_D,
            has_z=has_z,
            has_initial_states=has_init,
        )
        provided_written.extend(
            bwd_workspace._active_written_buffers(
                chunk_size=Q,
                has_D=has_D,
                has_z=has_z,
                has_dt_bias=has_dt_bias,
                has_initial_states=has_init,
            )
        )

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    need_ws = workspace is None
    need_bws = bwd_workspace is None
    if need_ws or need_bws:
        if _capture.depth:
            if need_ws:
                raise CaptureError(f"{fn}: 'workspace' must be pre-allocated during CUDA Graph capture")
            raise CaptureError(f"{fn}: 'bwd_workspace' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_ws:
                workspace = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=alloc_ref)
                for ws_b in (workspace.dt_eff, workspace.dA_cumsum, workspace.chunk_states, workspace.cb):
                    _record_foreign_stream(ws_b, foreign_ext)
            if need_bws:
                bwd_workspace = SSDBwdWorkspace.allocate(
                    B,
                    T,
                    H,
                    G,
                    P,
                    N,
                    has_D=has_D,
                    has_z=has_z,
                    chunk_size=Q,
                    dt_dtype=dt_dt,
                    has_initial_states=has_init,
                    ref=alloc_ref,
                )
                for _, bws_b in bwd_workspace._named_buffers():
                    _record_foreign_stream(bws_b, foreign_ext)

    null_ptr = ("u64", 0)

    # Recompute forward intermediates into workspace (Stages 1, 2, 3, 4a) so standalone bwd & mutated CUDAGraph
    # replay are always exact and NaN-poison-safe!
    _launch_fwd_intermediates(
        x=x,
        dt=dt,
        A=A,
        B_ssm=B_ssm,
        C_ssm=C_ssm,
        workspace=workspace,
        B=B,
        T=T,
        H=H,
        G=G,
        P=P,
        N=N,
        Q=Q,
        nchunks=nchunks,
        dt_dt=dt_dt,
        dt_bias=dt_bias,
        dt_bias_dt=dt_bias_dt,
        dt_softplus=bool(dt_softplus),
        dt_lo=dt_lo,
        dt_hi=dt_hi,
        has_dt_limit=has_dt_limit,
        initial_states=initial_states,
        final_states_out=None,
        eff_target=eff_target,
        eff_stream=eff_stream,
    )

    # Stage B0: Optional SiLU gate backward (recompute y_pre via Stage 4b has_z=False + fused z_gate bwd)
    if has_z:
        k_ypre = _get_chunk_scan_out_kernel(eff_target, Q, P, N, has_D, d_dt, False)
        k_ypre.launch(
            grid=(grid_dx, 1, 1),
            block=(128, 1, 1),
            args=[
                x,
                C_ssm,
                workspace.dt_eff,
                workspace.dA_cumsum,
                workspace.chunk_states,
                workspace.cb,
                D if has_D else null_ptr,
                null_ptr,
                bwd_workspace.y_pre,
                int(T),
                int(H),
                int(G),
                int(group_size),
                int(nchunks),
            ],
            stream=eff_stream,
        )
        k_zgate = _get_bwd_z_gate_kernel(eff_target)
        k_zgate.launch(
            grid=(grid_z, 1, 1),
            block=(256, 1, 1),
            args=[
                dout,
                bwd_workspace.y_pre,
                z,
                bwd_workspace.dy_pre,
                bwd_workspace.dz,
                ("u64", int(npairs_z)),
            ],
            stream=eff_stream,
        )
        dy_pre = bwd_workspace.dy_pre
    else:
        dy_pre = dout

    # Stage B1: Local inter-chunk state gradient dH_from_out -> bwd_workspace.dstates
    k_dh_loc = _get_bwd_dh_local_kernel(eff_target, Q, P, N)
    k_dh_loc.launch(
        grid=(grid_cstate, 1, 1),
        block=(128, 1, 1),
        args=[
            dy_pre,
            C_ssm,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage B2: Reverse inter-chunk state passing (in-place dstates -> dH_out, + dinitial_states + ddA_sp_partials)
    k_bwd_sp = _get_bwd_state_passing_kernel(eff_target)
    k_bwd_sp.launch(
        grid=(grid_spass, 1, 1),
        block=(128, 1, 1),
        args=[
            bwd_workspace.dstates,
            workspace.chunk_states,
            workspace.dA_cumsum,
            dfinal_states if has_dfinal else null_ptr,
            bwd_workspace.dinitial_states if has_init else null_ptr,
            bwd_workspace.ddA_sp_partials,
            int(nchunks),
            int(H),
            int(pn),
            int(Q),
            int(pn_blocks),
        ],
        stream=eff_stream,
    )

    # Stage B3: Group-summed dCB_G + disjoint per-tile intra-chunk ddA & ddt partials
    k_dcb = _get_bwd_dcb_kernel(eff_target, Q, P)
    k_dcb.launch(
        grid=(grid_cb, 1, 1),
        block=(128, 1, 1),
        args=[
            dy_pre,
            x,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.cb,
            bwd_workspace.dcb,
            bwd_workspace.ddA_intra_0,
            bwd_workspace.ddA_intra_1 if Q == 64 else null_ptr,
            bwd_workspace.ddt_intra_0,
            bwd_workspace.ddt_intra_1 if Q == 64 else null_ptr,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage B4: Fused dx + optional deterministic dD_partials
    k_dx = _get_bwd_dx_kernel(eff_target, Q, P, N, has_D, d_dt)
    k_dx.launch(
        grid=(grid_dx, 1, 1),
        block=(128, 1, 1),
        args=[
            dy_pre,
            B_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            workspace.cb,
            D if has_D else null_ptr,
            x if has_D else null_ptr,
            bwd_workspace.dx,
            bwd_workspace.dD_partials if has_D else null_ptr,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage B5a: Group-reduced dC + per-head ddA_inter_partials
    k_dc = _get_bwd_dc_kernel(eff_target, Q, P, N)
    k_dc.launch(
        grid=(grid_dbc, 1, 1),
        block=(128, 1, 1),
        args=[
            dy_pre,
            B_ssm,
            C_ssm,
            workspace.dA_cumsum,
            workspace.chunk_states,
            bwd_workspace.dcb,
            bwd_workspace.dC,
            bwd_workspace.ddA_inter_partials,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage B5b: Group-reduced dB + per-head unscaled ddt_state_partials
    k_db = _get_bwd_db_kernel(eff_target, Q, P, N)
    k_db.launch(
        grid=(grid_dbc, 1, 1),
        block=(128, 1, 1),
        args=[
            x,
            B_ssm,
            C_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            bwd_workspace.dcb,
            bwd_workspace.dB,
            bwd_workspace.ddt_state_partials,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage B6a: Reverse suffix sum -> ddt + chunk-level dA & ddt_bias partials
    k_ddt_dA = _get_bwd_ddt_dA_kernel(
        eff_target, Q, dt_dt, has_dt_bias, dt_bias_dt, bool(dt_softplus), has_dt_limit, n_tiles
    )
    k_ddt_dA.launch(
        grid=(grid_cumsum, 1, 1),
        block=(Q, 1, 1),
        args=[
            dt,
            A,
            dt_bias if has_dt_bias else null_ptr,
            workspace.dt_eff,
            bwd_workspace.ddA_sp_partials,
            bwd_workspace.ddA_intra_0,
            bwd_workspace.ddA_intra_1 if Q == 64 else null_ptr,
            bwd_workspace.ddt_intra_0,
            bwd_workspace.ddt_intra_1 if Q == 64 else null_ptr,
            bwd_workspace.ddA_inter_partials,
            bwd_workspace.ddt_state_partials,
            bwd_workspace.ddt,
            bwd_workspace.dA_chunk_partials,
            bwd_workspace.ddt_bias_chunk_partials if has_dt_bias else null_ptr,
            int(T),
            int(H),
            int(nchunks),
            int(pn_blocks),
            float(dt_lo),
            float(dt_hi),
        ],
        stream=eff_stream,
    )

    # Stage B6b: Deterministic per-head reduction -> dA[H], optional ddt_bias[H], optional dD[H]
    k_red_h = _get_bwd_reduce_head_kernel(eff_target, has_dt_bias, has_D)
    k_red_h.launch(
        grid=(H, 1, 1),
        block=(256, 1, 1),
        args=[
            bwd_workspace.dA_chunk_partials,
            bwd_workspace.ddt_bias_chunk_partials if has_dt_bias else null_ptr,
            bwd_workspace.dD_partials if has_D else null_ptr,
            bwd_workspace.dA,
            bwd_workspace.ddt_bias if has_dt_bias else null_ptr,
            bwd_workspace.dD if has_D else null_ptr,
            int(H),
            int(B * nchunks),
            int(d_tiles),
        ],
        stream=eff_stream,
    )

    for _, buf in bwd_workspace._active_written_buffers(
        chunk_size=Q,
        has_D=has_D,
        has_z=has_z,
        has_dt_bias=has_dt_bias,
        has_initial_states=has_init,
    ):
        _bump_version(buf)

    return {
        "dx": bwd_workspace.dx,
        "ddt": bwd_workspace.ddt,
        "dA": bwd_workspace.dA,
        "dB": bwd_workspace.dB,
        "dC": bwd_workspace.dC,
        "dD": bwd_workspace.dD if has_D else None,
        "dz": bwd_workspace.dz if has_z else None,
        "ddt_bias": bwd_workspace.ddt_bias if has_dt_bias else None,
        "dinitial_states": bwd_workspace.dinitial_states if has_init else None,
    }


# ---------------------------------------------------------------------------
# 5. Independent Pure-NumPy Float64 Unchunked Sequential Backward Oracle
# ---------------------------------------------------------------------------


def _sigmoid_f64(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overflow-free, cancellation-free, NaN-preserving ``(sigmoid(x), 1 - sigmoid(x))`` in float64."""
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(-np.abs(x))
        inv = 1.0 / (1.0 + e)
        p1 = inv
        p0 = e * inv
        ge0 = x >= 0.0
        sig = np.where(np.isnan(x), x, np.where(ge0, p1, p0))
        oms = np.where(np.isnan(x), x, np.where(ge0, p0, p1))
    return sig, oms


def mamba2_ssd_bwd_reference_f64(
    dout: np.ndarray,
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B_ssm: np.ndarray,
    C_ssm: np.ndarray,
    *,
    D: np.ndarray | None = None,
    z: np.ndarray | None = None,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: np.ndarray | None = None,
    dfinal_states: np.ndarray | None = None,
) -> dict[str, np.ndarray | None]:
    """Exact unchunked ``float64`` reverse-mode sequential recurrence backward oracle for Mamba-2 SSD.

    Differentiates the exact unchunked sequential recurrence without chunking and is independently
    verified against central finite differences across all 9 inputs and ``dfinal_states``.
    """
    fn = "mamba2_ssd_bwd_reference_f64"
    dout_arr = np.asarray(dout, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    dt_arr = np.asarray(dt, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B_ssm, dtype=np.float64)
    C_arr = np.asarray(C_ssm, dtype=np.float64)

    if x_arr.ndim != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {x_arr.shape}")
    B, T, H, P = x_arr.shape
    if dout_arr.shape != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {dout_arr.shape}")
    if dt_arr.shape != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {dt_arr.shape}")
    if A_arr.shape != (H,):
        raise ValueError(f"{fn}: A must have shape {(H,)}, got {A_arr.shape}")
    if B_arr.ndim != 4 or B_arr.shape[:2] != (B, T) or C_arr.shape != B_arr.shape:
        raise ValueError(f"{fn}: B_ssm/C_ssm shape mismatch: B={B_arr.shape}, C={C_arr.shape}")
    G, N = B_arr.shape[2], B_arr.shape[3]
    if B <= 0 or T <= 0 or H <= 0 or G <= 0 or P <= 0 or N <= 0 or (H % G) != 0:
        raise ValueError(
            f"{fn}: invalid dimensions B={B}, T={T}, H={H}, G={G}, P={P}, N={N} (H % G must be 0)"
        )

    u = dt_arr.copy()
    if dt_bias is not None:
        bias_arr = np.asarray(dt_bias, dtype=np.float64)
        if bias_arr.shape != (H,):
            raise ValueError(f"{fn}: dt_bias must have shape {(H,)}, got {bias_arr.shape}")
        u = u + bias_arr[None, None, :]

    if dt_softplus:
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))
            v = np.where(np.isnan(u), u, v)
    else:
        v = u.copy()

    lo, hi, has_limit = _validate_dt_limit(dt_limit, fn)
    if has_limit:
        dt_eff = np.where(np.isnan(v), v, np.clip(v, lo, hi))
    else:
        dt_eff = v

    if initial_states is None:
        init_arr = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        init_arr = np.asarray(initial_states, dtype=np.float64)
        if init_arr.shape != (B, H, P, N):
            raise ValueError(f"{fn}: initial_states must have shape {(B, H, P, N)}, got {init_arr.shape}")

    if dfinal_states is None:
        dstate = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        dstate = np.asarray(dfinal_states, dtype=np.float64).copy()
        if dstate.shape != (B, H, P, N):
            raise ValueError(f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {dstate.shape}")

    D_arr = None
    if D is not None:
        D_arr = np.asarray(D, dtype=np.float64)
        if D_arr.shape != (H,):
            raise ValueError(f"{fn}: D must have shape {(H,)}, got {D_arr.shape}")

    z_arr = None
    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {z_arr.shape}")

    group_size = H // G
    B_exp = np.repeat(B_arr, group_size, axis=2)  # [B, T, H, N]
    C_exp = np.repeat(C_arr, group_size, axis=2)  # [B, T, H, N]

    # Forward tape: states[t] = state entering step t; states[t+1] = state after step t
    states = np.empty((T + 1, B, H, P, N), dtype=np.float64)
    decays = np.empty((T, B, H), dtype=np.float64)
    y_pre = np.empty((B, T, H, P), dtype=np.float64)
    states[0] = init_arr
    for t in range(T):
        dt_t = dt_eff[:, t, :]
        with np.errstate(over="ignore", invalid="ignore"):
            dec = np.exp(dt_t * A_arr[None, :])
        decays[t] = dec
        dtx = dt_t[:, :, None] * x_arr[:, t, :, :]
        st_next = dec[:, :, None, None] * states[t] + dtx[:, :, :, None] * B_exp[:, t, :, None, :]
        states[t + 1] = st_next
        y_pre[:, t, :, :] = np.einsum("bhpn,bhn->bhp", st_next, C_exp[:, t, :, :])

    if D_arr is not None:
        y_pre = y_pre + x_arr * D_arr[None, None, :, None]

    # Backward through optional SiLU gate
    if z_arr is not None:
        sig_z, oms_z = _sigmoid_f64(z_arr)
        with np.errstate(invalid="ignore"):
            silu_z = np.where(np.isneginf(z_arr), 0.0, z_arr * sig_z)
            z_clamped = np.where(np.isnan(z_arr), z_arr, np.clip(z_arr, -1000.0, 1000.0))
            dsilu_z = sig_z * (1.0 + z_clamped * oms_z)
        dy_pre = dout_arr * silu_z
        dz: np.ndarray | None = dout_arr * y_pre * dsilu_z
    else:
        dy_pre = dout_arr
        dz = None

    # Backward through optional skip D
    if D_arr is not None:
        dD: np.ndarray | None = np.sum(dy_pre * x_arr, axis=(0, 1, 3))
        dx = dy_pre * D_arr[None, None, :, None]
    else:
        dD = None
        dx = np.zeros_like(x_arr)

    # Reverse sequential recurrence
    dB_exp = np.empty((B, T, H, N), dtype=np.float64)
    dC_exp = np.empty((B, T, H, N), dtype=np.float64)
    ddt_eff = np.empty((B, T, H), dtype=np.float64)
    dA = np.zeros((H,), dtype=np.float64)

    for t in range(T - 1, -1, -1):
        dy_t = dy_pre[:, t, :, :]  # [B, H, P]
        st_next = states[t + 1]
        st_prev = states[t]
        dt_t = dt_eff[:, t, :]
        dec = decays[t]

        # y_ssm[t] = einsum("bhpn,bhn->bhp", st_next, C_exp[t])
        dC_exp[:, t, :, :] = np.einsum("bhp,bhpn->bhn", dy_t, st_next)
        dstate = dstate + dy_t[:, :, :, None] * C_exp[:, t, :, None, :]

        # st_next = dec * st_prev + dt_t * x[t] * B_exp[t]
        d_dec_prod = np.sum(dstate * (dec[:, :, None, None] * st_prev), axis=(2, 3))
        dA += np.sum(d_dec_prod * dt_t, axis=0)
        xB_dot = np.einsum("bhpn,bhp,bhn->bh", dstate, x_arr[:, t, :, :], B_exp[:, t, :, :])
        ddt_eff[:, t, :] = d_dec_prod * A_arr[None, :] + xB_dot
        dx[:, t, :, :] += dt_t[:, :, None] * np.einsum("bhpn,bhn->bhp", dstate, B_exp[:, t, :, :])
        dB_exp[:, t, :, :] = dt_t[:, :, None] * np.einsum("bhpn,bhp->bhn", dstate, x_arr[:, t, :, :])
        dstate = dstate * dec[:, :, None, None]

    dinitial_states: np.ndarray | None = dstate if initial_states is not None else None
    dB = dB_exp.reshape(B, T, G, group_size, N).sum(axis=3)
    dC = dC_exp.reshape(B, T, G, group_size, N).sum(axis=3)

    # Backward through dt_limit, dt_softplus, dt_bias
    dv = ddt_eff
    if has_limit:
        in_range = (v >= lo) & (v <= hi)
        dv = np.where(np.isnan(v), v, np.where(in_range, dv, 0.0))
    if dt_softplus:
        sig_u, _ = _sigmoid_f64(u)
        du = dv * sig_u
    else:
        du = dv

    ddt = du
    ddt_bias: np.ndarray | None = np.sum(du, axis=(0, 1)) if dt_bias is not None else None

    return {
        "dx": dx,
        "ddt": ddt,
        "dA": dA,
        "dB": dB,
        "dC": dC,
        "dD": dD,
        "dz": dz,
        "ddt_bias": ddt_bias,
        "dinitial_states": dinitial_states,
    }
