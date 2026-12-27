# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Backward Kernels for Gated DeltaNet & Gated DeltaProduct.

Provides the 7 unified analytic backward chunkwise kernels shared across GDN (``n_h=1, gqa=1,
pad_resets_state=True``) and GDP (``n_h in {1..4}, gqa >= 1, pad_resets_state=False``):
  1. ``make_delta_bwd_du_intra_kernel``        — fused ``M^T @ dO`` and ``Q_tilde^T @ dO``
  2. ``make_delta_bwd_state_recurrence_kernel``— reverse BV=32 FP32 reg-resident adjoint recurrence
  3. ``make_delta_bwd_dm_da_kernel``           — fused scaled ``D^(M)`` and unscaled ``S^(A)``
  4. ``make_delta_bwd_dq_kernel``              — inter + intra ``dq`` + deterministic ``dg_q`` partials
  5. ``make_delta_bwd_dk_kernel``              — ``eta`` / ``dk_state`` / ``dk_neg`` -> ``dk`` + partials
  6. ``make_delta_bwd_dg_dbeta_kernel``        — deterministic partial merge + reverse suffix sum
  7. ``make_delta_bwd_reduce_gqa_kernel``      — 0-bit deterministic GQA head reduction

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

from ._delta_cute import (
    _VALID_CHUNK_SIZES,
    _VALID_DK,
    _VALID_NH,
    _build_sseg_svalid,
    _fill_chunk_doc_flags_tile,
    _load_f32_cc_swz,
    _load_f32_state_tile_swz,
    _load_io_rowmajor_swz,
    _load_io_transposed_swz,
    _make_mma_objs,
    _make_swz_layout,
    _mma_gemm_swz,
    _norm_io_dtype,
    _norm_scalar_dtype,
    _ops,
    _row_dot_reduce_store,
)

# ---------------------------------------------------------------------------
# 1. Backward Kernel 1: Unified bwd_du_intra (M^T @ dO and local dH_out)
# ---------------------------------------------------------------------------


def make_delta_bwd_du_intra_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified Stage-1 backward kernel computing ``dU_corr_intra = M^T @ dO`` and ``dH_out_local = Q_tilde^T @ dO``."""
    fn = "make_delta_bwd_du_intra_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    K_tile = 32 if DK == 32 else 64
    K_iters = DK // K_tile
    V_tile = 32 if DV == 32 else 64
    V_tiles = DV // V_tile
    M_c = C // 32
    N_m = C // 16
    N_v = V_tile // 16
    M_h = K_tile // 32
    s_half_elems = max(C * K_tile, K_tile * C, C * C, V_tile * C)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _bwd_du_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        dout_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        du_corr_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sQsc_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(V_tiles == 2):
            vt = cta & cutlass.Uint32(1)
            bch = cta >> cutlass.Uint32(1)
            v0 = vt << cutlass.Uint32(6)
        else:
            bch = cta
            v0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sqsc_base = op.smem_ptr_u32(sQsc_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            g_v = op.ld_g_f32(g_cs_ptr + (((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)))
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), g_v)

        qk_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        q_base = q_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK * 2))
        k_base = k_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK * 2))

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)

        # Phase 1: K @ Q^T -> M^T (row=j, col=i, j <= i, exp(G[i]-G[j]) * scale) in swizzled sA[C, C]
        sK_p1 = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, K_tile))
        sQ_p1 = cute.make_tensor(sB_ptr, _make_swz_layout(cute, C, K_tile))
        tCrM = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, C)), cutlass.Float32)
        tCrM.fill(0.0)
        tCcM = thr_mma.partition_C(cute.make_identity_tensor((C, C)))

        for kb in cutlass.range_constexpr(K_iters):
            if cutlass.const_expr(kb > 0):
                cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base,
                g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=qk_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
            )
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sb_base,
                g_base=q_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=qk_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sK_p1, sQ_p1, tCrM, C, C, K_tile)

        cute.arch.barrier()
        for mi in cutlass.range_constexpr(M_c):
            j0 = cutlass.Uint32(tCcM[(0, 0), mi, 0][0])
            j1 = cutlass.Uint32(tCcM[(0, 1), mi, 0][0])
            gj0 = op.ld_s_f32(sg_base + (j0 << cutlass.Uint32(2)))
            gj1 = op.ld_s_f32(sg_base + (j1 << cutlass.Uint32(2)))
            sj0 = op.ld_s_s32(sseg_base + (j0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            sj1 = op.ld_s_s32(sseg_base + (j1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            vj0 = (op.ld_s_u32(sval_base + (j0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            vj1 = (op.ld_s_u32(sval_base + (j1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            for nj in cutlass.range_constexpr(N_m):
                i0 = cutlass.Uint32(tCcM[(0, 0), 0, nj][1])
                i1 = i0 + cutlass.Uint32(1)
                gi0 = op.ld_s_f32(sg_base + (i0 << cutlass.Uint32(2)))
                gi1 = op.ld_s_f32(sg_base + (i1 << cutlass.Uint32(2)))
                si0 = op.ld_s_s32(sseg_base + (i0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                si1 = op.ld_s_s32(sseg_base + (i1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                vi0 = (op.ld_s_u32(sval_base + (i0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
                vi1 = (op.ld_s_u32(sval_base + (i1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)

                p00 = j0 <= i0
                p01 = j0 <= i1
                p10 = j1 <= i0
                p11 = j1 <= i1
                if cutlass.const_expr(doc_f):
                    p00 = p00 & vi0 & vj0 & (si0 == sj0)
                    p01 = p01 & vi1 & vj0 & (si1 == sj0)
                    p10 = p10 & vi0 & vj1 & (si0 == sj1)
                    p11 = p11 & vi1 & vj1 & (si1 == sj1)

                m00 = cutlass.select_(p00, tCrM[(0, 0), mi, nj] * (op.safe_exp_f32(gi0 - gj0, p00) * scale_f), cutlass.Float32(0.0))
                m01 = cutlass.select_(p01, tCrM[(1, 0), mi, nj] * (op.safe_exp_f32(gi1 - gj0, p01) * scale_f), cutlass.Float32(0.0))
                m10 = cutlass.select_(p10, tCrM[(0, 1), mi, nj] * (op.safe_exp_f32(gi0 - gj1, p10) * scale_f), cutlass.Float32(0.0))
                m11 = cutlass.select_(p11, tCrM[(1, 1), mi, nj] * (op.safe_exp_f32(gi1 - gj1, p11) * scale_f), cutlass.Float32(0.0))

                op.st_s_b32(sa_base + op.swz_byte_off(j0, i0, C), op.pack_io2(m00, m01, io_norm))
                op.st_s_b32(sa_base + op.swz_byte_off(j1, i0, C), op.pack_io2(m10, m11, io_norm))

        # Phase 2: Load sDO_t[V_tile, C] into sB ONCE, compute dU_corr_intra = sMt @ sDO_t^T
        do_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DV * 2)
        do_base = dout_ptr + (
            ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(DV) + cutlass.Uint64(v0))
            << cutlass.Uint64(1)
        )
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=do_base, g_tstr=do_tstr,
            s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm, nh=nh,
            has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
        )
        cute.arch.barrier()

        sMt = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, C))
        sDO_t = cute.make_tensor(sB_ptr, _make_swz_layout(cute, V_tile, C))
        tCrU = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, V_tile)), cutlass.Float32)
        tCrU.fill(0.0)
        tCcU = thr_mma.partition_C(cute.make_identity_tensor((C, V_tile)))
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sMt, sDO_t, tCrU, C, V_tile, C)

        du_c = du_corr_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * DV * 2)
        du_thr = du_c + (
            cutlass.Uint64(
                cutlass.Uint32(tCcU[(0, 0), 0, 0][0]) * cutlass.Uint32(DV)
                + v0
                + cutlass.Uint32(tCcU[(0, 0), 0, 0][1])
            )
            << cutlass.Uint64(1)
        )
        for mi in cutlass.range_constexpr(M_c):
            for nj in cutlass.range_constexpr(N_v):
                uo0 = (mi * 32 * DV + nj * 16) * 2
                uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                op.st_g_b32_off(du_thr, uo0, op.pack_io2(tCrU[(0, 0), mi, nj], tCrU[(1, 0), mi, nj], io_norm))
                op.st_g_b32_off(du_thr, uo1, op.pack_io2(tCrU[(0, 1), mi, nj], tCrU[(1, 1), mi, nj], io_norm))

        # Phase 3: Reuse sDO_t in sB! For kb in range(K_iters), load sQt[K_tile, C] into sA -> dH_out_local
        if tid < cutlass.Uint32(C):
            g_v = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
            if cutlass.const_expr(doc_f):
                m0 = (op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                qsc = op.safe_exp_f32(g_v, m0) * scale_f
            else:
                qsc = op.safe_exp_f32(g_v) * scale_f
            op.st_s_f32(sqsc_base + (tid << cutlass.Uint32(2)), qsc)

        sQt = cute.make_tensor(sA_ptr, _make_swz_layout(cute, K_tile, C))
        tCrH = cute.make_rmem_tensor(thr_mma.partition_shape_C((K_tile, V_tile)), cutlass.Float32)
        tCcH = thr_mma.partition_C(cute.make_identity_tensor((K_tile, V_tile)))
        dh_c = dh_states_ptr + cutlass.Uint64(bch) * cutlass.Uint64(DK * DV * 4)
        dh_thr = dh_c + (
            cutlass.Uint64(
                cutlass.Uint32(tCcH[(0, 0), 0, 0][0]) * cutlass.Uint32(DV)
                + v0
                + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
            )
            << cutlass.Uint64(2)
        )

        for kb in cutlass.range_constexpr(K_iters):
            cute.arch.barrier()
            _load_io_transposed_swz(
                op, cutlass, tid=tid, s_base=sa_base,
                g_base=q_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=qk_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
                row_scale_base=sqsc_base, j_last_only=True,
            )
            cute.arch.barrier()
            tCrH.fill(0.0)
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sQt, sDO_t, tCrH, K_tile, V_tile, C)
            for mi in cutlass.range_constexpr(M_h):
                for nj in cutlass.range_constexpr(N_v):
                    ho0 = ((kb * K_tile + mi * 32) * DV + nj * 16) * 4
                    ho1 = ((kb * K_tile + mi * 32 + 8) * DV + nj * 16) * 4
                    op.st_g_v2_f32_off(dh_thr, ho0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                    op.st_g_v2_f32_off(dh_thr, ho1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        dout_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        du_corr_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_du_kernel(
            q_ptr, k_ptr, dout_ptr, g_cs_ptr, du_corr_ptr, dh_states_ptr, doc_ptr,
            scale_f, T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 2. Backward Kernel 2: Unified bwd_state_recurrence (Reverse BV=32 FP32 dH)
# ---------------------------------------------------------------------------


def make_delta_bwd_state_recurrence_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified reverse BV=32 FP32 register-resident adjoint state recurrence (GDN + GDP GQA)."""
    fn = "make_delta_bwd_state_recurrence_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    V_tiles = DV // 32
    v_shift = {1: 0, 2: 1, 4: 2}[V_tiles]
    K_tile = 32 if DK == 32 else 64
    K_iters = DK // K_tile
    M_h = DK // 32
    M_u = C // 32

    skt_elems = C * K_tile
    sdh_elems = 32 * K_tile
    swt_elems = DK * C
    sdu_elems = 32 * C
    s_main_elems = max(skt_elems + sdh_elems, swt_elems + sdu_elems)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _bwd_rec_kernel(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        w_mat_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        du_corr_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        dfinal_ptr: cutlass.Uint64,
        dinit_ptr: cutlass.Uint64,
        dg_carry_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sMain_ptr = cute.arch.alloc_smem(ab_dt, s_main_elems, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sGsc_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sWred_ptr = cute.arch.alloc_smem(cutlass.Float32, 4, alignment=16)
        if cutlass.const_expr(doc_f):
            sCfl_ptr = cute.arch.alloc_smem(cutlass.Uint32, 128, alignment=16)
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        if cutlass.const_expr(V_tiles > 1):
            vt = cta & cutlass.Uint32(V_tiles - 1)
            bh = cta >> cutlass.Uint32(v_shift)
            v0 = vt << cutlass.Uint32(5)
        else:
            vt = cutlass.Uint32(0)
            bh = cta
            v0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bh % Hv
        b_idx = bh // Hv
        hk = hv // gqa

        sKt1 = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, C, K_tile))
        sDH = cute.make_tensor(sMain_ptr + skt_elems, _make_swz_layout(cute, 32, K_tile))
        sWt = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, DK, C))
        sDU = cute.make_tensor(sMain_ptr + swt_elems, _make_swz_layout(cute, 32, C))

        skt1_base = op.smem_ptr_u32(sMain_ptr)
        sdh_base = skt1_base + cutlass.Uint32(skt_elems * 2)
        swt_base = skt1_base
        sdu_base = skt1_base + cutlass.Uint32(swt_elems * 2)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sgsc_base = op.smem_ptr_u32(sGsc_ptr)
        swred_base = op.smem_ptr_u32(sWred_ptr)
        scfl_base = op.smem_ptr_u32(sCfl_ptr) if doc_f else cutlass.Uint32(0)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrDH = cute.make_rmem_tensor(thr_mma.partition_shape_C((DK, 32)), cutlass.Float32)
        tCrDH.fill(0.0)
        tCcH = thr_mma.partition_C(cute.make_identity_tensor((DK, 32)))
        tCcU = thr_mma.partition_C(cute.make_identity_tensor((C, 32)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        thr_r0 = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
        thr_c0 = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
        h_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(2)
        u_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(1)

        if dfinal_ptr != cutlass.Uint64(0):
            load_df = cutlass.Boolean(True)
            if cutlass.const_expr(pad_rst):
                doc_b0 = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                load_df = op.ld_g_s32(doc_b0 + (cutlass.Uint64(T - cutlass.Uint32(1)) << cutlass.Uint64(2))) >= cutlass.Int32(0)
            if load_df:
                df_bh = dfinal_ptr + cutlass.Uint64(bh) * cutlass.Uint64(DK * DV * 4) + h_thr_off0
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(2):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        f0, f1 = op.ld_g_v2_f32_off(df_bh, off0)
                        f2, f3 = op.ld_g_v2_f32_off(df_bh, off1)
                        tCrDH[(0, 0), mi, nj] = f0
                        tCrDH[(1, 0), mi, nj] = f1
                        tCrDH[(0, 1), mi, nj] = f2
                        tCrDH[(1, 1), mi, nj] = f3

        ncm1 = nchunks - cutlass.Uint32(1)
        bch_last = (cutlass.Uint64(b_idx) * cutlass.Uint64(nchunks) + cutlass.Uint64(ncm1)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
        h_c = h_states_ptr + bch_last * cutlass.Uint64(DK * DV * 4) + h_thr_off0
        dh_c = dh_states_ptr + bch_last * cutlass.Uint64(DK * DV * 4) + h_thr_off0
        w_c = w_mat_ptr + bch_last * cutlass.Uint64(C * DK * 2)
        du_c = du_corr_ptr + bch_last * cutlass.Uint64(C * DV * 2) + u_thr_off0
        g_c = g_cs_ptr + bch_last * cutlass.Uint64(C * 4)
        cp_c = dg_carry_part_ptr + ((bch_last * cutlass.Uint64(V_tiles) + cutlass.Uint64(vt)) << cutlass.Uint64(2))

        k_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        k_base = k_ptr + (
            (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk))
            * cutlass.Uint64(DK * 2)
        )

        c_rem = nchunks
        while c_rem > cutlass.Uint32(0):
            c_idx = c_rem - cutlass.Uint32(1)
            s0 = c_idx << cutlass.Uint32(q_shift)
            carry_in = cutlass.Boolean(True)
            same_span = cutlass.Boolean(True)
            if cutlass.const_expr(doc_f):
                cloc = c_idx & cutlass.Uint32(127)
                if (c_idx == ncm1) | (cloc == cutlass.Uint32(127)):
                    if c_idx != ncm1:
                        cute.arch.barrier()
                    tbase = c_idx & cutlass.Uint32(0xFFFFFF80)
                    doc_b_cur = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                    _fill_chunk_doc_flags_tile(
                        op, cute, cutlass, tid=tid, scfl_base=scfl_base, c_tile_base=tbase,
                        nchunks=nchunks, doc_b_ptr=doc_b_cur, T=T, S_len=S_len, C=C, nh=nh, pad_resets_state=pad_rst,
                    )
                fl = op.ld_s_u32(scfl_base + (cloc << cutlass.Uint32(2)))
                carry_in = (fl & cutlass.Uint32(1)) != cutlass.Uint32(0)
                same_span = (fl & cutlass.Uint32(2)) != cutlass.Uint32(0)
                _build_sseg_svalid(
                    op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                    doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
                )

            if tid < cutlass.Uint32(C):
                op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_c + (cutlass.Uint64(tid) << cutlass.Uint64(2))))
            cute.arch.barrier()

            glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
            seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
            if tid < cutlass.Uint32(C):
                s_loc = s0 + tid
                inb = s_loc < S_len
                if cutlass.const_expr(doc_f):
                    inb = inb & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                        op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                    )
                g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast - g_j, inb))

            # 1. Deterministic carry dot product <dH_out, H_in> -> dg_carry_part[b, c, hv, vt]
            cdot = cutlass.Float32(0.0)
            if same_span:
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(2):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        f0, f1 = op.ld_g_v2_f32_off(h_c, off0)
                        cdot = op.fma_rn_f32(tCrDH[(0, 0), mi, nj], f0, cdot)
                        cdot = op.fma_rn_f32(tCrDH[(1, 0), mi, nj], f1, cdot)
                        f2, f3 = op.ld_g_v2_f32_off(h_c, off1)
                        cdot = op.fma_rn_f32(tCrDH[(0, 1), mi, nj], f2, cdot)
                        cdot = op.fma_rn_f32(tCrDH[(1, 1), mi, nj], f3, cdot)
            for sh_i in cutlass.range_constexpr(5):
                cdot = cdot + ao.shfl_bfly_mask(cdot, 16 >> sh_i)
            if lane == cutlass.Uint32(0):
                op.st_s_f32(swred_base + (warp_id << cutlass.Uint32(2)), cdot)
            cute.arch.barrier()
            if tid == cutlass.Uint32(0):
                csum = (
                    op.ld_s_f32_off(swred_base, 0)
                    + op.ld_s_f32_off(swred_base, 4)
                    + op.ld_s_f32_off(swred_base, 8)
                    + op.ld_s_f32_off(swred_base, 12)
                )
                dec0 = op.safe_exp_f32(glast, same_span) if doc_f else op.safe_exp_f32(glast)
                csum = cutlass.select_(same_span, csum * dec0, cutlass.Float32(0.0)) if doc_f else csum * dec0
                op.st_g_f32(cp_c, csum)

            # 2. Phase 1: tCrDU = K_tilde @ dH_out
            tCrDU = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, 32)), cutlass.Float32)
            tCrDU.fill(0.0)
            for kb in cutlass.range_constexpr(K_iters):
                if cutlass.const_expr(kb > 0):
                    cute.arch.barrier()
                mi_lo = kb * (K_tile // 32)
                mi_hi = mi_lo + (K_tile // 32)
                for mi in cutlass.range_constexpr(mi_lo, mi_hi):
                    kr0 = cutlass.Uint32(tCcH[(0, 0), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                    kr1 = cutlass.Uint32(tCcH[(0, 1), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                    for nj in cutlass.range_constexpr(2):
                        vc0 = cutlass.Uint32(tCcH[(0, 0), 0, nj][1])
                        vc1 = vc0 + cutlass.Uint32(1)
                        op.st_s_io(sdh_base + op.swz_byte_off(vc0, kr0, K_tile), tCrDH[(0, 0), mi, nj], io_norm)
                        op.st_s_io(sdh_base + op.swz_byte_off(vc1, kr0, K_tile), tCrDH[(1, 0), mi, nj], io_norm)
                        op.st_s_io(sdh_base + op.swz_byte_off(vc0, kr1, K_tile), tCrDH[(0, 1), mi, nj], io_norm)
                        op.st_s_io(sdh_base + op.swz_byte_off(vc1, kr1, K_tile), tCrDH[(1, 1), mi, nj], io_norm)
                _load_io_rowmajor_swz(
                    op, cutlass, tid=tid, s_base=skt1_base,
                    g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                    g_tstr=k_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                    io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
                    row_scale_base=sgsc_base,
                )
                cute.arch.barrier()
                _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sKt1, sDH, tCrDU, C, 32, K_tile)

            # Phase 1 epilogue: du_corr = du_intra + tCrDU -> batch global loads first, then store du_corr & sDU[32, C]
            cute.arch.barrier()
            du_raw0 = []
            du_raw1 = []
            for mi in cutlass.range_constexpr(M_u):
                for nj in cutlass.range_constexpr(2):
                    du_raw0.append(op.ld_g_b32_off(du_c, (mi * 32 * DV + nj * 16) * 2))
                    du_raw1.append(op.ld_g_b32_off(du_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
            for mi in cutlass.range_constexpr(M_u):
                r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                for nj in cutlass.range_constexpr(2):
                    idx_u = mi * 2 + nj
                    vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                    vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                    uo0 = (mi * 32 * DV + nj * 16) * 2
                    uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                    f0, f1 = op.unpack_io2(du_raw0[idx_u], io_norm)
                    pk0 = op.pack_io2(f0 + tCrDU[(0, 0), mi, nj], f1 + tCrDU[(1, 0), mi, nj], io_norm)
                    op.st_g_b32_off(du_c, uo0, pk0)
                    op.st_s_u16_lo_hi(sdu_base + op.swz_byte_off(vc_loc0, r0, C), sdu_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                    f2, f3 = op.unpack_io2(du_raw1[idx_u], io_norm)
                    pk1 = op.pack_io2(f2 + tCrDU[(0, 1), mi, nj], f3 + tCrDU[(1, 1), mi, nj], io_norm)
                    op.st_g_b32_off(du_c, uo1, pk1)
                    op.st_s_u16_lo_hi(sdu_base + op.swz_byte_off(vc_loc0, r1, C), sdu_base + op.swz_byte_off(vc_loc1, r1, C), pk1)

            # 3. Phase 2: Load -W^T into sWt[DK, C], swap dh_states in-place (batched loads -> stores), accumulate -W^T @ dU_corr
            for kb in cutlass.range_constexpr(K_iters):
                _load_io_transposed_swz(
                    op, cutlass, tid=tid,
                    s_base=swt_base + cutlass.Uint32(kb * K_tile * C * 2),
                    g_base=w_c + cutlass.Uint64(kb * K_tile * 2),
                    g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=K_tile,
                    io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DK * 2, negate=True,
                )
            cute.arch.barrier()

            dec = op.safe_exp_f32(glast, same_span) if doc_f else op.safe_exp_f32(glast)
            dh_step = 2 if M_h >= 2 else 1
            for mi_b in cutlass.range_constexpr(0, M_h, dh_step):
                loc_vals = []
                for mi in cutlass.range_constexpr(mi_b, mi_b + dh_step):
                    for nj in cutlass.range_constexpr(2):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        l0, l1 = op.ld_g_v2_f32_off(dh_c, off0)
                        l2, l3 = op.ld_g_v2_f32_off(dh_c, off1)
                        loc_vals.append((l0, l1, l2, l3))
                for mi in cutlass.range_constexpr(mi_b, mi_b + dh_step):
                    for nj in cutlass.range_constexpr(2):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        op.st_g_v2_f32_off(dh_c, off0, tCrDH[(0, 0), mi, nj], tCrDH[(1, 0), mi, nj])
                        op.st_g_v2_f32_off(dh_c, off1, tCrDH[(0, 1), mi, nj], tCrDH[(1, 1), mi, nj])
                for mi in cutlass.range_constexpr(mi_b, mi_b + dh_step):
                    for nj in cutlass.range_constexpr(2):
                        loc0, loc1, loc2, loc3 = loc_vals[(mi - mi_b) * 2 + nj]
                        if cutlass.const_expr(doc_f):
                            tCrDH[(0, 0), mi, nj] = cutlass.select_(same_span, tCrDH[(0, 0), mi, nj] * dec, cutlass.Float32(0.0)) + loc0
                            tCrDH[(1, 0), mi, nj] = cutlass.select_(same_span, tCrDH[(1, 0), mi, nj] * dec, cutlass.Float32(0.0)) + loc1
                            tCrDH[(0, 1), mi, nj] = cutlass.select_(same_span, tCrDH[(0, 1), mi, nj] * dec, cutlass.Float32(0.0)) + loc2
                            tCrDH[(1, 1), mi, nj] = cutlass.select_(same_span, tCrDH[(1, 1), mi, nj] * dec, cutlass.Float32(0.0)) + loc3
                        else:
                            tCrDH[(0, 0), mi, nj] = op.fma_rn_f32(tCrDH[(0, 0), mi, nj], dec, loc0)
                            tCrDH[(1, 0), mi, nj] = op.fma_rn_f32(tCrDH[(1, 0), mi, nj], dec, loc1)
                            tCrDH[(0, 1), mi, nj] = op.fma_rn_f32(tCrDH[(0, 1), mi, nj], dec, loc2)
                            tCrDH[(1, 1), mi, nj] = op.fma_rn_f32(tCrDH[(1, 1), mi, nj], dec, loc3)

            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sWt, sDU, tCrDH, DK, 32, C)

            if cutlass.const_expr(doc_f):
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(2):
                        tCrDH[(0, 0), mi, nj] = cutlass.select_(carry_in, tCrDH[(0, 0), mi, nj], cutlass.Float32(0.0))
                        tCrDH[(1, 0), mi, nj] = cutlass.select_(carry_in, tCrDH[(1, 0), mi, nj], cutlass.Float32(0.0))
                        tCrDH[(0, 1), mi, nj] = cutlass.select_(carry_in, tCrDH[(0, 1), mi, nj], cutlass.Float32(0.0))
                        tCrDH[(1, 1), mi, nj] = cutlass.select_(carry_in, tCrDH[(1, 1), mi, nj], cutlass.Float32(0.0))

            h_c = h_c - cutlass.Uint64(Hv) * cutlass.Uint64(DK * DV * 4)
            dh_c = dh_c - cutlass.Uint64(Hv) * cutlass.Uint64(DK * DV * 4)
            w_c = w_c - cutlass.Uint64(Hv) * cutlass.Uint64(C * DK * 2)
            du_c = du_c - cutlass.Uint64(Hv) * cutlass.Uint64(C * DV * 2)
            g_c = g_c - cutlass.Uint64(Hv) * cutlass.Uint64(C * 4)
            cp_c = cp_c - cutlass.Uint64(Hv) * cutlass.Uint64(V_tiles * 4)
            c_rem = c_rem - cutlass.Uint32(1)

        if dinit_ptr != cutlass.Uint64(0):
            r_di = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
            c_di = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
            di_bh = (
                dinit_ptr
                + cutlass.Uint64(bh) * cutlass.Uint64(DK * DV * 4)
                + (cutlass.Uint64(r_di * cutlass.Uint32(DV) + c_di) << cutlass.Uint64(2))
            )
            for mi in cutlass.range_constexpr(M_h):
                for nj in cutlass.range_constexpr(2):
                    off0 = (mi * 32 * DV + nj * 16) * 4
                    off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                    op.st_g_v2_f32_off(di_bh, off0, tCrDH[(0, 0), mi, nj], tCrDH[(1, 0), mi, nj])
                    op.st_g_v2_f32_off(di_bh, off1, tCrDH[(0, 1), mi, nj], tCrDH[(1, 1), mi, nj])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        w_mat_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        du_corr_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        dfinal_ptr: cutlass.Uint64,
        dinit_ptr: cutlass.Uint64,
        dg_carry_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_rec_kernel(
            k_ptr, g_cs_ptr, w_mat_ptr, h_states_ptr, du_corr_ptr, dh_states_ptr,
            dfinal_ptr, dinit_ptr, dg_carry_part_ptr, doc_ptr, T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), min_blocks_per_mp=(3 if DK == 128 else 4), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 3. Backward Kernel 3: Unified bwd_dm_da (Fused D^(M) and S^(A))
# ---------------------------------------------------------------------------


def make_delta_bwd_dm_da_kernel(
    chunk_size: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified fused ``D^(M)`` and ``S^(A)`` backward matrix kernel (reusing ``U_corr`` in SMEM)."""
    fn = "make_delta_bwd_dm_da_kernel"
    C = int(chunk_size)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    V_tile = 32 if DV == 32 else 64
    V_iters = DV // V_tile
    M_rep = C // 32
    N_rep = C // 16

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _bwd_dmda_kernel(
        dout_ptr: cutlass.Uint64,
        r_bar_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        sa_mat_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, C * V_tile, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, C * V_tile, alignment=128)
        sA = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, V_tile))
        sB = cute.make_tensor(sB_ptr, _make_swz_layout(cute, C, V_tile))
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bch = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            g_v = op.ld_g_f32(g_cs_ptr + (((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)))
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), g_v)

        do_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DV * 2)
        do_base = dout_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(DV * 2))
        r_base = r_bar_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * DV * 2)
        u_base = u_corr_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * DV * 2)

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrDM = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, C)), cutlass.Float32)
        tCrSA = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, C)), cutlass.Float32)
        tCrDM.fill(0.0)
        tCrSA.fill(0.0)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((C, C)))

        for vb in cutlass.range_constexpr(V_iters):
            if cutlass.const_expr(vb > 0):
                cute.arch.barrier()
            v_off = cutlass.Uint64(vb * V_tile * 2)
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=u_base + v_off, g_tstr=cutlass.Uint64(0),
                s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DV * 2,
            )
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base, g_base=do_base + v_off, g_tstr=do_tstr,
                s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm, nh=nh,
                has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA, sB, tCrDM, C, C, V_tile)
            cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base, g_base=r_base + v_off, g_tstr=cutlass.Uint64(0),
                s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DV * 2,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA, sB, tCrSA, C, C, V_tile)

        mat_off = cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)
        dm_out = dm_mat_ptr + mat_off
        sa_out = sa_mat_ptr + mat_off

        for mi in cutlass.range_constexpr(M_rep):
            i0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            i1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            gi0 = op.ld_s_f32(sg_base + (i0 << cutlass.Uint32(2)))
            gi1 = op.ld_s_f32(sg_base + (i1 << cutlass.Uint32(2)))
            si0 = op.ld_s_s32(sseg_base + (i0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            si1 = op.ld_s_s32(sseg_base + (i1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            vi0 = (op.ld_s_u32(sval_base + (i0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            vi1 = (op.ld_s_u32(sval_base + (i1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            for nj in cutlass.range_constexpr(N_rep):
                j0 = cutlass.Uint32(tCcC[(0, 0), 0, nj][1])
                j1 = j0 + cutlass.Uint32(1)
                gj0 = op.ld_s_f32(sg_base + (j0 << cutlass.Uint32(2)))
                gj1 = op.ld_s_f32(sg_base + (j1 << cutlass.Uint32(2)))
                sj0 = op.ld_s_s32(sseg_base + (j0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                sj1 = op.ld_s_s32(sseg_base + (j1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                vj0 = (op.ld_s_u32(sval_base + (j0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
                vj1 = (op.ld_s_u32(sval_base + (j1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)

                ge00 = i0 >= j0
                ge01 = i0 >= j1
                ge10 = i1 >= j0
                ge11 = i1 >= j1
                gt00 = i0 > j0
                gt01 = i0 > j1
                gt10 = i1 > j0
                gt11 = i1 > j1
                if cutlass.const_expr(doc_f):
                    ge00 = ge00 & vi0 & vj0 & (si0 == sj0)
                    ge01 = ge01 & vi0 & vj1 & (si0 == sj1)
                    ge10 = ge10 & vi1 & vj0 & (si1 == sj0)
                    ge11 = ge11 & vi1 & vj1 & (si1 == sj1)
                    gt00 = gt00 & ge00
                    gt01 = gt01 & ge01
                    gt10 = gt10 & ge10
                    gt11 = gt11 & ge11

                ex00 = op.safe_exp_f32(gi0 - gj0, ge00)
                ex01 = op.safe_exp_f32(gi0 - gj1, ge01)
                ex10 = op.safe_exp_f32(gi1 - gj0, ge10)
                ex11 = op.safe_exp_f32(gi1 - gj1, ge11)

                d00 = cutlass.select_(ge00, tCrDM[(0, 0), mi, nj] * (ex00 * scale_f), cutlass.Float32(0.0))
                d01 = cutlass.select_(ge01, tCrDM[(1, 0), mi, nj] * (ex01 * scale_f), cutlass.Float32(0.0))
                d10 = cutlass.select_(ge10, tCrDM[(0, 1), mi, nj] * (ex10 * scale_f), cutlass.Float32(0.0))
                d11 = cutlass.select_(ge11, tCrDM[(1, 1), mi, nj] * (ex11 * scale_f), cutlass.Float32(0.0))

                a00 = cutlass.select_(gt00, cutlass.Float32(0.0) - tCrSA[(0, 0), mi, nj] * ex00, cutlass.Float32(0.0))
                a01 = cutlass.select_(gt01, cutlass.Float32(0.0) - tCrSA[(1, 0), mi, nj] * ex01, cutlass.Float32(0.0))
                a10 = cutlass.select_(gt10, cutlass.Float32(0.0) - tCrSA[(0, 1), mi, nj] * ex10, cutlass.Float32(0.0))
                a11 = cutlass.select_(gt11, cutlass.Float32(0.0) - tCrSA[(1, 1), mi, nj] * ex11, cutlass.Float32(0.0))

                o0 = cutlass.Uint64((i0 << cutlass.Uint32(q_shift)) + j0) << cutlass.Uint64(2)
                o1 = cutlass.Uint64((i1 << cutlass.Uint32(q_shift)) + j0) << cutlass.Uint64(2)
                op.st_g_v2_f32(dm_out + o0, d00, d01)
                op.st_g_v2_f32(dm_out + o1, d10, d11)
                op.st_g_v2_f32(sa_out + o0, a00, a01)
                op.st_g_v2_f32(sa_out + o1, a10, a11)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        dout_ptr: cutlass.Uint64,
        r_bar_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        sa_mat_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_dmda_kernel(
            dout_ptr, r_bar_ptr, u_corr_ptr, g_cs_ptr, dm_mat_ptr, sa_mat_ptr, doc_ptr,
            scale_f, T, Hv, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 4. Backward Kernel 4: Unified bwd_dq (dq + deterministic dg_q partials)
# ---------------------------------------------------------------------------


def make_delta_bwd_dq_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified ``dq`` + deterministic ``dg_q_part`` backward kernel (GDN + GDP GQA)."""
    fn = "make_delta_bwd_dq_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    K_tile = 32 if DK == 32 else 64
    K_tiles = DK // K_tile
    V_tile = 32 if DV == 32 else 64
    V_iters = DV // V_tile
    M_rep = C // 32
    N_rep = K_tile // 16
    s_half_elems = max(C * V_tile, K_tile * V_tile, C * C, K_tile * C)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _bwd_dq_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        dout_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        dq_ptr: cutlass.Uint64,
        dg_q_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sRed_ptr = cute.arch.alloc_smem(cutlass.Float32, C * 2, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(K_tiles == 2):
            kt = cta & cutlass.Uint32(1)
            bch = cta >> cutlass.Uint32(1)
            k0 = kt << cutlass.Uint32(6)
        else:
            kt = cutlass.Uint32(0)
            bch = cta
            k0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sred_base = op.smem_ptr_u32(sRed_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            g_v = op.ld_g_f32(g_cs_ptr + (((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)))
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), g_v)

        do_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DV * 2)
        do_base = dout_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(DV * 2))
        qk_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        q_base = q_ptr + (((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK) + cutlass.Uint64(k0)) << cutlass.Uint64(1))
        k_base = k_ptr + (((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK) + cutlass.Uint64(k0)) << cutlass.Uint64(1))
        h_base = h_states_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(DK * DV) + cutlass.Uint64(k0) * cutlass.Uint64(DV)) << cutlass.Uint64(2))

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, K_tile)), cutlass.Float32)
        tCrC.fill(0.0)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((C, K_tile)))

        # Phase 1: dO @ H_in^T -> scale by m_0(row) * scale * exp(G[row])
        sDO_p1 = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, V_tile))
        sH_p1 = cute.make_tensor(sB_ptr, _make_swz_layout(cute, K_tile, V_tile))
        for vb in cutlass.range_constexpr(V_iters):
            if cutlass.const_expr(vb > 0):
                cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base, g_base=do_base + cutlass.Uint64(vb * V_tile * 2),
                g_tstr=do_tstr, s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm, nh=nh,
                has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
            )
            _load_f32_state_tile_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=h_base + cutlass.Uint64(vb * V_tile * 4),
                rows=K_tile, cols=V_tile, g_row_stride_elems=DV, io_norm=io_norm, transpose=False,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sDO_p1, sH_p1, tCrC, C, K_tile, V_tile)

        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            g0 = op.ld_s_f32(sg_base + (r0 << cutlass.Uint32(2)))
            g1 = op.ld_s_f32(sg_base + (r1 << cutlass.Uint32(2)))
            if cutlass.const_expr(doc_f):
                v0 = (op.ld_s_s32(sseg_base + (r0 << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                v1 = (op.ld_s_s32(sseg_base + (r1 << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                sc0 = op.safe_exp_f32(g0, v0) * scale_f
                sc1 = op.safe_exp_f32(g1, v1) * scale_f
            else:
                v0 = cutlass.Boolean(True)
                v1 = cutlass.Boolean(True)
                sc0 = op.safe_exp_f32(g0) * scale_f
                sc1 = op.safe_exp_f32(g1) * scale_f
            for nj in cutlass.range_constexpr(N_rep):
                tCrC[(0, 0), mi, nj] = cutlass.select_(v0, tCrC[(0, 0), mi, nj] * sc0, cutlass.Float32(0.0)) if doc_f else tCrC[(0, 0), mi, nj] * sc0
                tCrC[(1, 0), mi, nj] = cutlass.select_(v0, tCrC[(1, 0), mi, nj] * sc0, cutlass.Float32(0.0)) if doc_f else tCrC[(1, 0), mi, nj] * sc0
                tCrC[(0, 1), mi, nj] = cutlass.select_(v1, tCrC[(0, 1), mi, nj] * sc1, cutlass.Float32(0.0)) if doc_f else tCrC[(0, 1), mi, nj] * sc1
                tCrC[(1, 1), mi, nj] = cutlass.select_(v1, tCrC[(1, 1), mi, nj] * sc1, cutlass.Float32(0.0)) if doc_f else tCrC[(1, 1), mi, nj] * sc1

        # Phase 2: + D^(M) @ K
        cute.arch.barrier()
        dm_c = dm_mat_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)
        _load_f32_cc_swz(op, cutlass, tid=tid, s_base=sa_base, g_base=dm_c, C=C, io_norm=io_norm, transpose=False)
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=k_base, g_tstr=qk_tstr,
            s0=s0, S_len=S_len, C=C, cols=K_tile, io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
        )
        cute.arch.barrier()

        sDM = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, C))
        sKt = cute.make_tensor(sB_ptr, _make_swz_layout(cute, K_tile, C))
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sDM, sKt, tCrC, C, K_tile, C)

        # Epilogue: store dq_exp[b, t, hv, k0 + col] (only at j == nh - 1) & compute dg_q_part = <dq, q>
        c_base = cutlass.Uint32(tCcC[(0, 0), 0, 0][1])
        dq_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DK * 2)
        dq_base = dq_ptr + (
            (
                (cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                * cutlass.Uint64(DK)
                + cutlass.Uint64(k0 + c_base)
            )
            << cutlass.Uint64(1)
        )
        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            sr0 = s0 + r0
            sr1 = s0 + r1
            t0_o, j0_o = op.divmod_nh(sr0, nh)
            t1_o, j1_o = op.divmod_nh(sr1, nh)
            p0 = (sr0 < S_len) & (j0_o == cutlass.Uint32(nh - 1))
            p1 = (sr1 < S_len) & (j1_o == cutlass.Uint32(nh - 1))
            v0_ok = (op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            v1_ok = (op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            g0 = dq_base + cutlass.Uint64(t0_o) * dq_tstr
            g1 = dq_base + cutlass.Uint64(t1_o) * dq_tstr
            for nj in cutlass.range_constexpr(N_rep):
                if p0:
                    pk0 = op.pack_io2(tCrC[(0, 0), mi, nj], tCrC[(1, 0), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk0 = cutlass.select_(v0_ok, pk0, cutlass.Uint32(0))
                    op.st_g_b32_off(g0, nj * 32, pk0)
                if p1:
                    pk1 = op.pack_io2(tCrC[(0, 1), mi, nj], tCrC[(1, 1), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk1 = cutlass.select_(v1_ok, pk1, cutlass.Uint32(0))
                    op.st_g_b32_off(g1, nj * 32, pk1)

        _row_dot_reduce_store(
            op, ao, cute, cutlass, tid=tid, tCrC=tCrC, tCcC=tCcC, C=C, N_tile=K_tile,
            sred_base=sred_base, part_ptr=dg_q_part_ptr, bch_idx=bch, tile_idx=kt, n_tiles=K_tiles,
            vec_mode="global_io", io_norm=io_norm, s0=s0, S_len=S_len, nh=nh,
            has_doc_id=doc_f, sval_base=sval_base, g_vec_base=q_base, g_vec_tstr=qk_tstr, j_last_only=True,
        )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        dout_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        dq_ptr: cutlass.Uint64,
        dg_q_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_dq_kernel(
            q_ptr, k_ptr, dout_ptr, g_cs_ptr, h_states_ptr, dm_mat_ptr, dq_ptr, dg_q_part_ptr, doc_ptr,
            scale_f, T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 5. Backward Kernel 5: Unified bwd_dk (dk + dbeta_k / dg_kstate / dg_kneg)
# ---------------------------------------------------------------------------


def make_delta_bwd_dk_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified ``dk`` + deterministic ``dbeta_k`` / ``dg_kstate`` / ``dg_kneg`` backward kernel."""
    fn = "make_delta_bwd_dk_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    K_tile = 32 if DK == 32 else 64
    K_tiles = DK // K_tile
    V_tile = 32 if DV == 32 else 64
    V_iters = DV // V_tile
    M_rep = C // 32
    N_rep = K_tile // 16
    s_half_elems = max(C * V_tile, K_tile * V_tile, C * C, K_tile * C)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _bwd_dk_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        r_bar_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        sa_mat_ptr: cutlass.Uint64,
        dk_ptr: cutlass.Uint64,
        dbeta_k_part_ptr: cutlass.Uint64,
        dg_kstate_part_ptr: cutlass.Uint64,
        dg_kneg_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sTot_ptr = cute.arch.alloc_smem(cutlass.Float32, C * K_tile, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sBeta_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sRed_ptr = cute.arch.alloc_smem(cutlass.Float32, C * 2, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(K_tiles == 2):
            kt = cta & cutlass.Uint32(1)
            bch = cta >> cutlass.Uint32(1)
            k0 = kt << cutlass.Uint32(6)
        else:
            kt = cutlass.Uint32(0)
            bch = cta
            k0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sbeta_base = op.smem_ptr_u32(sBeta_ptr)
        sred_base = op.smem_ptr_u32(sRed_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            off_gb = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_cs_ptr + off_gb))
            op.st_s_f32(sbeta_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(beta_eff_ptr + off_gb))

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrCur = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, K_tile)), cutlass.Float32)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((C, K_tile)))

        sA_v = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, V_tile))
        sB_v = cute.make_tensor(sB_ptr, _make_swz_layout(cute, K_tile, V_tile))
        sA_c = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, C))
        sB_c = cute.make_tensor(sB_ptr, _make_swz_layout(cute, K_tile, C))

        # Stage 1a: tCrCur = (-R_bar) @ H_in^T, scaled by m_0(row) * exp(G[row])
        tCrCur.fill(0.0)
        r_base = r_bar_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * DV * 2)
        h_base = h_states_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(DK * DV) + cutlass.Uint64(k0) * cutlass.Uint64(DV)) << cutlass.Uint64(2))
        for vb in cutlass.range_constexpr(V_iters):
            if cutlass.const_expr(vb > 0):
                cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base, g_base=r_base + cutlass.Uint64(vb * V_tile * 2),
                g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=V_tile,
                io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DV * 2, negate=True,
            )
            _load_f32_state_tile_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=h_base + cutlass.Uint64(vb * V_tile * 4),
                rows=K_tile, cols=V_tile, g_row_stride_elems=DV, io_norm=io_norm, transpose=False,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA_v, sB_v, tCrCur, C, K_tile, V_tile)

        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            g0 = op.ld_s_f32(sg_base + (r0 << cutlass.Uint32(2)))
            g1 = op.ld_s_f32(sg_base + (r1 << cutlass.Uint32(2)))
            if cutlass.const_expr(doc_f):
                v0 = (op.ld_s_s32(sseg_base + (r0 << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                v1 = (op.ld_s_s32(sseg_base + (r1 << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                sc0 = op.safe_exp_f32(g0, v0)
                sc1 = op.safe_exp_f32(g1, v1)
            else:
                v0 = cutlass.Boolean(True)
                v1 = cutlass.Boolean(True)
                sc0 = op.safe_exp_f32(g0)
                sc1 = op.safe_exp_f32(g1)
            for nj in cutlass.range_constexpr(N_rep):
                tCrCur[(0, 0), mi, nj] = cutlass.select_(v0, tCrCur[(0, 0), mi, nj] * sc0, cutlass.Float32(0.0)) if doc_f else tCrCur[(0, 0), mi, nj] * sc0
                tCrCur[(1, 0), mi, nj] = cutlass.select_(v0, tCrCur[(1, 0), mi, nj] * sc0, cutlass.Float32(0.0)) if doc_f else tCrCur[(1, 0), mi, nj] * sc0
                tCrCur[(0, 1), mi, nj] = cutlass.select_(v1, tCrCur[(0, 1), mi, nj] * sc1, cutlass.Float32(0.0)) if doc_f else tCrCur[(0, 1), mi, nj] * sc1
                tCrCur[(1, 1), mi, nj] = cutlass.select_(v1, tCrCur[(1, 1), mi, nj] * sc1, cutlass.Float32(0.0)) if doc_f else tCrCur[(1, 1), mi, nj] * sc1

        # Stage 1b: tCrCur += S^(A) @ K -> eta; dbeta_k_part = <eta, K>; stash beta_eff * eta in sTot
        qk_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        k_base = k_ptr + (((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK) + cutlass.Uint64(k0)) << cutlass.Uint64(1))
        mat_off = cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)
        cute.arch.barrier()
        _load_f32_cc_swz(op, cutlass, tid=tid, s_base=sa_base, g_base=sa_mat_ptr + mat_off, C=C, io_norm=io_norm, transpose=False)
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=k_base, g_tstr=qk_tstr,
            s0=s0, S_len=S_len, C=C, cols=K_tile, io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
        )
        cute.arch.barrier()
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA_c, sB_c, tCrCur, C, K_tile, C)

        _row_dot_reduce_store(
            op, ao, cute, cutlass, tid=tid, tCrC=tCrCur, tCcC=tCcC, C=C, N_tile=K_tile,
            sred_base=sred_base, part_ptr=dbeta_k_part_ptr, bch_idx=bch, tile_idx=kt, n_tiles=K_tiles,
            vec_mode="smem_transposed", io_norm=io_norm, svec_base=sb_base, svec_k_dim=C,
        )

        stot_tid = op.smem_ptr_u32(sTot_ptr) + (tid << cutlass.Uint32(2))
        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            b0 = op.ld_s_f32(sbeta_base + (r0 << cutlass.Uint32(2)))
            b1 = op.ld_s_f32(sbeta_base + (r1 << cutlass.Uint32(2)))
            for nj in cutlass.range_constexpr(N_rep):
                slot = (mi * N_rep + nj) * 4
                op.st_s_f32_off(stot_tid, (slot + 0) * 512, tCrCur[(0, 0), mi, nj] * b0)
                op.st_s_f32_off(stot_tid, (slot + 1) * 512, tCrCur[(1, 0), mi, nj] * b0)
                op.st_s_f32_off(stot_tid, (slot + 2) * 512, tCrCur[(0, 1), mi, nj] * b1)
                op.st_s_f32_off(stot_tid, (slot + 3) * 512, tCrCur[(1, 1), mi, nj] * b1)

        # Stage 2: tCrCur = m_end(row) * exp(G[C-1] - G[row]) * (U_corr @ dH_out^T) -> dg_kstate_part
        tCrCur.fill(0.0)
        u_base = u_corr_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * DV * 2)
        dh_base = dh_states_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(DK * DV) + cutlass.Uint64(k0) * cutlass.Uint64(DV)) << cutlass.Uint64(2))
        for vb in cutlass.range_constexpr(V_iters):
            cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base, g_base=u_base + cutlass.Uint64(vb * V_tile * 2),
                g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=V_tile,
                io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DV * 2,
            )
            _load_f32_state_tile_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=dh_base + cutlass.Uint64(vb * V_tile * 4),
                rows=K_tile, cols=V_tile, g_row_stride_elems=DV, io_norm=io_norm, transpose=False,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA_v, sB_v, tCrCur, C, K_tile, V_tile)

        glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
        seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            p0 = (s0 + r0) < S_len
            p1 = (s0 + r1) < S_len
            if cutlass.const_expr(doc_f):
                p0 = p0 & (op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                    op.ld_s_s32(sseg_base + (r0 << cutlass.Uint32(2))) == seg_end
                )
                p1 = p1 & (op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                    op.ld_s_s32(sseg_base + (r1 << cutlass.Uint32(2))) == seg_end
                )
            sc0 = op.safe_exp_f32(glast - op.ld_s_f32(sg_base + (r0 << cutlass.Uint32(2))), p0)
            sc1 = op.safe_exp_f32(glast - op.ld_s_f32(sg_base + (r1 << cutlass.Uint32(2))), p1)
            for nj in cutlass.range_constexpr(N_rep):
                tCrCur[(0, 0), mi, nj] = cutlass.select_(p0, tCrCur[(0, 0), mi, nj] * sc0, cutlass.Float32(0.0))
                tCrCur[(1, 0), mi, nj] = cutlass.select_(p0, tCrCur[(1, 0), mi, nj] * sc0, cutlass.Float32(0.0))
                tCrCur[(0, 1), mi, nj] = cutlass.select_(p1, tCrCur[(0, 1), mi, nj] * sc1, cutlass.Float32(0.0))
                tCrCur[(1, 1), mi, nj] = cutlass.select_(p1, tCrCur[(1, 1), mi, nj] * sc1, cutlass.Float32(0.0))

        cute.arch.barrier()
        _row_dot_reduce_store(
            op, ao, cute, cutlass, tid=tid, tCrC=tCrCur, tCcC=tCcC, C=C, N_tile=K_tile,
            sred_base=sred_base, part_ptr=dg_kstate_part_ptr, bch_idx=bch, tile_idx=kt, n_tiles=K_tiles,
            vec_mode="global_io", io_norm=io_norm, s0=s0, S_len=S_len, nh=nh,
            has_doc_id=doc_f, sval_base=sval_base, g_vec_base=k_base, g_vec_tstr=qk_tstr,
        )

        # Stage 3a: tCrCur += (D^(M))^T @ Q
        q_base = q_ptr + (((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK) + cutlass.Uint64(k0)) << cutlass.Uint64(1))
        cute.arch.barrier()
        _load_f32_cc_swz(op, cutlass, tid=tid, s_base=sa_base, g_base=dm_mat_ptr + mat_off, C=C, io_norm=io_norm, transpose=True)
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=q_base, g_tstr=qk_tstr,
            s0=s0, S_len=S_len, C=C, cols=K_tile, io_norm=io_norm, nh=nh,
            has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
        )
        cute.arch.barrier()
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA_c, sB_c, tCrCur, C, K_tile, C)

        # Stage 3b: tCrCur += (D^(A))^T @ K (D^(A)[i, j] = beta[i] * S^(A)[i, j]) -> dg_kneg_part = <tCrCur, K>
        cute.arch.barrier()
        _load_f32_cc_swz(
            op, cutlass, tid=tid, s_base=sa_base, g_base=sa_mat_ptr + mat_off, C=C,
            io_norm=io_norm, transpose=True, row_scale_base=sbeta_base,
        )
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=k_base, g_tstr=qk_tstr,
            s0=s0, S_len=S_len, C=C, cols=K_tile, io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
        )
        cute.arch.barrier()
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA_c, sB_c, tCrCur, C, K_tile, C)

        _row_dot_reduce_store(
            op, ao, cute, cutlass, tid=tid, tCrC=tCrCur, tCcC=tCcC, C=C, N_tile=K_tile,
            sred_base=sred_base, part_ptr=dg_kneg_part_ptr, bch_idx=bch, tile_idx=kt, n_tiles=K_tiles,
            vec_mode="smem_transposed", io_norm=io_norm, svec_base=sb_base, svec_k_dim=C,
        )

        # Final epilogue: store dk = sTot + tCrCur -> dk_exp[b, s, hv, k0 + col]
        c_base = cutlass.Uint32(tCcC[(0, 0), 0, 0][1])
        dk_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DK * 2)
        dk_base = dk_ptr + (
            (
                (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                * cutlass.Uint64(DK)
                + cutlass.Uint64(k0 + c_base)
            )
            << cutlass.Uint64(1)
        )
        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            sr0 = s0 + r0
            sr1 = s0 + r1
            p0 = sr0 < S_len
            p1 = sr1 < S_len
            v0_ok = (op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            v1_ok = (op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            g0 = dk_base + cutlass.Uint64(sr0) * dk_tstr
            g1 = dk_base + cutlass.Uint64(sr1) * dk_tstr
            for nj in cutlass.range_constexpr(N_rep):
                slot = (mi * N_rep + nj) * 4
                if p0:
                    tot00 = op.ld_s_f32_off(stot_tid, (slot + 0) * 512)
                    tot10 = op.ld_s_f32_off(stot_tid, (slot + 1) * 512)
                    pk0 = op.pack_io2(tot00 + tCrCur[(0, 0), mi, nj], tot10 + tCrCur[(1, 0), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk0 = cutlass.select_(v0_ok, pk0, cutlass.Uint32(0))
                    op.st_g_b32_off(g0, nj * 32, pk0)
                if p1:
                    tot01 = op.ld_s_f32_off(stot_tid, (slot + 2) * 512)
                    tot11 = op.ld_s_f32_off(stot_tid, (slot + 3) * 512)
                    pk1 = op.pack_io2(tot01 + tCrCur[(0, 1), mi, nj], tot11 + tCrCur[(1, 1), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk1 = cutlass.select_(v1_ok, pk1, cutlass.Uint32(0))
                    op.st_g_b32_off(g1, nj * 32, pk1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        r_bar_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        dh_states_ptr: cutlass.Uint64,
        dm_mat_ptr: cutlass.Uint64,
        sa_mat_ptr: cutlass.Uint64,
        dk_ptr: cutlass.Uint64,
        dbeta_k_part_ptr: cutlass.Uint64,
        dg_kstate_part_ptr: cutlass.Uint64,
        dg_kneg_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_dk_kernel(
            q_ptr, k_ptr, g_cs_ptr, beta_eff_ptr, u_corr_ptr, r_bar_ptr, h_states_ptr, dh_states_ptr,
            dm_mat_ptr, sa_mat_ptr, dk_ptr, dbeta_k_part_ptr, dg_kstate_part_ptr, dg_kneg_part_ptr,
            doc_ptr, T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 6. Backward Kernel 6: Unified bwd_dg_dbeta (Deterministic Merge + Suffix Sum)
# ---------------------------------------------------------------------------


def make_delta_bwd_dg_dbeta_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    g_dtype: str = "float32",
    beta_dtype: str = "float32",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified deterministic partial-merge + segment-local inclusive suffix sum for ``dg`` and ``dbeta``."""
    fn = "make_delta_bwd_dg_dbeta_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    g_norm = _norm_scalar_dtype(g_dtype, "g_dtype", fn)
    b_norm = _norm_scalar_dtype(beta_dtype, "beta_dtype", fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    k_tiles = max(1, DK // 64)
    v_tiles = max(1, DV // 64)
    sv_tiles = DV // 32
    g_sh = 2 if g_norm == "float32" else 1
    b_sh = 2 if b_norm == "float32" else 1

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _bwd_dg_dbeta_kernel(
        beta_eff_ptr: cutlass.Uint64,
        dg_q_part_ptr: cutlass.Uint64,
        dbeta_u_part_ptr: cutlass.Uint64,
        dbeta_k_part_ptr: cutlass.Uint64,
        dg_kneg_part_ptr: cutlass.Uint64,
        dg_kstate_part_ptr: cutlass.Uint64,
        dg_carry_part_ptr: cutlass.Uint64,
        dg_ptr: cutlass.Uint64,
        dbeta_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        smem = SmemAllocator()
        if cutlass.const_expr(C == 64):
            s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2,)), 16)
            if cutlass.const_expr(doc_f):
                s_seg = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3,)), 16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        idx = cutlass.Uint32(bid_x)
        l_idx = cutlass.Uint32(tid_x)
        lane = l_idx & cutlass.Uint32(31)

        S_len = T * cutlass.Uint32(nh)
        hv = idx % Hv
        bc = idx // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        s0 = c_idx << cutlass.Uint32(q_shift)
        s_loc = s0 + l_idx
        t_loc, j_loc = op.divmod_nh(s_loc, nh)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        seg_id = cutlass.Int32(0)
        valid_f = s_loc < S_len
        reset_u = cutlass.Uint32(0)
        doc_cur = cutlass.Int32(0)

        if cutlass.const_expr(doc_f):
            if cutlass.const_expr(pad_rst):
                # GDN semantics (nh == 1)
                t_clamped = cutlass.select_(s_loc < T, s_loc, T - cutlass.Uint32(1))
                doc_cur = op.ld_g_s32(doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_clamped)) << cutlass.Uint64(2)))
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b, doc_cur)
                    cute.arch.barrier()
                doc_prev = op.shfl_up_s32(doc_cur, 1)
                if lane == cutlass.Uint32(0):
                    if cutlass.const_expr(C == 64):
                        if l_idx == cutlass.Uint32(32):
                            doc_prev = op.ld_s_s32(op.smem_ptr_u32(s_seg.iterator))
                        else:
                            doc_prev = doc_cur
                    else:
                        doc_prev = doc_cur
                seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b + cutlass.Uint32(4), seg_id)
                    cute.arch.barrier()
                    if l_idx >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_b + cutlass.Uint32(4))
                seg_id = cutlass.select_(doc_cur < cutlass.Int32(0), cutlass.Int32(-1), seg_id)
                valid_f = doc_cur >= cutlass.Int32(0)
            else:
                # GDP semantics
                valid_f = cutlass.Boolean(False)
                if s_loc < S_len:
                    d_addr = doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) << cutlass.Uint64(2))
                    doc_cur = op.ld_g_s32(d_addr)
                    if doc_cur >= cutlass.Int32(0):
                        valid_f = cutlass.Boolean(True)
                        if (j_loc == cutlass.Uint32(0)) & (t_loc > cutlass.Uint32(0)):
                            dp = op.ld_g_s32(d_addr - cutlass.Uint64(4))
                            reset_u = cutlass.select_(doc_cur != dp, cutlass.Uint32(1), cutlass.Uint32(0))
                seg_id = cutlass.select_(l_idx > cutlass.Uint32(0), cutlass.Int32(reset_u), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b, seg_id)
                    cute.arch.barrier()
                    if l_idx >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_b)

        off1 = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift)) + cutlass.Uint64(l_idx)) << cutlass.Uint64(2)
        off2 = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift + 1)) + cutlass.Uint64(l_idx)) << cutlass.Uint64(2)

        beta_v = op.ld_g_f32(beta_eff_ptr + off1)
        if cutlass.const_expr(k_tiles == 1):
            dgq = op.ld_g_f32(dg_q_part_ptr + off1)
            dbk = op.ld_g_f32(dbeta_k_part_ptr + off1)
            dgn = op.ld_g_f32(dg_kneg_part_ptr + off1)
            kst = op.ld_g_f32(dg_kstate_part_ptr + off1)
        else:
            dgq = op.ld_g_f32(dg_q_part_ptr + off2) + op.ld_g_f32(dg_q_part_ptr + off2 + cutlass.Uint64(C * 4))
            dbk = op.ld_g_f32(dbeta_k_part_ptr + off2) + op.ld_g_f32(dbeta_k_part_ptr + off2 + cutlass.Uint64(C * 4))
            dgn = op.ld_g_f32(dg_kneg_part_ptr + off2) + op.ld_g_f32(dg_kneg_part_ptr + off2 + cutlass.Uint64(C * 4))
            kst = op.ld_g_f32(dg_kstate_part_ptr + off2) + op.ld_g_f32(dg_kstate_part_ptr + off2 + cutlass.Uint64(C * 4))
        if cutlass.const_expr(v_tiles == 1):
            dbu = op.ld_g_f32(dbeta_u_part_ptr + off1)
        else:
            dbu = op.ld_g_f32(dbeta_u_part_ptr + off2) + op.ld_g_f32(dbeta_u_part_ptr + off2 + cutlass.Uint64(C * 4))

        dbeta = dbu + dbk
        dG = op.fma_rn_f32(beta_v, dbk, dgq) - dgn
        if cutlass.const_expr(doc_f):
            dbeta = cutlass.select_(valid_f, dbeta, cutlass.Float32(0.0))
            dG = cutlass.select_(valid_f, dG, cutlass.Float32(0.0))
            kst = cutlass.select_(valid_f, kst, cutlass.Float32(0.0))

        # Reduce dg_kstate across C threads -> kst_sum
        kst_sum = kst
        for sh_i in cutlass.range_constexpr(5):
            kst_sum = kst_sum + ao.shfl_bfly_mask(kst_sum, 16 >> sh_i)
        if cutlass.const_expr(C == 64):
            sw_b = op.smem_ptr_u32(s_w.iterator)
            cute.arch.barrier()
            if l_idx == cutlass.Uint32(0):
                op.st_s_f32_off(sw_b, 0, kst_sum)
            if l_idx == cutlass.Uint32(32):
                op.st_s_f32_off(sw_b, 4, kst_sum)
            cute.arch.barrier()
            kst_sum = op.ld_s_f32_off(sw_b, 0) + op.ld_s_f32_off(sw_b, 4)

        # Add sum(dg_carry_part) + kst_sum at slot l == C - 1
        if l_idx == cutlass.Uint32(C - 1):
            cp_base = dg_carry_part_ptr + (cutlass.Uint64(idx) * cutlass.Uint64(sv_tiles) << cutlass.Uint64(2))
            csum = op.ld_g_f32_off(cp_base, 0)
            for sv in cutlass.range_constexpr(1, sv_tiles):
                csum = csum + op.ld_g_f32_off(cp_base, sv * 4)
            csum = csum + kst_sum
            if cutlass.const_expr(pad_rst):
                csum = cutlass.select_(valid_f, csum, cutlass.Float32(0.0))
            dG = dG + csum

        # Segment-local reverse inclusive suffix sum across C threads
        if cutlass.const_expr(doc_f):
            for sh_i in cutlass.range_constexpr(5):
                off = 1 << sh_i
                g_shf = op.shfl_down_f32(dG, off)
                s_shf = op.shfl_down_s32(seg_id, off)
                ok = (lane + cutlass.Uint32(off) < cutlass.Uint32(32)) & (seg_id == s_shf)
                dG = cutlass.select_(ok, dG + g_shf, dG)
            if cutlass.const_expr(C == 64):
                sw_b = op.smem_ptr_u32(s_w.iterator)
                sseg_b = op.smem_ptr_u32(s_seg.iterator)
                cute.arch.barrier()
                if l_idx == cutlass.Uint32(32):
                    op.st_s_f32_off(sw_b, 0, dG)
                    op.st_s_s32(sseg_b + cutlass.Uint32(8), seg_id)
                cute.arch.barrier()
                if l_idx < cutlass.Uint32(32):
                    s_shf = op.ld_s_s32(sseg_b + cutlass.Uint32(8))
                    g_shf = op.ld_s_f32_off(sw_b, 0)
                    dG = cutlass.select_(seg_id == s_shf, dG + g_shf, dG)
        else:
            for sh_i in cutlass.range_constexpr(5):
                off = 1 << sh_i
                g_shf = op.shfl_down_f32(dG, off)
                dG = cutlass.select_(lane + cutlass.Uint32(off) < cutlass.Uint32(32), dG + g_shf, dG)
            if cutlass.const_expr(C == 64):
                sw_b = op.smem_ptr_u32(s_w.iterator)
                cute.arch.barrier()
                if l_idx == cutlass.Uint32(32):
                    op.st_s_f32_off(sw_b, 0, dG)
                cute.arch.barrier()
                if l_idx < cutlass.Uint32(32):
                    dG = dG + op.ld_s_f32_off(sw_b, 0)

        if s_loc < S_len:
            bsh = (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) + cutlass.Uint64(s_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
            op.st_scalar(dbeta_ptr + (bsh << cutlass.Uint64(b_sh)), dbeta, b_norm)

            if j_loc == cutlass.Uint32(0):
                if cutlass.const_expr(doc_f):
                    if cutlass.const_expr(pad_rst):
                        dG = cutlass.select_(valid_f, dG, cutlass.Float32(0.0))
                        if valid_f & (t_loc > cutlass.Uint32(0)):
                            dp = op.ld_g_s32(doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc - cutlass.Uint32(1))) << cutlass.Uint64(2)))
                            dG = cutlass.select_(doc_cur == dp, dG, cutlass.Float32(0.0))
                    else:
                        dG = cutlass.select_(valid_f & (reset_u == cutlass.Uint32(0)), dG, cutlass.Float32(0.0))
                bth = (cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                op.st_scalar(dg_ptr + (bth << cutlass.Uint64(g_sh)), dG, g_norm)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        beta_eff_ptr: cutlass.Uint64,
        dg_q_part_ptr: cutlass.Uint64,
        dbeta_u_part_ptr: cutlass.Uint64,
        dbeta_k_part_ptr: cutlass.Uint64,
        dg_kneg_part_ptr: cutlass.Uint64,
        dg_kstate_part_ptr: cutlass.Uint64,
        dg_carry_part_ptr: cutlass.Uint64,
        dg_ptr: cutlass.Uint64,
        dbeta_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _bwd_dg_dbeta_kernel(
            beta_eff_ptr, dg_q_part_ptr, dbeta_u_part_ptr, dbeta_k_part_ptr,
            dg_kneg_part_ptr, dg_kstate_part_ptr, dg_carry_part_ptr,
            dg_ptr, dbeta_ptr, doc_ptr, T, Hv, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(C, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 7. Backward Kernel 7: Unified bwd_reduce_gqa (0-Bit Deterministic GQA Sum)
# ---------------------------------------------------------------------------


def make_delta_bwd_reduce_gqa_kernel(
    d_k: int = 64,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Deterministic ascending FP32 GQA head-group reduction ``[M, Hk, gqa, DK] -> [M, Hk, DK]``."""
    fn = "make_delta_bwd_reduce_gqa_kernel"
    DK = int(d_k)
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    use_pdl = bool(pdl)

    dk_half = DK // 2
    dk_half_shift = {32: 4, 64: 5, 128: 6}[DK]

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _reduce_gqa_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint64,
        Hk: cutlass.Uint32,
        gqa: cutlass.Uint32,
    ):
        bx, _, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        idx = (cutlass.Uint64(bx) << cutlass.Uint64(7)) + cutlass.Uint64(tx)
        hk_u64 = cutlass.Uint64(Hk)
        total = (M * hk_u64) << cutlass.Uint64(dk_half_shift)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if idx < total:
            col2 = idx & cutlass.Uint64(dk_half - 1)
            mhk = idx >> cutlass.Uint64(dk_half_shift)
            hk = mhk % hk_u64
            m_idx = mhk // hk_u64
            gqa_u64 = cutlass.Uint64(gqa)
            Hv = hk_u64 * gqa_u64
            hv0 = hk * gqa_u64
            s_addr = src_ptr + (
                ((m_idx * Hv + hv0) * cutlass.Uint64(DK) + (col2 << cutlass.Uint64(1)))
                << cutlass.Uint64(1)
            )
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            r_idx = cutlass.Uint32(0)
            while r_idx < gqa:
                f0, f1 = op.unpack_io2(op.ld_g_b32(s_addr), io_norm)
                a0 = a0 + f0
                a1 = a1 + f1
                s_addr = s_addr + cutlass.Uint64(DK * 2)
                r_idx = r_idx + cutlass.Uint32(1)
            op.st_g_b32(dst_ptr + (idx << cutlass.Uint64(2)), op.pack_io2(a0, a1, io_norm))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint64,
        Hk: cutlass.Uint32,
        gqa: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _reduce_gqa_kernel(src_ptr, dst_ptr, M, Hk, gqa).launch(
            grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args
