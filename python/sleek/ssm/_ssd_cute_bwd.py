# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified Layer-2 CuTe DSL 4.9.0 Blackwell Mamba-2 SSD Backward Kernel Factories.

Implements all 9 Mamba-2 SSD analytic backward kernels (via 8 factories, sharing ``dC``/``dB``)
using native CuTe warp MMA (``MmaF16BF16Op((16, 8, 16))``), ``LdMatrix8x8x16bOp``, XOR-swizzled
static SMEM, Blackwell PDL (``griddepcontrol.wait`` / ``launch_dependents``), ``0 B`` local-memory
stack spills, and 100% 0-bit determinism (zero floating-point atomics):

  1. ``make_ssd_bwd_z_gate_kernel``       — fused SiLU gate backward (``dy_pre``, ``dz``)
  2. ``make_ssd_bwd_dh_local_kernel``     — Stage-B1 local ``dH_from_out = (dy_pre * exp(dA)) @ C``
  3. ``make_ssd_bwd_state_passing_kernel``— Stage-B2 reverse pipelined ``v4.f32`` state passing
  4. ``make_ssd_bwd_dcb_kernel``          — Stage-B3 group-summed ``dCB_G`` + intra ``ddA``/``ddt``
  5. ``make_ssd_bwd_dx_kernel``           — Stage-B4 fused ``dx`` + optional ``D`` skip & ``dD`` partials
  6. ``make_ssd_bwd_dc_or_db_kernel``     — Stage-B5/B6 shared ``dC`` + ``ddA_inter`` / ``dB`` + ``ddt_state``
  7. ``make_ssd_bwd_ddt_dA_kernel``       — Stage-B7 reverse suffix sum ``ddt`` + chunk ``dA``/``dbias``
  8. ``make_ssd_bwd_reduce_head_kernel``  — Stage-B8 deterministic 256-thread head reduction

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 FrontendNext
    resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside factories).
  - ZERO raw hand-written PTX kernel entry strings.
  - Zero ``bf16`` tokens emitted in ``float16`` PTX; zero ``cutlass`` substrings in symbols.
"""

from ._ssd_cute import (
    _FP32_OR_LOWP,
    _IO_DTYPES,
    _VALID_CHUNK_SIZES,
    _VALID_DSTATES,
    _VALID_HEADDIMS,
    _elem_shift,
    _ops,
)

# ---------------------------------------------------------------------------
# 1. Stage-B0: Fused SiLU Output Gate Backward (dy_pre & dz)
# ---------------------------------------------------------------------------


def make_ssd_bwd_z_gate_kernel(
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for fused Mamba-2 SSD SiLU gate backward (``dy_pre``, ``dz``)."""
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")
    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _ssd_bwd_z_gate_kernel(
        dout_ptr: cutlass.Uint64,
        ypre_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        dypre_ptr: cutlass.Uint64,
        dz_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        npairs: cutlass.Uint64,
        hp_pairs: cutlass.Uint64,
    ):
        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        idx = cutlass.Uint64(cta_i) * cutlass.Uint64(256) + cutlass.Uint64(tid_i)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if idx < npairs:
            byte_off = idx << cutlass.Uint64(2)
            do_gate = cutlass.Boolean(True)
            if cutlass.const_expr(doc):
                bt = idx // hp_pairs
                d_val = op.ld_g_s32(doc_id_ptr + (bt << cutlass.Uint64(2)))
                do_gate = d_val >= cutlass.Int32(0)

            if do_gate:
                pk_do = op.ld_g_b32(dout_ptr + byte_off)
                pk_yp = op.ld_g_b32(ypre_ptr + byte_off)
                pk_z = op.ld_g_b32(z_ptr + byte_off)

                do0, do1 = op.unpack_io_x2(pk_do, is_f16)
                yp0, yp1 = op.unpack_io_x2(pk_yp, is_f16)
                z0, z1 = op.unpack_io_x2(pk_z, is_f16)

                silu0, dsilu0 = op.silu_and_dsilu_f32(z0)
                dy0 = do0 * silu0
                dz0 = (do0 * yp0) * dsilu0

                silu1, dsilu1 = op.silu_and_dsilu_f32(z1)
                dy1 = do1 * silu1
                dz1 = (do1 * yp1) * dsilu1

                op.st_g_b32(dypre_ptr + byte_off, op.pack_io_x2(dy0, dy1, is_f16))
                op.st_g_b32(dz_ptr + byte_off, op.pack_io_x2(dz0, dz1, is_f16))
            else:
                op.st_g_b32(dypre_ptr + byte_off, cutlass.Uint32(0))
                op.st_g_b32(dz_ptr + byte_off, cutlass.Uint32(0))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dout_ptr: cutlass.Uint64,
        ypre_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        dypre_ptr: cutlass.Uint64,
        dz_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        npairs: cutlass.Uint64,
        hp_pairs: cutlass.Uint64,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_z_gate_kernel(
            dout_ptr, ypre_ptr, z_ptr, dypre_ptr, dz_ptr, doc_id_ptr, npairs, hp_pairs
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(256),
        cutlass.Uint64(128),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"has_doc_id": doc, "io_dtype": io_dtype, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Stage-B1: Local Chunk dH_from_out = (dy_pre * exp(dA_cs)) @ C
# ---------------------------------------------------------------------------


def make_ssd_bwd_dh_local_kernel(
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Blackwell Tensor-Core Stage-B1 ``dH_local`` kernel."""
    Q = int(chunk_size)
    P = int(headdim)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BM = min(P, 64)
    BN = min(N, 64)
    P_tiles = P // BM
    N_tiles = N // BN
    q_shift = 5 if Q == 32 else 6
    M_rep = BM // 32
    N_rep = BN // 16

    dy_step_l = 128 // BM
    dy_n_iters = Q // dy_step_l
    dy_p_mask = BM - 1
    dy_p_shift = 5 if BM == 32 else 6

    c_step_l = 128 // BN
    c_n_iters = Q // c_step_l
    c_n_mask = BN - 1
    c_n_shift = 4 if BN == 16 else (5 if BN == 32 else 6)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_bwd_dh_local_kernel(
        dypre_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dstates_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sW = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        if cutlass.const_expr(doc):
            sSeg = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Int32, Q + 4 if Q == 64 else Q, alignment=16),
                (Q + 4 if Q == 64 else Q,),
            )
        else:
            sSeg = None
        pDY = cute.arch.alloc_smem(ab_dt, BM * Q, alignment=128)
        pC = cute.arch.alloc_smem(ab_dt, BN * Q, alignment=128)
        sDY = cute.make_tensor(pDY, op.make_swz_layout(BM, Q))
        sC = cute.make_tensor(pC, op.make_swz_layout(BN, Q))

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)

        bch = cutlass.Uint32(cta_i)
        if cutlass.const_expr(N_tiles == 2):
            nt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            nt = cutlass.Uint32(0)
        if cutlass.const_expr(P_tiles == 2):
            pt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            pt = cutlass.Uint32(0)

        h = bch % H
        bc = bch // H
        c = bc % nchunks
        b = bc // nchunks
        g = h // grp_sz

        t0 = c << cutlass.Uint32(q_shift)
        p0 = pt * cutlass.Uint32(BM)
        n0 = nt * cutlass.Uint32(BN)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc):
            op.build_sseg_128(Q, tid, b, T, t0, doc_id_ptr, sSeg)

        if tid < cutlass.Uint32(Q):
            da_off = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            f_w = op.exp_ftz_f32(op.ld_g_f32(dA_cs_ptr + da_off))
            if cutlass.const_expr(doc):
                f_w = cutlass.select_(sSeg[cutlass.Int32(tid)] == cutlass.Int32(0), f_w, cutlass.Float32(0.0))
            sW[cutlass.Int32(tid)] = f_w
        cute.arch.sync_threads()

        # Load dy_pre[b, t0 + l, h, p0 + ploc] * sW[l] -> sDY[ploc, l]
        ploc = tid & cutlass.Uint32(dy_p_mask)
        l0_dy = tid >> cutlass.Uint32(dy_p_shift)
        pabs = p0 + ploc
        dy_base = dypre_ptr + (
            (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0)) * cutlass.Uint64(H) + cutlass.Uint64(h))
                * cutlass.Uint64(P)
                + cutlass.Uint64(pabs)
            )
            << cutlass.Uint64(1)
        )
        dy_lstr = cutlass.Uint64(H) * cutlass.Uint64(P * 2)
        for it in cutlass.range_constexpr(dy_n_iters):
            l_cur = l0_dy + cutlass.Uint32(it * dy_step_l)
            inb_dy = (t0 + l_cur) < T
            if cutlass.const_expr(doc):
                inb_dy = inb_dy & (sSeg[cutlass.Int32(l_cur)] == cutlass.Int32(0))
            val_dy = ab_dt(0.0)
            if inb_dy:
                f_dy = op.ld_scalar_f32(dy_base + cutlass.Uint64(l_cur) * dy_lstr, io_dtype)
                val_dy = ab_dt(f_dy * sW[cutlass.Int32(l_cur)])
            sDY[cutlass.Int32(ploc), cutlass.Int32(l_cur)] = val_dy

        # Load C_ssm[b, t0 + l, g, n0 + nloc] -> sC[nloc, l]
        nloc = tid & cutlass.Uint32(c_n_mask)
        l0_c = tid >> cutlass.Uint32(c_n_shift)
        nabs = n0 + nloc
        c_base = C_ptr + (
            (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
                * cutlass.Uint64(N)
                + cutlass.Uint64(nabs)
            )
            << cutlass.Uint64(1)
        )
        c_lstr = cutlass.Uint64(G) * cutlass.Uint64(N * 2)
        for it in cutlass.range_constexpr(c_n_iters):
            l_cur = l0_c + cutlass.Uint32(it * c_step_l)
            inb_c = (t0 + l_cur) < T
            if cutlass.const_expr(doc):
                inb_c = inb_c & (sSeg[cutlass.Int32(l_cur)] == cutlass.Int32(0))
            val_c = ab_dt(0.0)
            if inb_c:
                val_c = op.u16_to_ab(op.ld_g_u16(c_base + cutlass.Uint64(l_cur) * c_lstr), is_f16)
            sC[cutlass.Int32(nloc), cutlass.Int32(l_cur)] = val_c
        cute.arch.sync_threads()

        # Tensor Core MMA: [BM, Q] @ [BN, Q]^T -> FP32 [BM, BN]
        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, BN)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((BM, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((BN, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)
        tCrC.fill(0.0)

        op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sDY, sC, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, Q)

        # Epilogue: coalesced v2.f32 stores to dstates[bch, P, N]
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        out_base = dstates_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(P * N)) << cutlass.Uint64(2))
        for mi in cutlass.range_constexpr(M_rep):
            r0 = p0 + cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = p0 + cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            row0_ptr = out_base + ((cutlass.Uint64(r0) * cutlass.Uint64(N)) << cutlass.Uint64(2))
            row1_ptr = out_base + ((cutlass.Uint64(r1) * cutlass.Uint64(N)) << cutlass.Uint64(2))
            for ni in cutlass.range_constexpr(N_rep):
                c0 = n0 + cutlass.Uint32(tCcC[(0, 0), mi, ni][1])
                cb_off = cutlass.Uint64(c0) << cutlass.Uint64(2)
                op.st_g_v2_f32(row0_ptr + cb_off, tCrC[(0, 0), mi, ni], tCrC[(1, 0), mi, ni])
                op.st_g_v2_f32(row1_ptr + cb_off, tCrC[(0, 1), mi, ni], tCrC[(1, 1), mi, ni])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dypre_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dstates_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_dh_local_kernel(
            dypre_ptr, C_ptr, dA_cs_ptr, dstates_ptr, doc_id_ptr, T, H, G, grp_sz, nchunks
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 3. Stage-B2: Reverse FP32 Inter-Chunk State Passing (Ping-Pong s_red[8])
# ---------------------------------------------------------------------------


def make_ssd_bwd_state_passing_kernel(has_doc_id: bool = False, pdl: bool = True):
    """Build ``@cute.jit`` factory for reverse FP32 state passing + deterministic ``ddA_sp_partials``."""
    doc = bool(has_doc_id)
    use_pdl = bool(pdl)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _ssd_bwd_state_passing_kernel(
        dstates_ptr: cutlass.Uint64,
        h_in_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dfinal_ptr: cutlass.Uint64,
        dinit_ptr: cutlass.Uint64,
        ddA_sp_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        nchunks: cutlass.Uint32,
        H: cutlass.Uint32,
        PN: cutlass.Uint32,
        Q: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        T: cutlass.Uint32,
    ):
        s_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=32), (8,))
        if cutlass.const_expr(doc):
            s_cfl = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, 128, alignment=16), (128,))
        else:
            s_cfl = None

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        pn_blk = cta % pn_blocks
        bh = cta // pn_blocks
        h = bh % H
        b = bh // H
        pn_idx = (pn_blk << cutlass.Uint32(9)) + (tid << cutlass.Uint32(2))

        if cutlass.const_expr(doc):
            doc_b_ptr = doc_id_ptr + ((cutlass.Uint64(b) * cutlass.Uint64(T)) << cutlass.Uint64(2))
            tm1 = T - cutlass.Uint32(1)
        else:
            doc_b_ptr = cutlass.Uint64(0)
            tm1 = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Initialize carry from optional dfinal_states (scalar loads -> 4B alignment safe)
        dh0 = cutlass.Float32(0.0)
        dh1 = cutlass.Float32(0.0)
        dh2 = cutlass.Float32(0.0)
        dh3 = cutlass.Float32(0.0)
        if dfinal_ptr != cutlass.Uint64(0):
            load_df = cutlass.Boolean(True)
            if cutlass.const_expr(doc):
                d_last = op.ld_g_s32(doc_b_ptr + (cutlass.Uint64(tm1) << cutlass.Uint64(2)))
                load_df = d_last >= cutlass.Int32(0)
            if load_df:
                df_off = (cutlass.Uint64(bh) * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2)
                df_p = dfinal_ptr + df_off
                dh0 = op.ld_g_f32(df_p)
                dh1 = op.ld_g_f32(df_p + cutlass.Uint64(4))
                dh2 = op.ld_g_f32(df_p + cutlass.Uint64(8))
                dh3 = op.ld_g_f32(df_p + cutlass.Uint64(12))

        # Pointers at last chunk (nchunks - 1), stepping backwards by chunk stride
        bch_last = (
            (cutlass.Uint64(b) * cutlass.Uint64(nchunks) + cutlass.Uint64(nchunks - cutlass.Uint32(1)))
            * cutlass.Uint64(H)
            + cutlass.Uint64(h)
        )
        st_off = (bch_last * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2)
        p_dst = dstates_ptr + st_off
        p_hin = h_in_ptr + st_off
        st_str = (cutlass.Uint64(H) * cutlass.Uint64(PN)) << cutlass.Uint64(2)

        da_off = (bch_last * cutlass.Uint64(Q) + cutlass.Uint64(Q - cutlass.Uint32(1))) << cutlass.Uint64(2)
        p_da = dA_cs_ptr + da_off
        da_str = (cutlass.Uint64(H) * cutlass.Uint64(Q)) << cutlass.Uint64(2)

        dda_off = (bch_last * cutlass.Uint64(pn_blocks) + cutlass.Uint64(pn_blk)) << cutlass.Uint64(2)
        p_dda = ddA_sp_ptr + dda_off
        dda_str = (cutlass.Uint64(H) * cutlass.Uint64(pn_blocks)) << cutlass.Uint64(2)

        red_bank = cutlass.Int32(0)
        rem = nchunks
        while rem > cutlass.Uint32(0):
            c_cur = rem - cutlass.Uint32(1)
            if cutlass.const_expr(doc):
                cloc = c_cur & cutlass.Uint32(127)
                if (cloc == cutlass.Uint32(127)) | (rem == nchunks):
                    if rem < nchunks:
                        cute.arch.sync_threads()
                    tbase = c_cur & cutlass.Uint32(0xFFFFFF80)
                    tlen = nchunks - tbase
                    tlen = cutlass.select_(tlen < cutlass.Uint32(128), tlen, cutlass.Uint32(128))
                    op.fill_chunk_doc_flags_tile(s_cfl, tbase, tlen, doc_b_ptr, tm1, Q, warp_id, lane)
                fl = s_cfl[cutlass.Int32(cloc)]
                p_entry = (fl & cutlass.Uint32(1)) != cutlass.Uint32(0)
                p_span = (fl & cutlass.Uint32(2)) != cutlass.Uint32(0)
            else:
                p_entry = cutlass.Boolean(True)
                p_span = cutlass.Boolean(True)

            l0, l1, l2, l3 = op.ld_g_v4_f32(p_dst)
            if p_span:
                hi0, hi1, hi2, hi3 = op.ld_g_v4_f32(p_hin)
                f_da = op.ld_g_f32(p_da)
                op.st_g_v4_f32(p_dst, dh0, dh1, dh2, dh3)
                f_sc = op.exp_ftz_f32(f_da)

                t0 = f_sc * hi0
                t1 = f_sc * hi1
                t2 = f_sc * hi2
                t3 = f_sc * hi3
                f_dot = dh0 * t0 + dh1 * t1 + dh2 * t2 + dh3 * t3

                for off in cutlass.range_constexpr(5):
                    step = 16 >> off
                    f_dot = f_dot + cute.arch.shuffle_sync_bfly(f_dot, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                if lane == cutlass.Uint32(0):
                    s_red[red_bank + cutlass.Int32(warp_id)] = f_dot
                cute.arch.sync_threads()
                if tid == cutlass.Uint32(0):
                    s0 = s_red[red_bank] + s_red[red_bank + cutlass.Int32(1)]
                    s1 = s_red[red_bank + cutlass.Int32(2)] + s_red[red_bank + cutlass.Int32(3)]
                    op.st_g_f32(p_dda, s0 + s1)
                red_bank = cutlass.Int32(4) - red_bank

                dh0 = f_sc * dh0 + l0
                dh1 = f_sc * dh1 + l1
                dh2 = f_sc * dh2 + l2
                dh3 = f_sc * dh3 + l3
            else:
                op.st_g_v4_f32(p_dst, dh0, dh1, dh2, dh3)
                if tid == cutlass.Uint32(0):
                    op.st_g_f32(p_dda, cutlass.Float32(0.0))
                dh0 = l0
                dh1 = l1
                dh2 = l2
                dh3 = l3

            if cutlass.const_expr(doc):
                dh0 = cutlass.select_(p_entry, dh0, cutlass.Float32(0.0))
                dh1 = cutlass.select_(p_entry, dh1, cutlass.Float32(0.0))
                dh2 = cutlass.select_(p_entry, dh2, cutlass.Float32(0.0))
                dh3 = cutlass.select_(p_entry, dh3, cutlass.Float32(0.0))

            p_dst = p_dst - st_str
            p_hin = p_hin - st_str
            p_da = p_da - da_str
            p_dda = p_dda - dda_str
            rem = rem - cutlass.Uint32(1)

        if dinit_ptr != cutlass.Uint64(0):
            di_off = (cutlass.Uint64(bh) * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2)
            di_p = dinit_ptr + di_off
            op.st_g_f32(di_p, dh0)
            op.st_g_f32(di_p + cutlass.Uint64(4), dh1)
            op.st_g_f32(di_p + cutlass.Uint64(8), dh2)
            op.st_g_f32(di_p + cutlass.Uint64(12), dh3)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dstates_ptr: cutlass.Uint64,
        h_in_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dfinal_ptr: cutlass.Uint64,
        dinit_ptr: cutlass.Uint64,
        ddA_sp_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        nchunks: cutlass.Uint32,
        H: cutlass.Uint32,
        PN: cutlass.Uint32,
        Q: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        T: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_state_passing_kernel(
            dstates_ptr, h_in_ptr, dA_cs_ptr, dfinal_ptr, dinit_ptr, ddA_sp_ptr, doc_id_ptr,
            nchunks, H, PN, Q, pn_blocks, T,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(4),
        cutlass.Uint32(4096),
        cutlass.Uint32(64),
        cutlass.Uint32(8),
        cutlass.Uint32(256),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"has_doc_id": doc, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. Stage-B3: Group-Summed dCB_G + Disjoint Intra ddA / ddt Partials
# ---------------------------------------------------------------------------


def make_ssd_bwd_dcb_kernel(
    chunk_size: int = 64,
    headdim: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Stage-B3 Tensor-Core ``dCB_G`` + intra ``ddA``/``ddt`` kernel."""
    Q = int(chunk_size)
    P = int(headdim)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BK = min(P, 64)
    K_iters = P // BK
    q_shift = 5 if Q == 32 else 6

    words_per_row = BK // 2
    rows_per_step = 128 // words_per_row
    load_iters = 32 // rows_per_step
    w_mask = words_per_row - 1
    w_shift = 4 if words_per_row == 16 else 5

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_bwd_dcb_kernel(
        dypre_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        dCB_ptr: cutlass.Uint64,
        ddA0_ptr: cutlass.Uint64,
        ddA1_ptr: cutlass.Uint64,
        ddt0_ptr: cutlass.Uint64,
        ddt1_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sDA = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        sDT = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        sRedRow = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 64, alignment=16), (64,))
        sRedColA = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 64, alignment=16), (64,))
        sRedColT = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 64, alignment=16), (64,))
        if cutlass.const_expr(doc):
            sSeg = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Int32, Q + 4 if Q == 64 else Q, alignment=16),
                (Q + 4 if Q == 64 else Q,),
            )
        else:
            sSeg = None
        pA = cute.arch.alloc_smem(ab_dt, 32 * BK, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, 32 * BK, alignment=128)
        sA = cute.make_tensor(pA, op.make_swz_layout(32, BK))
        sB = cute.make_tensor(pB, op.make_swz_layout(32, BK))
        sA_u32 = cute.recast_tensor(sA, cutlass.Uint32)
        sB_u32 = cute.recast_tensor(sB, cutlass.Uint32)

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        wm = warp_id >> cutlass.Uint32(1)
        wn = warp_id & cutlass.Uint32(1)
        gid = lane >> cutlass.Uint32(2)
        tig = lane & cutlass.Uint32(3)

        if cutlass.const_expr(Q == 64):
            tile = cta % cutlass.Uint32(3)
            bcg = cta // cutlass.Uint32(3)
            i0 = cutlass.select_(tile != cutlass.Uint32(0), cutlass.Uint32(32), cutlass.Uint32(0))
            j0 = cutlass.select_(tile == cutlass.Uint32(2), cutlass.Uint32(32), cutlass.Uint32(0))
        else:
            tile = cutlass.Uint32(0)
            bcg = cta
            i0 = cutlass.Uint32(0)
            j0 = cutlass.Uint32(0)

        g = bcg % G
        bc = bcg // G
        c = bc % nchunks
        b = bc // nchunks
        h0 = g * grp_sz

        t0 = c << cutlass.Uint32(q_shift)
        ti0 = t0 + i0
        tj0 = t0 + j0

        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, 32)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((32, 32)))

        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
        r1_loc = cutlass.Int32(tCcC[(0, 1), 0, 0][0])
        c0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][1])
        c1_loc = c0_loc + cutlass.Int32(1)
        c2_loc = cutlass.Int32(tCcC[(0, 0), 0, 1][1])
        c3_loc = c2_loc + cutlass.Int32(1)

        or0 = i0 + cutlass.Uint32(r0_loc)
        or1 = i0 + cutlass.Uint32(r1_loc)
        oc0 = j0 + cutlass.Uint32(c0_loc)
        oc1 = j0 + cutlass.Uint32(c1_loc)
        oc2 = j0 + cutlass.Uint32(c2_loc)
        oc3 = j0 + cutlass.Uint32(c3_loc)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc):
            op.build_sseg_128(Q, tid, b, T, t0, doc_id_ptr, sSeg)

        # Preload causal CB[bcg, or, oc] & doc validity bits into registers once before head loop
        cb_base = CB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        tCrCb = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 32)), cutlass.Float32)
        tCrCb.fill(0.0)
        doc_bits = cutlass.Uint32(0)

        if cutlass.const_expr(doc):
            seg_r0 = sSeg[cutlass.Int32(or0)]
            seg_r1 = sSeg[cutlass.Int32(or1)]
            seg_c0 = sSeg[cutlass.Int32(oc0)]
            seg_c1 = sSeg[cutlass.Int32(oc1)]
            seg_c2 = sSeg[cutlass.Int32(oc2)]
            seg_c3 = sSeg[cutlass.Int32(oc3)]
        else:
            seg_r0 = cutlass.Int32(0)
            seg_r1 = cutlass.Int32(0)
            seg_c0 = cutlass.Int32(0)
            seg_c1 = cutlass.Int32(0)
            seg_c2 = cutlass.Int32(0)
            seg_c3 = cutlass.Int32(0)

        cb_coords = (
            ((0, 0), 0, or0, oc0, seg_r0, seg_c0),
            ((1, 0), 0, or0, oc1, seg_r0, seg_c1),
            ((0, 0), 1, or0, oc2, seg_r0, seg_c2),
            ((1, 0), 1, or0, oc3, seg_r0, seg_c3),
            ((0, 1), 0, or1, oc0, seg_r1, seg_c0),
            ((1, 1), 0, or1, oc1, seg_r1, seg_c1),
            ((0, 1), 1, or1, oc2, seg_r1, seg_c2),
            ((1, 1), 1, or1, oc3, seg_r1, seg_c3),
        )
        for k_idx in cutlass.range_constexpr(8):
            uv, ni_c, rr, cc, sr, sc = cb_coords[k_idx]
            le_ok = cc <= rr
            if cutlass.const_expr(doc):
                le_ok = le_ok & (sr >= cutlass.Int32(0)) & (sr == sc)
                if le_ok:
                    doc_bits = doc_bits | cutlass.Uint32(1 << k_idx)
                if le_ok & (cc < rr):
                    doc_bits = doc_bits | cutlass.Uint32(1 << (8 + k_idx))
            if le_ok:
                cb_off = (((cutlass.Uint64(rr) << cutlass.Uint64(q_shift)) + cutlass.Uint64(cc)) << cutlass.Uint64(2))
                tCrCb[uv, 0, ni_c] = op.ld_g_f32(cb_base + cb_off)

        wloc = tid & cutlass.Uint32(w_mask)
        row0 = tid >> cutlass.Uint32(w_shift)
        wbyte = cutlass.Uint64(wloc) << cutlass.Uint64(2)
        tstr = cutlass.Uint64(H) * cutlass.Uint64(P * 2)

        if cutlass.const_expr(doc):
            for it in cutlass.range_constexpr(load_iters):
                r_ld = row0 + cutlass.Uint32(it * rows_per_step)
                if ((ti0 + r_ld) < T) & (sSeg[cutlass.Int32(i0 + r_ld)] >= cutlass.Int32(0)):
                    doc_bits = doc_bits | cutlass.Uint32(1 << (16 + it))
            if cutlass.const_expr(Q == 64):
                for it in cutlass.range_constexpr(load_iters):
                    r_ld = row0 + cutlass.Uint32(it * rows_per_step)
                    if ((tj0 + r_ld) < T) & (sSeg[cutlass.Int32(j0 + r_ld)] >= cutlass.Int32(0)):
                        doc_bits = doc_bits | cutlass.Uint32(1 << (24 + it))

        dy_row_base = (
            dypre_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(ti0)) * cutlass.Uint64(H))
            * cutlass.Uint64(P * 2)
            + wbyte
        )
        x_row_base = (
            x_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tj0)) * cutlass.Uint64(H))
            * cutlass.Uint64(P * 2)
            + wbyte
        )

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((32, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((32, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrDcb = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 32)), cutlass.Float32)
        tCrDcb.fill(0.0)
        tCrAcc = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 32)), cutlass.Float32)

        for h_off in cutlass.range(grp_sz, unroll=1):
            cute.arch.sync_threads()
            h = h0 + h_off
            bch = bc * H + h

            if tid < cutlass.Uint32(Q):
                meta_off = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                sDA[cutlass.Int32(tid)] = op.ld_g_f32(dA_cs_ptr + meta_off)
                sDT[cutlass.Int32(tid)] = op.ld_g_f32(dt_eff_ptr + meta_off)

            h_byte = cutlass.Uint64(h) * cutlass.Uint64(P * 2)
            dy_base = dy_row_base + h_byte
            x_base = x_row_base + h_byte

            tCrAcc.fill(0.0)
            for kb in cutlass.range_constexpr(K_iters):
                p_off = cutlass.Uint64(kb * BK * 2)
                if cutlass.const_expr(kb > 0):
                    cute.arch.sync_threads()
                for it in cutlass.range_constexpr(load_iters):
                    r_ld = row0 + cutlass.Uint32(it * rows_per_step)
                    if cutlass.const_expr(doc):
                        inb_dy = (doc_bits & cutlass.Uint32(1 << (16 + it))) != cutlass.Uint32(0)
                    else:
                        inb_dy = (ti0 + r_ld) < T
                    v_dy = cutlass.Uint32(0)
                    if inb_dy:
                        v_dy = op.ld_g_b32(dy_base + cutlass.Uint64(r_ld) * tstr + p_off)
                    sA_u32[cutlass.Int32(r_ld), cutlass.Int32(wloc)] = v_dy

                x_vbase = 24 if Q == 64 else 16
                for it in cutlass.range_constexpr(load_iters):
                    r_ld = row0 + cutlass.Uint32(it * rows_per_step)
                    if cutlass.const_expr(doc):
                        inb_x = (doc_bits & cutlass.Uint32(1 << (x_vbase + it))) != cutlass.Uint32(0)
                    else:
                        inb_x = (tj0 + r_ld) < T
                    v_x = cutlass.Uint32(0)
                    if inb_x:
                        v_x = op.ld_g_b32(x_base + cutlass.Uint64(r_ld) * tstr + p_off)
                    sB_u32[cutlass.Int32(r_ld), cutlass.Int32(wloc)] = v_x
                cute.arch.sync_threads()
                op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA, sB, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrAcc, BK)

            dar0 = sDA[cutlass.Int32(or0)]
            dar1 = sDA[cutlass.Int32(or1)]
            dac0 = sDA[cutlass.Int32(oc0)]
            dac1 = sDA[cutlass.Int32(oc1)]
            dac2 = sDA[cutlass.Int32(oc2)]
            dac3 = sDA[cutlass.Int32(oc3)]
            dtc0 = sDT[cutlass.Int32(oc0)]
            dtc1 = sDT[cutlass.Int32(oc1)]
            dtc2 = sDT[cutlass.Int32(oc2)]
            dtc3 = sDT[cutlass.Int32(oc3)]

            wr0 = cutlass.Float32(0.0)
            wr1 = cutlass.Float32(0.0)
            wc0 = cutlass.Float32(0.0)
            wc1 = cutlass.Float32(0.0)
            wc2 = cutlass.Float32(0.0)
            wc3 = cutlass.Float32(0.0)
            dt_c0 = cutlass.Float32(0.0)
            dt_c1 = cutlass.Float32(0.0)
            dt_c2 = cutlass.Float32(0.0)
            dt_c3 = cutlass.Float32(0.0)

            e_rows = (
                (0, (0, 0), 0, or0, oc0, dar0, dac0, dtc0),
                (1, (1, 0), 0, or0, oc1, dar0, dac1, dtc1),
                (2, (0, 0), 1, or0, oc2, dar0, dac2, dtc2),
                (3, (1, 0), 1, or0, oc3, dar0, dac3, dtc3),
                (4, (0, 1), 0, or1, oc0, dar1, dac0, dtc0),
                (5, (1, 1), 0, or1, oc1, dar1, dac1, dtc1),
                (6, (0, 1), 1, or1, oc2, dar1, dac2, dtc2),
                (7, (1, 1), 1, or1, oc3, dar1, dac3, dtc3),
            )
            for k_idx, uv, ni_c, rr, cc, dar, dac, dtc in e_rows:
                if cutlass.const_expr(doc):
                    p_le = (doc_bits & cutlass.Uint32(1 << k_idx)) != cutlass.Uint32(0)
                    p_lt = (doc_bits & cutlass.Uint32(1 << (8 + k_idx))) != cutlass.Uint32(0)
                else:
                    p_le = cc <= rr
                    p_lt = cc < rr
                diff = cutlass.select_(p_le, dar - dac, cutlass.Float32(0.0))
                f_L = cutlass.select_(p_le, op.exp_ftz_f32(diff), cutlass.Float32(0.0))
                f_Lg = cutlass.select_(p_le, f_L * tCrAcc[uv, 0, ni_c], cutlass.Float32(0.0))
                tCrDcb[uv, 0, ni_c] = tCrDcb[uv, 0, ni_c] + f_Lg * dtc
                f_dt = f_Lg * tCrCb[uv, 0, ni_c]
                f_da = cutlass.select_(p_lt, f_dt * dtc, cutlass.Float32(0.0))

                if cutlass.const_expr(k_idx < 4):
                    wr0 = wr0 + f_da
                else:
                    wr1 = wr1 + f_da
                if cutlass.const_expr((k_idx & 3) == 0):
                    dt_c0 = dt_c0 + f_dt
                    wc0 = wc0 + f_da
                elif cutlass.const_expr((k_idx & 3) == 1):
                    dt_c1 = dt_c1 + f_dt
                    wc1 = wc1 + f_da
                elif cutlass.const_expr((k_idx & 3) == 2):
                    dt_c2 = dt_c2 + f_dt
                    wc2 = wc2 + f_da
                else:
                    dt_c3 = dt_c3 + f_dt
                    wc3 = wc3 + f_da

            # Row reduction across tig (offsets 1, 2)
            wr0 = wr0 + cute.arch.shuffle_sync_bfly(wr0, 1, mask=0xFFFFFFFF, mask_and_clamp=31)
            wr0 = wr0 + cute.arch.shuffle_sync_bfly(wr0, 2, mask=0xFFFFFFFF, mask_and_clamp=31)
            wr1 = wr1 + cute.arch.shuffle_sync_bfly(wr1, 1, mask=0xFFFFFFFF, mask_and_clamp=31)
            wr1 = wr1 + cute.arch.shuffle_sync_bfly(wr1, 2, mask=0xFFFFFFFF, mask_and_clamp=31)

            # Col reduction across gid (offsets 4, 8, 16)
            for off in cutlass.range_constexpr(3):
                step = 4 << off
                wc0 = wc0 + cute.arch.shuffle_sync_bfly(wc0, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                wc1 = wc1 + cute.arch.shuffle_sync_bfly(wc1, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                wc2 = wc2 + cute.arch.shuffle_sync_bfly(wc2, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                wc3 = wc3 + cute.arch.shuffle_sync_bfly(wc3, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                dt_c0 = dt_c0 + cute.arch.shuffle_sync_bfly(dt_c0, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                dt_c1 = dt_c1 + cute.arch.shuffle_sync_bfly(dt_c1, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                dt_c2 = dt_c2 + cute.arch.shuffle_sync_bfly(dt_c2, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                dt_c3 = dt_c3 + cute.arch.shuffle_sync_bfly(dt_c3, step, mask=0xFFFFFFFF, mask_and_clamp=31)

            if tig == cutlass.Uint32(0):
                wn_off = cutlass.Int32(wn) << cutlass.Int32(5)
                sRedRow[wn_off + r0_loc] = wr0
                sRedRow[wn_off + r1_loc] = wr1
            if gid == cutlass.Uint32(0):
                wm_off = cutlass.Int32(wm) << cutlass.Int32(5)
                sRedColA[wm_off + c0_loc] = wc0
                sRedColA[wm_off + c1_loc] = wc1
                sRedColA[wm_off + c2_loc] = wc2
                sRedColA[wm_off + c3_loc] = wc3
                sRedColT[wm_off + c0_loc] = dt_c0
                sRedColT[wm_off + c1_loc] = dt_c1
                sRedColT[wm_off + c2_loc] = dt_c2
                sRedColT[wm_off + c3_loc] = dt_c3
            cute.arch.sync_threads()

            if tid < cutlass.Uint32(32):
                ti_i = cutlass.Int32(tid)
                row_sum = sRedRow[ti_i] + sRedRow[ti_i + cutlass.Int32(32)]
                col_sum = sRedColA[ti_i] + sRedColA[ti_i + cutlass.Int32(32)]
                ddt_sum = sRedColT[ti_i] + sRedColT[ti_i + cutlass.Int32(32)]

                if cutlass.const_expr(Q == 32):
                    o_off = ((cutlass.Uint64(bch) << cutlass.Uint64(5)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                    op.st_g_f32(ddA0_ptr + o_off, row_sum - col_sum)
                    op.st_g_f32(ddt0_ptr + o_off, ddt_sum)
                else:
                    o_off64 = ((cutlass.Uint64(bch) << cutlass.Uint64(6)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                    if tile == cutlass.Uint32(1):
                        op.st_g_f32(ddA1_ptr + o_off64, -col_sum)
                        op.st_g_f32(ddA1_ptr + o_off64 + cutlass.Uint64(128), row_sum)
                        o_off32 = ((cutlass.Uint64(bch) << cutlass.Uint64(5)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                        op.st_g_f32(ddt1_ptr + o_off32, ddt_sum)
                    else:
                        t2_off = cutlass.select_(tile == cutlass.Uint32(2), cutlass.Uint64(128), cutlass.Uint64(0))
                        op.st_g_f32(ddA0_ptr + o_off64 + t2_off, row_sum - col_sum)
                        op.st_g_f32(ddt0_ptr + o_off64 + t2_off, ddt_sum)

        # Store group-summed 32x32 FP32 tile to dCB_G[bcg, or, oc]
        dcb_base = dCB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        row0_dcb = dcb_base + ((cutlass.Uint64(or0) * cutlass.Uint64(Q)) << cutlass.Uint64(2))
        row1_dcb = dcb_base + ((cutlass.Uint64(or1) * cutlass.Uint64(Q)) << cutlass.Uint64(2))
        oc0_b = cutlass.Uint64(oc0) << cutlass.Uint64(2)
        oc2_b = cutlass.Uint64(oc2) << cutlass.Uint64(2)
        op.st_g_v2_f32(row0_dcb + oc0_b, tCrDcb[(0, 0), 0, 0], tCrDcb[(1, 0), 0, 0])
        op.st_g_v2_f32(row1_dcb + oc0_b, tCrDcb[(0, 1), 0, 0], tCrDcb[(1, 1), 0, 0])
        op.st_g_v2_f32(row0_dcb + oc2_b, tCrDcb[(0, 0), 0, 1], tCrDcb[(1, 0), 0, 1])
        op.st_g_v2_f32(row1_dcb + oc2_b, tCrDcb[(0, 1), 0, 1], tCrDcb[(1, 1), 0, 1])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dypre_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        dCB_ptr: cutlass.Uint64,
        ddA0_ptr: cutlass.Uint64,
        ddA1_ptr: cutlass.Uint64,
        ddt0_ptr: cutlass.Uint64,
        ddt1_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_dcb_kernel(
            dypre_ptr, x_ptr, dt_eff_ptr, dA_cs_ptr, CB_ptr, dCB_ptr, ddA0_ptr, ddA1_ptr, ddt0_ptr, ddt1_ptr,
            doc_id_ptr, T, H, G, grp_sz, nchunks,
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
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "headdim": P,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 5. Stage-B4: Fused Backward dx (+ Optional D Skip & Deterministic dD Partials)
# ---------------------------------------------------------------------------


def make_ssd_bwd_dx_kernel(
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for fused Stage-B4 Tensor-Core backward ``dx`` (+ ``dD`` partials)."""
    Q = int(chunk_size)
    P = int(headdim)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if d_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"d_dtype must be in {_FP32_OR_LOWP}, got {d_dtype!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    has_d_flag = bool(has_D)
    eff_d_dt = d_dtype if has_d_flag else "float32"
    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BM = 32
    BN = min(P, 64)
    M_tiles = Q // 32
    P_tiles = P // BN
    d_tiles = M_tiles * P_tiles
    N_rep = BN // 16
    q_shift = 5 if Q == 32 else 6
    d_sh = _elem_shift(eff_d_dt)

    BK_n = min(N, 64)
    N_iters = N // BK_n
    p1_wpr = BK_n // 2
    p1_w_mask = p1_wpr - 1
    p1_w_shift = 3 if p1_wpr == 8 else (4 if p1_wpr == 16 else 5)
    p1_rps = 128 // p1_wpr
    p1_b_iters = BM // p1_rps
    p1_h_iters = BN // p1_rps

    dy_p_mask = BN - 1
    dy_p_shift = 5 if BN == 32 else 6
    dy_l_step = 128 // BN
    dy_l_iters = 32 // dy_l_step

    sA_elems = max(BM * BK_n, BM * 32)
    sB_elems = max(BN * BK_n, BN * 32)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_bwd_dx_kernel(
        dypre_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dstates_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        dD_part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sDA = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        sDT = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        if cutlass.const_expr(doc):
            sSeg = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Int32, Q + 4 if Q == 64 else Q, alignment=16),
                (Q + 4 if Q == 64 else Q,),
            )
        else:
            sSeg = None
        if cutlass.const_expr(has_d_flag):
            sDD = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 4, alignment=16), (4,))
        else:
            sDD = None

        pA = cute.arch.alloc_smem(ab_dt, sA_elems, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, sB_elems, alignment=128)
        sA1 = cute.make_tensor(pA, op.make_swz_layout(BM, BK_n))
        sB1 = cute.make_tensor(pB, op.make_swz_layout(BN, BK_n))
        sA1_u32 = cute.recast_tensor(sA1, cutlass.Uint32)
        sB1_u32 = cute.recast_tensor(sB1, cutlass.Uint32)
        sA2 = cute.make_tensor(pA, op.make_swz_layout(BM, 32))
        sB2 = cute.make_tensor(pB, op.make_swz_layout(BN, 32))

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        bch = cutlass.Uint32(cta_i)
        if cutlass.const_expr(P_tiles == 2):
            pt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            pt = cutlass.Uint32(0)
        if cutlass.const_expr(M_tiles == 2):
            mt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            mt = cutlass.Uint32(0)

        h = bch % H
        bc = bch // H
        c = bc % nchunks
        b = bc // nchunks
        g = h // grp_sz
        bcg = bc * G + g

        t0 = c << cutlass.Uint32(q_shift)
        s0 = mt << cutlass.Uint32(5)
        p0 = pt * cutlass.Uint32(BN)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if tid < cutlass.Uint32(Q):
            meta_off = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            sDA[cutlass.Int32(tid)] = op.ld_g_f32(dA_cs_ptr + meta_off)
            sDT[cutlass.Int32(tid)] = op.ld_g_f32(dt_eff_ptr + meta_off)
        if cutlass.const_expr(doc):
            op.build_sseg_128(Q, tid, b, T, t0, doc_id_ptr, sSeg)
            seg_end_raw = sSeg[Q - 1]
            seg_end = cutlass.select_(seg_end_raw < cutlass.Int32(0), cutlass.Int32(-2), seg_end_raw)
        else:
            seg_end = cutlass.Int32(0)

        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, BN)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((BM, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((BN, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)
        tCrC.fill(0.0)

        # --- Phase 1: B[32, N] @ dH_out[BN, N]^T ---
        wloc = tid & cutlass.Uint32(p1_w_mask)
        r0_ld = tid >> cutlass.Uint32(p1_w_shift)
        wbyte = cutlass.Uint64(wloc) << cutlass.Uint64(2)
        fbyte = cutlass.Uint64(wloc) << cutlass.Uint64(3)
        ts0 = t0 + s0
        b_base = (
            B_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(ts0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
            * cutlass.Uint64(N * 2)
            + wbyte
        )
        b_tstr = cutlass.Uint64(G) * cutlass.Uint64(N * 2)
        dh_base = (
            dstates_ptr
            + ((cutlass.Uint64(bch) * cutlass.Uint64(P * N) + cutlass.Uint64(p0) * cutlass.Uint64(N)) << cutlass.Uint64(2))
            + fbyte
        )

        for kb in cutlass.range_constexpr(N_iters):
            b_noff = cutlass.Uint64(kb * BK_n * 2)
            h_noff = cutlass.Uint64(kb * BK_n * 4)
            if cutlass.const_expr(kb > 0):
                cute.arch.sync_threads()
            for it in cutlass.range_constexpr(p1_b_iters):
                r = r0_ld + cutlass.Uint32(it * p1_rps)
                inb_b = (ts0 + r) < T
                if cutlass.const_expr(doc):
                    inb_b = inb_b & (sSeg[cutlass.Int32(s0 + r)] == seg_end)
                val_b = cutlass.Uint32(0)
                if inb_b:
                    val_b = op.ld_g_b32(b_base + cutlass.Uint64(r) * b_tstr + b_noff)
                sA1_u32[cutlass.Int32(r), cutlass.Int32(wloc)] = val_b
            for it in cutlass.range_constexpr(p1_h_iters):
                r = r0_ld + cutlass.Uint32(it * p1_rps)
                f0, f1 = op.ld_g_v2_f32(dh_base + cutlass.Uint64(r) * cutlass.Uint64(N * 4) + h_noff)
                sB1_u32[cutlass.Int32(r), cutlass.Int32(wloc)] = op.pack_io_x2(f0, f1, is_f16)
            cute.arch.sync_threads()
            op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA1, sB1, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, BK_n)
        cute.arch.sync_threads()

        # Scale Phase-1 accumulator by exp(dA_cs[Q-1] - dA_cs[r]) * dt_eff[r]
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
        r1_loc = cutlass.Int32(tCcC[(0, 1), 0, 0][0])
        r0 = s0 + cutlass.Uint32(r0_loc)
        r1 = s0 + cutlass.Uint32(r1_loc)
        da_end = sDA[Q - 1]
        if cutlass.const_expr(doc):
            p_m0 = sSeg[cutlass.Int32(r0)] == seg_end
            p_m1 = sSeg[cutlass.Int32(r1)] == seg_end
            d0 = cutlass.select_(p_m0, da_end - sDA[cutlass.Int32(r0)], cutlass.Float32(0.0))
            d1 = cutlass.select_(p_m1, da_end - sDA[cutlass.Int32(r1)], cutlass.Float32(0.0))
            sc0 = cutlass.select_(p_m0, op.exp_ftz_f32(d0) * sDT[cutlass.Int32(r0)], cutlass.Float32(0.0))
            sc1 = cutlass.select_(p_m1, op.exp_ftz_f32(d1) * sDT[cutlass.Int32(r1)], cutlass.Float32(0.0))
        else:
            p_m0 = cutlass.Boolean(True)
            p_m1 = cutlass.Boolean(True)
            sc0 = op.exp_ftz_f32(da_end - sDA[cutlass.Int32(r0)]) * sDT[cutlass.Int32(r0)]
            sc1 = op.exp_ftz_f32(da_end - sDA[cutlass.Int32(r1)]) * sDT[cutlass.Int32(r1)]

        for ni in cutlass.range_constexpr(N_rep):
            a0 = tCrC[(0, 0), 0, ni] * sc0
            a1 = tCrC[(1, 0), 0, ni] * sc0
            a2 = tCrC[(0, 1), 0, ni] * sc1
            a3 = tCrC[(1, 1), 0, ni] * sc1
            if cutlass.const_expr(doc):
                a0 = cutlass.select_(p_m0, a0, cutlass.Float32(0.0))
                a1 = cutlass.select_(p_m0, a1, cutlass.Float32(0.0))
                a2 = cutlass.select_(p_m1, a2, cutlass.Float32(0.0))
                a3 = cutlass.select_(p_m1, a3, cutlass.Float32(0.0))
            tCrC[(0, 0), 0, ni] = a0
            tCrC[(1, 0), 0, ni] = a1
            tCrC[(0, 1), 0, ni] = a2
            tCrC[(1, 1), 0, ni] = a3

        # --- Phase 2: Upper-triangular M^T[s, l] @ dy_pre[l, p] ---
        cb_base = CB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        ploc = tid & cutlass.Uint32(dy_p_mask)
        l0_ld = tid >> cutlass.Uint32(dy_p_shift)
        pabs = p0 + ploc
        dy_ploc_base = dypre_ptr + (
            (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0)) * cutlass.Uint64(H) + cutlass.Uint64(h))
                * cutlass.Uint64(P)
                + cutlass.Uint64(pabs)
            )
            << cutlass.Uint64(1)
        )
        dy_tstr = cutlass.Uint64(H) * cutlass.Uint64(P * 2)

        def _intra_stage(l_base, check_causal):
            lloc = tid & cutlass.Uint32(31)
            sloc0 = tid >> cutlass.Uint32(5)
            labs = lloc + l_base
            f_dal = sDA[cutlass.Int32(labs)]
            if cutlass.const_expr(doc):
                seg_l = sSeg[cutlass.Int32(labs)]
            for it in cutlass.range_constexpr(8):
                sloc = sloc0 + cutlass.Uint32(it * 4)
                sabs = s0 + sloc
                valid_m = cutlass.Boolean(True)
                if cutlass.const_expr(check_causal):
                    valid_m = labs >= sabs
                if cutlass.const_expr(doc):
                    seg_s = sSeg[cutlass.Int32(sabs)]
                    valid_m = valid_m & (seg_l >= cutlass.Int32(0)) & (seg_l == seg_s)
                val_m = ab_dt(0.0)
                if valid_m:
                    cb_off = (((cutlass.Uint64(labs) << cutlass.Uint64(q_shift)) + cutlass.Uint64(sabs)) << cutlass.Uint64(2))
                    f_cb = op.ld_g_f32(cb_base + cb_off)
                    f_das = sDA[cutlass.Int32(sabs)]
                    f_dts = sDT[cutlass.Int32(sabs)]
                    val_m = ab_dt(op.exp_ftz_f32(f_dal - f_das) * f_dts * f_cb)
                sA2[cutlass.Int32(sloc), cutlass.Int32(lloc)] = val_m

            for it in cutlass.range_constexpr(dy_l_iters):
                lloc_d = l0_ld + cutlass.Uint32(it * dy_l_step)
                labs_d = lloc_d + l_base
                inb_d = (t0 + labs_d) < T
                if cutlass.const_expr(doc):
                    inb_d = inb_d & (sSeg[cutlass.Int32(labs_d)] >= cutlass.Int32(0))
                val_d = ab_dt(0.0)
                if inb_d:
                    val_d = op.u16_to_ab(op.ld_g_u16(dy_ploc_base + cutlass.Uint64(labs_d) * dy_tstr), is_f16)
                sB2[cutlass.Int32(ploc), cutlass.Int32(lloc_d)] = val_d
            cute.arch.sync_threads()
            op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA2, sB2, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, 32)

        # When Q==64 and mt==0, run off-diagonal l_base=32 FIRST so diagonal l_base=s0 leaves dy_pre[s0..+31] in sB2!
        if cutlass.const_expr(Q == 64):
            if mt == cutlass.Uint32(0):
                _intra_stage(cutlass.Uint32(32), False)
                cute.arch.sync_threads()
        _intra_stage(s0, True)

        # --- Epilogue: optional + D * dy_pre & dD_partials, b32 store dx ---
        t0_out = t0 + r0
        t1_out = t0 + r1
        p_t0 = t0_out < T
        p_t1 = t1_out < T
        if cutlass.const_expr(doc):
            p_v0 = p_t0 & (sSeg[cutlass.Int32(r0)] >= cutlass.Int32(0))
            p_v1 = p_t1 & (sSeg[cutlass.Int32(r1)] >= cutlass.Int32(0))
        else:
            p_v0 = p_t0
            p_v1 = p_t1

        base_row0 = (
            (
                (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0_out)) * cutlass.Uint64(H)
                + cutlass.Uint64(h)
            )
            * cutlass.Uint64(P)
            + cutlass.Uint64(p0)
        ) << cutlass.Uint64(1)
        base_row1 = base_row0 + cutlass.Uint64(H) * cutlass.Uint64(8 * P * 2)

        if cutlass.const_expr(has_d_flag):
            f_D = op.ld_scalar_f32(D_ptr + (cutlass.Uint64(h) << cutlass.Uint64(d_sh)), eff_d_dt)
            dd_acc = cutlass.Float32(0.0)
            for ni in cutlass.range_constexpr(N_rep):
                cl = cutlass.Int32(tCcC[(0, 0), 0, ni][1])
                col_b = cutlass.Uint64(cl) << cutlass.Uint64(1)
                x_pk0 = cutlass.Uint32(0)
                if p_v0:
                    x_pk0 = op.ld_g_b32(x_ptr + base_row0 + col_b)
                x0, x1 = op.unpack_io_x2(x_pk0, is_f16)
                dy0 = cutlass.Float32(sB2[cl, r0_loc])
                dy1 = cutlass.Float32(sB2[cl + cutlass.Int32(1), r0_loc])
                tCrC[(0, 0), 0, ni] = tCrC[(0, 0), 0, ni] + f_D * dy0
                tCrC[(1, 0), 0, ni] = tCrC[(1, 0), 0, ni] + f_D * dy1
                dd_acc = dd_acc + dy0 * x0 + dy1 * x1

                x_pk1 = cutlass.Uint32(0)
                if p_v1:
                    x_pk1 = op.ld_g_b32(x_ptr + base_row1 + col_b)
                x2, x3 = op.unpack_io_x2(x_pk1, is_f16)
                dy2 = cutlass.Float32(sB2[cl, r1_loc])
                dy3 = cutlass.Float32(sB2[cl + cutlass.Int32(1), r1_loc])
                tCrC[(0, 1), 0, ni] = tCrC[(0, 1), 0, ni] + f_D * dy2
                tCrC[(1, 1), 0, ni] = tCrC[(1, 1), 0, ni] + f_D * dy3
                dd_acc = dd_acc + dy2 * x2 + dy3 * x3

            for off in cutlass.range_constexpr(5):
                step = 16 >> off
                dd_acc = dd_acc + cute.arch.shuffle_sync_bfly(dd_acc, step, mask=0xFFFFFFFF, mask_and_clamp=31)
            if lane == cutlass.Uint32(0):
                sDD[cutlass.Int32(warp_id)] = dd_acc
            cute.arch.sync_threads()
            if tid == cutlass.Uint32(0):
                dd_tot = (sDD[0] + sDD[1]) + (sDD[2] + sDD[3])
                dd_idx = cutlass.Uint64(bch) * cutlass.Uint64(d_tiles) + cutlass.Uint64(
                    mt * cutlass.Uint32(P_tiles) + pt
                )
                op.st_g_f32(dD_part_ptr + (dd_idx << cutlass.Uint64(2)), dd_tot)

        for ni in cutlass.range_constexpr(N_rep):
            col_loc = cutlass.Uint32(tCcC[(0, 0), 0, ni][1])
            col_b = cutlass.Uint64(col_loc) << cutlass.Uint64(1)
            a0 = tCrC[(0, 0), 0, ni]
            a1 = tCrC[(1, 0), 0, ni]
            a2 = tCrC[(0, 1), 0, ni]
            a3 = tCrC[(1, 1), 0, ni]
            if cutlass.const_expr(doc):
                a0 = cutlass.select_(p_v0, a0, cutlass.Float32(0.0))
                a1 = cutlass.select_(p_v0, a1, cutlass.Float32(0.0))
                a2 = cutlass.select_(p_v1, a2, cutlass.Float32(0.0))
                a3 = cutlass.select_(p_v1, a3, cutlass.Float32(0.0))
            if p_t0:
                op.st_g_b32(dx_ptr + base_row0 + col_b, op.pack_io_x2(a0, a1, is_f16))
            if p_t1:
                op.st_g_b32(dx_ptr + base_row1 + col_b, op.pack_io_x2(a2, a3, is_f16))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dypre_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        dstates_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        dD_part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_dx_kernel(
            dypre_ptr, B_ptr, dt_eff_ptr, dA_cs_ptr, dstates_ptr, CB_ptr, D_ptr, x_ptr, dx_ptr, dD_part_ptr,
            doc_id_ptr, T, H, G, grp_sz, nchunks,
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
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_D": has_d_flag,
        "d_dtype": eff_d_dt,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 6. Stage-B5/B6: Shared dC (+ ddA_inter) / dB (+ ddt_state) Tensor-Core Kernel
# ---------------------------------------------------------------------------


def make_ssd_bwd_dc_or_db_kernel(
    is_db: bool = False,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for shared Tensor-Core ``dC`` (``is_db=False``) or ``dB`` (``is_db=True``)."""
    db_mode = bool(is_db)
    Q = int(chunk_size)
    P = int(headdim)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BM = 32
    BN = min(N, 64)
    M_tiles = Q // 32
    N_tiles = N // BN
    N_rep = BN // 16
    q_shift = 5 if Q == 32 else 6

    BK_p = 32
    P_iters = P // BK_p

    n_pairs = BN // 2
    np_mask = n_pairs - 1
    np_shift = 3 if n_pairs == 8 else (4 if n_pairs == 16 else 5)
    bc_k_step = 128 // n_pairs
    bc_k_iters = 32 // bc_k_step

    p2_wpr = BK_p // 2
    p2_w_mask = p2_wpr - 1
    p2_w_shift = 4 if p2_wpr == 16 else 5
    p2_rps = 128 // p2_wpr
    p2_a_iters = BM // p2_rps

    h_p_step = 128 // n_pairs
    h_p_iters = BK_p // h_p_step

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_bwd_dc_db_kernel(
        a_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        st_ptr: cutlass.Uint64,
        dCB_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sRed = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 64, alignment=16), (64,))
        if cutlass.const_expr(doc):
            sSeg = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Int32, Q + 4 if Q == 64 else Q, alignment=16),
                (Q + 4 if Q == 64 else Q,),
            )
        else:
            sSeg = None
        pA = cute.arch.alloc_smem(ab_dt, BM * 32, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, BN * 32, alignment=128)
        sA1 = cute.make_tensor(pA, op.make_swz_layout(BM, 32))
        sB1 = cute.make_tensor(pB, op.make_swz_layout(BN, 32))
        sA2 = sA1
        sB2 = sB1
        sA2_u32 = cute.recast_tensor(sA1, cutlass.Uint32)

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        wn = warp_id & cutlass.Uint32(1)
        tig = lane & cutlass.Uint32(3)

        bcg = cutlass.Uint32(cta_i)
        if cutlass.const_expr(N_tiles == 2):
            nt = bcg & cutlass.Uint32(1)
            bcg = bcg >> cutlass.Uint32(1)
        else:
            nt = cutlass.Uint32(0)
        if cutlass.const_expr(M_tiles == 2):
            mt = bcg & cutlass.Uint32(1)
            bcg = bcg >> cutlass.Uint32(1)
        else:
            mt = cutlass.Uint32(0)

        g = bcg % G
        bc = bcg // G
        c = bc % nchunks
        b = bc // nchunks
        t0 = c << cutlass.Uint32(q_shift)
        m0 = mt << cutlass.Uint32(5)
        n0 = nt * cutlass.Uint32(BN)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc):
            op.build_sseg_128(Q, tid, b, T, t0, doc_id_ptr, sSeg)
            if cutlass.const_expr(db_mode):
                se_raw = sSeg[Q - 1]
                seg_target = cutlass.select_(se_raw < cutlass.Int32(0), cutlass.Int32(-2), se_raw)
            else:
                seg_target = cutlass.Int32(0)
        else:
            seg_target = cutlass.Int32(0)

        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, BN)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((BM, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((BN, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrTot = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)
        tCrTot.fill(0.0)
        tCrHd = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)

        # --- Phase 1: Intra-chunk (dCB_G @ B for dC; dCB_G^T @ C for dB) ---
        dcb_base = dCB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        np_loc = tid & cutlass.Uint32(np_mask)
        k0_ld = tid >> cutlass.Uint32(np_shift)
        nloc = np_loc << cutlass.Uint32(1)
        nabs = n0 + nloc
        partner_ptr = C_ptr if cutlass.const_expr(db_mode) else B_ptr
        partner_np = partner_ptr + (
            (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
                * cutlass.Uint64(N)
                + cutlass.Uint64(nabs)
            )
            << cutlass.Uint64(1)
        )
        g_tstr = cutlass.Uint64(G) * cutlass.Uint64(N * 2)

        def _p1_stage(k_base, check_causal):
            kloc = tid & cutlass.Uint32(31)
            mloc0 = tid >> cutlass.Uint32(5)
            kabs = kloc + k_base
            if cutlass.const_expr(doc):
                seg_k = sSeg[cutlass.Int32(kabs)]
            for it in cutlass.range_constexpr(8):
                mloc = mloc0 + cutlass.Uint32(it * 4)
                mabs = m0 + mloc
                valid_m = cutlass.Boolean(True)
                if cutlass.const_expr(check_causal):
                    valid_m = (kabs >= mabs) if cutlass.const_expr(db_mode) else (kabs <= mabs)
                if cutlass.const_expr(doc):
                    seg_m = sSeg[cutlass.Int32(mabs)]
                    valid_m = valid_m & (seg_k >= cutlass.Int32(0)) & (seg_k == seg_m)
                val_m = ab_dt(0.0)
                if valid_m:
                    r_i = kabs if cutlass.const_expr(db_mode) else mabs
                    c_i = mabs if cutlass.const_expr(db_mode) else kabs
                    dcb_off = (((cutlass.Uint64(r_i) << cutlass.Uint64(q_shift)) + cutlass.Uint64(c_i)) << cutlass.Uint64(2))
                    val_m = ab_dt(op.ld_g_f32(dcb_base + dcb_off))
                sA1[cutlass.Int32(mloc), cutlass.Int32(kloc)] = val_m

            for it in cutlass.range_constexpr(bc_k_iters):
                kloc_p = k0_ld + cutlass.Uint32(it * bc_k_step)
                kabs_p = kloc_p + k_base
                inb_p = (t0 + kabs_p) < T
                if cutlass.const_expr(doc):
                    inb_p = inb_p & (sSeg[cutlass.Int32(kabs_p)] >= cutlass.Int32(0))
                pk = cutlass.Uint32(0)
                if inb_p:
                    pk = op.ld_g_b32(partner_np + cutlass.Uint64(kabs_p) * g_tstr)
                h0, h1 = op.u32_to_u16x2(pk)
                sB1[cutlass.Int32(nloc), cutlass.Int32(kloc_p)] = op.u16_to_ab(h0, is_f16)
                sB1[cutlass.Int32(nloc + cutlass.Uint32(1)), cutlass.Int32(kloc_p)] = op.u16_to_ab(h1, is_f16)
            cute.arch.sync_threads()
            op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA1, sB1, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrTot, 32)

        if cutlass.const_expr(Q == 32):
            _p1_stage(cutlass.Uint32(0), True)
        elif cutlass.const_expr(not db_mode):
            _p1_stage(cutlass.Uint32(0), True)
            if mt != cutlass.Uint32(0):
                cute.arch.sync_threads()
                _p1_stage(cutlass.Uint32(32), True)
        else:
            if mt == cutlass.Uint32(0):
                _p1_stage(cutlass.Uint32(32), False)
                cute.arch.sync_threads()
            _p1_stage(m0, True)

        # Pre-cache self reference (C for dC, B for dB) in registers for per-head dot product
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
        r0 = m0 + cutlass.Uint32(r0_loc)
        t0_r0 = t0 + r0
        p_ref0 = t0_r0 < T
        p_ref1 = (t0_r0 + cutlass.Uint32(8)) < T
        if cutlass.const_expr(doc):
            p_ref0 = p_ref0 & (sSeg[cutlass.Int32(r0)] >= cutlass.Int32(0))
            p_ref1 = p_ref1 & (sSeg[cutlass.Int32(r0) + cutlass.Int32(8)] >= cutlass.Int32(0))

        ref_row0 = (
            (
                (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0_r0)) * cutlass.Uint64(G)
                + cutlass.Uint64(g)
            )
            * cutlass.Uint64(N)
            + cutlass.Uint64(n0)
        ) << cutlass.Uint64(1)
        ref_row1 = ref_row0 + cutlass.Uint64(G) * cutlass.Uint64(8 * N * 2)

        ref_ptr = B_ptr if cutlass.const_expr(db_mode) else C_ptr
        tRef0 = cute.make_rmem_tensor((N_rep,), cutlass.Uint32)
        tRef1 = cute.make_rmem_tensor((N_rep,), cutlass.Uint32)
        for ni in cutlass.range_constexpr(N_rep):
            col_b = cutlass.Uint64(cutlass.Uint32(tCcC[(0, 0), 0, ni][1])) << cutlass.Uint64(1)
            rpk0 = cutlass.Uint32(0)
            if p_ref0:
                rpk0 = op.ld_g_b32(ref_ptr + ref_row0 + col_b)
            tRef0[ni] = rpk0
            rpk1 = cutlass.Uint32(0)
            if p_ref1:
                rpk1 = op.ld_g_b32(ref_ptr + ref_row1 + col_b)
            tRef1[ni] = rpk1

        # --- Phase 2: Loop h_off = 0..grp_sz-1 ---
        wloc2 = tid & cutlass.Uint32(p2_w_mask)
        r0_ld2 = tid >> cutlass.Uint32(p2_w_shift)
        wbyte2 = cutlass.Uint64(wloc2) << cutlass.Uint64(2)
        tm0 = t0 + m0
        h_tstr = cutlass.Uint64(H) * cutlass.Uint64(P * 2)
        p0_ld = tid >> cutlass.Uint32(np_shift)
        h0 = g * grp_sz

        for h_off in cutlass.range(grp_sz, unroll=1):
            h = h0 + h_off
            bch = bc * H + h
            a_base = (
                a_ptr
                + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tm0)) * cutlass.Uint64(H) + cutlass.Uint64(h))
                * cutlass.Uint64(P * 2)
                + wbyte2
            )
            st_base = st_ptr + (
                (cutlass.Uint64(bch) * cutlass.Uint64(P * N) + cutlass.Uint64(nabs)) << cutlass.Uint64(2)
            )

            tCrHd.fill(0.0)
            if cutlass.const_expr(P_iters >= 4 and BN == 64):
                for kb in cutlass.range(P_iters, unroll=1):
                    a_poff = cutlass.Uint64(kb) * cutlass.Uint64(BK_p * 2)
                    st_poff = cutlass.Uint64(kb) * cutlass.Uint64(BK_p * N * 4)
                    cute.arch.sync_threads()
                    for it in cutlass.range_constexpr(p2_a_iters):
                        r = r0_ld2 + cutlass.Uint32(it * p2_rps)
                        inb_a = (tm0 + r) < T
                        if cutlass.const_expr(doc):
                            inb_a = inb_a & (sSeg[cutlass.Int32(m0 + r)] == seg_target)
                        v_a = cutlass.Uint32(0)
                        if inb_a:
                            v_a = op.ld_g_b32(a_base + cutlass.Uint64(r) * h_tstr + a_poff)
                        sA2_u32[cutlass.Int32(r), cutlass.Int32(wloc2)] = v_a

                    for it in cutlass.range_constexpr(h_p_iters):
                        p_loc = p0_ld + cutlass.Uint32(it * h_p_step)
                        f0, f1 = op.ld_g_v2_f32(st_base + cutlass.Uint64(p_loc) * cutlass.Uint64(N * 4) + st_poff)
                        sB2[cutlass.Int32(nloc), cutlass.Int32(p_loc)] = ab_dt(f0)
                        sB2[cutlass.Int32(nloc + cutlass.Uint32(1)), cutlass.Int32(p_loc)] = ab_dt(f1)
                    cute.arch.sync_threads()
                    op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA2, sB2, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrHd, BK_p)
            else:
                for kb in cutlass.range_constexpr(P_iters):
                    a_poff = cutlass.Uint64(kb * BK_p * 2)
                    st_poff = cutlass.Uint64(kb * BK_p * N * 4)
                    cute.arch.sync_threads()
                    for it in cutlass.range_constexpr(p2_a_iters):
                        r = r0_ld2 + cutlass.Uint32(it * p2_rps)
                        inb_a = (tm0 + r) < T
                        if cutlass.const_expr(doc):
                            inb_a = inb_a & (sSeg[cutlass.Int32(m0 + r)] == seg_target)
                        v_a = cutlass.Uint32(0)
                        if inb_a:
                            v_a = op.ld_g_b32(a_base + cutlass.Uint64(r) * h_tstr + a_poff)
                        sA2_u32[cutlass.Int32(r), cutlass.Int32(wloc2)] = v_a

                    for it in cutlass.range_constexpr(h_p_iters):
                        p_loc = p0_ld + cutlass.Uint32(it * h_p_step)
                        f0, f1 = op.ld_g_v2_f32(st_base + cutlass.Uint64(p_loc) * cutlass.Uint64(N * 4) + st_poff)
                        sB2[cutlass.Int32(nloc), cutlass.Int32(p_loc)] = ab_dt(f0)
                        sB2[cutlass.Int32(nloc + cutlass.Uint32(1)), cutlass.Int32(p_loc)] = ab_dt(f1)
                    cute.arch.sync_threads()
                    op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA2, sB2, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrHd, BK_p)

            da_base = dA_cs_ptr + (cutlass.Uint64(bch) << cutlass.Uint64(q_shift + 2))
            r0_b = cutlass.Uint64(r0) << cutlass.Uint64(2)
            dot0 = cutlass.Float32(0.0)
            dot1 = cutlass.Float32(0.0)
            if cutlass.const_expr(doc):
                p_seg0 = (t0 + r0) < T
                p_seg0 = p_seg0 & (sSeg[cutlass.Int32(r0)] == seg_target)
                p_seg1 = (t0 + r0 + cutlass.Uint32(8)) < T
                p_seg1 = p_seg1 & (sSeg[cutlass.Int32(r0) + cutlass.Int32(8)] == seg_target)
            else:
                p_seg0 = cutlass.Boolean(True)
                p_seg1 = cutlass.Boolean(True)

            if cutlass.const_expr(not db_mode):
                da0 = op.ld_g_f32(da_base + r0_b)
                da1 = op.ld_g_f32(da_base + r0_b + cutlass.Uint64(32))
                if cutlass.const_expr(doc):
                    da0 = cutlass.select_(p_seg0, da0, cutlass.Float32(0.0))
                    da1 = cutlass.select_(p_seg1, da1, cutlass.Float32(0.0))
                e0 = op.exp_ftz_f32(da0)
                e1 = op.exp_ftz_f32(da1)
                if cutlass.const_expr(doc):
                    e0 = cutlass.select_(p_seg0, e0, cutlass.Float32(0.0))
                    e1 = cutlass.select_(p_seg1, e1, cutlass.Float32(0.0))

                for ni in cutlass.range_constexpr(N_rep):
                    h00 = tCrHd[(0, 0), 0, ni] * e0
                    h10 = tCrHd[(1, 0), 0, ni] * e0
                    h01 = tCrHd[(0, 1), 0, ni] * e1
                    h11 = tCrHd[(1, 1), 0, ni] * e1
                    if cutlass.const_expr(doc):
                        h00 = cutlass.select_(p_seg0, h00, cutlass.Float32(0.0))
                        h10 = cutlass.select_(p_seg0, h10, cutlass.Float32(0.0))
                        h01 = cutlass.select_(p_seg1, h01, cutlass.Float32(0.0))
                        h11 = cutlass.select_(p_seg1, h11, cutlass.Float32(0.0))
                    tCrTot[(0, 0), 0, ni] = tCrTot[(0, 0), 0, ni] + h00
                    tCrTot[(1, 0), 0, ni] = tCrTot[(1, 0), 0, ni] + h10
                    tCrTot[(0, 1), 0, ni] = tCrTot[(0, 1), 0, ni] + h01
                    tCrTot[(1, 1), 0, ni] = tCrTot[(1, 1), 0, ni] + h11
                    rf0, rf1 = op.unpack_io_x2(tRef0[ni], is_f16)
                    dot0 = dot0 + h00 * rf0 + h10 * rf1
                    rf2, rf3 = op.unpack_io_x2(tRef1[ni], is_f16)
                    dot1 = dot1 + h01 * rf2 + h11 * rf3
            else:
                da_end = op.ld_g_f32(da_base + cutlass.Uint64((Q - 1) * 4))
                d0 = da_end - op.ld_g_f32(da_base + r0_b)
                d1 = da_end - op.ld_g_f32(da_base + r0_b + cutlass.Uint64(32))
                if cutlass.const_expr(doc):
                    d0 = cutlass.select_(p_seg0, d0, cutlass.Float32(0.0))
                    d1 = cutlass.select_(p_seg1, d1, cutlass.Float32(0.0))
                e0 = op.exp_ftz_f32(d0)
                e1 = op.exp_ftz_f32(d1)
                if cutlass.const_expr(doc):
                    e0 = cutlass.select_(p_seg0, e0, cutlass.Float32(0.0))
                    e1 = cutlass.select_(p_seg1, e1, cutlass.Float32(0.0))
                dt_base = dt_eff_ptr + (cutlass.Uint64(bch) << cutlass.Uint64(q_shift + 2)) + r0_b
                dt0 = op.ld_g_f32(dt_base)
                dt1 = op.ld_g_f32(dt_base + cutlass.Uint64(32))

                for ni in cutlass.range_constexpr(N_rep):
                    h00 = tCrHd[(0, 0), 0, ni] * e0
                    h10 = tCrHd[(1, 0), 0, ni] * e0
                    h01 = tCrHd[(0, 1), 0, ni] * e1
                    h11 = tCrHd[(1, 1), 0, ni] * e1
                    if cutlass.const_expr(doc):
                        h00 = cutlass.select_(p_seg0, h00, cutlass.Float32(0.0))
                        h10 = cutlass.select_(p_seg0, h10, cutlass.Float32(0.0))
                        h01 = cutlass.select_(p_seg1, h01, cutlass.Float32(0.0))
                        h11 = cutlass.select_(p_seg1, h11, cutlass.Float32(0.0))
                    rf0, rf1 = op.unpack_io_x2(tRef0[ni], is_f16)
                    dot0 = dot0 + h00 * rf0 + h10 * rf1
                    rf2, rf3 = op.unpack_io_x2(tRef1[ni], is_f16)
                    dot1 = dot1 + h01 * rf2 + h11 * rf3
                    tCrTot[(0, 0), 0, ni] = tCrTot[(0, 0), 0, ni] + h00 * dt0
                    tCrTot[(1, 0), 0, ni] = tCrTot[(1, 0), 0, ni] + h10 * dt0
                    tCrTot[(0, 1), 0, ni] = tCrTot[(0, 1), 0, ni] + h01 * dt1
                    tCrTot[(1, 1), 0, ni] = tCrTot[(1, 1), 0, ni] + h11 * dt1

            # Deterministic row reduction of dot0, dot1 across tig (offsets 1, 2) + wn (SMEM)
            dot0 = dot0 + cute.arch.shuffle_sync_bfly(dot0, 1, mask=0xFFFFFFFF, mask_and_clamp=31)
            dot0 = dot0 + cute.arch.shuffle_sync_bfly(dot0, 2, mask=0xFFFFFFFF, mask_and_clamp=31)
            dot1 = dot1 + cute.arch.shuffle_sync_bfly(dot1, 1, mask=0xFFFFFFFF, mask_and_clamp=31)
            dot1 = dot1 + cute.arch.shuffle_sync_bfly(dot1, 2, mask=0xFFFFFFFF, mask_and_clamp=31)
            if tig == cutlass.Uint32(0):
                wn_off = cutlass.Int32(wn) << cutlass.Int32(5)
                sRed[wn_off + r0_loc] = dot0
                sRed[wn_off + r0_loc + cutlass.Int32(8)] = dot1
            cute.arch.sync_threads()
            if tid < cutlass.Uint32(32):
                ti_i = cutlass.Int32(tid)
                d_tot = sRed[ti_i] + sRed[ti_i + cutlass.Int32(32)]
                p_idx = (
                    ((cutlass.Uint64(bch) * cutlass.Uint64(N_tiles) + cutlass.Uint64(nt)) << cutlass.Uint64(q_shift))
                    + cutlass.Uint64(m0 + tid)
                )
                op.st_g_f32(part_ptr + (p_idx << cutlass.Uint64(2)), d_tot)

        # Epilogue: recompute output row offsets & store dC or dB [B, T, G, N] via b32
        t0_epi = t0 + r0
        p_t0 = t0_epi < T
        p_t1 = (t0_epi + cutlass.Uint32(8)) < T
        out_row0 = (
            (
                (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0_epi)) * cutlass.Uint64(G)
                + cutlass.Uint64(g)
            )
            * cutlass.Uint64(N)
            + cutlass.Uint64(n0)
        ) << cutlass.Uint64(1)
        out_row1 = out_row0 + cutlass.Uint64(G) * cutlass.Uint64(8 * N * 2)
        if cutlass.const_expr(doc):
            p_v0 = p_t0 & (sSeg[cutlass.Int32(r0)] >= cutlass.Int32(0))
            p_v1 = p_t1 & (sSeg[cutlass.Int32(r0) + cutlass.Int32(8)] >= cutlass.Int32(0))
        else:
            p_v0 = p_t0
            p_v1 = p_t1

        for ni in cutlass.range_constexpr(N_rep):
            col_b = cutlass.Uint64(cutlass.Uint32(tCcC[(0, 0), 0, ni][1])) << cutlass.Uint64(1)
            a0 = tCrTot[(0, 0), 0, ni]
            a1 = tCrTot[(1, 0), 0, ni]
            a2 = tCrTot[(0, 1), 0, ni]
            a3 = tCrTot[(1, 1), 0, ni]
            if cutlass.const_expr(doc):
                a0 = cutlass.select_(p_v0, a0, cutlass.Float32(0.0))
                a1 = cutlass.select_(p_v0, a1, cutlass.Float32(0.0))
                a2 = cutlass.select_(p_v1, a2, cutlass.Float32(0.0))
                a3 = cutlass.select_(p_v1, a3, cutlass.Float32(0.0))
            if p_t0:
                op.st_g_b32(out_ptr + out_row0 + col_b, op.pack_io_x2(a0, a1, is_f16))
            if p_t1:
                op.st_g_b32(out_ptr + out_row1 + col_b, op.pack_io_x2(a2, a3, is_f16))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        a_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        st_ptr: cutlass.Uint64,
        dCB_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_dc_db_kernel(
            a_ptr, B_ptr, C_ptr, dt_eff_ptr, dA_cs_ptr, st_ptr, dCB_ptr, out_ptr, part_ptr, doc_id_ptr,
            T, H, G, grp_sz, nchunks,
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
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "is_db": db_mode,
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 7. Stage-B7: Reverse Suffix Sum ddt + Chunk dA / ddt_bias Partials
# ---------------------------------------------------------------------------


def make_ssd_bwd_ddt_dA_kernel(
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    n_tiles: int = 1,
    has_doc_id: bool = False,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Stage-B7 reverse-suffix-sum ``ddt`` + ``dA``/``dbias`` partials."""
    Q = int(chunk_size)
    nt = int(n_tiles)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if dt_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_dtype must be in {_FP32_OR_LOWP}, got {dt_dtype!r}")
    if dt_bias_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_bias_dtype must be in {_FP32_OR_LOWP}, got {dt_bias_dtype!r}")
    if nt not in (1, 2):
        raise ValueError(f"n_tiles must be 1 or 2, got {n_tiles!r}")

    hb = bool(has_dt_bias)
    eff_bias_dt = dt_bias_dtype if hb else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl)
    need_raw = sp or lim
    q_shift = 5 if Q == 32 else 6
    dt_sh = _elem_shift(dt_dtype)
    bias_sh = _elem_shift(eff_bias_dt)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.jit
    def _q_reduce(val, s_w, l):
        out = val
        for off in cutlass.range_constexpr(5):
            step = 16 >> off
            out = out + cute.arch.shuffle_sync_bfly(out, step, mask=0xFFFFFFFF, mask_and_clamp=31)
        if cutlass.const_expr(Q == 64):
            cute.arch.sync_threads()
            if l == cutlass.Uint32(0):
                s_w[0] = out
            if l == cutlass.Uint32(32):
                s_w[1] = out
            cute.arch.sync_threads()
            out = s_w[0] + s_w[1]
        return out

    @cute.kernel
    def _ssd_bwd_ddt_dA_kernel(
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        ddA_sp_ptr: cutlass.Uint64,
        ddA_intra0_ptr: cutlass.Uint64,
        ddA_intra1_ptr: cutlass.Uint64,
        ddt_intra0_ptr: cutlass.Uint64,
        ddt_intra1_ptr: cutlass.Uint64,
        ddA_inter_ptr: cutlass.Uint64,
        ddt_state_ptr: cutlass.Uint64,
        ddt_out_ptr: cutlass.Uint64,
        dA_part_ptr: cutlass.Uint64,
        dbias_part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
    ):
        if cutlass.const_expr(Q == 64):
            s_w = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 2, alignment=16), (2,))
            if cutlass.const_expr(doc):
                s_seg_w0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 3, alignment=16), (3,))
            else:
                s_seg_w0 = None
        else:
            s_w = None
            s_seg_w0 = None

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        idx = cutlass.Uint32(cta_i)
        l = cutlass.Uint32(tid_i)
        lane = l & cutlass.Uint32(31)

        h = idx % H
        bc = idx // H
        c = bc % nchunks
        b = bc // nchunks
        t0 = c << cutlass.Uint32(q_shift)
        t = t0 + l
        p_inb = t < T

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc):
            doc_cur, seg_id = op.build_chunk_seg_regs(Q, l, b, T, t0, doc_id_ptr, s_seg_w0)
            p_valid = p_inb & (doc_cur >= cutlass.Int32(0))
        else:
            doc_cur = cutlass.Int32(0)
            seg_id = cutlass.Int32(0)
            p_valid = p_inb

        # Load intra, inter, and state partials
        off = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift)) + cutlass.Uint64(l)) << cutlass.Uint64(2)
        f_dt_eff = op.ld_g_f32(dt_eff_ptr + off)
        f_ddA_cs = op.ld_g_f32(ddA_intra0_ptr + off)
        f_ddt_dir = op.ld_g_f32(ddt_intra0_ptr + off)

        if cutlass.const_expr(Q == 64):
            f_ddA_cs = f_ddA_cs + op.ld_g_f32(ddA_intra1_ptr + off)
            if l < cutlass.Uint32(32):
                off32 = ((cutlass.Uint64(idx) << cutlass.Uint64(5)) + cutlass.Uint64(l)) << cutlass.Uint64(2)
                f_ddt_dir = f_ddt_dir + op.ld_g_f32(ddt_intra1_ptr + off32)

        if cutlass.const_expr(nt == 1):
            f_ddA_cs = f_ddA_cs + op.ld_g_f32(ddA_inter_ptr + off)
            f_ddt_st = op.ld_g_f32(ddt_state_ptr + off)
        else:
            nt_off = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift + 1)) + cutlass.Uint64(l)) << cutlass.Uint64(2)
            f_ddA_cs = (
                f_ddA_cs
                + op.ld_g_f32(ddA_inter_ptr + nt_off)
                + op.ld_g_f32(ddA_inter_ptr + nt_off + cutlass.Uint64(Q * 4))
            )
            f_ddt_st = op.ld_g_f32(ddt_state_ptr + nt_off) + op.ld_g_f32(
                ddt_state_ptr + nt_off + cutlass.Uint64(Q * 4)
            )

        # u_l = dt_eff[l] * ddt_st[l] (masked on OOB / padding), sum into Q - 1
        f_ddt_dir = f_ddt_dir + f_ddt_st
        f_u = cutlass.select_(p_valid, f_dt_eff * f_ddt_st, cutlass.Float32(0.0))
        f_ddA_cs = f_ddA_cs - f_u
        f_u_sum = _q_reduce(f_u, s_w, l)

        if l == cutlass.Uint32(Q - 1):
            f_ddA_cs = f_ddA_cs + f_u_sum
            sp_base = ddA_sp_ptr + ((cutlass.Uint64(idx) * cutlass.Uint64(pn_blocks)) << cutlass.Uint64(2))
            f_sp_sum = cutlass.Float32(0.0)
            for pb in cutlass.range(pn_blocks, unroll=1):
                f_sp_sum = f_sp_sum + op.ld_g_f32(sp_base + (cutlass.Uint64(pb) << cutlass.Uint64(2)))
            f_ddA_cs = f_ddA_cs + f_sp_sum

        # Exact reverse suffix sum: ddA[l] = sum_{m=l}^{seg_end} ddA_cs[m]
        for off_i in cutlass.range_constexpr(5):
            step = 1 << off_i
            shf_v = cute.arch.shuffle_sync_down(f_ddA_cs, step, mask=0xFFFFFFFF, mask_and_clamp=31)
            ok = (lane + cutlass.Uint32(step)) < cutlass.Uint32(32)
            if cutlass.const_expr(doc):
                shf_seg = cute.arch.shuffle_sync_down(seg_id, step, mask=0xFFFFFFFF, mask_and_clamp=31)
                ok = ok & (seg_id == shf_seg)
            f_ddA_cs = cutlass.select_(ok, f_ddA_cs + shf_v, f_ddA_cs)

        if cutlass.const_expr(Q == 64):
            cute.arch.sync_threads()
            if l == cutlass.Uint32(32):
                s_w[0] = f_ddA_cs
                if cutlass.const_expr(doc):
                    s_seg_w0[2] = seg_id
            cute.arch.sync_threads()
            if l < cutlass.Uint32(32):
                add_w = cutlass.Boolean(True)
                if cutlass.const_expr(doc):
                    add_w = seg_id == s_seg_w0[2]
                if add_w:
                    f_ddA_cs = f_ddA_cs + s_w[0]

        # Chain rule through dA = dt_eff * A, dt_limit, dt_softplus, dt_bias
        f_dA_c = cutlass.Float32(0.0)
        f_du = cutlass.Float32(0.0)
        if p_inb:
            dt_off = (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t)) * cutlass.Uint64(H) + cutlass.Uint64(h))
                << cutlass.Uint64(dt_sh)
            )
            if p_valid:
                if cutlass.const_expr(doc):
                    if t > cutlass.Uint32(0):
                        d_prev = op.ld_g_s32(
                            doc_id_ptr
                            + (
                                (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t - cutlass.Uint32(1)))
                                << cutlass.Uint64(2)
                            )
                        )
                        f_ddA_cs = cutlass.select_(doc_cur == d_prev, f_ddA_cs, cutlass.Float32(0.0))

                f_A = op.ld_g_f32(A_ptr + (cutlass.Uint64(h) << cutlass.Uint64(2)))
                f_dA_c = f_ddA_cs * f_dt_eff
                f_du = f_ddA_cs * f_A + f_ddt_dir

                if cutlass.const_expr(need_raw):
                    f_uraw = op.ld_scalar_f32(dt_ptr + dt_off, dt_dtype)
                    if cutlass.const_expr(hb):
                        f_uraw = f_uraw + op.ld_scalar_f32(
                            dt_bias_ptr + (cutlass.Uint64(h) << cutlass.Uint64(bias_sh)), eff_bias_dt
                        )
                else:
                    f_uraw = cutlass.Float32(0.0)

                if cutlass.const_expr(lim):
                    f_v = op.softplus_f32(f_uraw) if cutlass.const_expr(sp) else f_uraw
                    f_du = op.clamp_subgrad_f32(f_du, f_v, dt_min, dt_max)
                if cutlass.const_expr(sp):
                    f_du = f_du * op.sigmoid_f32(f_uraw)

            op.st_scalar_f32(ddt_out_ptr + dt_off, f_du, dt_dtype)

        # Deterministic Q-thread chunk reductions for dA_part & optional dbias_part
        da_sum = _q_reduce(f_dA_c, s_w, l)
        if l == cutlass.Uint32(0):
            op.st_g_f32(dA_part_ptr + (cutlass.Uint64(idx) << cutlass.Uint64(2)), da_sum)

        if cutlass.const_expr(hb):
            db_sum = _q_reduce(f_du, s_w, l)
            if l == cutlass.Uint32(0):
                op.st_g_f32(dbias_part_ptr + (cutlass.Uint64(idx) << cutlass.Uint64(2)), db_sum)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        ddA_sp_ptr: cutlass.Uint64,
        ddA_intra0_ptr: cutlass.Uint64,
        ddA_intra1_ptr: cutlass.Uint64,
        ddt_intra0_ptr: cutlass.Uint64,
        ddt_intra1_ptr: cutlass.Uint64,
        ddA_inter_ptr: cutlass.Uint64,
        ddt_state_ptr: cutlass.Uint64,
        ddt_out_ptr: cutlass.Uint64,
        dA_part_ptr: cutlass.Uint64,
        dbias_part_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_ddt_dA_kernel(
            dt_ptr, A_ptr, dt_bias_ptr, dt_eff_ptr, ddA_sp_ptr, ddA_intra0_ptr, ddA_intra1_ptr,
            ddt_intra0_ptr, ddt_intra1_ptr, ddA_inter_ptr, ddt_state_ptr, ddt_out_ptr, dA_part_ptr,
            dbias_part_ptr, doc_id_ptr, T, H, nchunks, pn_blocks, dt_min, dt_max,
        ).launch(grid=(grid_x, 1, 1), block=(Q, 1, 1), stream=stream, use_pdl=use_pdl)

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
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(8),
        cutlass.Float32(0.0),
        cutlass.Float32(1e9),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "dt_dtype": dt_dtype,
        "has_dt_bias": hb,
        "dt_bias_dtype": eff_bias_dt,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "n_tiles": nt,
        "has_doc_id": doc,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 8. Stage-B8: Deterministic 256-Thread Per-Head Reduction (dA, ddt_bias, dD)
# ---------------------------------------------------------------------------


def make_ssd_bwd_reduce_head_kernel(
    has_dt_bias: bool = False,
    has_D: bool = False,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for deterministic 256-thread per-head reduction."""
    hb = bool(has_dt_bias)
    hd = bool(has_D)
    use_pdl = bool(pdl)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.jit
    def _cta_reduce_256(acc, s_red, warp_id, lane):
        val = acc
        for off in cutlass.range_constexpr(5):
            step = 16 >> off
            val = val + cute.arch.shuffle_sync_bfly(val, step, mask=0xFFFFFFFF, mask_and_clamp=31)
        if lane == cutlass.Uint32(0):
            s_red[cutlass.Int32(warp_id)] = val
        cute.arch.sync_threads()
        out = cutlass.Float32(0.0)
        if (warp_id == cutlass.Uint32(0)) & (lane == cutlass.Uint32(0)):
            s01 = s_red[0] + s_red[1]
            s23 = s_red[2] + s_red[3]
            s45 = s_red[4] + s_red[5]
            s67 = s_red[6] + s_red[7]
            out = (s01 + s23) + (s45 + s67)
        return out

    @cute.kernel
    def _ssd_bwd_reduce_head_kernel(
        dA_part_ptr: cutlass.Uint64,
        dbias_part_ptr: cutlass.Uint64,
        dD_part_ptr: cutlass.Uint64,
        dA_out_ptr: cutlass.Uint64,
        dbias_out_ptr: cutlass.Uint64,
        dD_out_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        Bnc: cutlass.Uint32,
        d_tiles: cutlass.Uint32,
    ):
        s_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), (8,))

        h_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        h = cutlass.Uint32(h_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        h64 = cutlass.Uint64(h)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # 1. dA_out[h] = sum_{i=0..Bnc-1} dA_part[i * H + h]
        acc = cutlass.Float32(0.0)
        i = tid
        while i < Bnc:
            off = (cutlass.Uint64(i) * cutlass.Uint64(H) + h64) << cutlass.Uint64(2)
            acc = acc + op.ld_g_f32(dA_part_ptr + off)
            i = i + cutlass.Uint32(256)
        tot_da = _cta_reduce_256(acc, s_red, warp_id, lane)
        if tid == cutlass.Uint32(0):
            op.st_g_f32(dA_out_ptr + (h64 << cutlass.Uint64(2)), tot_da)

        # 2. Optional dbias_out[h]
        if cutlass.const_expr(hb):
            cute.arch.sync_threads()
            acc_b = cutlass.Float32(0.0)
            ib = tid
            while ib < Bnc:
                off = (cutlass.Uint64(ib) * cutlass.Uint64(H) + h64) << cutlass.Uint64(2)
                acc_b = acc_b + op.ld_g_f32(dbias_part_ptr + off)
                ib = ib + cutlass.Uint32(256)
            tot_db = _cta_reduce_256(acc_b, s_red, warp_id, lane)
            if tid == cutlass.Uint32(0):
                op.st_g_f32(dbias_out_ptr + (h64 << cutlass.Uint64(2)), tot_db)

        # 3. Optional dD_out[h]
        if cutlass.const_expr(hd):
            cute.arch.sync_threads()
            acc_d = cutlass.Float32(0.0)
            md = Bnc * d_tiles
            id_ = tid
            while id_ < md:
                bc_i = id_ // d_tiles
                dt_i = id_ % d_tiles
                off = (
                    (cutlass.Uint64(bc_i) * cutlass.Uint64(H) + h64) * cutlass.Uint64(d_tiles) + cutlass.Uint64(dt_i)
                ) << cutlass.Uint64(2)
                acc_d = acc_d + op.ld_g_f32(dD_part_ptr + off)
                id_ = id_ + cutlass.Uint32(256)
            tot_dd = _cta_reduce_256(acc_d, s_red, warp_id, lane)
            if tid == cutlass.Uint32(0):
                op.st_g_f32(dD_out_ptr + (h64 << cutlass.Uint64(2)), tot_dd)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dA_part_ptr: cutlass.Uint64,
        dbias_part_ptr: cutlass.Uint64,
        dD_part_ptr: cutlass.Uint64,
        dA_out_ptr: cutlass.Uint64,
        dbias_out_ptr: cutlass.Uint64,
        dD_out_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        Bnc: cutlass.Uint32,
        d_tiles: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_bwd_reduce_head_kernel(
            dA_part_ptr, dbias_part_ptr, dD_part_ptr, dA_out_ptr, dbias_out_ptr, dD_out_ptr, H, Bnc, d_tiles
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"has_dt_bias": hb, "has_D": hd, "pdl": use_pdl}
