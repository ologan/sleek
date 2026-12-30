# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL 4.9 (FrontendNext) factory for coalesced sparse-column residual addition.

Computes ``out[m, out_col_offset + n] = epilogue(out[m, out_col_offset + n] + sum_{j=0}^{k_hot-1}
x[m, col_indices[j]] * delta_w[j, n])`` with:
  - ``block=(128, 1, 1)``, ``tile_m=4``, ``tile_n=256``, chunked in ``k_hot`` steps of ``16``.
  - ``256 B`` SMEM ONLY (``sm_x[4 * 16]`` FP32; no ``sm_idx`` in SMEM -> zero intra-CTA RAW race).
  - Two unconditional ``arch.sync_threads()`` inside the ``j0`` loop (``SLK-BAR-002`` clean).
  - Coalesced ``vec2`` (``bf16x2`` / ``f16x2`` / ``f32x2``) loads/stores when ``N``, ``out_stride``,
    and ``out_col_offset`` are even and ``out``/``delta_w`` satisfy dtype-aware natural alignment
    (``8 B`` for ``float32``, ``4 B`` for ``bfloat16``/``float16``); clean coalesced scalar fallback
    otherwise.
  - ``epilogue="relu2"`` preserves ``NaN`` via ``max.NaN.f32``.
  - Unconditional ``griddepcontrol.wait`` at entry and ``griddepcontrol.launch_dependents`` at the
    single exit when ``pdl=True`` (``SLK-PDL-003`` + ``entry_wait_ok=True`` clean).

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` for CuTe 4.9.0 FrontendNext.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside factory).
  - ``0 B`` local-memory stack spills across Blackwell targets.
"""

from ._cute_ops import _ops

_SPARSE_COL_DTYPES = ("bfloat16", "float16", "float32")
_SPARSE_COL_EPILOGUES = ("none", "relu2")
_TILE_M = 4
_TILE_N = 256
_K_CHUNK = 16


def make_sparse_col_residual_kernel(
    dtype="bfloat16",
    epilogue="none",
    pdl=True,
):
    """Build CuTe DSL sparse-column residual kernel factory (``0 B`` spills, ``256 B`` SMEM)."""
    if not isinstance(dtype, str):
        raise TypeError(f"make_sparse_col_residual_kernel: dtype must be a str, got {type(dtype).__name__}")
    dt = dtype.strip().lower()
    if dt not in _SPARSE_COL_DTYPES:
        raise ValueError(
            f"make_sparse_col_residual_kernel: dtype must be in {_SPARSE_COL_DTYPES}, got {dtype!r}"
        )
    if not isinstance(epilogue, str):
        raise TypeError(f"make_sparse_col_residual_kernel: epilogue must be a str, got {type(epilogue).__name__}")
    epi = epilogue.strip().lower()
    if epi not in _SPARSE_COL_EPILOGUES:
        raise ValueError(
            f"make_sparse_col_residual_kernel: epilogue must be in {_SPARSE_COL_EPILOGUES}, got {epilogue!r}"
        )
    if not isinstance(pdl, bool):
        raise TypeError(f"make_sparse_col_residual_kernel: pdl must be a bool, got {type(pdl).__name__}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    is_f32 = dt == "float32"
    elem_bytes = 4 if is_f32 else 2
    vec2_align_mask = 7 if is_f32 else 3
    use_relu2 = epi == "relu2"
    use_pdl = pdl

    @cute.kernel
    def _sparse_col_residual_kernel(
        out_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_hot: cutlass.Uint32,
        out_stride: cutlass.Uint32,
        out_col_offset: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        smem = cutlass.memory.SmemAllocator()
        sm_x = smem.allocate_tensor(cutlass.Float32, cute.make_layout(64), 16)
        sm_x_base = op.smem_ptr_u32(sm_x.iterator)

        tid_i, _, _ = arch.thread_idx()
        bx_i, by_i, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        bx = cutlass.Uint32(bx_i)
        by = cutlass.Uint32(by_i)

        m0 = by << cutlass.Uint32(2)
        n_tile = bx << cutlass.Uint32(8)

        c_v = n_tile + (tid << cutlass.Uint32(1))
        c0_s = n_tile + tid
        c1_s = c0_s + cutlass.Uint32(128)

        p_cv = c_v < N
        p_c0_s = c0_s < N
        p_c1_s = c1_s < N
        p_cv_u = cutlass.select_(p_cv, cutlass.Uint32(1), cutlass.Uint32(0))
        p_c0_su = cutlass.select_(p_c0_s, cutlass.Uint32(1), cutlass.Uint32(0))
        p_c1_su = cutlass.select_(p_c1_s, cutlass.Uint32(1), cutlass.Uint32(0))

        u_one = cutlass.Uint32(1)
        u_zero = cutlass.Uint32(0)
        align_m = cutlass.Uint64(vec2_align_mask)
        use_vec2 = (
            ((N & u_one) == u_zero)
            & ((out_stride & u_one) == u_zero)
            & ((out_col_offset & u_one) == u_zero)
            & ((out_ptr & align_m) == cutlass.Uint64(0))
            & ((dw_ptr & align_m) == cutlass.Uint64(0))
        )

        p_r0 = m0 < M
        p_r1 = (m0 + cutlass.Uint32(1)) < M
        p_r2 = (m0 + cutlass.Uint32(2)) < M
        p_r3 = (m0 + cutlass.Uint32(3)) < M

        elem_b_u64 = cutlass.Uint64(elem_bytes)
        out_str_b = cutlass.Uint64(out_stride) * elem_b_u64
        out_base = out_ptr + (cutlass.Uint64(m0) * cutlass.Uint64(out_stride) + cutlass.Uint64(out_col_offset)) * elem_b_u64

        out_off_v = cutlass.Uint64(c_v) * elem_b_u64
        out_off_0 = cutlass.Uint64(c0_s) * elem_b_u64
        out_off_1 = cutlass.Uint64(c1_s) * elem_b_u64
        dw_off_v = out_off_v
        dw_off_0 = out_off_0
        dw_off_1 = out_off_1

        a0 = cutlass.Float32(0.0)
        b0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        b1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        b2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        b3 = cutlass.Float32(0.0)

        if use_vec2:
            a0, b0 = op.load_pair_f32_pred_z(
                out_base + out_off_v,
                cutlass.select_(p_r0 & p_cv, u_one, u_zero),
                dt=dt,
            )
            a1, b1 = op.load_pair_f32_pred_z(
                out_base + out_str_b + out_off_v,
                cutlass.select_(p_r1 & p_cv, u_one, u_zero),
                dt=dt,
            )
            a2, b2 = op.load_pair_f32_pred_z(
                out_base + out_str_b * cutlass.Uint64(2) + out_off_v,
                cutlass.select_(p_r2 & p_cv, u_one, u_zero),
                dt=dt,
            )
            a3, b3 = op.load_pair_f32_pred_z(
                out_base + out_str_b * cutlass.Uint64(3) + out_off_v,
                cutlass.select_(p_r3 & p_cv, u_one, u_zero),
                dt=dt,
            )
        else:
            p00 = cutlass.select_(p_r0 & p_c0_s, u_one, u_zero)
            p01 = cutlass.select_(p_r0 & p_c1_s, u_one, u_zero)
            p10 = cutlass.select_(p_r1 & p_c0_s, u_one, u_zero)
            p11 = cutlass.select_(p_r1 & p_c1_s, u_one, u_zero)
            p20 = cutlass.select_(p_r2 & p_c0_s, u_one, u_zero)
            p21 = cutlass.select_(p_r2 & p_c1_s, u_one, u_zero)
            p30 = cutlass.select_(p_r3 & p_c0_s, u_one, u_zero)
            p31 = cutlass.select_(p_r3 & p_c1_s, u_one, u_zero)
            a0 = op.load_elem_f32_pred_z(out_base + out_off_0, p00, dt=dt)
            b0 = op.load_elem_f32_pred_z(out_base + out_off_1, p01, dt=dt)
            a1 = op.load_elem_f32_pred_z(out_base + out_str_b + out_off_0, p10, dt=dt)
            b1 = op.load_elem_f32_pred_z(out_base + out_str_b + out_off_1, p11, dt=dt)
            a2 = op.load_elem_f32_pred_z(out_base + out_str_b * cutlass.Uint64(2) + out_off_0, p20, dt=dt)
            b2 = op.load_elem_f32_pred_z(out_base + out_str_b * cutlass.Uint64(2) + out_off_1, p21, dt=dt)
            a3 = op.load_elem_f32_pred_z(out_base + out_str_b * cutlass.Uint64(3) + out_off_0, p30, dt=dt)
            b3 = op.load_elem_f32_pred_z(out_base + out_str_b * cutlass.Uint64(3) + out_off_1, p31, dt=dt)

        k_u64 = cutlass.Uint64(K)
        n_u64 = cutlass.Uint64(N)
        sm_wr_addr = sm_x_base + (tid << cutlass.Uint32(2))
        r_ld = tid >> cutlass.Uint32(4)
        j_ld = tid & cutlass.Uint32(15)
        row_ld = m0 + r_ld
        row_ld_ok = row_ld < M
        x_row_ld = x_ptr + (cutlass.Uint64(row_ld) * k_u64) * elem_b_u64

        j0 = cutlass.Uint32(0)
        rem = k_hot
        while rem > u_zero:
            # Stage x[m0 + r, col_indices[j0 + j]] directly via registers into 256 B SMEM (no sm_idx -> zero RAW race).
            if tid < cutlass.Uint32(64):
                j_abs = j0 + j_ld
                j_ok = j_ld < rem
                col_u32 = op.ld_g_b32_pred_z(
                    idx_ptr + (cutlass.Uint64(j_abs) << cutlass.Uint64(2)),
                    cutlass.select_(j_ok, u_one, u_zero),
                )
                col_ok = (col_u32 < cutlass.Uint32(0x80000000)) & (col_u32 < K)
                x_ok = cutlass.select_(j_ok & row_ld_ok & col_ok, u_one, u_zero)
                x_val = op.load_elem_f32_pred_z(
                    x_row_ld + cutlass.Uint64(col_u32) * elem_b_u64,
                    x_ok,
                    dt=dt,
                    nc=True,
                )
                op.st_s_f32(sm_wr_addr, x_val)

            arch.sync_threads()

            chunk_n = cutlass.select_(rem < cutlass.Uint32(_K_CHUNK), rem, cutlass.Uint32(_K_CHUNK))
            j = cutlass.Uint32(0)
            while j < chunk_n:
                j_off = j << cutlass.Uint32(2)
                x0 = op.ld_s_f32(sm_x_base + j_off)
                x1 = op.ld_s_f32(sm_x_base + j_off + cutlass.Uint32(64))
                x2 = op.ld_s_f32(sm_x_base + j_off + cutlass.Uint32(128))
                x3 = op.ld_s_f32(sm_x_base + j_off + cutlass.Uint32(192))

                dw_row = dw_ptr + (cutlass.Uint64(j0 + j) * n_u64) * elem_b_u64
                dw0 = cutlass.Float32(0.0)
                dw1 = cutlass.Float32(0.0)
                if use_vec2:
                    dw0, dw1 = op.load_pair_f32_pred_z(dw_row + dw_off_v, p_cv_u, dt=dt)
                else:
                    dw0 = op.load_elem_f32_pred_z(dw_row + dw_off_0, p_c0_su, dt=dt, nc=True)
                    dw1 = op.load_elem_f32_pred_z(dw_row + dw_off_1, p_c1_su, dt=dt, nc=True)

                a0 = op.fma_rn_f32(x0, dw0, a0)
                b0 = op.fma_rn_f32(x0, dw1, b0)
                a1 = op.fma_rn_f32(x1, dw0, a1)
                b1 = op.fma_rn_f32(x1, dw1, b1)
                a2 = op.fma_rn_f32(x2, dw0, a2)
                b2 = op.fma_rn_f32(x2, dw1, b2)
                a3 = op.fma_rn_f32(x3, dw0, a3)
                b3 = op.fma_rn_f32(x3, dw1, b3)
                j = j + u_one

            arch.sync_threads()
            j0 = j0 + chunk_n
            rem = rem - chunk_n

        if cutlass.const_expr(use_relu2):
            f_zero = cutlass.Float32(0.0)
            a0 = op.ao.max_nan_f32(a0, f_zero)
            a0 = op.mul_f32(a0, a0)
            b0 = op.ao.max_nan_f32(b0, f_zero)
            b0 = op.mul_f32(b0, b0)
            a1 = op.ao.max_nan_f32(a1, f_zero)
            a1 = op.mul_f32(a1, a1)
            b1 = op.ao.max_nan_f32(b1, f_zero)
            b1 = op.mul_f32(b1, b1)
            a2 = op.ao.max_nan_f32(a2, f_zero)
            a2 = op.mul_f32(a2, a2)
            b2 = op.ao.max_nan_f32(b2, f_zero)
            b2 = op.mul_f32(b2, b2)
            a3 = op.ao.max_nan_f32(a3, f_zero)
            a3 = op.mul_f32(a3, a3)
            b3 = op.ao.max_nan_f32(b3, f_zero)
            b3 = op.mul_f32(b3, b3)

        if use_vec2:
            op.store_pair_f32_pred(
                out_base + out_off_v,
                a0,
                b0,
                cutlass.select_(p_r0 & p_cv, u_one, u_zero),
                dt=dt,
            )
            op.store_pair_f32_pred(
                out_base + out_str_b + out_off_v,
                a1,
                b1,
                cutlass.select_(p_r1 & p_cv, u_one, u_zero),
                dt=dt,
            )
            op.store_pair_f32_pred(
                out_base + out_str_b * cutlass.Uint64(2) + out_off_v,
                a2,
                b2,
                cutlass.select_(p_r2 & p_cv, u_one, u_zero),
                dt=dt,
            )
            op.store_pair_f32_pred(
                out_base + out_str_b * cutlass.Uint64(3) + out_off_v,
                a3,
                b3,
                cutlass.select_(p_r3 & p_cv, u_one, u_zero),
                dt=dt,
            )
        else:
            p00 = cutlass.select_(p_r0 & p_c0_s, u_one, u_zero)
            p01 = cutlass.select_(p_r0 & p_c1_s, u_one, u_zero)
            p10 = cutlass.select_(p_r1 & p_c0_s, u_one, u_zero)
            p11 = cutlass.select_(p_r1 & p_c1_s, u_one, u_zero)
            p20 = cutlass.select_(p_r2 & p_c0_s, u_one, u_zero)
            p21 = cutlass.select_(p_r2 & p_c1_s, u_one, u_zero)
            p30 = cutlass.select_(p_r3 & p_c0_s, u_one, u_zero)
            p31 = cutlass.select_(p_r3 & p_c1_s, u_one, u_zero)
            op.store_elem_f32_pred(out_base + out_off_0, a0, p00, dt=dt)
            op.store_elem_f32_pred(out_base + out_off_1, b0, p01, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b + out_off_0, a1, p10, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b + out_off_1, b1, p11, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b * cutlass.Uint64(2) + out_off_0, a2, p20, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b * cutlass.Uint64(2) + out_off_1, b2, p21, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b * cutlass.Uint64(3) + out_off_0, a3, p30, dt=dt)
            op.store_elem_f32_pred(out_base + out_str_b * cutlass.Uint64(3) + out_off_1, b3, p31, dt=dt)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        out_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        idx_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        N: cutlass.Uint32,
        K: cutlass.Uint32,
        k_hot: cutlass.Uint32,
        out_stride: cutlass.Uint32,
        out_col_offset: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _sparse_col_residual_kernel(
            out_ptr,
            x_ptr,
            idx_ptr,
            dw_ptr,
            M,
            N,
            K,
            k_hot,
            out_stride,
            out_col_offset,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(256),
        cutlass.Uint32(256),
        cutlass.Uint32(16),
        cutlass.Uint32(256),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args
