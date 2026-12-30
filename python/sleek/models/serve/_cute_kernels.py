# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL serving kernels: 2-stage 128-bit argmax, greedy & top-k/top-p samplers,
device counter updates, and speculative verify preparation.

Hard invariants:
  - ZERO top-level ``cutlass``, ``cuda``, ``numpy``, or ``torch`` imports (lazy inside factories).
  - NO ``from __future__ import annotations`` (required for Python 3.14 / CuTe ``FrontendNext``).
  - ZERO raw PTX kernel entry strings.
  - Every pure arithmetic/bitcast/conversion ``inline_ptx`` sets ``has_side_effects=False``.
  - Blackwell PDL (``griddepcontrol_wait`` before first global load, ``griddepcontrol_launch_dependents``
    at exit, ``.launch(..., use_pdl=use_pdl)``) across ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``.
"""
# NOTE: Do NOT add `from __future__ import annotations` in this file (CuTe FrontendNext requirement).

import math


_LOG2E_F32 = 1.4426950408889634
_SCALE_2POW24_F32 = 16777216.0
_INV_2POW24_F32 = 1.0 / 16777216.0
_LOWBIAS32_SALT = 0x5A17C0DE
_RNG_STEP_SALT = 0x9E3779B9


def _build_local_ops():
    """Build tiny local ``@dsl_user_op`` helpers lazily inside a CuTe compile worker."""
    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    @dsl_user_op
    def u32_bits_to_f32(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def f32_to_u32_bits(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u16(addr_u64, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr_u64)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_f32(addr_u64, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr_u64)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u32(addr_u64, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr_u64)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u32(addr_u64, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr_u64), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_rni_u32_f32(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rni.u32.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_rpi_u64_f64(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rpi.u64.f64 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint64],
            read_only_args=[cutlass.Float64(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def atom_shared_add_u32(smem_u32, val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "atom.shared.add.u32 {$w0}, [{$r0}], {$r1};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(smem_u32), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    return (
        u32_bits_to_f32,
        f32_to_u32_bits,
        ld_global_u16,
        ld_global_f32,
        ld_global_u32,
        st_global_u32,
        cvt_rni_u32_f32,
        cvt_rpi_u64_f64,
        smem_ptr_u32,
        atom_shared_add_u32,
    )


# ---------------------------------------------------------------------------
# 1. Single-CTA Deterministic BF16 Greedy Sampler (V < 4096 / arbitrary V)
# ---------------------------------------------------------------------------


def make_gpu_sample_greedy_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for single-CTA deterministic BF16 argmax (``[B, V] -> int32[B]``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)
    (
        u32_bits_to_f32,
        _f32_to_u32_bits,
        ld_global_u16,
        _ld_global_f32,
        _ld_global_u32,
        _st_global_u32,
        _cvt_rni_u32_f32,
        _cvt_rpi_u64_f64,
        _smem_ptr_u32,
        _atom_shared_add_u32,
    ) = _build_local_ops()

    @cute.kernel
    def _greedy_kernel(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        V: cutlass.Int32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_idx = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

        if use_pdl:
            ao.griddepcontrol_wait()

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> cutlass.Int32(5)
        lane = tid & cutlass.Int32(31)

        v_u32 = cutlass.Uint32(V)
        base_u64 = cutlass.Uint64(logits.iterator.toint())
        row_u64 = base_u64 + ((cutlass.Uint64(cutlass.Uint32(b)) * cutlass.Uint64(v_u32)) << cutlass.Uint64(1))

        best_v = cutlass.Float32(-math.inf)
        best_i = cutlass.Uint32(0x7FFFFFFF)
        is_empty = cutlass.Boolean(True)

        v = cutlass.Uint32(tid)
        ptr_u64 = row_u64 + (cutlass.Uint64(v) << cutlass.Uint64(1))
        while v < v_u32:
            h_u16 = ld_global_u16(ptr_u64)
            fv = u32_bits_to_f32(cutlass.Uint32(h_u16) << cutlass.Uint32(16))
            take = (fv > best_v) | ((fv == best_v) & is_empty)
            best_v = cutlass.select_(take, fv, best_v)
            best_i = cutlass.select_(take, v, best_i)
            is_empty = is_empty & (~take)
            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
            v = v + cutlass.Uint32(256)

        for off_idx in cutlass.range_constexpr(5):
            sh = 16 >> off_idx
            ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(sh))
            oi = ao.shfl_bfly_mask(best_i, cutlass.Int32(sh))
            take = (ov > best_v) | ((ov == best_v) & (oi < best_i))
            best_v = cutlass.select_(take, ov, best_v)
            best_i = cutlass.select_(take, oi, best_i)

        if lane == cutlass.Int32(0):
            s_val[warp] = best_v
            s_idx[warp] = best_i
        cute.arch.barrier()

        if tid == cutlass.Int32(0):
            gv = s_val[cutlass.Int32(0)]
            gi = s_idx[cutlass.Int32(0)]
            for w_idx in cutlass.range_constexpr(1, 8):
                ov = s_val[cutlass.Int32(w_idx)]
                oi = s_idx[cutlass.Int32(w_idx)]
                take = (ov > gv) | ((ov == gv) & (oi < gi))
                gv = cutlass.select_(take, ov, gv)
                gi = cutlass.select_(take, oi, gi)
            gi = cutlass.select_(gi == cutlass.Uint32(0x7FFFFFFF), cutlass.Uint32(0), gi)
            out_tokens[b] = cutlass.Int32(gi)

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        B: cutlass.Int32,
        V: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _greedy_kernel(logits, out_tokens, V).launch(
            grid=(B, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_lg = cute.sym_int32()
    n_out = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Uint16, (n_lg,), stride_order=(0,), assumed_align=2),
        make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. 2-Level 256-Bin BF16 Radix Top-K / Top-P / Temperature Sampler
# ---------------------------------------------------------------------------


def make_gpu_sample_top_k_p_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for exact 2-level 256-bin BF16 radix top-k / top-p sampler."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)
    (
        u32_bits_to_f32,
        f32_to_u32_bits,
        ld_global_u16,
        _ld_global_f32,
        _ld_global_u32,
        _st_global_u32,
        cvt_rni_u32_f32,
        cvt_rpi_u64_f64,
        smem_ptr_u32,
        atom_shared_add_u32,
    ) = _build_local_ops()

    @cute.kernel
    def _topkp_kernel(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        V: cutlass.Uint32,
        inv_temp: cutlass.Float32,
        top_k: cutlass.Uint32,
        top_p: cutlass.Float32,
        seed: cutlass.Uint32,
        step: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_bins = smem.allocate_tensor(cutlass.Uint64, cute.make_layout(256), 16)
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_wmask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)
        s_tie_cnt = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(1), 16)
        # s_ctrl: [0]=k_thresh, [1]=hi_bin, [2]=eff_thresh, [3]=eff_tie_budget,
        #         [4]=max_val_bits, [5]=target_bits, [6]=cum_lo_or_rem_lo, [7]=found_or_rem_hi
        s_ctrl = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

        if use_pdl:
            ao.griddepcontrol_wait()

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> cutlass.Int32(5)
        lane = tid & cutlass.Int32(31)

        s_bins_addr = smem_ptr_u32(s_bins.iterator)
        s_tie_addr = smem_ptr_u32(s_tie_cnt.iterator)

        base_u64 = cutlass.Uint64(logits.iterator.toint())
        row_u64 = base_u64 + ((cutlass.Uint64(cutlass.Uint32(b)) * cutlass.Uint64(V)) << cutlass.Uint64(1))
        tid_u32 = cutlass.Uint32(tid)
        tid_byte_off = cutlass.Uint64(tid_u32) << cutlass.Uint64(1)

        # ---- Stage 1: max_val + high-byte descending count histogram ----
        s_bins[tid] = cutlass.Uint64(0)
        cute.arch.barrier()

        f_max = cutlass.Float32(-math.inf)
        v = tid_u32
        ptr_u64 = row_u64 + tid_byte_off
        while v < V:
            h = cutlass.Uint32(ld_global_u16(ptr_u64))
            is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
            h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
            h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
            fv = u32_bits_to_f32(h << cutlass.Uint32(16))
            f_max = cute.arch.fmax(f_max, fv)

            is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
            rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
            hi = rev_key >> cutlass.Uint32(8)
            ao.atom_shared_add_u64(s_bins_addr + (hi << cutlass.Uint32(3)), cutlass.Uint64(1))

            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
            v = v + cutlass.Uint32(256)

        for off_idx in cutlass.range_constexpr(5):
            sh = 16 >> off_idx
            f_sh = ao.shfl_bfly_mask(f_max, cutlass.Int32(sh))
            f_max = cute.arch.fmax(f_max, f_sh)

        if lane == cutlass.Int32(0):
            s_red[warp] = f_max
        cute.arch.barrier()

        use_k = (top_k > cutlass.Uint32(0)) & (top_k < V)

        if tid == cutlass.Int32(0):
            gm = s_red[cutlass.Int32(0)]
            for w_idx in cutlass.range_constexpr(1, 8):
                gm = cute.arch.fmax(gm, s_red[cutlass.Int32(w_idx)])
            s_ctrl[cutlass.Int32(4)] = f32_to_u32_bits(gm)
            # Defaults: no top-k filtering (max allowed rev_key = 0xFFFF = all tokens)
            s_ctrl[cutlass.Int32(0)] = cutlass.Uint32(0xFFFF)
            s_ctrl[cutlass.Int32(3)] = cutlass.Uint32(0xFFFFFFFF)
            if use_k:
                cum = cutlass.Uint64(0)
                tgt_k = cutlass.Uint64(top_k)
                found_bin = cutlass.Uint32(255)
                found_hi = cutlass.Boolean(False)
                b_i = cutlass.Uint32(0)
                while (b_i < cutlass.Uint32(256)) & (~found_hi):
                    bv = s_bins[cutlass.Int32(b_i)]
                    tot = cum + bv
                    if tot >= tgt_k:
                        found_bin = b_i
                        found_hi = cutlass.Boolean(True)
                    else:
                        cum = tot
                        b_i = b_i + cutlass.Uint32(1)
                s_ctrl[cutlass.Int32(1)] = found_bin
                s_ctrl[cutlass.Int32(6)] = cutlass.Uint32(cum)

        cute.arch.barrier()

        f_max_bits = s_ctrl[cutlass.Int32(4)]
        f_max = u32_bits_to_f32(f_max_bits)
        # All -inf / NaN / empty vocab -> deterministic token 0
        degenerate_ninf = (f_max <= cutlass.Float32(-math.inf)) | (f_max != f_max)
        if degenerate_ninf:
            if tid == cutlass.Int32(0):
                out_tokens[b] = cutlass.Int32(0)
        else:
            max_is_inf = f_max_bits == cutlass.Uint32(0x7F800000)

            # ---- Stage 1b: Top-K low-byte pass ----
            if use_k:
                hi_bin = s_ctrl[cutlass.Int32(1)]
                s_bins[tid] = cutlass.Uint64(0)
                cute.arch.barrier()

                v = tid_u32
                ptr_u64 = row_u64 + tid_byte_off
                while v < V:
                    h = cutlass.Uint32(ld_global_u16(ptr_u64))
                    is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
                    h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
                    h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
                    is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                    rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
                    if (rev_key >> cutlass.Uint32(8)) == hi_bin:
                        lo = rev_key & cutlass.Uint32(0xFF)
                        ao.atom_shared_add_u64(s_bins_addr + (lo << cutlass.Uint32(3)), cutlass.Uint64(1))
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    v = v + cutlass.Uint32(256)

                cute.arch.barrier()
                if tid == cutlass.Int32(0):
                    cum = cutlass.Uint64(s_ctrl[cutlass.Int32(6)])
                    tgt_k = cutlass.Uint64(top_k)
                    found_lo_bin = cutlass.Uint32(255)
                    found_lo = cutlass.Boolean(False)
                    b_i = cutlass.Uint32(0)
                    while (b_i < cutlass.Uint32(256)) & (~found_lo):
                        bv = s_bins[cutlass.Int32(b_i)]
                        tot = cum + bv
                        if tot >= tgt_k:
                            found_lo_bin = b_i
                            found_lo = cutlass.Boolean(True)
                        else:
                            cum = tot
                            b_i = b_i + cutlass.Uint32(1)
                    k_th = (hi_bin << cutlass.Uint32(8)) | found_lo_bin
                    k_bud = cutlass.Uint32(tgt_k - cum)
                    s_ctrl[cutlass.Int32(0)] = k_th
                    s_ctrl[cutlass.Int32(3)] = k_bud
                cute.arch.barrier()

            k_th = s_ctrl[cutlass.Int32(0)]
            k_bud = s_ctrl[cutlass.Int32(3)]
            if tid == cutlass.Int32(0):
                s_ctrl[cutlass.Int32(2)] = k_th
            cute.arch.barrier()

            # ---- Stage 2: Top-P nucleus cutoff (if top_p < 1.0) ----
            use_p = top_p < cutlass.Float32(1.0)
            if use_p:
                s_bins[tid] = cutlass.Uint64(0)
                cute.arch.barrier()

                v = tid_u32
                ptr_u64 = row_u64 + tid_byte_off
                while v < V:
                    h = cutlass.Uint32(ld_global_u16(ptr_u64))
                    is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
                    h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
                    h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
                    is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                    rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
                    skip_tok = use_k & (rev_key >= k_th)
                    if ~skip_tok:
                        fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                        fw = cute.math.exp2(
                            (fv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                            approx=True,
                            ftz=True,
                        )
                        inf_w = cutlass.select_(
                            fv == cutlass.Float32(math.inf),
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                        )
                        fw = cutlass.select_(max_is_inf, inf_w, fw)
                        w_u32 = cvt_rni_u32_f32(fw * cutlass.Float32(_SCALE_2POW24_F32))
                        hi = rev_key >> cutlass.Uint32(8)
                        ao.atom_shared_add_u64(
                            s_bins_addr + (hi << cutlass.Uint32(3)),
                            cutlass.Uint64(w_u32),
                        )
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    v = v + cutlass.Uint32(256)

                cute.arch.barrier()
                if tid == cutlass.Int32(0):
                    if use_k:
                        th_h = cutlass.select_(
                            k_th < cutlass.Uint32(0x8000),
                            k_th ^ cutlass.Uint32(0x7FFF),
                            k_th,
                        )
                        f_thv = u32_bits_to_f32(th_h << cutlass.Uint32(16))
                        f_wtie = cute.math.exp2(
                            (f_thv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                            approx=True,
                            ftz=True,
                        )
                        inf_w = cutlass.select_(
                            f_thv == cutlass.Float32(math.inf),
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                        )
                        f_wtie = cutlass.select_(max_is_inf, inf_w, f_wtie)
                        wt_u32 = cvt_rni_u32_f32(f_wtie * cutlass.Float32(_SCALE_2POW24_F32))
                        hi_k = cutlass.Int32(k_th >> cutlass.Uint32(8))
                        s_bins[hi_k] = s_bins[hi_k] + (cutlass.Uint64(wt_u32) * cutlass.Uint64(k_bud))

                    tot_mass = cutlass.Uint64(0)
                    b_i = cutlass.Int32(0)
                    while b_i < cutlass.Int32(256):
                        tot_mass = tot_mass + s_bins[b_i]
                        b_i = b_i + cutlass.Int32(1)

                    fd_tgt = cutlass.Float64(tot_mass) * cutlass.Float64(top_p)
                    tgt_mass = cvt_rpi_u64_f64(fd_tgt)
                    tgt_mass = cutlass.select_(tgt_mass < cutlass.Uint64(1), cutlass.Uint64(1), tgt_mass)

                    cum = cutlass.Uint64(0)
                    found_p_hi = cutlass.Uint32(255)
                    got_p_hi = cutlass.Boolean(False)
                    b_u = cutlass.Uint32(0)
                    while (b_u < cutlass.Uint32(256)) & (~got_p_hi):
                        bv = s_bins[cutlass.Int32(b_u)]
                        nxt = cum + bv
                        if nxt >= tgt_mass:
                            found_p_hi = b_u
                            got_p_hi = cutlass.Boolean(True)
                        else:
                            cum = nxt
                            b_u = b_u + cutlass.Uint32(1)
                    s_ctrl[cutlass.Int32(1)] = found_p_hi
                    rem_mass = tgt_mass - cum
                    s_ctrl[cutlass.Int32(6)] = cutlass.Uint32(rem_mass & cutlass.Uint64(0xFFFFFFFF))
                    s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(rem_mass >> cutlass.Uint64(32))

                cute.arch.barrier()
                hi_p = s_ctrl[cutlass.Int32(1)]

                # Stage 2b: low-byte mass pass for hi == hi_p
                s_bins[tid] = cutlass.Uint64(0)
                cute.arch.barrier()

                v = tid_u32
                ptr_u64 = row_u64 + tid_byte_off
                while v < V:
                    h = cutlass.Uint32(ld_global_u16(ptr_u64))
                    is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
                    h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
                    h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
                    is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                    rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
                    in_hi = (rev_key >> cutlass.Uint32(8)) == hi_p
                    ok_k = (~use_k) | (rev_key < k_th)
                    if in_hi & ok_k:
                        fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                        fw = cute.math.exp2(
                            (fv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                            approx=True,
                            ftz=True,
                        )
                        inf_w = cutlass.select_(
                            fv == cutlass.Float32(math.inf),
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                        )
                        fw = cutlass.select_(max_is_inf, inf_w, fw)
                        w_u32 = cvt_rni_u32_f32(fw * cutlass.Float32(_SCALE_2POW24_F32))
                        lo = rev_key & cutlass.Uint32(0xFF)
                        ao.atom_shared_add_u64(
                            s_bins_addr + (lo << cutlass.Uint32(3)),
                            cutlass.Uint64(w_u32),
                        )
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    v = v + cutlass.Uint32(256)

                cute.arch.barrier()
                if tid == cutlass.Int32(0):
                    if use_k & ((k_th >> cutlass.Uint32(8)) == hi_p):
                        th_h = cutlass.select_(
                            k_th < cutlass.Uint32(0x8000),
                            k_th ^ cutlass.Uint32(0x7FFF),
                            k_th,
                        )
                        f_thv = u32_bits_to_f32(th_h << cutlass.Uint32(16))
                        f_wtie = cute.math.exp2(
                            (f_thv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                            approx=True,
                            ftz=True,
                        )
                        inf_w = cutlass.select_(
                            f_thv == cutlass.Float32(math.inf),
                            cutlass.Float32(1.0),
                            cutlass.Float32(0.0),
                        )
                        f_wtie = cutlass.select_(max_is_inf, inf_w, f_wtie)
                        wt_u32 = cvt_rni_u32_f32(f_wtie * cutlass.Float32(_SCALE_2POW24_F32))
                        lo_k = cutlass.Int32(k_th & cutlass.Uint32(0xFF))
                        s_bins[lo_k] = s_bins[lo_k] + (cutlass.Uint64(wt_u32) * cutlass.Uint64(k_bud))

                    rem_lo = cutlass.Uint64(s_ctrl[cutlass.Int32(6)])
                    rem_hi = cutlass.Uint64(s_ctrl[cutlass.Int32(7)])
                    rem_tgt = (rem_hi << cutlass.Uint64(32)) | rem_lo
                    cum = cutlass.Uint64(0)
                    found_p_lo = cutlass.Uint32(255)
                    got_p_lo = cutlass.Boolean(False)
                    b_u = cutlass.Uint32(0)
                    while (b_u < cutlass.Uint32(256)) & (~got_p_lo):
                        bv = s_bins[cutlass.Int32(b_u)]
                        nxt = cum + bv
                        if nxt >= rem_tgt:
                            found_p_lo = b_u
                            got_p_lo = cutlass.Boolean(True)
                        else:
                            cum = nxt
                            b_u = b_u + cutlass.Uint32(1)
                    p_th = (hi_p << cutlass.Uint32(8)) | found_p_lo
                    tighter = p_th < k_th
                    s_ctrl[cutlass.Int32(2)] = cutlass.select_(tighter, p_th, k_th)
                    s_ctrl[cutlass.Int32(3)] = cutlass.select_(tighter, cutlass.Uint32(0xFFFFFFFF), k_bud)

                cute.arch.barrier()

            eff_th = s_ctrl[cutlass.Int32(2)]
            eff_bud = s_ctrl[cutlass.Int32(3)]

            # ---- Stage 3: Exact FP32 partition function Z_eff + lowbias32 target draw ----
            if tid == cutlass.Int32(0):
                s_tie_cnt[cutlass.Int32(0)] = cutlass.Uint32(0)
            cute.arch.barrier()

            f_sum = cutlass.Float32(0.0)
            v = tid_u32
            ptr_u64 = row_u64 + tid_byte_off
            while v < V:
                h = cutlass.Uint32(ld_global_u16(ptr_u64))
                is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
                h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
                h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
                is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
                if rev_key < eff_th:
                    fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                    fw = cute.math.exp2(
                        (fv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                        approx=True,
                        ftz=True,
                    )
                    inf_w = cutlass.select_(
                        fv == cutlass.Float32(math.inf),
                        cutlass.Float32(1.0),
                        cutlass.Float32(0.0),
                    )
                    fw = cutlass.select_(max_is_inf, inf_w, fw)
                    f_sum = f_sum + fw
                else:
                    if rev_key == eff_th:
                        atom_shared_add_u32(s_tie_addr, cutlass.Uint32(1))
                ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                v = v + cutlass.Uint32(256)

            for off_idx in cutlass.range_constexpr(5):
                sh = 16 >> off_idx
                f_sum = f_sum + ao.shfl_bfly_mask(f_sum, cutlass.Int32(sh))

            if lane == cutlass.Int32(0):
                s_red[warp] = f_sum
            cute.arch.barrier()

            if tid == cutlass.Int32(0):
                f_z = s_red[cutlass.Int32(0)]
                for w_idx in cutlass.range_constexpr(1, 8):
                    f_z = f_z + s_red[cutlass.Int32(w_idx)]
                tcnt = s_tie_cnt[cutlass.Int32(0)]
                tcnt = cutlass.select_(tcnt < eff_bud, tcnt, eff_bud)
                if tcnt != cutlass.Uint32(0):
                    th_h = cutlass.select_(
                        eff_th < cutlass.Uint32(0x8000),
                        eff_th ^ cutlass.Uint32(0x7FFF),
                        eff_th,
                    )
                    f_thv = u32_bits_to_f32(th_h << cutlass.Uint32(16))
                    f_wtie = cute.math.exp2(
                        (f_thv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                        approx=True,
                        ftz=True,
                    )
                    inf_w = cutlass.select_(
                        f_thv == cutlass.Float32(math.inf),
                        cutlass.Float32(1.0),
                        cutlass.Float32(0.0),
                    )
                    f_wtie = cutlass.select_(max_is_inf, inf_w, f_wtie)
                    f_z = f_z + cutlass.Float32(tcnt) * f_wtie

                if (f_z <= cutlass.Float32(0.0)) | (f_z != f_z):
                    out_tokens[b] = cutlass.Int32(0)
                    s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(1)
                else:
                    rng_u32 = ao.lowbias32(
                        seed,
                        step,
                        cutlass.Uint32(b),
                        cutlass.Uint32(0),
                        salt=_LOWBIAS32_SALT,
                    )
                    f_u = cutlass.Float32(rng_u32 >> cutlass.Uint32(8)) * cutlass.Float32(_INV_2POW24_F32)
                    f_tgt = f_u * f_z
                    s_ctrl[cutlass.Int32(5)] = f32_to_u32_bits(f_tgt)
                    s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(0)

            cute.arch.barrier()

            # ---- Stage 4: Chunked 256-element Inverse-CDF Scan (with warp-ballot empty-warp skip) ----
            found_flag = s_ctrl[cutlass.Int32(7)]
            if found_flag == cutlass.Uint32(0):
                f_tgt = u32_bits_to_f32(s_ctrl[cutlass.Int32(5)])
                f_cdf = cutlass.Float32(0.0)
                last_tok = cutlass.Uint32(0)
                rem_bud = eff_bud
                base_v = cutlass.Uint32(0)
                ptr_u64 = row_u64 + tid_byte_off

                while (base_v < V) & (found_flag == cutlass.Uint32(0)):
                    v = base_v + tid_u32
                    flag = cutlass.Uint32(0)
                    fw = cutlass.Float32(0.0)
                    if v < V:
                        h = cutlass.Uint32(ld_global_u16(ptr_u64))
                        is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
                        h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
                        h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
                        is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                        rev_key = cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))
                        if rev_key <= eff_th:
                            flag = cutlass.select_(
                                rev_key == eff_th,
                                cutlass.Uint32(1),
                                cutlass.Uint32(2),
                            )
                            fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                            fw = cute.math.exp2(
                                (fv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
                                approx=True,
                                ftz=True,
                            )
                            inf_w = cutlass.select_(
                                fv == cutlass.Float32(math.inf),
                                cutlass.Float32(1.0),
                                cutlass.Float32(0.0),
                            )
                            fw = cutlass.select_(max_is_inf, inf_w, fw)

                    w_bits = f32_to_u32_bits(fw)
                    packed = cutlass.Uint64(w_bits) | (cutlass.Uint64(flag) << cutlass.Uint64(32))
                    s_bins[tid] = packed

                    # Warp ballot so thread 0 skips empty 32-token warps in 1 cycle (bit-identical scan!)
                    w_mask = cute.arch.vote_ballot_sync(flag != cutlass.Uint32(0))
                    if lane == cutlass.Int32(0):
                        s_wmask[warp] = cutlass.Uint32(w_mask)
                    cute.arch.barrier()

                    if tid == cutlass.Int32(0):
                        lim = V - base_v
                        lim = cutlass.select_(lim < cutlass.Uint32(256), lim, cutlass.Uint32(256))
                        hit = cutlass.Boolean(False)
                        w_idx = cutlass.Int32(0)
                        while (w_idx < cutlass.Int32(8)) & (~hit):
                            wm = s_wmask[w_idx]
                            if wm != cutlass.Uint32(0):
                                i_u = cutlass.Uint32(w_idx) << cutlass.Uint32(5)
                                i_end = i_u + cutlass.Uint32(32)
                                i_end = cutlass.select_(i_end < lim, i_end, lim)
                                while (i_u < i_end) & (~hit):
                                    pk = s_bins[cutlass.Int32(i_u)]
                                    fl = cutlass.Uint32(pk >> cutlass.Uint64(32))
                                    take_elem = fl != cutlass.Uint32(0)
                                    if fl == cutlass.Uint32(1):
                                        if rem_bud == cutlass.Uint32(0):
                                            take_elem = cutlass.Boolean(False)
                                        else:
                                            rem_bud = rem_bud - cutlass.Uint32(1)
                                    if take_elem:
                                        w_cur = u32_bits_to_f32(cutlass.Uint32(pk & cutlass.Uint64(0xFFFFFFFF)))
                                        if w_cur > cutlass.Float32(0.0):
                                            last_tok = base_v + i_u
                                            f_cdf = f_cdf + w_cur
                                            if f_cdf > f_tgt:
                                                out_tokens[b] = cutlass.Int32(last_tok)
                                                s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(1)
                                                hit = cutlass.Boolean(True)
                                    i_u = i_u + cutlass.Uint32(1)
                            w_idx = w_idx + cutlass.Int32(1)

                    cute.arch.barrier()
                    found_flag = s_ctrl[cutlass.Int32(7)]
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    base_v = base_v + cutlass.Uint32(256)

                if found_flag == cutlass.Uint32(0):
                    if tid == cutlass.Int32(0):
                        out_tokens[b] = cutlass.Int32(last_tok)

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        B: cutlass.Int32,
        V: cutlass.Uint32,
        inv_temp: cutlass.Float32,
        top_k: cutlass.Uint32,
        top_p: cutlass.Float32,
        seed: cutlass.Uint32,
        step: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _topkp_kernel(logits, out_tokens, V, inv_temp, top_k, top_p, seed, step).launch(
            grid=(B, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_lg = cute.sym_int32()
    n_out = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Uint16, (n_lg,), stride_order=(0,), assumed_align=2),
        make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(1),
        cutlass.Uint32(256),
        cutlass.Float32(1.0),
        cutlass.Uint32(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 3. 2-Stage 128-Bit Batched BF16 Argmax (Stage 1)
# ---------------------------------------------------------------------------


def make_argmax_stage1_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for Stage-1 128-bit batched BF16 vocab argmax scan."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)
    (
        u32_bits_to_f32,
        _f32_to_u32_bits,
        ld_global_u16,
        _ld_global_f32,
        _ld_global_u32,
        _st_global_u32,
        _cvt_rni_u32_f32,
        _cvt_rpi_u64_f64,
        _smem_ptr_u32,
        _atom_shared_add_u32,
    ) = _build_local_ops()

    @cute.kernel
    def _stage1_kernel(
        logits: cute.Tensor,
        part_val: cute.Tensor,
        part_idx: cute.Tensor,
        M: cutlass.Int32,
        V: cutlass.Int32,
        n_blocks: cutlass.Int32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_idx = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

        if use_pdl:
            ao.griddepcontrol_wait()

        bx, m, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)

        if (bx < n_blocks) & (m < M):
            v_u32 = cutlass.Uint32(V)
            nb_u32 = cutlass.Uint32(n_blocks)
            base_u64 = cutlass.Uint64(logits.iterator.toint())
            row_u64 = base_u64 + ((cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(v_u32)) << cutlass.Uint64(1))

            best_v = cutlass.Float32(-math.inf)
            best_i = cutlass.Uint32(0x7FFFFFFF)
            is_empty = cutlass.Boolean(True)

            # 128-bit ld_global_nc_v4 vectorized scan iff V % 8 == 0 and row is 16B-aligned
            align_bits = ((v_u32 & cutlass.Uint32(7)) | cutlass.Uint32(row_u64 & cutlass.Uint64(15))) & cutlass.Uint32(15)
            if align_bits == cutlass.Uint32(0):
                stride_e = nb_u32 << cutlass.Uint32(11)
                idx = ((cutlass.Uint32(bx) << cutlass.Uint32(8)) + cutlass.Uint32(tid)) << cutlass.Uint32(3)
                ptr_u64 = row_u64 + (cutlass.Uint64(idx) << cutlass.Uint64(1))
                byte_stride = cutlass.Uint64(stride_e) << cutlass.Uint64(1)
                while idx < v_u32:
                    w0, w1, w2, w3 = ao.ld_global_nc_v4(ptr_u64, cutlass.Uint32)
                    words = (w0, w1, w2, w3)
                    for j in cutlass.range_constexpr(4):
                        wj = words[j]
                        f0 = u32_bits_to_f32(wj << cutlass.Uint32(16))
                        f1 = u32_bits_to_f32(wj & cutlass.Uint32(0xFFFF0000))
                        t0 = (f0 > best_v) | ((f0 == best_v) & is_empty)
                        best_v = cutlass.select_(t0, f0, best_v)
                        idx0 = idx if j == 0 else (idx + cutlass.Uint32(2 * j))
                        best_i = cutlass.select_(t0, idx0, best_i)
                        is_empty = is_empty & (~t0)

                        t1 = (f1 > best_v) | ((f1 == best_v) & is_empty)
                        best_v = cutlass.select_(t1, f1, best_v)
                        best_i = cutlass.select_(t1, idx + cutlass.Uint32(2 * j + 1), best_i)
                        is_empty = is_empty & (~t1)
                    ptr_u64 = ptr_u64 + byte_stride
                    idx = idx + stride_e
            else:
                stride_e = nb_u32 << cutlass.Uint32(8)
                idx = (cutlass.Uint32(bx) << cutlass.Uint32(8)) + cutlass.Uint32(tid)
                ptr_u64 = row_u64 + (cutlass.Uint64(idx) << cutlass.Uint64(1))
                byte_stride = cutlass.Uint64(stride_e) << cutlass.Uint64(1)
                while idx < v_u32:
                    h_u16 = ld_global_u16(ptr_u64)
                    fv = u32_bits_to_f32(cutlass.Uint32(h_u16) << cutlass.Uint32(16))
                    take = (fv > best_v) | ((fv == best_v) & is_empty)
                    best_v = cutlass.select_(take, fv, best_v)
                    best_i = cutlass.select_(take, idx, best_i)
                    is_empty = is_empty & (~take)
                    ptr_u64 = ptr_u64 + byte_stride
                    idx = idx + stride_e

            for off_idx in cutlass.range_constexpr(5):
                sh = 16 >> off_idx
                ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(sh))
                oi = ao.shfl_bfly_mask(best_i, cutlass.Int32(sh))
                take = (ov > best_v) | ((ov == best_v) & (oi < best_i))
                best_v = cutlass.select_(take, ov, best_v)
                best_i = cutlass.select_(take, oi, best_i)

            if lane == cutlass.Int32(0):
                s_val[warp] = best_v
                s_idx[warp] = best_i
            cute.arch.barrier()

            if tid == cutlass.Int32(0):
                gv = s_val[cutlass.Int32(0)]
                gi = s_idx[cutlass.Int32(0)]
                for w_idx in cutlass.range_constexpr(1, 8):
                    ov = s_val[cutlass.Int32(w_idx)]
                    oi = s_idx[cutlass.Int32(w_idx)]
                    take = (ov > gv) | ((ov == gv) & (oi < gi))
                    gv = cutlass.select_(take, ov, gv)
                    gi = cutlass.select_(take, oi, gi)
                slot = m * n_blocks + bx
                part_val[slot] = gv
                part_idx[slot] = cutlass.Int32(gi)

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        logits: cute.Tensor,
        part_val: cute.Tensor,
        part_idx: cute.Tensor,
        M: cutlass.Int32,
        V: cutlass.Int32,
        n_blocks: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _stage1_kernel(logits, part_val, part_idx, M, V, n_blocks).launch(
            grid=(n_blocks, M, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_lg = cute.sym_int32()
    n_p = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Uint16, (n_lg,), stride_order=(0,), assumed_align=2),
        make_fake_compact_tensor(cutlass.Float32, (n_p,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_p,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(1),
        cutlass.Int32(4096),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. 2-Stage Argmax Merge (Stage 2: step_mode=True / step_mode=False)
# ---------------------------------------------------------------------------


def make_argmax_stage2_kernel(step_mode: bool = True, pdl: bool = True):
    """Build ``@cute.jit`` factory for Stage-2 deterministic argmax merge (``step`` or ``batch`` mode)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)
    is_step = bool(step_mode)
    (
        _u32_bits_to_f32,
        _f32_to_u32_bits,
        _ld_global_u16,
        ld_global_f32,
        ld_global_u32,
        st_global_u32,
        _cvt_rni_u32_f32,
        _cvt_rpi_u64_f64,
        _smem_ptr_u32,
        _atom_shared_add_u32,
    ) = _build_local_ops()

    if is_step:

        @cute.kernel
        def _stage2_step_kernel(
            part_val: cute.Tensor,
            part_idx: cute.Tensor,
            cur_tok: cute.Tensor,
            pos_dev: cute.Tensor,
            out_tokens: cute.Tensor,
            M: cutlass.Int32,
            n_blocks: cutlass.Int32,
            max_out: cutlass.Int32,
            advance_pos: cutlass.Int32,
            out_stride: cutlass.Int32,
            pos_per_batch: cutlass.Int32,
        ):
            smem = cutlass.utils.SmemAllocator()
            s_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
            s_idx = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

            if use_pdl:
                ao.griddepcontrol_wait()

            _, m, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = tid & cutlass.Int32(31)
            warp = tid >> cutlass.Int32(5)

            if m < M:
                nb_u32 = cutlass.Uint32(n_blocks)
                best_v = cutlass.Float32(-math.inf)
                best_i = cutlass.Uint32(0x7FFFFFFF)
                i_u = cutlass.Uint32(tid)
                slot0 = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(nb_u32) + cutlass.Uint64(i_u)
                off0 = slot0 << cutlass.Uint64(2)
                pvp = cutlass.Uint64(part_val.iterator.toint()) + off0
                pip = cutlass.Uint64(part_idx.iterator.toint()) + off0
                while i_u < nb_u32:
                    fv = ld_global_f32(pvp)
                    fi = ld_global_u32(pip)
                    take = (fv > best_v) | ((fv == best_v) & (fi < best_i))
                    best_v = cutlass.select_(take, fv, best_v)
                    best_i = cutlass.select_(take, fi, best_i)
                    pvp = pvp + cutlass.Uint64(1024)
                    pip = pip + cutlass.Uint64(1024)
                    i_u = i_u + cutlass.Uint32(256)

                for off_idx in cutlass.range_constexpr(5):
                    sh = 16 >> off_idx
                    ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(sh))
                    oi = ao.shfl_bfly_mask(best_i, cutlass.Int32(sh))
                    take = (ov > best_v) | ((ov == best_v) & (oi < best_i))
                    best_v = cutlass.select_(take, ov, best_v)
                    best_i = cutlass.select_(take, oi, best_i)

                if lane == cutlass.Int32(0):
                    s_val[warp] = best_v
                    s_idx[warp] = best_i
                cute.arch.barrier()

                if tid == cutlass.Int32(0):
                    gv = s_val[cutlass.Int32(0)]
                    gi = s_idx[cutlass.Int32(0)]
                    for w_idx in cutlass.range_constexpr(1, 8):
                        ov = s_val[cutlass.Int32(w_idx)]
                        oi = s_idx[cutlass.Int32(w_idx)]
                        take = (ov > gv) | ((ov == gv) & (oi < gi))
                        gv = cutlass.select_(take, ov, gv)
                        gi = cutlass.select_(take, oi, gi)
                    gi = cutlass.select_(gi == cutlass.Uint32(0x7FFFFFFF), cutlass.Uint32(0), gi)
                    cur_tok[m] = cutlass.Int32(gi)

                    pos_idx = cutlass.select_(pos_per_batch != cutlass.Int32(0), m, cutlass.Int32(0))
                    pos = pos_dev[pos_idx]
                    if cutlass.Uint32(pos) < cutlass.Uint32(max_out):
                        out_slot = (
                            cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(cutlass.Uint32(out_stride))
                            + cutlass.Uint64(cutlass.Uint32(pos))
                        )
                        out_addr = cutlass.Uint64(out_tokens.iterator.toint()) + (out_slot << cutlass.Uint64(2))
                        st_global_u32(out_addr, gi)
                    if advance_pos != cutlass.Int32(0):
                        pos_dev[pos_idx] = pos + advance_pos

            if use_pdl:
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_step(
            part_val: cute.Tensor,
            part_idx: cute.Tensor,
            cur_tok: cute.Tensor,
            pos_dev: cute.Tensor,
            out_tokens: cute.Tensor,
            M: cutlass.Int32,
            n_blocks: cutlass.Int32,
            max_out: cutlass.Int32,
            advance_pos: cutlass.Int32,
            out_stride: cutlass.Int32,
            pos_per_batch: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _stage2_step_kernel(
                part_val,
                part_idx,
                cur_tok,
                pos_dev,
                out_tokens,
                M,
                n_blocks,
                max_out,
                advance_pos,
                out_stride,
                pos_per_batch,
            ).launch(
                grid=(1, M, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        n_p = cute.sym_int32()
        n_m = cute.sym_int32()
        n_pos = cute.sym_int32()
        n_out = cute.sym_int32()
        fake_args = (
            make_fake_compact_tensor(cutlass.Float32, (n_p,), stride_order=(0,), assumed_align=4),
            make_fake_compact_tensor(cutlass.Int32, (n_p,), stride_order=(0,), assumed_align=4),
            make_fake_compact_tensor(cutlass.Int32, (n_m,), stride_order=(0,), assumed_align=4),
            make_fake_compact_tensor(cutlass.Int32, (n_pos,), stride_order=(0,), assumed_align=4),
            make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
            cutlass.Int32(1),
            cutlass.Int32(2),
            cutlass.Int32(16),
            cutlass.Int32(1),
            cutlass.Int32(16),
            cutlass.Int32(0),
            cuda_driver.CUstream(0),
        )
        return _launch_step, fake_args, {"step_mode": True, "pdl": use_pdl}

    @cute.kernel
    def _stage2_batch_kernel(
        part_val: cute.Tensor,
        part_idx: cute.Tensor,
        out_tokens: cute.Tensor,
        M: cutlass.Int32,
        n_blocks: cutlass.Int32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_val = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_idx = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

        if use_pdl:
            ao.griddepcontrol_wait()

        _, m, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)

        if m < M:
            nb_u32 = cutlass.Uint32(n_blocks)
            best_v = cutlass.Float32(-math.inf)
            best_i = cutlass.Uint32(0x7FFFFFFF)
            i_u = cutlass.Uint32(tid)
            slot0 = cutlass.Uint64(cutlass.Uint32(m)) * cutlass.Uint64(nb_u32) + cutlass.Uint64(i_u)
            off0 = slot0 << cutlass.Uint64(2)
            pvp = cutlass.Uint64(part_val.iterator.toint()) + off0
            pip = cutlass.Uint64(part_idx.iterator.toint()) + off0
            while i_u < nb_u32:
                fv = ld_global_f32(pvp)
                fi = ld_global_u32(pip)
                take = (fv > best_v) | ((fv == best_v) & (fi < best_i))
                best_v = cutlass.select_(take, fv, best_v)
                best_i = cutlass.select_(take, fi, best_i)
                pvp = pvp + cutlass.Uint64(1024)
                pip = pip + cutlass.Uint64(1024)
                i_u = i_u + cutlass.Uint32(256)

            for off_idx in cutlass.range_constexpr(5):
                sh = 16 >> off_idx
                ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(sh))
                oi = ao.shfl_bfly_mask(best_i, cutlass.Int32(sh))
                take = (ov > best_v) | ((ov == best_v) & (oi < best_i))
                best_v = cutlass.select_(take, ov, best_v)
                best_i = cutlass.select_(take, oi, best_i)

            if lane == cutlass.Int32(0):
                s_val[warp] = best_v
                s_idx[warp] = best_i
            cute.arch.barrier()

            if tid == cutlass.Int32(0):
                gv = s_val[cutlass.Int32(0)]
                gi = s_idx[cutlass.Int32(0)]
                for w_idx in cutlass.range_constexpr(1, 8):
                    ov = s_val[cutlass.Int32(w_idx)]
                    oi = s_idx[cutlass.Int32(w_idx)]
                    take = (ov > gv) | ((ov == gv) & (oi < gi))
                    gv = cutlass.select_(take, ov, gv)
                    gi = cutlass.select_(take, oi, gi)
                gi = cutlass.select_(gi == cutlass.Uint32(0x7FFFFFFF), cutlass.Uint32(0), gi)
                out_tokens[m] = cutlass.Int32(gi)

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_batch(
        part_val: cute.Tensor,
        part_idx: cute.Tensor,
        out_tokens: cute.Tensor,
        M: cutlass.Int32,
        n_blocks: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _stage2_batch_kernel(part_val, part_idx, out_tokens, M, n_blocks).launch(
            grid=(1, M, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_p = cute.sym_int32()
    n_out = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Float32, (n_p,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_p,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch_batch, fake_args, {"step_mode": False, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 5. In-Place Device Counter Update: pos_add_i32
# ---------------------------------------------------------------------------


def make_pos_add_i32_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for CUDAGraph-safe ``pos_dev[:count] += delta``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)

    @cute.kernel
    def _pos_add_kernel(
        pos_dev: cute.Tensor,
        delta: cutlass.Int32,
        count: cutlass.Int32,
    ):
        if use_pdl:
            ao.griddepcontrol_wait()

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = bidx * cutlass.Int32(32) + tidx
        if idx < count:
            pos_dev[idx] = pos_dev[idx] + delta

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        pos_dev: cute.Tensor,
        delta: cutlass.Int32,
        count: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        grid_x = (count + cutlass.Int32(31)) // cutlass.Int32(32)
        _pos_add_kernel(pos_dev, delta, count).launch(
            grid=(grid_x, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_pos = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Int32, (n_pos,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 6. Speculative Verify Preparation: spec_prepare_verify
# ---------------------------------------------------------------------------


def make_spec_prepare_verify_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for device-only draft->verify gather + zero-pad + pos rewind."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)

    @cute.kernel
    def _spec_prep_kernel(
        out_tokens: cute.Tensor,
        pos_dev: cute.Tensor,
        prompt_buf: cute.Tensor,
        cur_gamma: cutlass.Int32,
        verify_len: cutlass.Int32,
        max_out: cutlass.Int32,
    ):
        if use_pdl:
            ao.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        pos_end = cutlass.Uint32(pos_dev[cutlass.Int32(0)])
        cg_u = cutlass.Uint32(cur_gamma)
        mo_u = cutlass.Uint32(max_out)
        start = pos_end - cg_u
        n_fill = cutlass.Uint32(verify_len - cutlass.Int32(1))

        i_u = cutlass.Uint32(tid)
        while i_u < n_fill:
            tok = cutlass.Int32(0)
            if i_u < cg_u:
                src = start + i_u
                if src < mo_u:
                    tok = out_tokens[cutlass.Int32(src)]
            prompt_buf[cutlass.Int32(i_u + cutlass.Uint32(1))] = tok
            i_u = i_u + cutlass.Uint32(256)

        cute.arch.barrier()
        if tid == cutlass.Int32(0):
            pos_dev[cutlass.Int32(0)] = cutlass.Int32(start)

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        out_tokens: cute.Tensor,
        pos_dev: cute.Tensor,
        prompt_buf: cute.Tensor,
        cur_gamma: cutlass.Int32,
        verify_len: cutlass.Int32,
        max_out: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _spec_prep_kernel(out_tokens, pos_dev, prompt_buf, cur_gamma, verify_len, max_out).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_out = cute.sym_int32()
    n_pos = cute.sym_int32()
    n_pb = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_pos,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_pb,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(4),
        cutlass.Int32(5),
        cutlass.Int32(32),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 7. Stateful Per-Slot Top-K / Top-P / Temperature Decode Step Kernel
# ---------------------------------------------------------------------------


def make_gpu_sample_step_top_kp_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for stateful per-slot BF16 top-k/top-p decode sampling.

    Reads per-row device state (``seed_dev``, ``step_dev``, ``inv_temp_dev``, ``top_p_dev``,
    ``top_k_dev``), uses slot-independent ``lowbias32(seed_dev[b], step_dev[b])`` RNG, and
    uniformly commits ``out_tokens[b, pos + pos_write_offset]``, ``cur_tok[b]``,
    ``pos_dev[b] += advance_pos``, and ``step_dev[b] += 1`` inside one CUDAGraph-safe launch.
    When ``skip_greedy != 0`` and ``inv_temp_dev[b] <= 0.0``, the CTA skips work uniformly and
    flows through ``griddepcontrol_launch_dependents()`` (zero ``SLK-PDL-003`` hazards).
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    use_pdl = bool(pdl)
    (
        u32_bits_to_f32,
        f32_to_u32_bits,
        ld_global_u16,
        ld_global_f32,
        ld_global_u32,
        st_global_u32,
        cvt_rni_u32_f32,
        cvt_rpi_u64_f64,
        smem_ptr_u32,
        atom_shared_add_u32,
    ) = _build_local_ops()

    def _canon_bf16(raw_u16: cutlass.Uint16) -> cutlass.Uint32:
        h = cutlass.Uint32(raw_u16)
        is_nan = (h & cutlass.Uint32(0x7FFF)) > cutlass.Uint32(0x7F80)
        h = cutlass.select_(is_nan, cutlass.Uint32(0xFF80), h)
        h = cutlass.select_(h == cutlass.Uint32(0x8000), cutlass.Uint32(0), h)
        return h

    def _rev_key(h: cutlass.Uint32) -> cutlass.Uint32:
        is_neg = (h & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
        return cutlass.select_(is_neg, h, h ^ cutlass.Uint32(0x7FFF))

    def _weight_f32(
        fv: cutlass.Float32,
        f_max: cutlass.Float32,
        inv_temp: cutlass.Float32,
        max_is_inf: cutlass.Boolean,
    ) -> cutlass.Float32:
        fw = cute.math.exp2(
            (fv - f_max) * inv_temp * cutlass.Float32(_LOG2E_F32),
            approx=True,
            ftz=True,
        )
        inf_w = cutlass.select_(
            fv == cutlass.Float32(math.inf),
            cutlass.Float32(1.0),
            cutlass.Float32(0.0),
        )
        return cutlass.select_(max_is_inf, inf_w, fw)

    @cute.kernel
    def _sample_step_kernel(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        cur_tok: cute.Tensor,
        pos_dev: cute.Tensor,
        seed_ptr: cutlass.Int64,
        step_ptr: cutlass.Int64,
        inv_temp_ptr: cutlass.Int64,
        top_p_ptr: cutlass.Int64,
        top_k_ptr: cutlass.Int64,
        vocab_size: cutlass.Int32,
        out_stride: cutlass.Int32,
        max_out: cutlass.Int32,
        advance_pos: cutlass.Int32,
        pos_write_offset: cutlass.Int32,
        skip_greedy: cutlass.Int32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_bins = smem.allocate_tensor(cutlass.Uint64, cute.make_layout(256), 16)
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_tie = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(1), 16)
        # s_ctrl: [0]=k_th, [1]=hi_bin, [2]=eff_th, [3]=eff_bud,
        #         [4]=max_bits, [5]=tgt_bits, [6]=rem_lo_or_last, [7]=flag_or_rem_hi
        s_ctrl = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)
        s_out = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), 16)
        s_gidx = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), 16)
        s_wmask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(8), 16)

        if use_pdl:
            ao.griddepcontrol_wait()

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> cutlass.Int32(5)
        lane = tid & cutlass.Int32(31)

        b_off_u64 = cutlass.Uint64(cutlass.Uint32(b)) << cutlass.Uint64(2)
        inv_temp = ld_global_f32(cutlass.Uint64(inv_temp_ptr) + b_off_u64)
        # CTA-uniform skip when skip_greedy == 1 and row is greedy; flows through PDL exit.
        if not (skip_greedy != cutlass.Int32(0) and inv_temp <= cutlass.Float32(0.0)):
            s_bins_addr = smem_ptr_u32(s_bins.iterator)
            s_tie_addr = smem_ptr_u32(s_tie.iterator)
            V = cutlass.Uint32(vocab_size)
            tid_u32 = cutlass.Uint32(tid)
            base_u64 = cutlass.Uint64(logits.iterator.toint())
            row_u64 = base_u64 + ((cutlass.Uint64(cutlass.Uint32(b)) * cutlass.Uint64(V)) << cutlass.Uint64(1))
            tid_byte_off = cutlass.Uint64(tid_u32) << cutlass.Uint64(1)

            top_p = ld_global_f32(cutlass.Uint64(top_p_ptr) + b_off_u64)
            top_k_i = cutlass.Int32(ld_global_u32(cutlass.Uint64(top_k_ptr) + b_off_u64))
            top_k = cutlass.select_(top_k_i > cutlass.Int32(0), cutlass.Uint32(top_k_i), cutlass.Uint32(0))
            use_k = (top_k > cutlass.Uint32(0)) & (top_k < V)
            is_greedy = (inv_temp <= cutlass.Float32(0.0)) | (top_k == cutlass.Uint32(1)) | (top_p <= cutlass.Float32(0.0))

            if is_greedy:
                best_v = cutlass.Float32(-math.inf)
                best_i = cutlass.Int32(0)
                v = tid_u32
                ptr_u64 = row_u64 + tid_byte_off
                while v < V:
                    h = _canon_bf16(ld_global_u16(ptr_u64))
                    fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                    vi = cutlass.Int32(v)
                    better = (fv > best_v) | ((fv == best_v) & (vi < best_i))
                    best_v = cutlass.select_(better, fv, best_v)
                    best_i = cutlass.select_(better, vi, best_i)
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    v = v + cutlass.Uint32(256)

                for off_idx in cutlass.range_constexpr(5):
                    sh = 16 >> off_idx
                    ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(sh))
                    oi = ao.shfl_bfly_mask(best_i, cutlass.Int32(sh))
                    better = (ov > best_v) | ((ov == best_v) & (oi < best_i))
                    best_v = cutlass.select_(better, ov, best_v)
                    best_i = cutlass.select_(better, oi, best_i)

                if lane == cutlass.Int32(0):
                    s_red[warp] = best_v
                    s_gidx[warp] = best_i
                cute.arch.barrier()

                if tid == cutlass.Int32(0):
                    bv = s_red[cutlass.Int32(0)]
                    bi = s_gidx[cutlass.Int32(0)]
                    for w_idx in cutlass.range_constexpr(1, 8):
                        wv = s_red[cutlass.Int32(w_idx)]
                        wi = s_gidx[cutlass.Int32(w_idx)]
                        better = (wv > bv) | ((wv == bv) & (wi < bi))
                        bv = cutlass.select_(better, wv, bv)
                        bi = cutlass.select_(better, wi, bi)
                    s_out[cutlass.Int32(0)] = cutlass.select_(bv != bv, cutlass.Int32(0), bi)
                cute.arch.barrier()
            else:
                # ---- Stage 1: max_val + descending high-byte count histogram ----
                s_bins[tid] = cutlass.Uint64(0)
                cute.arch.barrier()

                f_max = cutlass.Float32(-math.inf)
                v = tid_u32
                ptr_u64 = row_u64 + tid_byte_off
                while v < V:
                    h = _canon_bf16(ld_global_u16(ptr_u64))
                    fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                    f_max = cute.arch.fmax(f_max, fv)
                    hi = _rev_key(h) >> cutlass.Uint32(8)
                    ao.atom_shared_add_u64(s_bins_addr + (hi << cutlass.Uint32(3)), cutlass.Uint64(1))
                    ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                    v = v + cutlass.Uint32(256)

                for off_idx in cutlass.range_constexpr(5):
                    sh = 16 >> off_idx
                    f_max = cute.arch.fmax(f_max, ao.shfl_bfly_mask(f_max, cutlass.Int32(sh)))
                if lane == cutlass.Int32(0):
                    s_red[warp] = f_max
                cute.arch.barrier()

                if tid == cutlass.Int32(0):
                    fm = s_red[cutlass.Int32(0)]
                    for w_idx in cutlass.range_constexpr(1, 8):
                        fm = cute.arch.fmax(fm, s_red[cutlass.Int32(w_idx)])
                    s_ctrl[cutlass.Int32(4)] = f32_to_u32_bits(fm)
                    degen = (fm != fm) | (fm == cutlass.Float32(-math.inf))
                    s_ctrl[cutlass.Int32(7)] = cutlass.select_(degen, cutlass.Uint32(1), cutlass.Uint32(0))
                    s_out[cutlass.Int32(0)] = cutlass.Int32(0)

                    if use_k:
                        cum_k = cutlass.Uint64(0)
                        hi_k = cutlass.Uint32(255)
                        got_k = cutlass.Boolean(False)
                        bi = cutlass.Uint32(0)
                        while (bi < cutlass.Uint32(256)) & (~got_k):
                            cnt = s_bins[cutlass.Int32(bi)]
                            if cum_k + cnt >= cutlass.Uint64(top_k):
                                hi_k = bi
                                got_k = cutlass.Boolean(True)
                            else:
                                cum_k = cum_k + cnt
                                bi = bi + cutlass.Uint32(1)
                        s_ctrl[cutlass.Int32(1)] = hi_k
                        s_ctrl[cutlass.Int32(6)] = cutlass.Uint32(cutlass.Uint64(top_k) - cum_k)
                    else:
                        s_ctrl[cutlass.Int32(0)] = cutlass.Uint32(0x10000)
                        s_ctrl[cutlass.Int32(3)] = cutlass.Uint32(0)
                cute.arch.barrier()

                if s_ctrl[cutlass.Int32(7)] == cutlass.Uint32(0):
                    f_max = u32_bits_to_f32(s_ctrl[cutlass.Int32(4)])
                    max_is_inf = f_max == cutlass.Float32(math.inf)

                    # ---- Stage 1b: exact top_k rev threshold ----
                    if use_k:
                        hi_k = s_ctrl[cutlass.Int32(1)]
                        s_bins[tid] = cutlass.Uint64(0)
                        cute.arch.barrier()
                        v = tid_u32
                        ptr_u64 = row_u64 + tid_byte_off
                        while v < V:
                            rk = _rev_key(_canon_bf16(ld_global_u16(ptr_u64)))
                            if (rk >> cutlass.Uint32(8)) == hi_k:
                                lo = rk & cutlass.Uint32(0xFF)
                                ao.atom_shared_add_u64(s_bins_addr + (lo << cutlass.Uint32(3)), cutlass.Uint64(1))
                            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                            v = v + cutlass.Uint32(256)
                        cute.arch.barrier()
                        if tid == cutlass.Int32(0):
                            rem_k = cutlass.Uint64(s_ctrl[cutlass.Int32(6)])
                            cum_l = cutlass.Uint64(0)
                            lo_k = cutlass.Uint32(255)
                            got_lk = cutlass.Boolean(False)
                            bi = cutlass.Uint32(0)
                            while (bi < cutlass.Uint32(256)) & (~got_lk):
                                cnt = s_bins[cutlass.Int32(bi)]
                                if cum_l + cnt >= rem_k:
                                    lo_k = bi
                                    got_lk = cutlass.Boolean(True)
                                else:
                                    cum_l = cum_l + cnt
                                    bi = bi + cutlass.Uint32(1)
                            s_ctrl[cutlass.Int32(0)] = (hi_k << cutlass.Uint32(8)) | lo_k
                            s_ctrl[cutlass.Int32(3)] = cutlass.Uint32(rem_k - cum_l)
                        cute.arch.barrier()

                    k_th = s_ctrl[cutlass.Int32(0)]
                    k_bud = s_ctrl[cutlass.Int32(3)]
                    eff_th = k_th
                    eff_bud = k_bud

                    # ---- Stage 2: exact 2-level 256-bin uint64 fixed-point mass top-p ----
                    if top_p < cutlass.Float32(1.0):
                        s_bins[tid] = cutlass.Uint64(0)
                        cute.arch.barrier()
                        v = tid_u32
                        ptr_u64 = row_u64 + tid_byte_off
                        while v < V:
                            h = _canon_bf16(ld_global_u16(ptr_u64))
                            rk = _rev_key(h)
                            if (~use_k) | (rk < k_th):
                                fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                                fw = _weight_f32(fv, f_max, inv_temp, max_is_inf)
                                wq = cutlass.Uint64(cvt_rni_u32_f32(fw * cutlass.Float32(_SCALE_2POW24_F32)))
                                hi = rk >> cutlass.Uint32(8)
                                ao.atom_shared_add_u64(s_bins_addr + (hi << cutlass.Uint32(3)), wq)
                            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                            v = v + cutlass.Uint32(256)
                        cute.arch.barrier()

                        if tid == cutlass.Int32(0):
                            if use_k and (k_bud > cutlass.Uint32(0)):
                                th_h = cutlass.select_(k_th < cutlass.Uint32(0x8000), k_th ^ cutlass.Uint32(0x7FFF), k_th)
                                f_thv = u32_bits_to_f32(th_h << cutlass.Uint32(16))
                                f_wtie = _weight_f32(f_thv, f_max, inv_temp, max_is_inf)
                                wt_u64 = cutlass.Uint64(cvt_rni_u32_f32(f_wtie * cutlass.Float32(_SCALE_2POW24_F32)))
                                hi_k2 = cutlass.Int32(k_th >> cutlass.Uint32(8))
                                s_bins[hi_k2] = s_bins[hi_k2] + wt_u64 * cutlass.Uint64(k_bud)

                            tot_mass = cutlass.Uint64(0)
                            for bi in cutlass.range(cutlass.Int32(256), unroll=1):
                                tot_mass = tot_mass + s_bins[bi]
                            tgt_mass = cvt_rpi_u64_f64(cutlass.Float64(tot_mass) * cutlass.Float64(top_p))
                            tgt_mass = cutlass.select_(tgt_mass < cutlass.Uint64(1), cutlass.Uint64(1), tgt_mass)
                            cum = cutlass.Uint64(0)
                            found_hi = cutlass.Uint32(255)
                            got_hi = cutlass.Boolean(False)
                            bu = cutlass.Uint32(0)
                            while (bu < cutlass.Uint32(256)) & (~got_hi):
                                bv = s_bins[cutlass.Int32(bu)]
                                if cum + bv >= tgt_mass:
                                    found_hi = bu
                                    got_hi = cutlass.Boolean(True)
                                else:
                                    cum = cum + bv
                                    bu = bu + cutlass.Uint32(1)
                            s_ctrl[cutlass.Int32(1)] = found_hi
                            rem_m = tgt_mass - cum
                            s_ctrl[cutlass.Int32(6)] = cutlass.Uint32(rem_m & cutlass.Uint64(0xFFFFFFFF))
                            s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(rem_m >> cutlass.Uint64(32))
                        cute.arch.barrier()

                        hi_p = s_ctrl[cutlass.Int32(1)]
                        s_bins[tid] = cutlass.Uint64(0)
                        cute.arch.barrier()
                        v = tid_u32
                        ptr_u64 = row_u64 + tid_byte_off
                        while v < V:
                            h = _canon_bf16(ld_global_u16(ptr_u64))
                            rk = _rev_key(h)
                            if ((rk >> cutlass.Uint32(8)) == hi_p) & ((~use_k) | (rk < k_th)):
                                fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                                fw = _weight_f32(fv, f_max, inv_temp, max_is_inf)
                                wq = cutlass.Uint64(cvt_rni_u32_f32(fw * cutlass.Float32(_SCALE_2POW24_F32)))
                                lo = rk & cutlass.Uint32(0xFF)
                                ao.atom_shared_add_u64(s_bins_addr + (lo << cutlass.Uint32(3)), wq)
                            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                            v = v + cutlass.Uint32(256)
                        cute.arch.barrier()

                        if tid == cutlass.Int32(0):
                            rem_m = cutlass.Uint64(s_ctrl[cutlass.Int32(6)]) | (
                                cutlass.Uint64(s_ctrl[cutlass.Int32(7)]) << cutlass.Uint64(32)
                            )
                            if use_k and (k_bud > cutlass.Uint32(0)) and ((k_th >> cutlass.Uint32(8)) == hi_p):
                                th_h = cutlass.select_(k_th < cutlass.Uint32(0x8000), k_th ^ cutlass.Uint32(0x7FFF), k_th)
                                f_thv = u32_bits_to_f32(th_h << cutlass.Uint32(16))
                                f_wtie = _weight_f32(f_thv, f_max, inv_temp, max_is_inf)
                                wt_u64 = cutlass.Uint64(cvt_rni_u32_f32(f_wtie * cutlass.Float32(_SCALE_2POW24_F32)))
                                lo_k2 = cutlass.Int32(k_th & cutlass.Uint32(0xFF))
                                s_bins[lo_k2] = s_bins[lo_k2] + wt_u64 * cutlass.Uint64(k_bud)

                            cum_l = cutlass.Uint64(0)
                            found_lo = cutlass.Uint32(255)
                            got_lo = cutlass.Boolean(False)
                            bu = cutlass.Uint32(0)
                            while (bu < cutlass.Uint32(256)) & (~got_lo):
                                bv = s_bins[cutlass.Int32(bu)]
                                if cum_l + bv >= rem_m:
                                    found_lo = bu
                                    got_lo = cutlass.Boolean(True)
                                else:
                                    cum_l = cum_l + bv
                                    bu = bu + cutlass.Uint32(1)
                            p_th = (hi_p << cutlass.Uint32(8)) | found_lo
                            th_hp = cutlass.select_(p_th < cutlass.Uint32(0x8000), p_th ^ cutlass.Uint32(0x7FFF), p_th)
                            f_thp = u32_bits_to_f32(th_hp << cutlass.Uint32(16))
                            f_wp = _weight_f32(f_thp, f_max, inv_temp, max_is_inf)
                            one_w = cutlass.Uint64(cvt_rni_u32_f32(f_wp * cutlass.Float32(_SCALE_2POW24_F32)))
                            rem_lo = rem_m - cum_l
                            denom = cutlass.select_(one_w > cutlass.Uint64(0), one_w, cutlass.Uint64(1))
                            q_u64 = (rem_lo + denom - cutlass.Uint64(1)) // denom
                            q_u32 = cutlass.select_(
                                q_u64 > cutlass.Uint64(0x7FFFFFFF),
                                cutlass.Uint32(0x7FFFFFFF),
                                cutlass.Uint32(q_u64),
                            )
                            p_bud = cutlass.select_(one_w > cutlass.Uint64(0), q_u32, cutlass.Uint32(0x7FFFFFFF))
                            p_bud = cutlass.select_(p_bud < cutlass.Uint32(1), cutlass.Uint32(1), p_bud)
                            if use_k and (p_th == k_th):
                                p_bud = cutlass.select_(p_bud < k_bud, p_bud, k_bud)
                            s_ctrl[cutlass.Int32(2)] = p_th
                            s_ctrl[cutlass.Int32(3)] = p_bud
                        cute.arch.barrier()
                        eff_th = s_ctrl[cutlass.Int32(2)]
                        eff_bud = s_ctrl[cutlass.Int32(3)]
                    else:
                        if tid == cutlass.Int32(0):
                            s_ctrl[cutlass.Int32(2)] = eff_th
                            s_ctrl[cutlass.Int32(3)] = eff_bud
                        cute.arch.barrier()

                    # ---- Stage 3: exact partition sum Z + slot-independent lowbias32 draw ----
                    if tid == cutlass.Int32(0):
                        s_tie[cutlass.Int32(0)] = cutlass.Uint32(0)
                    cute.arch.barrier()

                    f_sum = cutlass.Float32(0.0)
                    v = tid_u32
                    ptr_u64 = row_u64 + tid_byte_off
                    while v < V:
                        h = _canon_bf16(ld_global_u16(ptr_u64))
                        rk = _rev_key(h)
                        if rk < eff_th:
                            fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                            f_sum = f_sum + _weight_f32(fv, f_max, inv_temp, max_is_inf)
                        elif rk == eff_th:
                            atom_shared_add_u32(s_tie_addr, cutlass.Uint32(1))
                        ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                        v = v + cutlass.Uint32(256)

                    for off_idx in cutlass.range_constexpr(5):
                        sh = 16 >> off_idx
                        f_sum = f_sum + ao.shfl_bfly_mask(f_sum, cutlass.Int32(sh))
                    if lane == cutlass.Int32(0):
                        s_red[warp] = f_sum
                    cute.arch.barrier()

                    if tid == cutlass.Int32(0):
                        f_z = s_red[cutlass.Int32(0)]
                        for w_idx in cutlass.range_constexpr(1, 8):
                            f_z = f_z + s_red[cutlass.Int32(w_idx)]
                        tcnt = s_tie[cutlass.Int32(0)]
                        tcnt = cutlass.select_(tcnt < eff_bud, tcnt, eff_bud)
                        if tcnt != cutlass.Uint32(0):
                            th_he = cutlass.select_(eff_th < cutlass.Uint32(0x8000), eff_th ^ cutlass.Uint32(0x7FFF), eff_th)
                            f_the = u32_bits_to_f32(th_he << cutlass.Uint32(16))
                            f_z = f_z + cutlass.Float32(tcnt) * _weight_f32(f_the, f_max, inv_temp, max_is_inf)

                        if (f_z <= cutlass.Float32(0.0)) | (f_z != f_z):
                            s_out[cutlass.Int32(0)] = cutlass.Int32(0)
                            s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(1)
                        else:
                            # Slot-independent RNG: depends ONLY on (seed_dev[b], step_dev[b]).
                            seed_u = ld_global_u32(cutlass.Uint64(seed_ptr) + b_off_u64)
                            step_u = ld_global_u32(cutlass.Uint64(step_ptr) + b_off_u64)
                            step_mix = ao.lowbias32(step_u ^ cutlass.Uint32(_RNG_STEP_SALT))
                            rng_u = ao.lowbias32(seed_u ^ step_mix)
                            f_u = cutlass.Float32(rng_u >> cutlass.Uint32(8)) * cutlass.Float32(_INV_2POW24_F32)
                            s_ctrl[cutlass.Int32(5)] = f32_to_u32_bits(f_u * f_z)
                            s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(0)
                    cute.arch.barrier()

                    # ---- Stage 4: chunked 256-elem inverse-CDF scan with ballot skip ----
                    if s_ctrl[cutlass.Int32(7)] == cutlass.Uint32(0):
                        f_tgt = u32_bits_to_f32(s_ctrl[cutlass.Int32(5)])
                        f_cdf = cutlass.Float32(0.0)
                        rem_bud = eff_bud
                        last_tok = cutlass.Int32(0)
                        found_flag = cutlass.Int32(0)
                        base_v = cutlass.Uint32(0)
                        ptr_u64 = row_u64 + tid_byte_off
                        while (base_v < V) & (found_flag == cutlass.Int32(0)):
                            v = base_v + tid_u32
                            is_s = cutlass.Boolean(False)
                            is_t = cutlass.Boolean(False)
                            fw = cutlass.Float32(0.0)
                            if v < V:
                                h = _canon_bf16(ld_global_u16(ptr_u64))
                                rk = _rev_key(h)
                                is_s = rk < eff_th
                                is_t = rk == eff_th
                                if is_s | is_t:
                                    fv = u32_bits_to_f32(h << cutlass.Uint32(16))
                                    fw = _weight_f32(fv, f_max, inv_temp, max_is_inf)
                            bm = cute.arch.vote_ballot_sync(is_s | is_t)
                            if lane == cutlass.Int32(0):
                                s_wmask[warp] = cutlass.Uint32(bm)
                            if is_s | is_t:
                                tag_u = cutlass.select_(is_s, cutlass.Uint32(1), cutlass.Uint32(2))
                                s_bins[tid] = cutlass.Uint64(f32_to_u32_bits(fw)) | (
                                    cutlass.Uint64(tag_u) << cutlass.Uint64(32)
                                )
                            # Unconditional Barrier #1: all s_wmask + eligible s_bins writes visible.
                            cute.arch.barrier()
                            if tid == cutlass.Int32(0):
                                w_idx = cutlass.Int32(0)
                                while (w_idx < cutlass.Int32(8)) & (found_flag == cutlass.Int32(0)):
                                    wmask = s_wmask[w_idx]
                                    if wmask != cutlass.Uint32(0):
                                        lane_i = cutlass.Int32(0)
                                        while (lane_i < cutlass.Int32(32)) & (found_flag == cutlass.Int32(0)):
                                            bit = (
                                                wmask >> (cutlass.Uint32(lane_i) & cutlass.Uint32(31))
                                            ) & cutlass.Uint32(1)
                                            if bit != cutlass.Uint32(0):
                                                bi = (w_idx << cutlass.Int32(5)) | lane_i
                                                packed = s_bins[bi]
                                                tag = cutlass.Uint32(packed >> cutlass.Uint64(32))
                                                use_el = tag == cutlass.Uint32(1)
                                                if (tag == cutlass.Uint32(2)) & (rem_bud > cutlass.Uint32(0)):
                                                    use_el = cutlass.Boolean(True)
                                                    rem_bud = rem_bud - cutlass.Uint32(1)
                                                if use_el:
                                                    wv = u32_bits_to_f32(cutlass.Uint32(packed & cutlass.Uint64(0xFFFFFFFF)))
                                                    if wv > cutlass.Float32(0.0):
                                                        last_tok = cutlass.Int32(base_v + cutlass.Uint32(bi))
                                                        f_cdf = f_cdf + wv
                                                        if f_cdf > f_tgt:
                                                            s_out[cutlass.Int32(0)] = last_tok
                                                            found_flag = cutlass.Int32(1)
                                            lane_i = lane_i + cutlass.Int32(1)
                                    w_idx = w_idx + cutlass.Int32(1)
                                s_ctrl[cutlass.Int32(7)] = cutlass.Uint32(found_flag)
                                s_ctrl[cutlass.Int32(6)] = cutlass.Uint32(last_tok)
                            # Unconditional Barrier #2: prevents cross-iteration s_wmask/s_bins WAR race
                            # and keeps all warps in exact bar.sync 0 lockstep on empty chunks.
                            cute.arch.barrier()
                            found_flag = cutlass.Int32(s_ctrl[cutlass.Int32(7)])
                            last_tok = cutlass.Int32(s_ctrl[cutlass.Int32(6)])
                            base_v = base_v + cutlass.Uint32(256)
                            ptr_u64 = ptr_u64 + cutlass.Uint64(512)
                        if tid == cutlass.Int32(0) and found_flag == cutlass.Int32(0):
                            s_out[cutlass.Int32(0)] = last_tok
                        cute.arch.barrier()

            # ---- Uniform commit of all 4 decode outputs on every non-skipped exit path ----
            if tid == cutlass.Int32(0):
                tok_out = s_out[cutlass.Int32(0)]
                pos_cur = pos_dev[b]
                wpos = pos_cur + pos_write_offset
                if wpos >= cutlass.Int32(0) and wpos < max_out:
                    out_slot = (
                        cutlass.Uint64(cutlass.Uint32(b)) * cutlass.Uint64(cutlass.Uint32(out_stride))
                        + cutlass.Uint64(cutlass.Uint32(wpos))
                    )
                    out_addr = cutlass.Uint64(out_tokens.iterator.toint()) + (out_slot << cutlass.Uint64(2))
                    st_global_u32(out_addr, cutlass.Uint32(tok_out))
                cur_tok[b] = tok_out
                pos_dev[b] = pos_cur + advance_pos
                step_addr = cutlass.Uint64(step_ptr) + b_off_u64
                st_global_u32(step_addr, ld_global_u32(step_addr) + cutlass.Uint32(1))

        if use_pdl:
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _l(
        logits: cute.Tensor,
        out_tokens: cute.Tensor,
        cur_tok: cute.Tensor,
        pos_dev: cute.Tensor,
        seed_ptr: cutlass.Int64,
        step_ptr: cutlass.Int64,
        inv_temp_ptr: cutlass.Int64,
        top_p_ptr: cutlass.Int64,
        top_k_ptr: cutlass.Int64,
        B: cutlass.Int32,
        V: cutlass.Int32,
        out_stride: cutlass.Int32,
        max_out: cutlass.Int32,
        advance_pos: cutlass.Int32,
        pos_write_offset: cutlass.Int32,
        skip_greedy: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _sample_step_kernel(
            logits,
            out_tokens,
            cur_tok,
            pos_dev,
            seed_ptr,
            step_ptr,
            inv_temp_ptr,
            top_p_ptr,
            top_k_ptr,
            V,
            out_stride,
            max_out,
            advance_pos,
            pos_write_offset,
            skip_greedy,
        ).launch(
            grid=(B, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    n_lg = cute.sym_int32()
    n_out = cute.sym_int32()
    n_ct = cute.sym_int32()
    n_pd = cute.sym_int32()
    fake_args = (
        make_fake_compact_tensor(cutlass.Uint16, (n_lg,), stride_order=(0,), assumed_align=2),
        make_fake_compact_tensor(cutlass.Int32, (n_out,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_ct,), stride_order=(0,), assumed_align=4),
        make_fake_compact_tensor(cutlass.Int32, (n_pd,), stride_order=(0,), assumed_align=4),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cutlass.Int32(16),
        cutlass.Int32(16),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cuda_driver.CUstream(0),
    )
    return _l, fake_args, {"pdl": use_pdl}


__all__ = [
    "make_argmax_stage1_kernel",
    "make_argmax_stage2_kernel",
    "make_gpu_sample_greedy_kernel",
    "make_gpu_sample_step_top_kp_kernel",
    "make_gpu_sample_top_k_p_kernel",
    "make_pos_add_i32_kernel",
    "make_spec_prepare_verify_kernel",
]
