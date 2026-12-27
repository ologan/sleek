# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL ``@cute.kernel`` factories for segmented causal 1st-order gated EMA scan.

Provides:
  - ``make_gated_ema_scan_kernel``: forward scan (default ``tile_d=32`` with 8-step
    unrolled branchless batched-load interior pipelining; ``tile_d=128`` compat).
  - ``make_gated_ema_scan_bwd_kernel``: reverse-scan backward (default ``tile_d=32``
    with 8-step unrolled branchless batched-load scan and barrier-free 1-warp
    interleaved butterfly reduction, 0 B SMEM, 0 ``bar.sync``, 0 float atomics;
    ``tile_d=128`` 4-warp fixed-order SMEM compat).
  - ``make_gated_ema_dp_reduce_kernel``: 256-thread deterministic CTA tree reduction.
  - ``make_gated_ema_step_kernel``: O(1) recurrent decode step.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazily imported annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports and zero module-level mutable state.
"""

_FP_DTYPES = ("float32", "bfloat16", "float16")
_VALID_TILE_D = (32, 128)
_CTA_D_STEP = 128


def _validate_fp(dt: str, name: str) -> str:
    if dt not in _FP_DTYPES:
        raise TypeError(f"{name} must be one of {_FP_DTYPES}, got {dt!r}")
    return dt


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def make_gated_ema_scan_kernel(
    x_dtype: str = "float32",
    p_dtype: str = "float32",
    out_dtype: str = "float32",
    scalar_p: bool = False,
    tile_d: int = 32,
    pdl: bool = True,
):
    """CuTe DSL factory for forward segmented causal 1st-order gated EMA scan."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    xdt = _validate_fp(x_dtype, "x_dtype")
    pdt = _validate_fp(p_dtype, "p_dtype")
    odt = _validate_fp(out_dtype, "out_dtype")
    sp = bool(scalar_p)
    td = int(tile_d)
    if td not in _VALID_TILE_D:
        raise ValueError(f"tile_d must be 32 or 128, got {td}")
    use_pdl = bool(pdl)

    x_eb = _elem_bytes(xdt)
    p_eb = _elem_bytes(pdt)
    o_eb = _elem_bytes(odt)
    use_batch8 = td == 32

    def _ld_f32(addr, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            return cute.make_tensor(ptr, (1,))[0]
        if cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            return cutlass.Float32(cute.make_tensor(ptr, (1,))[0])
        ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
        return cutlass.Float32(cute.make_tensor(ptr, (1,))[0])

    def _ld_raw(addr, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            return cute.make_tensor(ptr, (1,))[0]
        if cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            return cute.make_tensor(ptr, (1,))[0]
        ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
        return cute.make_tensor(ptr, (1,))[0]

    def _st_f32(addr, val, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            cute.make_tensor(ptr, (1,))[0] = val
        elif cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.BFloat16(val)
        else:
            ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.Float16(val)

    x_ctype = cutlass.Float32 if xdt == "float32" else (cutlass.BFloat16 if xdt == "bfloat16" else cutlass.Float16)
    p_ctype = cutlass.Float32 if pdt == "float32" else (cutlass.BFloat16 if pdt == "bfloat16" else cutlass.Float16)

    @cute.kernel
    def _gated_ema_scan_kernel(
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        seg_ptr: cutlass.Int64,
        doc_ptr: cutlass.Int64,
        cnt_ptr: cutlass.Int64,
        init_ptr: cutlass.Int64,
        final_ptr: cutlass.Int64,
        T: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        b = cta // n_d_tiles
        dtile = cta - b * n_d_tiles
        d = dtile * cutlass.Int32(td) + tid

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if d < D:
            act = T
            if cnt_ptr != cutlass.Int64(0):
                cp = cute.make_ptr(
                    cutlass.Int32,
                    cnt_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                act = cute.make_tensor(cp, (1,))[0]
                if act < cutlass.Int32(0):
                    act = cutlass.Int32(0)
                if act > T:
                    act = T

            D64 = cutlass.Int64(D)
            d64 = cutlass.Int64(d)
            bd = cutlass.Int64(b) * D64 + d64

            h = cutlass.Float32(0.0)
            if init_ptr != cutlass.Int64(0):
                ip = cute.make_ptr(
                    cutlass.Float32,
                    init_ptr + bd * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                h = cute.make_tensor(ip, (1,))[0]

            bt0 = cutlass.Int64(b) * cutlass.Int64(T)
            btd0 = bt0 * D64 + d64
            x_step = D64 * cutlass.Int64(x_eb)
            o_step = D64 * cutlass.Int64(o_eb)
            p_step = cutlass.Int64(p_eb) if cutlass.const_expr(sp) else (D64 * cutlass.Int64(p_eb))

            cur_x = x_ptr + btd0 * cutlass.Int64(x_eb)
            cur_o = out_ptr + btd0 * cutlass.Int64(o_eb)
            cur_p = p_ptr + (bt0 if cutlass.const_expr(sp) else btd0) * cutlass.Int64(p_eb)

            has_seg = seg_ptr != cutlass.Int64(0)
            has_doc = doc_ptr != cutlass.Int64(0)
            cur_seg = seg_ptr + bt0 * cutlass.Int64(4)
            cur_doc = doc_ptr + bt0 * cutlass.Int64(4)

            prev_doc = cutlass.Int32(0)
            t = cutlass.Int32(0)

            if cutlass.const_expr(use_batch8):
                bx = cute.make_rmem_tensor((8,), x_ctype)
                bp = cute.make_rmem_tensor((8,), p_ctype)
                bdoc = cute.make_rmem_tensor((8,), cutlass.Int32)
                bseg = cute.make_rmem_tensor((8,), cutlass.Int32)
                for k in cutlass.range_constexpr(8):
                    bdoc[k] = cutlass.Int32(0)
                    bseg[k] = cutlass.Int32(0)

                while t <= act - cutlass.Int32(8):
                    if has_doc:
                        dp_t = cute.make_tensor(
                            cute.make_ptr(cutlass.Int32, cur_doc, cutlass.AddressSpace.gmem, assumed_align=4),
                            (8,),
                        )
                        for k in cutlass.range_constexpr(8):
                            bdoc[k] = dp_t[k]
                    if has_seg:
                        sp_t = cute.make_tensor(
                            cute.make_ptr(cutlass.Int32, cur_seg, cutlass.AddressSpace.gmem, assumed_align=4),
                            (8,),
                        )
                        for k in cutlass.range_constexpr(8):
                            bseg[k] = sp_t[k]

                    # Issue all 8 x and 8 p loads back-to-back to hide global latency
                    for k in cutlass.range_constexpr(8):
                        bx[k] = _ld_raw(cur_x, xdt)
                        cur_x = cur_x + x_step
                    for k in cutlass.range_constexpr(8):
                        bp[k] = _ld_raw(cur_p, pdt)
                        cur_p = cur_p + p_step

                    # 8 branchless recurrence steps
                    for k in cutlass.range_constexpr(8):
                        xv = cutlass.Float32(bx[k])
                        pv = cutlass.Float32(bp[k])
                        dk = bdoc[k]
                        masked = dk < cutlass.Int32(0)
                        if cutlass.const_expr(k == 0):
                            rst = (t > cutlass.Int32(0) and (dk != prev_doc)) or (bseg[0] != cutlass.Int32(0))
                        else:
                            rst = (dk != bdoc[k - 1]) or (bseg[k] != cutlass.Int32(0))
                        hprev = cutlass.Float32(0.0) if rst else h
                        omp = cutlass.Float32(1.0) - pv
                        h_next = pv * xv + omp * hprev
                        h = cutlass.Float32(0.0) if masked else h_next
                        _st_f32(cur_o, h, odt)
                        cur_o = cur_o + o_step

                    prev_doc = bdoc[7]
                    cur_seg = cur_seg + cutlass.Int64(32)
                    cur_doc = cur_doc + cutlass.Int64(32)
                    t = t + cutlass.Int32(8)

            # Scalar tail (and full scan for tile_d=128)
            while t < T:
                if t >= act:
                    _st_f32(cur_o, cutlass.Float32(0.0), odt)
                else:
                    rst = cutlass.Boolean(False)
                    masked = cutlass.Boolean(False)
                    if has_doc:
                        dp_s = cute.make_ptr(cutlass.Int32, cur_doc, cutlass.AddressSpace.gmem, assumed_align=4)
                        doc = cute.make_tensor(dp_s, (1,))[0]
                        if doc < cutlass.Int32(0):
                            masked = cutlass.Boolean(True)
                            prev_doc = doc
                        else:
                            rst = (t > cutlass.Int32(0)) and (doc != prev_doc)
                            prev_doc = doc
                    if masked:
                        h = cutlass.Float32(0.0)
                        _st_f32(cur_o, cutlass.Float32(0.0), odt)
                    else:
                        if has_seg:
                            sp_s = cute.make_ptr(cutlass.Int32, cur_seg, cutlass.AddressSpace.gmem, assumed_align=4)
                            if cute.make_tensor(sp_s, (1,))[0] != cutlass.Int32(0):
                                rst = cutlass.Boolean(True)
                        hprev = cutlass.Float32(0.0) if rst else h
                        xv = _ld_f32(cur_x, xdt)
                        pv = _ld_f32(cur_p, pdt)
                        omp = cutlass.Float32(1.0) - pv
                        h = pv * xv + omp * hprev
                        _st_f32(cur_o, h, odt)

                cur_x = cur_x + x_step
                cur_p = cur_p + p_step
                cur_o = cur_o + o_step
                cur_seg = cur_seg + cutlass.Int64(4)
                cur_doc = cur_doc + cutlass.Int64(4)
                t = t + cutlass.Int32(1)

            if final_ptr != cutlass.Int64(0):
                fp = cute.make_ptr(
                    cutlass.Float32,
                    final_ptr + bd * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                cute.make_tensor(fp, (1,))[0] = h

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        seg_ptr: cutlass.Int64,
        doc_ptr: cutlass.Int64,
        cnt_ptr: cutlass.Int64,
        init_ptr: cutlass.Int64,
        final_ptr: cutlass.Int64,
        T: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_ema_scan_kernel(
            x_ptr, p_ptr, out_ptr, seg_ptr, doc_ptr, cnt_ptr, init_ptr, final_ptr, T, D, n_d_tiles
        ).launch(
            grid=(grid_x, 1, 1),
            block=(td, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "x_dtype": xdt,
        "p_dtype": pdt,
        "out_dtype": odt,
        "scalar_p": sp,
        "tile_d": td,
        "pdl": use_pdl,
    }


def make_gated_ema_scan_bwd_kernel(
    x_dtype: str = "float32",
    p_dtype: str = "float32",
    h_dtype: str = "float32",
    dh_dtype: str = "float32",
    dx_dtype: str = "float32",
    dp_dtype: str = "float32",
    scalar_p: bool = False,
    tile_d: int = 32,
    pdl: bool = True,
):
    """CuTe DSL factory for reverse-scan backward of segmented gated EMA (0 B spills, 0 atomics)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    from sleek.dsl._device import arch_ops as ao

    xdt = _validate_fp(x_dtype, "x_dtype")
    pdt = _validate_fp(p_dtype, "p_dtype")
    hdt = _validate_fp(h_dtype, "h_dtype")
    dhdt = _validate_fp(dh_dtype, "dh_dtype")
    dxdt = _validate_fp(dx_dtype, "dx_dtype")
    dpdt = _validate_fp(dp_dtype, "dp_dtype")
    sp = bool(scalar_p)
    td = int(tile_d)
    if td not in _VALID_TILE_D:
        raise ValueError(f"tile_d must be 32 or 128, got {td}")
    use_pdl = bool(pdl)

    x_eb = _elem_bytes(xdt)
    p_eb = _elem_bytes(pdt)
    h_eb = _elem_bytes(hdt)
    dh_eb = _elem_bytes(dhdt)
    dx_eb = _elem_bytes(dxdt)
    dp_eb = _elem_bytes(dpdt)

    warp_only_scalar = sp and (td == 32)
    legacy_scalar = sp and (td == 128)
    use_batch8 = td == 32

    def _ctype(dt_str):
        if dt_str == "float32":
            return cutlass.Float32
        if dt_str == "bfloat16":
            return cutlass.BFloat16
        return cutlass.Float16

    x_ctype = _ctype(xdt)
    p_ctype = _ctype(pdt)
    h_ctype = _ctype(hdt)
    dh_ctype = _ctype(dhdt)

    def _ld_raw(addr, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            return cute.make_tensor(ptr, (1,))[0]
        if cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            return cute.make_tensor(ptr, (1,))[0]
        ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
        return cute.make_tensor(ptr, (1,))[0]

    def _ld_f32(addr, dt_str):
        return cutlass.Float32(_ld_raw(addr, dt_str))

    def _st_f32(addr, val, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            cute.make_tensor(ptr, (1,))[0] = val
        elif cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.BFloat16(val)
        else:
            ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.Float16(val)

    def _warp_sum_f32(val):
        v = val
        for off in cutlass.range_constexpr(5):
            sh = cute.arch.shuffle_sync_bfly(v, cutlass.Int32(16 >> off))
            v = v + sh
        return v

    @cute.kernel
    def _gated_ema_scan_bwd_kernel(
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        h_ptr: cutlass.Int64,
        dh_ptr: cutlass.Int64,
        dx_ptr: cutlass.Int64,
        dp_ptr: cutlass.Int64,
        seg_ptr: cutlass.Int64,
        doc_ptr: cutlass.Int64,
        cnt_ptr: cutlass.Int64,
        init_ptr: cutlass.Int64,
        d_init_ptr: cutlass.Int64,
        T: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        b = cta // n_d_tiles
        dtile = cta - b * n_d_tiles
        d = dtile * cutlass.Int32(td) + tid
        in_d = d < D

        if cutlass.const_expr(legacy_scalar):
            smem = SmemAllocator()
            s_dp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4,)), byte_alignment=16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Non-scalar_p OOB lanes skip all work (still hit launch_dependents at exit)
        run_lane = cutlass.Boolean(True) if cutlass.const_expr(sp) else in_d
        if run_lane:
            act = T
            if cnt_ptr != cutlass.Int64(0):
                cp = cute.make_ptr(
                    cutlass.Int32,
                    cnt_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                act = cute.make_tensor(cp, (1,))[0]
                if act < cutlass.Int32(0):
                    act = cutlass.Int32(0)
                if act > T:
                    act = T

            D64 = cutlass.Int64(D)
            d64 = cutlass.Int64(d)
            bd = cutlass.Int64(b) * D64 + d64
            bt_base = cutlass.Int64(b) * cutlass.Int64(T)
            nt64 = cutlass.Int64(n_d_tiles)
            dt64 = cutlass.Int64(dtile)

            has_seg = seg_ptr != cutlass.Int64(0)
            has_doc = doc_ptr != cutlass.Int64(0)

            carry = cutlass.Float32(0.0)
            t = T - cutlass.Int32(1)

            if cutlass.const_expr(use_batch8):
                # Phase A: drain inactive tail t >= act (zero loop-carried pointers)
                while t >= cutlass.Int32(0) and t >= act:
                    bt_a = bt_base + cutlass.Int64(t)
                    if in_d:
                        btd_a = bt_a * D64 + d64
                        _st_f32(dx_ptr + btd_a * cutlass.Int64(dx_eb), cutlass.Float32(0.0), dxdt)
                    if cutlass.const_expr(sp):
                        if tid == cutlass.Int32(0):
                            dp_p = cute.make_ptr(
                                cutlass.Float32,
                                dp_ptr + (bt_a * nt64 + dt64) * cutlass.Int64(4),
                                cutlass.AddressSpace.gmem,
                                assumed_align=4,
                            )
                            cute.make_tensor(dp_p, (1,))[0] = cutlass.Float32(0.0)
                    else:
                        btd_a = bt_a * D64 + d64
                        _st_f32(dp_ptr + btd_a * cutlass.Int64(dp_eb), cutlass.Float32(0.0), dpdt)
                    t = t - cutlass.Int32(1)

                # Phase B: batched-load reverse scan for active interior.
                # Fast path (no doc_id, no seg_starts): 8-step unrolled with 0 doc/seg registers
                # so ptxas hoists all 32 global loads back-to-back (~76 regs, 0 B spills).
                # Segmented path (doc_id or seg_starts): 4-step branchless unrolled so all 16
                # global loads + doc/seg state fit cleanly below the ptxas register cliff.
                x_step = D64 * cutlass.Int64(x_eb)
                h_step = D64 * cutlass.Int64(h_eb)
                dh_step = D64 * cutlass.Int64(dh_eb)
                dx_step = D64 * cutlass.Int64(dx_eb)
                p_step = cutlass.Int64(p_eb) if cutlass.const_expr(sp) else (D64 * cutlass.Int64(p_eb))
                dp_step = (nt64 * cutlass.Int64(4)) if cutlass.const_expr(sp) else (D64 * cutlass.Int64(dp_eb))

                if (not has_doc) and (not has_seg):
                    if t >= cutlass.Int32(8):
                        bt_cur = bt_base + cutlass.Int64(t)
                        btd_cur = bt_cur * D64 + d64
                        cur_x = x_ptr + btd_cur * cutlass.Int64(x_eb)
                        cur_h = h_ptr + btd_cur * cutlass.Int64(h_eb)
                        cur_dh = dh_ptr + btd_cur * cutlass.Int64(dh_eb)
                        cur_dx = dx_ptr + btd_cur * cutlass.Int64(dx_eb)
                        cur_p = p_ptr + (bt_cur if cutlass.const_expr(sp) else btd_cur) * cutlass.Int64(p_eb)
                        if cutlass.const_expr(sp):
                            cur_dp = dp_ptr + (bt_cur * nt64 + dt64) * cutlass.Int64(4)
                        else:
                            cur_dp = dp_ptr + btd_cur * cutlass.Int64(dp_eb)

                        bdh = cute.make_rmem_tensor((8,), dh_ctype)
                        bx = cute.make_rmem_tensor((8,), x_ctype)
                        bhp = cute.make_rmem_tensor((8,), h_ctype)
                        bp = cute.make_rmem_tensor((8,), p_ctype)
                        bdp = cute.make_rmem_tensor((8,), cutlass.Float32)

                        while t >= cutlass.Int32(8):
                            if cutlass.const_expr(sp):
                                cur_p = cur_p - cutlass.Int64(8 * p_eb)

                            if in_d:
                                for k in cutlass.range_constexpr(8):
                                    bdh[k] = _ld_raw(cur_dh, dhdt)
                                    cur_dh = cur_dh - dh_step
                                for k in cutlass.range_constexpr(8):
                                    bx[k] = _ld_raw(cur_x, xdt)
                                    cur_x = cur_x - x_step
                                for k in cutlass.range_constexpr(8):
                                    cur_h = cur_h - h_step
                                    bhp[k] = _ld_raw(cur_h, hdt)
                                if cutlass.const_expr(sp):
                                    for k in cutlass.range_constexpr(8):
                                        bp[k] = _ld_raw(cur_p + cutlass.Int64((8 - k) * p_eb), pdt)
                                else:
                                    for k in cutlass.range_constexpr(8):
                                        bp[k] = _ld_raw(cur_p, pdt)
                                        cur_p = cur_p - p_step

                                for k in cutlass.range_constexpr(8):
                                    dhv = cutlass.Float32(bdh[k])
                                    xv = cutlass.Float32(bx[k])
                                    hpv = cutlass.Float32(bhp[k])
                                    pv = cutlass.Float32(bp[k])
                                    gbar = dhv + carry
                                    dxv = pv * gbar
                                    dpv = gbar * (xv - hpv)
                                    carry = (cutlass.Float32(1.0) - pv) * gbar
                                    _st_f32(cur_dx, dxv, dxdt)
                                    cur_dx = cur_dx - dx_step
                                    if cutlass.const_expr(sp):
                                        bdp[k] = dpv
                                    else:
                                        _st_f32(cur_dp, dpv, dpdt)
                                        cur_dp = cur_dp - dp_step
                            else:
                                if cutlass.const_expr(sp):
                                    for k in cutlass.range_constexpr(8):
                                        bdp[k] = cutlass.Float32(0.0)

                            if cutlass.const_expr(sp):
                                # Interleaved barrier-free 1-warp butterfly reduction across all 8 steps
                                for sh_i in cutlass.range_constexpr(5):
                                    off = cutlass.Int32(16 >> sh_i)
                                    sh0 = cute.arch.shuffle_sync_bfly(bdp[0], off)
                                    sh1 = cute.arch.shuffle_sync_bfly(bdp[1], off)
                                    sh2 = cute.arch.shuffle_sync_bfly(bdp[2], off)
                                    sh3 = cute.arch.shuffle_sync_bfly(bdp[3], off)
                                    bdp[0] = bdp[0] + sh0
                                    bdp[1] = bdp[1] + sh1
                                    bdp[2] = bdp[2] + sh2
                                    bdp[3] = bdp[3] + sh3
                                    sh4 = cute.arch.shuffle_sync_bfly(bdp[4], off)
                                    sh5 = cute.arch.shuffle_sync_bfly(bdp[5], off)
                                    sh6 = cute.arch.shuffle_sync_bfly(bdp[6], off)
                                    sh7 = cute.arch.shuffle_sync_bfly(bdp[7], off)
                                    bdp[4] = bdp[4] + sh4
                                    bdp[5] = bdp[5] + sh5
                                    bdp[6] = bdp[6] + sh6
                                    bdp[7] = bdp[7] + sh7
                                if tid == cutlass.Int32(0):
                                    for k in cutlass.range_constexpr(8):
                                        dp_p = cute.make_ptr(
                                            cutlass.Float32,
                                            cur_dp - cutlass.Int64(k) * dp_step,
                                            cutlass.AddressSpace.gmem,
                                            assumed_align=4,
                                        )
                                        cute.make_tensor(dp_p, (1,))[0] = bdp[k]
                                cur_dp = cur_dp - cutlass.Int64(8) * dp_step

                            t = t - cutlass.Int32(8)
                else:
                    if t >= cutlass.Int32(4):
                        bt_cur = bt_base + cutlass.Int64(t)
                        btd_cur = bt_cur * D64 + d64
                        cur_x = x_ptr + btd_cur * cutlass.Int64(x_eb)
                        cur_h = h_ptr + btd_cur * cutlass.Int64(h_eb)
                        cur_dh = dh_ptr + btd_cur * cutlass.Int64(dh_eb)
                        cur_dx = dx_ptr + btd_cur * cutlass.Int64(dx_eb)
                        cur_p = p_ptr + (bt_cur if cutlass.const_expr(sp) else btd_cur) * cutlass.Int64(p_eb)
                        if cutlass.const_expr(sp):
                            cur_dp = dp_ptr + (bt_cur * nt64 + dt64) * cutlass.Int64(4)
                        else:
                            cur_dp = dp_ptr + btd_cur * cutlass.Int64(dp_eb)
                        cur_seg = seg_ptr + bt_cur * cutlass.Int64(4)
                        cur_doc = doc_ptr + bt_cur * cutlass.Int64(4)

                        bdh4 = cute.make_rmem_tensor((4,), dh_ctype)
                        bx4 = cute.make_rmem_tensor((4,), x_ctype)
                        bhp4 = cute.make_rmem_tensor((4,), h_ctype)
                        bp4 = cute.make_rmem_tensor((4,), p_ctype)
                        bdoc4 = cute.make_rmem_tensor((5,), cutlass.Int32)
                        bseg4 = cute.make_rmem_tensor((4,), cutlass.Int32)
                        bdp4 = cute.make_rmem_tensor((4,), cutlass.Float32)

                        for k in cutlass.range_constexpr(5):
                            bdoc4[k] = cutlass.Int32(0)
                        for k in cutlass.range_constexpr(4):
                            bseg4[k] = cutlass.Int32(0)
                        if has_doc:
                            d0_p = cute.make_ptr(cutlass.Int32, cur_doc, cutlass.AddressSpace.gmem, assumed_align=4)
                            bdoc4[0] = cute.make_tensor(d0_p, (1,))[0]

                        while t >= cutlass.Int32(4):
                            cur_doc = cur_doc - cutlass.Int64(16)
                            if has_doc:
                                dt_p = cute.make_tensor(
                                    cute.make_ptr(cutlass.Int32, cur_doc, cutlass.AddressSpace.gmem, assumed_align=4),
                                    (4,),
                                )
                                for k in cutlass.range_constexpr(4):
                                    # bdoc4[1] = doc[t-1] = dt_p[3], ..., bdoc4[4] = doc[t-4] = dt_p[0]
                                    bdoc4[k + 1] = dt_p[3 - k]

                            cur_seg = cur_seg - cutlass.Int64(16)
                            if has_seg:
                                st_p = cute.make_tensor(
                                    cute.make_ptr(
                                        cutlass.Int32,
                                        cur_seg + cutlass.Int64(4),
                                        cutlass.AddressSpace.gmem,
                                        assumed_align=4,
                                    ),
                                    (4,),
                                )
                                for k in cutlass.range_constexpr(4):
                                    # bseg4[0] = seg[t] = st_p[3], ..., bseg4[3] = seg[t-3] = st_p[0]
                                    bseg4[k] = st_p[3 - k]

                            if cutlass.const_expr(sp):
                                cur_p = cur_p - cutlass.Int64(4 * p_eb)

                            if in_d:
                                for k in cutlass.range_constexpr(4):
                                    bdh4[k] = _ld_raw(cur_dh, dhdt)
                                    cur_dh = cur_dh - dh_step
                                for k in cutlass.range_constexpr(4):
                                    bx4[k] = _ld_raw(cur_x, xdt)
                                    cur_x = cur_x - x_step
                                for k in cutlass.range_constexpr(4):
                                    cur_h = cur_h - h_step
                                    bhp4[k] = _ld_raw(cur_h, hdt)
                                if cutlass.const_expr(sp):
                                    for k in cutlass.range_constexpr(4):
                                        bp4[k] = _ld_raw(cur_p + cutlass.Int64((4 - k) * p_eb), pdt)
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        bp4[k] = _ld_raw(cur_p, pdt)
                                        cur_p = cur_p - p_step

                                for k in cutlass.range_constexpr(4):
                                    dhv = cutlass.Float32(bdh4[k])
                                    xv = cutlass.Float32(bx4[k])
                                    hpv = cutlass.Float32(bhp4[k])
                                    pv = cutlass.Float32(bp4[k])
                                    masked = bdoc4[k] < cutlass.Int32(0)
                                    rst = (bdoc4[k] != bdoc4[k + 1]) or (bseg4[k] != cutlass.Int32(0))
                                    rst_m = rst or masked
                                    hprev = cutlass.Float32(0.0) if rst else hpv
                                    gbar = dhv + carry
                                    dxv = pv * gbar
                                    dpv = gbar * (xv - hprev)
                                    next_c = (cutlass.Float32(1.0) - pv) * gbar
                                    dxv = cutlass.Float32(0.0) if masked else dxv
                                    dpv = cutlass.Float32(0.0) if masked else dpv
                                    carry = cutlass.Float32(0.0) if rst_m else next_c
                                    _st_f32(cur_dx, dxv, dxdt)
                                    cur_dx = cur_dx - dx_step
                                    if cutlass.const_expr(sp):
                                        bdp4[k] = dpv
                                    else:
                                        _st_f32(cur_dp, dpv, dpdt)
                                        cur_dp = cur_dp - dp_step
                            else:
                                if cutlass.const_expr(sp):
                                    for k in cutlass.range_constexpr(4):
                                        bdp4[k] = cutlass.Float32(0.0)

                            if cutlass.const_expr(sp):
                                for sh_i in cutlass.range_constexpr(5):
                                    off = cutlass.Int32(16 >> sh_i)
                                    sh0 = cute.arch.shuffle_sync_bfly(bdp4[0], off)
                                    sh1 = cute.arch.shuffle_sync_bfly(bdp4[1], off)
                                    sh2 = cute.arch.shuffle_sync_bfly(bdp4[2], off)
                                    sh3 = cute.arch.shuffle_sync_bfly(bdp4[3], off)
                                    bdp4[0] = bdp4[0] + sh0
                                    bdp4[1] = bdp4[1] + sh1
                                    bdp4[2] = bdp4[2] + sh2
                                    bdp4[3] = bdp4[3] + sh3
                                if tid == cutlass.Int32(0):
                                    for k in cutlass.range_constexpr(4):
                                        dp_p = cute.make_ptr(
                                            cutlass.Float32,
                                            cur_dp - cutlass.Int64(k) * dp_step,
                                            cutlass.AddressSpace.gmem,
                                            assumed_align=4,
                                        )
                                        cute.make_tensor(dp_p, (1,))[0] = bdp4[k]
                                cur_dp = cur_dp - cutlass.Int64(4) * dp_step

                            bdoc4[0] = bdoc4[4]
                            t = t - cutlass.Int32(4)

            # Phase C: scalar tail loop (0 <= t < 8 for tile_d=32, or full T-1..0 for tile_d=128).
            # Recomputes addresses from (bt, btd) and kernel-param base pointers so zero 64-bit
            # running pointers or strides are carried across loop iterations (0 B spills on sm_100f/103f).
            while t >= cutlass.Int32(0):
                bt = bt_base + cutlass.Int64(t)
                btd = bt * D64 + d64
                zero_step = t >= act
                rst = cutlass.Boolean(False)
                if not zero_step:
                    if has_doc:
                        dp_s = cute.make_ptr(
                            cutlass.Int32, doc_ptr + bt * cutlass.Int64(4), cutlass.AddressSpace.gmem, assumed_align=4
                        )
                        doc = cute.make_tensor(dp_s, (1,))[0]
                        if doc < cutlass.Int32(0):
                            zero_step = cutlass.Boolean(True)
                        elif t > cutlass.Int32(0):
                            dp_prev = cute.make_ptr(
                                cutlass.Int32,
                                doc_ptr + (bt - cutlass.Int64(1)) * cutlass.Int64(4),
                                cutlass.AddressSpace.gmem,
                                assumed_align=4,
                            )
                            if doc != cute.make_tensor(dp_prev, (1,))[0]:
                                rst = cutlass.Boolean(True)
                    if (not zero_step) and has_seg:
                        sp_s = cute.make_ptr(
                            cutlass.Int32, seg_ptr + bt * cutlass.Int64(4), cutlass.AddressSpace.gmem, assumed_align=4
                        )
                        if cute.make_tensor(sp_s, (1,))[0] != cutlass.Int32(0):
                            rst = cutlass.Boolean(True)

                dp_addr_c = (
                    dp_ptr + (bt * nt64 + dt64) * cutlass.Int64(4)
                    if cutlass.const_expr(sp)
                    else dp_ptr + btd * cutlass.Int64(dp_eb)
                )

                if zero_step:
                    carry = cutlass.Float32(0.0)
                    if in_d:
                        _st_f32(dx_ptr + btd * cutlass.Int64(dx_eb), cutlass.Float32(0.0), dxdt)
                    if cutlass.const_expr(sp):
                        if tid == cutlass.Int32(0):
                            dp_p = cute.make_ptr(
                                cutlass.Float32, dp_addr_c, cutlass.AddressSpace.gmem, assumed_align=4
                            )
                            cute.make_tensor(dp_p, (1,))[0] = cutlass.Float32(0.0)
                    else:
                        _st_f32(dp_addr_c, cutlass.Float32(0.0), dpdt)
                else:
                    hprev = cutlass.Float32(0.0)
                    if (not rst) and in_d:
                        if t == cutlass.Int32(0):
                            if init_ptr != cutlass.Int64(0):
                                ip = cute.make_ptr(
                                    cutlass.Float32,
                                    init_ptr + bd * cutlass.Int64(4),
                                    cutlass.AddressSpace.gmem,
                                    assumed_align=4,
                                )
                                hprev = cute.make_tensor(ip, (1,))[0]
                        else:
                            hprev = _ld_f32(h_ptr + (btd - D64) * cutlass.Int64(h_eb), hdt)

                    dp_val = cutlass.Float32(0.0)
                    if in_d:
                        dhv = _ld_f32(dh_ptr + btd * cutlass.Int64(dh_eb), dhdt)
                        xv = _ld_f32(x_ptr + btd * cutlass.Int64(x_eb), xdt)
                        p_addr_c = p_ptr + (bt if cutlass.const_expr(sp) else btd) * cutlass.Int64(p_eb)
                        pv = _ld_f32(p_addr_c, pdt)
                        gbar = dhv + carry
                        dxv = pv * gbar
                        _st_f32(dx_ptr + btd * cutlass.Int64(dx_eb), dxv, dxdt)
                        dp_val = gbar * (xv - hprev)
                        next_c = (cutlass.Float32(1.0) - pv) * gbar
                        carry = cutlass.Float32(0.0) if rst else next_c

                    if cutlass.const_expr(warp_only_scalar):
                        wsum = _warp_sum_f32(dp_val)
                        if tid == cutlass.Int32(0):
                            dp_p = cute.make_ptr(
                                cutlass.Float32, dp_addr_c, cutlass.AddressSpace.gmem, assumed_align=4
                            )
                            cute.make_tensor(dp_p, (1,))[0] = wsum
                    elif cutlass.const_expr(legacy_scalar):
                        wsum = _warp_sum_f32(dp_val)
                        lane = tid & cutlass.Int32(31)
                        warp = tid >> cutlass.Int32(5)
                        cute.arch.barrier()
                        if lane == cutlass.Int32(0):
                            s_dp[warp] = wsum
                        cute.arch.barrier()
                        if tid == cutlass.Int32(0):
                            tot = ((s_dp[0] + s_dp[1]) + s_dp[2]) + s_dp[3]
                            dp_p = cute.make_ptr(
                                cutlass.Float32, dp_addr_c, cutlass.AddressSpace.gmem, assumed_align=4
                            )
                            cute.make_tensor(dp_p, (1,))[0] = tot
                    else:
                        _st_f32(dp_addr_c, dp_val, dpdt)

                t = t - cutlass.Int32(1)

            if d_init_ptr != cutlass.Int64(0) and in_d:
                dip = cute.make_ptr(
                    cutlass.Float32,
                    d_init_ptr + bd * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                cute.make_tensor(dip, (1,))[0] = carry

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        h_ptr: cutlass.Int64,
        dh_ptr: cutlass.Int64,
        dx_ptr: cutlass.Int64,
        dp_ptr: cutlass.Int64,
        seg_ptr: cutlass.Int64,
        doc_ptr: cutlass.Int64,
        cnt_ptr: cutlass.Int64,
        init_ptr: cutlass.Int64,
        d_init_ptr: cutlass.Int64,
        T: cutlass.Int32,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_ema_scan_bwd_kernel(
            x_ptr,
            p_ptr,
            h_ptr,
            dh_ptr,
            dx_ptr,
            dp_ptr,
            seg_ptr,
            doc_ptr,
            cnt_ptr,
            init_ptr,
            d_init_ptr,
            T,
            D,
            n_d_tiles,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(td, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(16),
        cutlass.Int32(32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "x_dtype": xdt,
        "p_dtype": pdt,
        "h_dtype": hdt,
        "dh_dtype": dhdt,
        "dx_dtype": dxdt,
        "dp_dtype": dpdt,
        "scalar_p": sp,
        "tile_d": td,
        "pdl": use_pdl,
    }


def make_gated_ema_dp_reduce_kernel(out_dtype: str = "float32", pdl: bool = True):
    """CuTe DSL factory for deterministic 256-thread CTA tree reduction of ``dp_scratch``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    from sleek.dsl._device import arch_ops as ao

    odt = _validate_fp(out_dtype, "out_dtype")
    o_eb = _elem_bytes(odt)
    use_pdl = bool(pdl)

    @cute.kernel
    def _gated_ema_dp_reduce_kernel(
        in_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        K: cutlass.Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid & cutlass.Int32(31)
        warp = tid >> cutlass.Int32(5)

        smem = SmemAllocator()
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        base = in_ptr + cutlass.Int64(row) * cutlass.Int64(K) * cutlass.Int64(4)
        p_in = cute.make_ptr(cutlass.Float32, base, cutlass.AddressSpace.gmem, assumed_align=4)
        t_in = cute.make_tensor(p_in, (K,))

        acc = cutlass.Float32(0.0)
        k = tid
        while k < K:
            acc = acc + t_in[k]
            k = k + cutlass.Int32(256)

        for sh_i in cutlass.range_constexpr(5):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, cutlass.Int32(16 >> sh_i))
        if lane == cutlass.Int32(0):
            s_red[warp] = acc
        cute.arch.barrier()

        if warp == cutlass.Int32(0):
            wval = s_red[lane] if lane < cutlass.Int32(8) else cutlass.Float32(0.0)
            for sh_i in cutlass.range_constexpr(3):
                wval = wval + cute.arch.shuffle_sync_bfly(wval, cutlass.Int32(4 >> sh_i))
            if tid == cutlass.Int32(0):
                dst_addr = out_ptr + cutlass.Int64(row) * cutlass.Int64(o_eb)
                if cutlass.const_expr(odt == "float32"):
                    dp = cute.make_ptr(cutlass.Float32, dst_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                    cute.make_tensor(dp, (1,))[0] = wval
                elif cutlass.const_expr(odt == "bfloat16"):
                    dp = cute.make_ptr(cutlass.BFloat16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cutlass.BFloat16(wval)
                else:
                    dp = cute.make_ptr(cutlass.Float16, dst_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                    cute.make_tensor(dp, (1,))[0] = cutlass.Float16(wval)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        in_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        K: cutlass.Int32,
        n_rows: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_ema_dp_reduce_kernel(in_ptr, out_ptr, K).launch(
            grid=(n_rows, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(32),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"out_dtype": odt, "pdl": use_pdl}


def make_gated_ema_step_kernel(
    x_dtype: str = "float32",
    p_dtype: str = "float32",
    out_dtype: str = "float32",
    scalar_p: bool = False,
):
    """CuTe DSL factory for O(1) recurrent decode step updating FP32 ``state[B, D]`` in-place."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    xdt = _validate_fp(x_dtype, "x_dtype")
    pdt = _validate_fp(p_dtype, "p_dtype")
    odt = _validate_fp(out_dtype, "out_dtype")
    sp = bool(scalar_p)

    x_eb = _elem_bytes(xdt)
    p_eb = _elem_bytes(pdt)
    o_eb = _elem_bytes(odt)

    def _ld_f32(addr, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            return cute.make_tensor(ptr, (1,))[0]
        if cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            return cutlass.Float32(cute.make_tensor(ptr, (1,))[0])
        ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
        return cutlass.Float32(cute.make_tensor(ptr, (1,))[0])

    def _st_f32(addr, val, dt_str):
        if cutlass.const_expr(dt_str == "float32"):
            ptr = cute.make_ptr(cutlass.Float32, addr, cutlass.AddressSpace.gmem, assumed_align=4)
            cute.make_tensor(ptr, (1,))[0] = val
        elif cutlass.const_expr(dt_str == "bfloat16"):
            ptr = cute.make_ptr(cutlass.BFloat16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.BFloat16(val)
        else:
            ptr = cute.make_ptr(cutlass.Float16, addr, cutlass.AddressSpace.gmem, assumed_align=2)
            cute.make_tensor(ptr, (1,))[0] = cutlass.Float16(val)

    @cute.kernel
    def _gated_ema_step_kernel(
        state_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        reset_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        b = cta // n_d_tiles
        dtile = cta - b * n_d_tiles
        d = dtile * cutlass.Int32(_CTA_D_STEP) + tid
        if d < D:
            bd = cutlass.Int64(b) * cutlass.Int64(D) + cutlass.Int64(d)
            st_addr = state_ptr + bd * cutlass.Int64(4)
            st_p = cute.make_ptr(cutlass.Float32, st_addr, cutlass.AddressSpace.gmem, assumed_align=4)

            rst = cutlass.Boolean(False)
            if reset_ptr != cutlass.Int64(0):
                rp = cute.make_ptr(
                    cutlass.Int32,
                    reset_ptr + cutlass.Int64(b) * cutlass.Int64(4),
                    cutlass.AddressSpace.gmem,
                    assumed_align=4,
                )
                rst = cute.make_tensor(rp, (1,))[0] != cutlass.Int32(0)

            hprev = cutlass.Float32(0.0)
            if not rst:
                hprev = cute.make_tensor(st_p, (1,))[0]

            xv = _ld_f32(x_ptr + bd * cutlass.Int64(x_eb), xdt)
            p_addr = p_ptr + (cutlass.Int64(b) if cutlass.const_expr(sp) else bd) * cutlass.Int64(p_eb)
            pv = _ld_f32(p_addr, pdt)
            omp = cutlass.Float32(1.0) - pv
            hnew = pv * xv + omp * hprev
            cute.make_tensor(st_p, (1,))[0] = hnew

            if out_ptr != cutlass.Int64(0):
                _st_f32(out_ptr + bd * cutlass.Int64(o_eb), hnew, odt)

    @cute.jit
    def _launch(
        state_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        p_ptr: cutlass.Int64,
        reset_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        D: cutlass.Int32,
        n_d_tiles: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_ema_step_kernel(state_ptr, x_ptr, p_ptr, reset_ptr, out_ptr, D, n_d_tiles).launch(
            grid=(grid_x, 1, 1),
            block=(_CTA_D_STEP, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "x_dtype": xdt,
        "p_dtype": pdt,
        "out_dtype": odt,
        "scalar_p": sp,
    }


__all__ = [
    "make_gated_ema_dp_reduce_kernel",
    "make_gated_ema_scan_bwd_kernel",
    "make_gated_ema_scan_kernel",
    "make_gated_ema_step_kernel",
]
