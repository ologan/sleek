# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (FrontendNext) factories for Wave 2A autograd norm kernels (Group 2).

Covers:
  - ``[Add+]RMSNorm`` & ``[Add+]LayerNorm`` forward (``make_norm_fwd``):
    all sub-warp, warp-per-row, multi-warp, and CTA-row modes + Blackwell 256-bit v8 + PDL.
  - Fused ``[Add+]RMSNorm`` & ``[Add+]LayerNorm`` -> BF16 + Row-MX8 (``make_norm_fwd_mx8``):
    arbitrary width ``D >= 32, D % 32 == 0``, 0 SMEM / 0 barriers, single-pass & multi-pass,
    deterministic ``PAD_SR_ONLY`` zero-padding, CUTLASS 128x4 UE8M0 scales, and 256-bit v8.
  - Fused ``[Add+]RMSNorm`` & ``[Add+]LayerNorm`` persistent-CTA backward (``make_norm_bwd``):
    all R110 multi-group (``g64v4``/``g96v4``/``g128v4`` with dynamic named barriers and
    hoisted ``dh_in`` LDG.128), CTA-row (``c256v4x*``/``c256v2x*``), sub-warp, single-warp,
    and legacy 256T multirow/chunk modes with 0 B spills, 256-bit v8 on ``sm_10x``, and PDL.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0
``FrontendNext`` resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
All ``cutlass`` / ``cuda.bindings`` imports are strictly lazy inside functions.
"""

from ._cute_misc import (
    _RCP_448_F,
    _cta_pingpong_sum_256,
    _elem_bytes,
    _elem_shift,
    _ld_4,
    _ld_elem,
    _ops,
    _pack_16x2,
    _silu_bwd_scalar,
    _st_4,
    _st_elem,
    _unpack_16x2,
    _warp_reduce_sum,
)

_LOWP = ("bfloat16", "float16")
_NORM_OPS_CACHE = None


def _norm_ops():
    """Lazy Blackwell intrinsics local to ``_cute_norms.py`` (fast 1-NR rsqrt)."""
    global _NORM_OPS_CACHE
    if _NORM_OPS_CACHE is not None:
        return _NORM_OPS_CACHE

    import cutlass
    from cutlass.cute import arch as _arch
    from cutlass.cutlass_dsl import dsl_user_op

    @dsl_user_op
    def rsqrt_1nr_f32(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .f32 rs0, t1, t2, err, rs_nr; .reg .pred p_ok; "
            "rsqrt.approx.f32 rs0, {$r0}; "
            "mul.rn.f32 t1, {$r0}, rs0; "
            "mul.rn.f32 t2, 0fBF000000, rs0; "
            "fma.rn.f32 err, t1, t2, 0f3F000000; "
            "fma.rn.f32 rs_nr, rs0, err, rs0; "
            "testp.finite.f32 p_ok, {$r0}; "
            "setp.gt.and.f32 p_ok, {$r0}, 0f00000000, p_ok; "
            "selp.f32 {$w0}, rs_nr, rs0, p_ok; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bar_sync_const(bar_id: int, num_threads: int, *, loc=None, ip=None):
        _arch.inline_ptx(
            f"bar.sync {int(bar_id)}, {int(num_threads)};",
            read_only_args=[],
            loc=loc,
            ip=ip,
        )

    class _NormOpsNS:
        pass

    ns = _NormOpsNS()
    ns.rsqrt_1nr_f32 = rsqrt_1nr_f32
    ns.bar_sync_const = bar_sync_const
    _NORM_OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# Straight-line Row-MX8 helpers (inlined at trace time)
# ---------------------------------------------------------------------------


def _mx8_absmax_v4(op, cutlass, u0, u1, u2, u3):
    m = cutlass.Uint32(0x7FFF7FFF)
    a0 = u0 & m
    a1 = u1 & m
    a2 = u2 & m
    a3 = u3 & m
    return op.max_nan_bf16x2(op.max_nan_bf16x2(a0, a1), op.max_nan_bf16x2(a2, a3))


def _mx8_absmax_v8(op, cutlass, u0, u1, u2, u3, u4, u5, u6, u7):
    return op.max_nan_bf16x2(
        _mx8_absmax_v4(op, cutlass, u0, u1, u2, u3),
        _mx8_absmax_v4(op, cutlass, u4, u5, u6, u7),
    )


def _mx8_quant_v4(op, cutlass, cute, mp, u0, u1, u2, u3):
    mp = op.max_nan_bf16x2(mp, op.ao.shfl_bfly_mask(mp, 1))
    mp = op.max_nan_bf16x2(mp, op.ao.shfl_bfly_mask(mp, 2))
    f0, f1 = op.unpack_bf16x2(mp)
    amax = op.mul_rn_f32(op.ao.max_nan_f32(f0, f1), cutlass.Float32(_RCP_448_F))
    b_sc = op.cvt_rp_ue8m0_u32(amax)
    sf_pk = b_sc | (op.ao.shfl_bfly_mask(b_sc, 4) << cutlass.Uint32(8))
    sf_pk = sf_pk | (op.ao.shfl_bfly_mask(sf_pk, 8) << cutlass.Uint32(16))
    inv_sc = op.ue8m0_inv_scale_f32(b_sc)

    a0, a1 = op.unpack_bf16x2(u0)
    a2, a3 = op.unpack_bf16x2(u1)
    p01 = cute.arch.mul_packed_f32x2((a0, a1), (inv_sc, inv_sc))
    p23 = cute.arch.mul_packed_f32x2((a2, a3), (inv_sc, inv_sc))
    q0 = op.pack_e4m3x4(p01[0], p01[1], p23[0], p23[1])

    b0, b1 = op.unpack_bf16x2(u2)
    b2, b3 = op.unpack_bf16x2(u3)
    p45 = cute.arch.mul_packed_f32x2((b0, b1), (inv_sc, inv_sc))
    p67 = cute.arch.mul_packed_f32x2((b2, b3), (inv_sc, inv_sc))
    q1 = op.pack_e4m3x4(p45[0], p45[1], p67[0], p67[1])

    q2 = op.ao.shfl_bfly_mask(q0, 1)
    q3 = op.ao.shfl_bfly_mask(q1, 1)
    return sf_pk, q0, q1, q2, q3


def _mx8_quant_v8(op, cutlass, cute, mp, u0, u1, u2, u3, u4, u5, u6, u7):
    mp = op.max_nan_bf16x2(mp, op.ao.shfl_bfly_mask(mp, 1))
    f0, f1 = op.unpack_bf16x2(mp)
    amax = op.mul_rn_f32(op.ao.max_nan_f32(f0, f1), cutlass.Float32(_RCP_448_F))
    b_sc = op.cvt_rp_ue8m0_u32(amax)
    sf_pk = b_sc | (op.ao.shfl_bfly_mask(b_sc, 2) << cutlass.Uint32(8))
    sf_pk = sf_pk | (op.ao.shfl_bfly_mask(sf_pk, 4) << cutlass.Uint32(16))
    inv_sc = op.ue8m0_inv_scale_f32(b_sc)

    us = (u0, u1, u2, u3, u4, u5, u6, u7)
    qs = []
    for qi in range(4):
        a0, a1 = op.unpack_bf16x2(us[2 * qi])
        a2, a3 = op.unpack_bf16x2(us[2 * qi + 1])
        p01 = cute.arch.mul_packed_f32x2((a0, a1), (inv_sc, inv_sc))
        p23 = cute.arch.mul_packed_f32x2((a2, a3), (inv_sc, inv_sc))
        qs.append(op.pack_e4m3x4(p01[0], p01[1], p23[0], p23[1]))
    q4 = op.ao.shfl_bfly_mask(qs[0], 1)
    q5 = op.ao.shfl_bfly_mask(qs[1], 1)
    q6 = op.ao.shfl_bfly_mask(qs[2], 1)
    q7 = op.ao.shfl_bfly_mask(qs[3], 1)
    return sf_pk, qs[0], qs[1], qs[2], qs[3], q4, q5, q6, q7


# =============================================================================
# 1. Unified [Add+]RMSNorm & [Add+]LayerNorm Forward
# =============================================================================


def make_norm_fwd(
    norm_kind: str = "rms",
    fused_add: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_b: str | None = None,
    save_stats: bool = True,
    lanes_per_row: int = 32,
    n_blocks: int = 1,
    blk_elems: int = 8,
    use_v8: bool = False,
    unit_offset: bool = False,
    bx: int = 256,
):
    """CuTe DSL factory for single-pass vectorized ``[Add+]RMSNorm`` and ``[Add+]LayerNorm`` forward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    nop = _norm_ops()
    is_ln = norm_kind == "ln"
    do_add = bool(fused_add)
    has_bias = is_ln and (dt_b is not None)
    eff_dt_b = "bfloat16" if dt_b is None else str(dt_b)
    do_stats = bool(save_stats)
    u_off = (not is_ln) and bool(unit_offset)
    lpr = int(lanes_per_row)
    n_blk = int(n_blocks)
    be = int(blk_elems)
    block_x = int(bx)
    rows_per_cta = block_x // lpr
    is_multiwarp = lpr > 32
    warps_per_row = lpr // 32 if is_multiwarp else 1
    sm_warp_slots = 16 if (block_x // 32) > 8 else 8
    n_pairs_blk = be // 2
    n_hpk = n_blk * n_pairs_blk
    elem_stride_b = 16 if be == 8 else 8
    f32_stride_b = 32 if be == 8 else 16
    d_shift = 3 if be == 8 else 2
    v8_en = bool(use_v8)
    has_v8_pairs = v8_en and (be == 8) and (n_blk >= 2)
    n_v8_pairs = (n_blk // 2) if has_v8_pairs else 0
    has_v4_tail = has_v8_pairs and ((n_blk % 2) == 1)
    v8_f32_param = v8_en and (not has_v8_pairs) and (be == 8) and ((dt_w == "float32") or (has_bias and eff_dt_b == "float32"))
    w_lowp = dt_w in _LOWP
    b_lowp = eff_dt_b in _LOWP
    # Keep bit-for-bit FP32 rstd parity with make_norm_fwd_mx8 for D <= 512 (single-warp, n_blk <= 2).
    exact_rms_stats = (not is_ln) and (not is_multiwarp) and (n_blk <= 2)

    @cute.jit
    def _reduce_row(val, sm_buf, lane, warp, rsub):
        shfl_max = min(lpr // 2, 16)
        if cutlass.const_expr(shfl_max >= 16):
            val = val + op.ao.shfl_bfly_mask(val, 16)
        if cutlass.const_expr(shfl_max >= 8):
            val = val + op.ao.shfl_bfly_mask(val, 8)
        if cutlass.const_expr(shfl_max >= 4):
            val = val + op.ao.shfl_bfly_mask(val, 4)
        if cutlass.const_expr(shfl_max >= 2):
            val = val + op.ao.shfl_bfly_mask(val, 2)
        if cutlass.const_expr(shfl_max >= 1):
            val = val + op.ao.shfl_bfly_mask(val, 1)
        res = val
        if cutlass.const_expr(is_multiwarp):
            if lane == cutlass.Uint32(0):
                sm_buf[cutlass.Int32(warp)] = val
            cute.arch.sync_threads()
            base_w = cutlass.Int32(rsub * cutlass.Uint32(warps_per_row))
            if cutlass.const_expr(warps_per_row == 12):
                a0, a1 = cute.arch.add_packed_f32x2((sm_buf[base_w], sm_buf[base_w + cutlass.Int32(2)]), (sm_buf[base_w + cutlass.Int32(1)], sm_buf[base_w + cutlass.Int32(3)]))
                b0, b1 = cute.arch.add_packed_f32x2((sm_buf[base_w + cutlass.Int32(4)], sm_buf[base_w + cutlass.Int32(6)]), (sm_buf[base_w + cutlass.Int32(5)], sm_buf[base_w + cutlass.Int32(7)]))
                c0, c1 = cute.arch.add_packed_f32x2((sm_buf[base_w + cutlass.Int32(8)], sm_buf[base_w + cutlass.Int32(10)]), (sm_buf[base_w + cutlass.Int32(9)], sm_buf[base_w + cutlass.Int32(11)]))
                d0, d1 = cute.arch.add_packed_f32x2((a0, b0), (a1, b1))
                e0, e1 = cute.arch.add_packed_f32x2((d0, c0), (d1, c1))
                res = e0 + e1
            elif cutlass.const_expr(warps_per_row == 8):
                a0, a1 = cute.arch.add_packed_f32x2((sm_buf[base_w], sm_buf[base_w + cutlass.Int32(2)]), (sm_buf[base_w + cutlass.Int32(1)], sm_buf[base_w + cutlass.Int32(3)]))
                b0, b1 = cute.arch.add_packed_f32x2((sm_buf[base_w + cutlass.Int32(4)], sm_buf[base_w + cutlass.Int32(6)]), (sm_buf[base_w + cutlass.Int32(5)], sm_buf[base_w + cutlass.Int32(7)]))
                c0, c1 = cute.arch.add_packed_f32x2((a0, b0), (a1, b1))
                res = c0 + c1
            elif cutlass.const_expr(warps_per_row == 6):
                a0, a1 = cute.arch.add_packed_f32x2((sm_buf[base_w], sm_buf[base_w + cutlass.Int32(2)]), (sm_buf[base_w + cutlass.Int32(1)], sm_buf[base_w + cutlass.Int32(3)]))
                b0, b1 = cute.arch.add_packed_f32x2((a0, sm_buf[base_w + cutlass.Int32(4)]), (a1, sm_buf[base_w + cutlass.Int32(5)]))
                res = b0 + b1
            elif cutlass.const_expr(warps_per_row == 4):
                a0, a1 = cute.arch.add_packed_f32x2((sm_buf[base_w], sm_buf[base_w + cutlass.Int32(2)]), (sm_buf[base_w + cutlass.Int32(1)], sm_buf[base_w + cutlass.Int32(3)]))
                res = a0 + a1
            else:
                tot = sm_buf[base_w]
                for wi in cutlass.range_constexpr(1, warps_per_row):
                    tot = tot + sm_buf[base_w + cutlass.Int32(wi)]
                res = tot
        return res

    @cute.jit
    def _fwd_body(p_x, p_res, p_w, p_b, p_y, p_h, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps, sm_s0, sm_s1):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        d_lim = p_d >> cutlass.Uint32(d_shift)
        d_lim16 = p_d >> cutlass.Uint32(4)

        is_v8 = cutlass.Boolean(False)
        if cutlass.const_expr(has_v8_pairs):
            chk = (p_d & cutlass.Uint32(15)) | (cutlass.Uint32(p_x) & cutlass.Uint32(31)) | (cutlass.Uint32(p_y) & cutlass.Uint32(31)) | (cutlass.Uint32(p_w) & cutlass.Uint32(31))
            if cutlass.const_expr(do_add):
                chk = chk | (cutlass.Uint32(p_res) & cutlass.Uint32(31)) | (cutlass.Uint32(p_h) & cutlass.Uint32(31))
            if cutlass.const_expr(has_bias):
                chk = chk | (cutlass.Uint32(p_b) & cutlass.Uint32(31))
            is_v8 = chk == cutlass.Uint32(0)
        elif cutlass.const_expr(v8_f32_param):
            chk = cutlass.Uint32(0)
            if cutlass.const_expr(dt_w == "float32"):
                chk = chk | (cutlass.Uint32(p_w) & cutlass.Uint32(31))
            if cutlass.const_expr(has_bias and eff_dt_b == "float32"):
                chk = chk | (cutlass.Uint32(p_b) & cutlass.Uint32(31))
            is_v8 = chk == cutlass.Uint32(0)

        if cutlass.const_expr(rows_per_cta == 1):
            rlane = tid
            rsub = cutlass.Uint32(0)
            row = cta
        else:
            rlane = tid & cutlass.Uint32(lpr - 1)
            rsub = tid >> cutlass.Uint32(lpr.bit_length() - 1)
            row = (cta << cutlass.Uint32(rows_per_cta.bit_length() - 1)) + rsub

        hpk = cute.make_rmem_tensor((n_hpk,), cutlass.Uint32)

        zf = cutlass.Float32(0.0)
        one = cutlass.Float32(1.0)
        acc1a = zf
        acc1b = zf
        row_ok = row < p_m

        op.ao.griddepcontrol_wait()

        row_off = (cutlass.Int64(row) * cutlass.Int64(p_d)) << cutlass.Int64(1)

        # ---- Pass 1: Load x (+ optional res -> store h) into hpk & accumulate ss / sum (2-way ILP) ----
        if row_ok:
            if cutlass.const_expr(has_v8_pairs):
                if is_v8:
                    for pk in cutlass.range_constexpr(n_v8_pairs):
                        ci = rlane + cutlass.Uint32(lpr * pk)
                        if ci < d_lim16:
                            p_off = row_off + (cutlass.Int64(ci) << cutlass.Int64(5))
                            xs = op.ld_g_v8_b32(p_x + p_off, l2_256b=True)
                            if cutlass.const_expr(do_add):
                                rs_v = op.ld_g_v8_b32(p_res + p_off, l2_256b=True)
                                for pi in cutlass.range_constexpr(8):
                                    f0, f1 = _unpack_16x2(op, dt_x, xs[pi])
                                    g0, g1 = _unpack_16x2(op, dt_x, rs_v[pi])
                                    f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (g0, g1))
                                    hp = _pack_16x2(op, dt_x, f0, f1)
                                    hpk[pk * 8 + pi] = hp
                                    if cutlass.const_expr(is_ln):
                                        r0, r1 = _unpack_16x2(op, dt_x, hp)
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (r0, r1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                                op.st_g_v8_b32(
                                    p_h + p_off,
                                    hpk[pk * 8], hpk[pk * 8 + 1], hpk[pk * 8 + 2], hpk[pk * 8 + 3],
                                    hpk[pk * 8 + 4], hpk[pk * 8 + 5], hpk[pk * 8 + 6], hpk[pk * 8 + 7],
                                )
                            else:
                                for pi in cutlass.range_constexpr(8):
                                    hp = xs[pi]
                                    hpk[pk * 8 + pi] = hp
                                    f0, f1 = _unpack_16x2(op, dt_x, hp)
                                    if cutlass.const_expr(is_ln):
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (f0, f1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                    if cutlass.const_expr(has_v4_tail):
                        bi = n_blk - 1
                        ci = rlane + cutlass.Uint32(lpr * bi)
                        if ci < d_lim:
                            p_off = row_off + (cutlass.Int64(ci) << cutlass.Int64(4))
                            xs = op.ld_g_v4_b32(p_x + p_off, l2_256b=True)
                            if cutlass.const_expr(do_add):
                                rs_v = op.ld_g_v4_b32(p_res + p_off, l2_256b=True)
                                for pi in cutlass.range_constexpr(4):
                                    f0, f1 = _unpack_16x2(op, dt_x, xs[pi])
                                    g0, g1 = _unpack_16x2(op, dt_x, rs_v[pi])
                                    f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (g0, g1))
                                    hp = _pack_16x2(op, dt_x, f0, f1)
                                    hpk[bi * 4 + pi] = hp
                                    if cutlass.const_expr(is_ln):
                                        r0, r1 = _unpack_16x2(op, dt_x, hp)
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (r0, r1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                                op.st_g_v4_b32(p_h + p_off, hpk[bi * 4], hpk[bi * 4 + 1], hpk[bi * 4 + 2], hpk[bi * 4 + 3])
                            else:
                                for pi in cutlass.range_constexpr(4):
                                    hp = xs[pi]
                                    hpk[bi * 4 + pi] = hp
                                    f0, f1 = _unpack_16x2(op, dt_x, hp)
                                    if cutlass.const_expr(is_ln):
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (f0, f1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))

            if (not cutlass.const_expr(has_v8_pairs)) or (not is_v8):
                for bi in cutlass.range_constexpr(n_blk):
                    ci = rlane + cutlass.Uint32(lpr * bi)
                    if ci < d_lim:
                        p_off = row_off + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b)
                        if cutlass.const_expr(be == 8):
                            xs = op.ld_g_v4_b32(p_x + p_off, l2_256b=v8_en)
                            if cutlass.const_expr(do_add):
                                rs_v = op.ld_g_v4_b32(p_res + p_off, l2_256b=v8_en)
                                for pi in cutlass.range_constexpr(4):
                                    f0, f1 = _unpack_16x2(op, dt_x, xs[pi])
                                    g0, g1 = _unpack_16x2(op, dt_x, rs_v[pi])
                                    f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (g0, g1))
                                    hp = _pack_16x2(op, dt_x, f0, f1)
                                    hpk[bi * 4 + pi] = hp
                                    if cutlass.const_expr(is_ln):
                                        r0, r1 = _unpack_16x2(op, dt_x, hp)
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (r0, r1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                                op.st_g_v4_b32(p_h + p_off, hpk[bi * 4], hpk[bi * 4 + 1], hpk[bi * 4 + 2], hpk[bi * 4 + 3])
                            else:
                                for pi in cutlass.range_constexpr(4):
                                    hp = xs[pi]
                                    hpk[bi * 4 + pi] = hp
                                    f0, f1 = _unpack_16x2(op, dt_x, hp)
                                    if cutlass.const_expr(is_ln):
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (f0, f1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                        else:
                            xs = op.ld_g_v2_b32(p_x + p_off, l2_256b=v8_en)
                            if cutlass.const_expr(do_add):
                                rs_v = op.ld_g_v2_b32(p_res + p_off, l2_256b=v8_en)
                                for pi in cutlass.range_constexpr(2):
                                    f0, f1 = _unpack_16x2(op, dt_x, xs[pi])
                                    g0, g1 = _unpack_16x2(op, dt_x, rs_v[pi])
                                    f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (g0, g1))
                                    hp = _pack_16x2(op, dt_x, f0, f1)
                                    hpk[bi * 2 + pi] = hp
                                    if cutlass.const_expr(is_ln):
                                        r0, r1 = _unpack_16x2(op, dt_x, hp)
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (r0, r1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))
                                op.st_g_v2_b32(p_h + p_off, hpk[bi * 2], hpk[bi * 2 + 1])
                            else:
                                for pi in cutlass.range_constexpr(2):
                                    hp = xs[pi]
                                    hpk[bi * 2 + pi] = hp
                                    f0, f1 = _unpack_16x2(op, dt_x, hp)
                                    if cutlass.const_expr(is_ln):
                                        acc1a, acc1b = cute.arch.add_packed_f32x2((acc1a, acc1b), (f0, f1))
                                    elif cutlass.const_expr(exact_rms_stats):
                                        acc1a = op.fma_rn_f32(f0, f0, acc1a)
                                        acc1a = op.fma_rn_f32(f1, f1, acc1a)
                                    else:
                                        acc1a, acc1b = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (acc1a, acc1b))

        # ---- Row reduction (convergent across CTA when is_multiwarp!) ----
        red1 = _reduce_row(acc1a if cutlass.const_expr(exact_rms_stats) else (acc1a + acc1b), sm_s0, lane, warp, rsub)
        mu = zf
        neg_mu = zf
        rs = zf

        if cutlass.const_expr(is_ln):
            mu = red1 * p_inv_d
            neg_mu = -mu
            var_a = zf
            var_b = zf
            if row_ok:
                if cutlass.const_expr(has_v8_pairs):
                    if is_v8:
                        for pk in cutlass.range_constexpr(n_v8_pairs):
                            if (rlane + cutlass.Uint32(lpr * pk)) < d_lim16:
                                for pi in cutlass.range_constexpr(8):
                                    f0, f1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                    d0, d1 = cute.arch.add_packed_f32x2((f0, f1), (neg_mu, neg_mu))
                                    var_a, var_b = cute.arch.fma_packed_f32x2((d0, d1), (d0, d1), (var_a, var_b))
                        if cutlass.const_expr(has_v4_tail):
                            bi = n_blk - 1
                            if (rlane + cutlass.Uint32(lpr * bi)) < d_lim:
                                for pi in cutlass.range_constexpr(4):
                                    f0, f1 = _unpack_16x2(op, dt_x, hpk[bi * 4 + pi])
                                    d0, d1 = cute.arch.add_packed_f32x2((f0, f1), (neg_mu, neg_mu))
                                    var_a, var_b = cute.arch.fma_packed_f32x2((d0, d1), (d0, d1), (var_a, var_b))
                if (not cutlass.const_expr(has_v8_pairs)) or (not is_v8):
                    for bi in cutlass.range_constexpr(n_blk):
                        if (rlane + cutlass.Uint32(lpr * bi)) < d_lim:
                            for pi in cutlass.range_constexpr(n_pairs_blk):
                                f0, f1 = _unpack_16x2(op, dt_x, hpk[bi * n_pairs_blk + pi])
                                d0, d1 = cute.arch.add_packed_f32x2((f0, f1), (neg_mu, neg_mu))
                                var_a, var_b = cute.arch.fma_packed_f32x2((d0, d1), (d0, d1), (var_a, var_b))
            var = _reduce_row(var_a + var_b, sm_s1, lane, warp, rsub)
            v_eps = op.fma_rn_f32(var, p_inv_d, p_eps)
            rs = nop.rsqrt_1nr_f32(v_eps)
        else:
            v_eps = op.fma_rn_f32(red1, p_inv_d, p_eps)
            if cutlass.const_expr(exact_rms_stats):
                rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(v_eps))
            else:
                rs = nop.rsqrt_1nr_f32(v_eps)

        # ---- Pass 2: Store stats + compute & store y (in-place in hpk to keep regs <= 48!) ----
        if row_ok:
            if cutlass.const_expr(do_stats):
                if rlane == cutlass.Uint32(0):
                    st_off = cutlass.Int64(row) << cutlass.Int64(2)
                    if cutlass.const_expr(is_ln):
                        op.st_g_f32(p_mean + st_off, mu)
                    op.st_g_f32(p_rstd + st_off, rs)

            if cutlass.const_expr(has_v8_pairs):
                if is_v8:
                    for pk in cutlass.range_constexpr(n_v8_pairs):
                        ci = rlane + cutlass.Uint32(lpr * pk)
                        if ci < d_lim16:
                            p_off = row_off + (cutlass.Int64(ci) << cutlass.Int64(5))
                            if cutlass.const_expr(w_lowp):
                                ws = op.ld_g_v8_b32(p_w + (cutlass.Int64(ci) << cutlass.Int64(5)), l2_256b=True)
                                if cutlass.const_expr(has_bias):
                                    if cutlass.const_expr(b_lowp):
                                        bs = op.ld_g_v8_b32(p_b + (cutlass.Int64(ci) << cutlass.Int64(5)), l2_256b=True)
                                        for pi in cutlass.range_constexpr(8):
                                            x0, x1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                            w0, w1 = _unpack_16x2(op, dt_w, ws[pi])
                                            b0, b1 = _unpack_16x2(op, eff_dt_b, bs[pi])
                                            p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                            y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                            hpk[pk * 8 + pi] = _pack_16x2(op, dt_x, y0, y1)
                                    else:
                                        for half in cutlass.range_constexpr(2):
                                            b8 = op.ld_g_v8_f32(p_b + (cutlass.Int64(ci) << cutlass.Int64(6)) + cutlass.Int64(half * 32), l2_256b=True)
                                            for pj in cutlass.range_constexpr(4):
                                                pi = half * 4 + pj
                                                x0, x1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                                w0, w1 = _unpack_16x2(op, dt_w, ws[pi])
                                                p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b8[2 * pj], b8[2 * pj + 1]))
                                                hpk[pk * 8 + pi] = _pack_16x2(op, dt_x, y0, y1)
                                else:
                                    for pi in cutlass.range_constexpr(8):
                                        x0, x1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                        w0, w1 = _unpack_16x2(op, dt_w, ws[pi])
                                        if cutlass.const_expr(u_off):
                                            w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                        if cutlass.const_expr(is_ln):
                                            x0, x1 = x0 - mu, x1 - mu
                                        p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                        y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                        hpk[pk * 8 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            elif cutlass.const_expr(has_bias and (not b_lowp)):
                                # Both w and b are FP32: stream 4 floats at a time (8 live f32 regs, 0 spills, <=48 regs!)
                                for q in cutlass.range_constexpr(4):
                                    w4 = op.ld_g_v4_f32(p_w + (cutlass.Int64(ci) << cutlass.Int64(6)) + cutlass.Int64(q * 16), l2_256b=True)
                                    b4 = op.ld_g_v4_f32(p_b + (cutlass.Int64(ci) << cutlass.Int64(6)) + cutlass.Int64(q * 16), l2_256b=True)
                                    for pj in cutlass.range_constexpr(2):
                                        pi = q * 2 + pj
                                        x0, x1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                        p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                        y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w4[2 * pj], w4[2 * pj + 1]), (b4[2 * pj], b4[2 * pj + 1]))
                                        hpk[pk * 8 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            else:
                                bs_low = op.ld_g_v8_b32(p_b + (cutlass.Int64(ci) << cutlass.Int64(5)), l2_256b=True) if cutlass.const_expr(has_bias and b_lowp) else None
                                for half in cutlass.range_constexpr(2):
                                    w8 = op.ld_g_v8_f32(p_w + (cutlass.Int64(ci) << cutlass.Int64(6)) + cutlass.Int64(half * 32), l2_256b=True)
                                    for pj in cutlass.range_constexpr(4):
                                        pi = half * 4 + pj
                                        x0, x1 = _unpack_16x2(op, dt_x, hpk[pk * 8 + pi])
                                        w0, w1 = w8[2 * pj], w8[2 * pj + 1]
                                        if cutlass.const_expr(u_off):
                                            w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                        if cutlass.const_expr(is_ln):
                                            x0, x1 = x0 - mu, x1 - mu
                                        p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                        if cutlass.const_expr(has_bias):
                                            b0, b1 = _unpack_16x2(op, eff_dt_b, bs_low[pi])
                                            y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                        else:
                                            y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                        hpk[pk * 8 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            op.st_g_v8_b32(
                                p_y + p_off,
                                hpk[pk * 8], hpk[pk * 8 + 1], hpk[pk * 8 + 2], hpk[pk * 8 + 3],
                                hpk[pk * 8 + 4], hpk[pk * 8 + 5], hpk[pk * 8 + 6], hpk[pk * 8 + 7],
                            )
                    if cutlass.const_expr(has_v4_tail):
                        bi = n_blk - 1
                        ci = rlane + cutlass.Uint32(lpr * bi)
                        if ci < d_lim:
                            p_off = row_off + (cutlass.Int64(ci) << cutlass.Int64(4))
                            if cutlass.const_expr((not w_lowp) and has_bias and (not b_lowp)):
                                for half in cutlass.range_constexpr(2):
                                    w4 = op.ld_g_v4_f32(p_w + (cutlass.Int64(ci) << cutlass.Int64(5)) + cutlass.Int64(half * 16), l2_256b=True)
                                    b4 = op.ld_g_v4_f32(p_b + (cutlass.Int64(ci) << cutlass.Int64(5)) + cutlass.Int64(half * 16), l2_256b=True)
                                    for pj in cutlass.range_constexpr(2):
                                        pi = half * 2 + pj
                                        x0, x1 = _unpack_16x2(op, dt_x, hpk[bi * 4 + pi])
                                        p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                        y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w4[2 * pj], w4[2 * pj + 1]), (b4[2 * pj], b4[2 * pj + 1]))
                                        hpk[bi * 4 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            else:
                                ws4 = op.ld_g_v4_b32(p_w + (cutlass.Int64(ci) << cutlass.Int64(4)), l2_256b=True) if cutlass.const_expr(w_lowp) else None
                                wf8 = op.ld_g_v8_f32(p_w + (cutlass.Int64(ci) << cutlass.Int64(5)), l2_256b=True) if cutlass.const_expr(not w_lowp) else None
                                bs4 = op.ld_g_v4_b32(p_b + (cutlass.Int64(ci) << cutlass.Int64(4)), l2_256b=True) if cutlass.const_expr(has_bias and b_lowp) else None
                                bf8 = op.ld_g_v8_f32(p_b + (cutlass.Int64(ci) << cutlass.Int64(5)), l2_256b=True) if cutlass.const_expr(has_bias and (not b_lowp)) else None
                                for pi in cutlass.range_constexpr(4):
                                    x0, x1 = _unpack_16x2(op, dt_x, hpk[bi * 4 + pi])
                                    if cutlass.const_expr(w_lowp):
                                        w0, w1 = _unpack_16x2(op, dt_w, ws4[pi])
                                    else:
                                        w0, w1 = wf8[2 * pi], wf8[2 * pi + 1]
                                    if cutlass.const_expr(u_off):
                                        w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                    if cutlass.const_expr(is_ln):
                                        x0, x1 = x0 - mu, x1 - mu
                                    p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                    if cutlass.const_expr(has_bias):
                                        if cutlass.const_expr(b_lowp):
                                            b0, b1 = _unpack_16x2(op, eff_dt_b, bs4[pi])
                                        else:
                                            b0, b1 = bf8[2 * pi], bf8[2 * pi + 1]
                                        y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                    else:
                                        y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                    hpk[bi * 4 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            op.st_g_v4_b32(p_y + p_off, hpk[bi * 4], hpk[bi * 4 + 1], hpk[bi * 4 + 2], hpk[bi * 4 + 3])

            if (not cutlass.const_expr(has_v8_pairs)) or (not is_v8):
                for bi in cutlass.range_constexpr(n_blk):
                    ci = rlane + cutlass.Uint32(lpr * bi)
                    if ci < d_lim:
                        p_off = row_off + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b)
                        w_addr = p_w + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b if w_lowp else f32_stride_b)
                        b_addr = p_b + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b if b_lowp else f32_stride_b)
                        if cutlass.const_expr(be == 8):
                            ws4 = op.ld_g_v4_b32(w_addr, l2_256b=v8_en) if cutlass.const_expr(w_lowp) else None
                            bs4 = op.ld_g_v4_b32(b_addr, l2_256b=v8_en) if cutlass.const_expr(has_bias and b_lowp) else None
                            if cutlass.const_expr(v8_f32_param and (not (has_bias and (not w_lowp) and (not b_lowp)))):
                                wf = cute.make_rmem_tensor((8 if (not w_lowp) else 1,), cutlass.Float32)
                                bf = cute.make_rmem_tensor((8 if (has_bias and (not b_lowp)) else 1,), cutlass.Float32)
                                if cutlass.const_expr(not w_lowp):
                                    if is_v8:
                                        w8 = op.ld_g_v8_f32(w_addr, l2_256b=True)
                                        for ei in cutlass.range_constexpr(8):
                                            wf[ei] = w8[ei]
                                    else:
                                        w03 = op.ld_g_v4_f32(w_addr, l2_256b=True)
                                        w47 = op.ld_g_v4_f32(w_addr + cutlass.Int64(16), l2_256b=True)
                                        for ei in cutlass.range_constexpr(4):
                                            wf[ei] = w03[ei]
                                            wf[ei + 4] = w47[ei]
                                if cutlass.const_expr(has_bias and (not b_lowp)):
                                    if is_v8:
                                        b8 = op.ld_g_v8_f32(b_addr, l2_256b=True)
                                        for ei in cutlass.range_constexpr(8):
                                            bf[ei] = b8[ei]
                                    else:
                                        b03 = op.ld_g_v4_f32(b_addr, l2_256b=True)
                                        b47 = op.ld_g_v4_f32(b_addr + cutlass.Int64(16), l2_256b=True)
                                        for ei in cutlass.range_constexpr(4):
                                            bf[ei] = b03[ei]
                                            bf[ei + 4] = b47[ei]
                                for pi in cutlass.range_constexpr(4):
                                    x0, x1 = _unpack_16x2(op, dt_x, hpk[bi * 4 + pi])
                                    if cutlass.const_expr(w_lowp):
                                        w0, w1 = _unpack_16x2(op, dt_w, ws4[pi])
                                    else:
                                        w0, w1 = wf[2 * pi], wf[2 * pi + 1]
                                    if cutlass.const_expr(u_off):
                                        w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                    if cutlass.const_expr(is_ln):
                                        x0, x1 = cute.arch.add_packed_f32x2((x0, x1), (neg_mu, neg_mu))
                                        sw0, sw1 = cute.arch.mul_packed_f32x2((w0, w1), (rs, rs))
                                        if cutlass.const_expr(has_bias):
                                            if cutlass.const_expr(b_lowp):
                                                b0, b1 = _unpack_16x2(op, eff_dt_b, bs4[pi])
                                            else:
                                                b0, b1 = bf[2 * pi], bf[2 * pi + 1]
                                            y0, y1 = cute.arch.fma_packed_f32x2((x0, x1), (sw0, sw1), (b0, b1))
                                        else:
                                            y0, y1 = cute.arch.mul_packed_f32x2((x0, x1), (sw0, sw1))
                                    else:
                                        p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                        y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                    hpk[bi * 4 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            else:
                                for half in cutlass.range_constexpr(2):
                                    w4 = op.ld_g_v4_f32(w_addr + cutlass.Int64(half * 16), l2_256b=v8_en) if cutlass.const_expr(not w_lowp) else None
                                    b4 = op.ld_g_v4_f32(b_addr + cutlass.Int64(half * 16), l2_256b=v8_en) if cutlass.const_expr(has_bias and (not b_lowp)) else None
                                    for pj in cutlass.range_constexpr(2):
                                        pi = half * 2 + pj
                                        x0, x1 = _unpack_16x2(op, dt_x, hpk[bi * 4 + pi])
                                        if cutlass.const_expr(w_lowp):
                                            w0, w1 = _unpack_16x2(op, dt_w, ws4[pi])
                                        else:
                                            w0, w1 = w4[2 * pj], w4[2 * pj + 1]
                                        if cutlass.const_expr(u_off):
                                            w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                        if cutlass.const_expr(is_ln):
                                            x0, x1 = cute.arch.add_packed_f32x2((x0, x1), (neg_mu, neg_mu))
                                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                            if cutlass.const_expr(has_bias):
                                                if cutlass.const_expr(b_lowp):
                                                    b0, b1 = _unpack_16x2(op, eff_dt_b, bs4[pi])
                                                else:
                                                    b0, b1 = b4[2 * pj], b4[2 * pj + 1]
                                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                            else:
                                                y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                        else:
                                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                            y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                        hpk[bi * 4 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            op.st_g_v4_b32(p_y + p_off, hpk[bi * 4], hpk[bi * 4 + 1], hpk[bi * 4 + 2], hpk[bi * 4 + 3])
                        else:
                            ws2 = op.ld_g_v2_b32(w_addr, l2_256b=v8_en) if cutlass.const_expr(w_lowp) else None
                            wf4 = op.ld_g_v4_f32(w_addr, l2_256b=v8_en) if cutlass.const_expr(not w_lowp) else None
                            bs2 = op.ld_g_v2_b32(b_addr, l2_256b=v8_en) if cutlass.const_expr(has_bias and b_lowp) else None
                            bf4 = op.ld_g_v4_f32(b_addr, l2_256b=v8_en) if cutlass.const_expr(has_bias and (not b_lowp)) else None
                            for pi in cutlass.range_constexpr(2):
                                x0, x1 = _unpack_16x2(op, dt_x, hpk[bi * 2 + pi])
                                if cutlass.const_expr(w_lowp):
                                    w0, w1 = _unpack_16x2(op, dt_w, ws2[pi])
                                else:
                                    w0, w1 = wf4[2 * pi], wf4[2 * pi + 1]
                                if cutlass.const_expr(u_off):
                                    w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                                if cutlass.const_expr(is_ln):
                                    x0, x1 = cute.arch.add_packed_f32x2((x0, x1), (neg_mu, neg_mu))
                                    sw0, sw1 = cute.arch.mul_packed_f32x2((w0, w1), (rs, rs))
                                    if cutlass.const_expr(has_bias):
                                        if cutlass.const_expr(b_lowp):
                                            b0, b1 = _unpack_16x2(op, eff_dt_b, bs2[pi])
                                        else:
                                            b0, b1 = bf4[2 * pi], bf4[2 * pi + 1]
                                        y0, y1 = cute.arch.fma_packed_f32x2((x0, x1), (sw0, sw1), (b0, b1))
                                    else:
                                        y0, y1 = cute.arch.mul_packed_f32x2((x0, x1), (sw0, sw1))
                                else:
                                    p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                                    y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                                hpk[bi * 2 + pi] = _pack_16x2(op, dt_x, y0, y1)
                            op.st_g_v2_b32(p_y + p_off, hpk[bi * 2], hpk[bi * 2 + 1])

        op.ao.griddepcontrol_launch_dependents()

    # Helper to allocate static shared memory only when is_multiwarp (0 dynamic SMEM required!)
    def _alloc_sm():
        if is_multiwarp:
            s0 = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Float32, sm_warp_slots, alignment=16), cute.make_layout((sm_warp_slots,))
            )
            s1 = (
                cute.make_tensor(
                    cute.arch.alloc_smem(cutlass.Float32, sm_warp_slots, alignment=16),
                    cute.make_layout((sm_warp_slots,)),
                )
                if is_ln
                else None
            )
            return s0, s1
        return None, None

    meta = {
        "norm_kind": norm_kind, "fused_add": do_add, "dt_x": dt_x, "dt_w": dt_w, "dt_b": dt_b,
        "save_stats": do_stats, "lanes_per_row": lpr, "n_blocks": n_blk, "blk_elems": be,
        "use_v8": v8_en, "unit_offset": u_off, "bx": block_x,
    }
    z64 = cutlass.Int64(0)
    tail = (cutlass.Uint32(1), cutlass.Uint32(8), cutlass.Float32(0.125), cutlass.Float32(1e-5), cutlass.Uint32(1), cuda_driver.CUstream(0))

    if not is_ln:
        # RMSNorm fwd: (p_x, [p_res], p_w, p_y, [p_h], [p_rstd], p_m, p_d, p_inv_d, p_eps)
        if (not do_add) and (not do_stats):
            @cute.kernel
            def _kr00(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
                s0, s1 = _alloc_sm()
                _fwd_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
            @cute.jit
            def _lr00(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kr00(p_x, p_w, p_y, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
            return _lr00, (z64, z64, z64, *tail), meta
        if (not do_add) and do_stats:
            @cute.kernel
            def _kr01(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
                s0, s1 = _alloc_sm()
                _fwd_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), cutlass.Int64(0), p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
            @cute.jit
            def _lr01(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kr01(p_x, p_w, p_y, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
            return _lr01, (z64, z64, z64, z64, *tail), meta
        if do_add and (not do_stats):
            @cute.kernel
            def _kr10(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
                s0, s1 = _alloc_sm()
                _fwd_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
            @cute.jit
            def _lr10(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kr10(p_x, p_res, p_w, p_y, p_h, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
            return _lr10, (z64, z64, z64, z64, z64, *tail), meta
        @cute.kernel
        def _kr11(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, cutlass.Int64(0), p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _lr11(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kr11(p_x, p_res, p_w, p_y, p_h, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _lr11, (z64, z64, z64, z64, z64, z64, *tail), meta

    # LayerNorm fwd: (p_x, [p_res], p_w, [p_b], p_y, [p_h], [p_mean, p_rstd], p_m, p_d, p_inv_d, p_eps)
    if (not do_add) and (not has_bias) and (not do_stats):
        @cute.kernel
        def _kl000(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll000(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl000(p_x, p_w, p_y, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll000, (z64, z64, z64, *tail), meta
    if (not do_add) and (not has_bias) and do_stats:
        @cute.kernel
        def _kl001(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll001(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl001(p_x, p_w, p_y, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll001, (z64, z64, z64, z64, z64, *tail), meta
    if (not do_add) and has_bias and (not do_stats):
        @cute.kernel
        def _kl010(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, cutlass.Int64(0), p_w, p_b, p_y, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll010(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl010(p_x, p_w, p_b, p_y, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll010, (z64, z64, z64, z64, *tail), meta
    if (not do_add) and has_bias and do_stats:
        @cute.kernel
        def _kl011(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, cutlass.Int64(0), p_w, p_b, p_y, cutlass.Int64(0), p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll011(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl011(p_x, p_w, p_b, p_y, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll011, (z64, z64, z64, z64, z64, z64, *tail), meta
    if do_add and (not has_bias) and (not do_stats):
        @cute.kernel
        def _kl100(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll100(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl100(p_x, p_res, p_w, p_y, p_h, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll100, (z64, z64, z64, z64, z64, *tail), meta
    if do_add and (not has_bias) and do_stats:
        @cute.kernel
        def _kl101(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll101(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl101(p_x, p_res, p_w, p_y, p_h, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll101, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if do_add and has_bias and (not do_stats):
        @cute.kernel
        def _kl110(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            s0, s1 = _alloc_sm()
            _fwd_body(p_x, p_res, p_w, p_b, p_y, p_h, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_inv_d, p_eps, s0, s1)
        @cute.jit
        def _ll110(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kl110(p_x, p_res, p_w, p_b, p_y, p_h, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
        return _ll110, (z64, z64, z64, z64, z64, z64, *tail), meta
    @cute.kernel
    def _kl111(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
        s0, s1 = _alloc_sm()
        _fwd_body(p_x, p_res, p_w, p_b, p_y, p_h, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps, s0, s1)
    @cute.jit
    def _ll111(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
        _kl111(p_x, p_res, p_w, p_b, p_y, p_h, p_mean, p_rstd, p_m, p_d, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True)
    return _ll111, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta


# =============================================================================
# 2. Unified Fused [Add+]RMSNorm & [Add+]LayerNorm -> BF16 + Row-MX8 Forward
# =============================================================================


def make_norm_fwd_mx8(
    norm_kind: str = "rms",
    d: int = 768,
    fused_add: bool = False,
    pdl: bool = True,
    dt_w: str = "bfloat16",
    dt_b: str | None = None,
    save_stats: bool = False,
    unit_offset: bool = False,
    use_v8: bool = False,
    single_pass: bool = True,
):
    """CuTe DSL factory for fused ``[Add+]RMSNorm`` / ``[Add+]LayerNorm`` -> BF16 + Row-MX8."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_ln = norm_kind == "ln"
    di = int(d)
    do_add = bool(fused_add)
    use_pdl = bool(pdl)
    has_bias = is_ln and (dt_b is not None)
    eff_dt_b = "bfloat16" if dt_b is None else str(dt_b)
    do_stats = bool(save_stats)
    u_off = (not is_ln) and bool(unit_offset)
    v8 = bool(use_v8)
    sp = bool(single_pass)
    w_bf16 = dt_w == "bfloat16"
    b_bf16 = eff_dt_b == "bfloat16"

    n_blocks = di // 32
    rk = (n_blocks + 3) // 4
    blks_per_step = 16 if v8 else 8
    n_full = n_blocks // blks_per_step
    n_tail = n_blocks % blks_per_step
    n_iters = (n_blocks + blks_per_step - 1) // blks_per_step
    n_ur = 8 if v8 else 4
    step_bf16_b = 1024 if v8 else 512
    lane_bf16_b = 32 if v8 else 16
    lane_qr_b = 16 if v8 else 8
    lane_w_b = (32 if w_bf16 else 64) if v8 else (16 if w_bf16 else 32)
    step_w_b = lane_w_b * 32
    lane_b_b = ((32 if b_bf16 else 64) if v8 else (16 if b_bf16 else 32)) if has_bias else 0
    step_b_b = lane_b_b * 32
    lanes_per_blk = 2 if v8 else 4
    inv_d_f = float(1.0 / float(di))

    @cute.jit
    def _ld_v8_b32_into(addr, v8_ok, dst):
        if v8_ok:
            v8_r = op.ld_g_v8_b32(addr, l2_256b=True)
            for i in cutlass.range_constexpr(8):
                dst[i] = v8_r[i]
        else:
            lo = op.ld_g_v4_b32(addr, l2_256b=True)
            hi = op.ld_g_v4_b32(addr + cutlass.Int64(16), l2_256b=True)
            for i in cutlass.range_constexpr(4):
                dst[i] = lo[i]
                dst[i + 4] = hi[i]

    @cute.jit
    def _ld_v8_f32_into(addr, v8_ok, dst):
        if v8_ok:
            v8_r = op.ld_g_v8_f32(addr, l2_256b=True)
            for i in cutlass.range_constexpr(8):
                dst[i] = v8_r[i]
        else:
            lo = op.ld_g_v4_f32(addr, l2_256b=True)
            hi = op.ld_g_v4_f32(addr + cutlass.Int64(16), l2_256b=True)
            for i in cutlass.range_constexpr(4):
                dst[i] = lo[i]
                dst[i + 4] = hi[i]

    @cute.jit
    def _st_v8_b32(addr, v8_ok, v0, v1, v2, v3, v4, v5, v6, v7):
        if v8_ok:
            op.st_g_v8_b32(addr, v0, v1, v2, v3, v4, v5, v6, v7)
        else:
            op.st_g_v4_b32(addr, v0, v1, v2, v3)
            op.st_g_v4_b32(addr + cutlass.Int64(16), v4, v5, v6, v7)

    @cute.jit
    def _mx8_step_quant(
        p_src_x, p_y, p_w_or_lane, p_b_or_lane, p_y_qr_or_lane, row_bf16_lane, sr_row_base,
        hpk, lane, mu, rs, step_idx, v8_ok, is_partial_c: cutlass.Constexpr[bool], n_rem_c: cutlass.Constexpr[int],
        static_step_c: cutlass.Constexpr[int],
    ):
        one = cutlass.Float32(1.0)
        active_lanes = n_rem_c * lanes_per_blk
        u = cute.make_rmem_tensor((n_ur,), cutlass.Uint32)
        for i in cutlass.range_constexpr(n_ur):
            u[i] = cutlass.Uint32(0)
        mp = cutlass.Uint32(0)

        is_act = (lane < cutlass.Uint32(active_lanes)) if cutlass.const_expr(is_partial_c) else cutlass.Boolean(True)
        if is_act:
            if cutlass.const_expr(sp):
                p_bf16 = row_bf16_lane + cutlass.Int64(static_step_c * step_bf16_b)
                w_addr = p_w_or_lane + cutlass.Int64(static_step_c * step_w_b)
                b_addr = p_b_or_lane + cutlass.Int64(static_step_c * step_b_b)
            else:
                if cutlass.const_expr(static_step_c >= 0):
                    p_bf16 = row_bf16_lane + cutlass.Int64(static_step_c * step_bf16_b)
                    w_off_u32 = lane * cutlass.Uint32(lane_w_b) + cutlass.Uint32(static_step_c * step_w_b)
                else:
                    p_bf16 = row_bf16_lane + cutlass.Int64(step_idx) * cutlass.Int64(step_bf16_b)
                    w_off_u32 = lane * cutlass.Uint32(lane_w_b) + step_idx * cutlass.Uint32(step_w_b)
                w_addr = p_w_or_lane + cutlass.Int64(w_off_u32)
                b_addr = cutlass.Int64(0)

            # Load source h (from hpk if single_pass else global)
            if cutlass.const_expr(sp):
                hb = static_step_c * n_ur
                for pi in cutlass.range_constexpr(n_ur):
                    u[pi] = hpk[hb + pi]
            else:
                if cutlass.const_expr(v8):
                    _ld_v8_b32_into(p_src_x + p_bf16, v8_ok, u)
                else:
                    hv = op.ld_g_v4_b32(p_src_x + p_bf16, l2_256b=False)
                    for pi in cutlass.range_constexpr(n_ur):
                        u[pi] = hv[pi]

            if cutlass.const_expr((not sp) and has_bias):
                if cutlass.const_expr(static_step_c >= 0):
                    b_off_u32 = lane * cutlass.Uint32(lane_b_b) + cutlass.Uint32(static_step_c * step_b_b)
                else:
                    b_off_u32 = lane * cutlass.Uint32(lane_b_b) + step_idx * cutlass.Uint32(step_b_b)
                b_addr = p_b_or_lane + cutlass.Int64(b_off_u32)

            # Compute y = norm(h) * w [+ b] -> rounded BF16x2 in u[0..n_ur-1] (2 elems at a time!)
            if cutlass.const_expr(v8):
                if cutlass.const_expr(w_bf16):
                    ws = cute.make_rmem_tensor((8,), cutlass.Uint32)
                    _ld_v8_b32_into(w_addr, v8_ok, ws)
                    if cutlass.const_expr(has_bias):
                        if cutlass.const_expr(b_bf16):
                            bs = cute.make_rmem_tensor((8,), cutlass.Uint32)
                            _ld_v8_b32_into(b_addr, v8_ok, bs)
                            for pi in cutlass.range_constexpr(8):
                                x0, x1 = op.unpack_bf16x2(u[pi])
                                w0, w1 = op.unpack_bf16x2(ws[pi])
                                b0, b1 = op.unpack_bf16x2(bs[pi])
                                p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                u[pi] = op.pack_bf16x2(y0, y1)
                        else:
                            b8 = cute.make_rmem_tensor((8,), cutlass.Float32)
                            for half in cutlass.range_constexpr(2):
                                _ld_v8_f32_into(b_addr + cutlass.Int64(half * 32), v8_ok, b8)
                                for pj in cutlass.range_constexpr(4):
                                    pi = half * 4 + pj
                                    x0, x1 = op.unpack_bf16x2(u[pi])
                                    w0, w1 = op.unpack_bf16x2(ws[pi])
                                    p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                    y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b8[2 * pj], b8[2 * pj + 1]))
                                    u[pi] = op.pack_bf16x2(y0, y1)
                    else:
                        for pi in cutlass.range_constexpr(8):
                            x0, x1 = op.unpack_bf16x2(u[pi])
                            w0, w1 = op.unpack_bf16x2(ws[pi])
                            if cutlass.const_expr(u_off):
                                w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                            if cutlass.const_expr(is_ln):
                                x0, x1 = x0 - mu, x1 - mu
                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                            y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                            u[pi] = op.pack_bf16x2(y0, y1)
                else:
                    bs_low = cute.make_rmem_tensor((8 if (has_bias and b_bf16) else 1,), cutlass.Uint32)
                    if cutlass.const_expr(has_bias and b_bf16):
                        _ld_v8_b32_into(b_addr, v8_ok, bs_low)
                    w8 = cute.make_rmem_tensor((8,), cutlass.Float32)
                    b8 = cute.make_rmem_tensor((8 if (has_bias and (not b_bf16)) else 1,), cutlass.Float32)
                    for half in cutlass.range_constexpr(2):
                        _ld_v8_f32_into(w_addr + cutlass.Int64(half * 32), v8_ok, w8)
                        if cutlass.const_expr(has_bias and (not b_bf16)):
                            _ld_v8_f32_into(b_addr + cutlass.Int64(half * 32), v8_ok, b8)
                        for pj in cutlass.range_constexpr(4):
                            pi = half * 4 + pj
                            x0, x1 = op.unpack_bf16x2(u[pi])
                            w0, w1 = w8[2 * pj], w8[2 * pj + 1]
                            if cutlass.const_expr(u_off):
                                w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                            if cutlass.const_expr(is_ln):
                                x0, x1 = x0 - mu, x1 - mu
                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                            if cutlass.const_expr(has_bias):
                                if cutlass.const_expr(b_bf16):
                                    b0, b1 = op.unpack_bf16x2(bs_low[pi])
                                else:
                                    b0, b1 = b8[2 * pj], b8[2 * pj + 1]
                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                            else:
                                y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                            u[pi] = op.pack_bf16x2(y0, y1)
                _st_v8_b32(p_y + p_bf16, v8_ok, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7])
                mp = _mx8_absmax_v8(op, cutlass, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7])
            else:
                if cutlass.const_expr(w_bf16):
                    ws = op.ld_g_v4_b32(w_addr, l2_256b=False)
                    if cutlass.const_expr(has_bias):
                        if cutlass.const_expr(b_bf16):
                            bs = op.ld_g_v4_b32(b_addr, l2_256b=False)
                            for pi in cutlass.range_constexpr(4):
                                x0, x1 = op.unpack_bf16x2(u[pi])
                                w0, w1 = op.unpack_bf16x2(ws[pi])
                                b0, b1 = op.unpack_bf16x2(bs[pi])
                                p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                                u[pi] = op.pack_bf16x2(y0, y1)
                        else:
                            for half in cutlass.range_constexpr(2):
                                b4 = op.ld_g_v4_f32(b_addr + cutlass.Int64(half * 16), l2_256b=False)
                                for pj in cutlass.range_constexpr(2):
                                    pi = half * 2 + pj
                                    x0, x1 = op.unpack_bf16x2(u[pi])
                                    w0, w1 = op.unpack_bf16x2(ws[pi])
                                    p0, p1 = cute.arch.mul_packed_f32x2((x0 - mu, x1 - mu), (rs, rs))
                                    y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b4[2 * pj], b4[2 * pj + 1]))
                                    u[pi] = op.pack_bf16x2(y0, y1)
                    else:
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = op.unpack_bf16x2(u[pi])
                            w0, w1 = op.unpack_bf16x2(ws[pi])
                            if cutlass.const_expr(u_off):
                                w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                            if cutlass.const_expr(is_ln):
                                x0, x1 = x0 - mu, x1 - mu
                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                            y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                            u[pi] = op.pack_bf16x2(y0, y1)
                else:
                    bs_low = op.ld_g_v4_b32(b_addr, l2_256b=False) if cutlass.const_expr(has_bias and b_bf16) else None
                    for half in cutlass.range_constexpr(2):
                        w4 = op.ld_g_v4_f32(w_addr + cutlass.Int64(half * 16), l2_256b=False)
                        b4 = op.ld_g_v4_f32(b_addr + cutlass.Int64(half * 16), l2_256b=False) if cutlass.const_expr(has_bias and (not b_bf16)) else None
                        for pj in cutlass.range_constexpr(2):
                            pi = half * 2 + pj
                            x0, x1 = op.unpack_bf16x2(u[pi])
                            w0, w1 = w4[2 * pj], w4[2 * pj + 1]
                            if cutlass.const_expr(u_off):
                                w0, w1 = cute.arch.add_packed_f32x2((w0, w1), (one, one))
                            if cutlass.const_expr(is_ln):
                                x0, x1 = x0 - mu, x1 - mu
                            p0, p1 = cute.arch.mul_packed_f32x2((x0, x1), (rs, rs))
                            if cutlass.const_expr(has_bias):
                                if cutlass.const_expr(b_bf16):
                                    b0, b1 = op.unpack_bf16x2(bs_low[pi])
                                else:
                                    b0, b1 = b4[2 * pj], b4[2 * pj + 1]
                                y0, y1 = cute.arch.fma_packed_f32x2((p0, p1), (w0, w1), (b0, b1))
                            else:
                                y0, y1 = cute.arch.mul_packed_f32x2((p0, p1), (w0, w1))
                            u[pi] = op.pack_bf16x2(y0, y1)
                op.st_g_v4_b32(p_y + p_bf16, u[0], u[1], u[2], u[3])
                mp = _mx8_absmax_v4(op, cutlass, u[0], u[1], u[2], u[3])

        # ---- Convergent warp Row-MX8 scale pack + E4M3 quant + stores ----
        if cutlass.const_expr(v8):
            sf_pk, q0, q1, q2, q3, q4, q5, q6, q7 = _mx8_quant_v8(op, cutlass, cute, mp, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7])
            n_sf_words = (n_rem_c + 3) // 4
            if cutlass.const_expr(n_sf_words > 1):
                sr_ok = ((lane & cutlass.Uint32(7)) == cutlass.Uint32(0)) and (lane < cutlass.Uint32(n_sf_words * 8) if cutlass.const_expr(n_sf_words < 4) else cutlass.Boolean(True))
                if sr_ok:
                    if cutlass.const_expr(static_step_c >= 0):
                        sr_addr = sr_row_base + (cutlass.Int64(lane >> cutlass.Uint32(3)) << cutlass.Int64(9)) + cutlass.Int64(static_step_c * 2048)
                    else:
                        sr_addr = sr_row_base + (cutlass.Int64((step_idx << cutlass.Uint32(2)) + (lane >> cutlass.Uint32(3))) << cutlass.Int64(9))
                    op.st_g_b32(sr_addr, sf_pk)
            else:
                if lane == cutlass.Uint32(0):
                    op.st_g_b32(sr_row_base + cutlass.Int64(static_step_c * 2048), sf_pk)
            if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and is_act:
                if cutlass.const_expr(sp):
                    qr_addr = p_y_qr_or_lane + cutlass.Int64(static_step_c * 512)
                else:
                    qr_step = cutlass.Int64(static_step_c * 512) if cutlass.const_expr(static_step_c >= 0) else (cutlass.Int64(step_idx) << cutlass.Int64(9))
                    qr_addr = p_y_qr_or_lane + (row_bf16_lane >> cutlass.Int64(1)) + qr_step
                _st_v8_b32(qr_addr, v8_ok, q0, q1, q2, q3, q4, q5, q6, q7)
        else:
            sf_pk, q0, q1, q2, q3 = _mx8_quant_v4(op, cutlass, cute, mp, u[0], u[1], u[2], u[3])
            if cutlass.const_expr(n_rem_c > 4):
                if (lane & cutlass.Uint32(15)) == cutlass.Uint32(0):
                    if cutlass.const_expr(static_step_c >= 0):
                        sr_addr = sr_row_base + (cutlass.Int64(lane >> cutlass.Uint32(4)) << cutlass.Int64(9)) + cutlass.Int64(static_step_c * 1024)
                    else:
                        sr_addr = sr_row_base + (cutlass.Int64((step_idx << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))) << cutlass.Int64(9))
                    op.st_g_b32(sr_addr, sf_pk)
            else:
                if lane == cutlass.Uint32(0):
                    op.st_g_b32(sr_row_base + cutlass.Int64(static_step_c * 1024), sf_pk)
            if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and is_act:
                if cutlass.const_expr(sp):
                    qr_addr = p_y_qr_or_lane + cutlass.Int64(static_step_c * 256)
                else:
                    qr_step = cutlass.Int64(static_step_c * 256) if cutlass.const_expr(static_step_c >= 0) else (cutlass.Int64(step_idx) << cutlass.Int64(8))
                    qr_addr = p_y_qr_or_lane + (row_bf16_lane >> cutlass.Int64(1)) + qr_step
                op.st_g_v4_b32(qr_addr, q0, q1, q2, q3)

    @cute.jit
    def _p1_step(
        p_x, p_res, p_h, row_bf16_lane, hpk, lane, step_idx, v8_ok,
        is_partial_c: cutlass.Constexpr[bool], n_rem_c: cutlass.Constexpr[int],
        static_step_c: cutlass.Constexpr[int], cur_acc,
    ):
        out_acc = cur_acc
        is_act = (lane < cutlass.Uint32(n_rem_c * lanes_per_blk)) if cutlass.const_expr(is_partial_c) else cutlass.Boolean(True)
        if is_act:
            p_bf16 = (row_bf16_lane + cutlass.Int64(static_step_c * step_bf16_b)) if cutlass.const_expr(static_step_c >= 0) else (row_bf16_lane + cutlass.Int64(step_idx) * cutlass.Int64(step_bf16_b))
            xs = cute.make_rmem_tensor((n_ur,), cutlass.Uint32)
            if cutlass.const_expr(v8):
                _ld_v8_b32_into(p_x + p_bf16, v8_ok, xs)
            else:
                x4 = op.ld_g_v4_b32(p_x + p_bf16, l2_256b=False)
                for pi in cutlass.range_constexpr(4):
                    xs[pi] = x4[pi]
            if cutlass.const_expr(do_add):
                rs_v = cute.make_rmem_tensor((n_ur,), cutlass.Uint32)
                if cutlass.const_expr(v8):
                    _ld_v8_b32_into(p_res + p_bf16, v8_ok, rs_v)
                else:
                    r4 = op.ld_g_v4_b32(p_res + p_bf16, l2_256b=False)
                    for pi in cutlass.range_constexpr(4):
                        rs_v[pi] = r4[pi]
                for pi in cutlass.range_constexpr(n_ur):
                    f0, f1 = op.unpack_bf16x2(xs[pi])
                    g0, g1 = op.unpack_bf16x2(rs_v[pi])
                    f0 = f0 + g0
                    f1 = f1 + g1
                    hp = op.pack_bf16x2(f0, f1)
                    xs[pi] = hp
                    if cutlass.const_expr(sp):
                        hpk[static_step_c * n_ur + pi] = hp
                    if cutlass.const_expr(is_ln):
                        r0, r1 = op.unpack_bf16x2(hp)
                        out_acc = out_acc + r0 + r1
                    else:
                        out_acc = op.fma_rn_f32(f0, f0, out_acc)
                        out_acc = op.fma_rn_f32(f1, f1, out_acc)
                if cutlass.const_expr(v8):
                    _st_v8_b32(p_h + p_bf16, v8_ok, xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7])
                else:
                    op.st_g_v4_b32(p_h + p_bf16, xs[0], xs[1], xs[2], xs[3])
            else:
                for pi in cutlass.range_constexpr(n_ur):
                    hp = xs[pi]
                    if cutlass.const_expr(sp):
                        hpk[static_step_c * n_ur + pi] = hp
                    f0, f1 = op.unpack_bf16x2(hp)
                    if cutlass.const_expr(is_ln):
                        out_acc = out_acc + f0 + f1
                    else:
                        out_acc = op.fma_rn_f32(f0, f0, out_acc)
                        out_acc = op.fma_rn_f32(f1, f1, out_acc)
        return out_acc

    @cute.jit
    def _var_step(
        p_src_h, row_bf16_lane, hpk, lane, mu, step_idx, v8_ok,
        is_partial_c: cutlass.Constexpr[bool], n_rem_c: cutlass.Constexpr[int],
        static_step_c: cutlass.Constexpr[int], cur_var,
    ):
        out_v = cur_var
        is_act = (lane < cutlass.Uint32(n_rem_c * lanes_per_blk)) if cutlass.const_expr(is_partial_c) else cutlass.Boolean(True)
        if is_act:
            if cutlass.const_expr(sp):
                for pi in cutlass.range_constexpr(n_ur):
                    f0, f1 = op.unpack_bf16x2(hpk[static_step_c * n_ur + pi])
                    d0 = f0 - mu
                    d1 = f1 - mu
                    out_v = op.fma_rn_f32(d0, d0, out_v)
                    out_v = op.fma_rn_f32(d1, d1, out_v)
            else:
                p_bf16 = (row_bf16_lane + cutlass.Int64(static_step_c * step_bf16_b)) if cutlass.const_expr(static_step_c >= 0) else (row_bf16_lane + cutlass.Int64(step_idx) * cutlass.Int64(step_bf16_b))
                hs = cute.make_rmem_tensor((n_ur,), cutlass.Uint32)
                if cutlass.const_expr(v8):
                    _ld_v8_b32_into(p_src_h + p_bf16, v8_ok, hs)
                else:
                    h4 = op.ld_g_v4_b32(p_src_h + p_bf16, l2_256b=False)
                    for pi in cutlass.range_constexpr(4):
                        hs[pi] = h4[pi]
                for pi in cutlass.range_constexpr(n_ur):
                    f0, f1 = op.unpack_bf16x2(hs[pi])
                    d0 = f0 - mu
                    d1 = f1 - mu
                    out_v = op.fma_rn_f32(d0, d0, out_v)
                    out_v = op.fma_rn_f32(d1, d1, out_v)
        return out_v

    @cute.jit
    def _mx8_body(p_x, p_res, p_w, p_b, p_y, p_h, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row = (cta << cutlass.Uint32(3)) + warp
        m_pad = (p_m + cutlass.Uint32(127)) & cutlass.Uint32(0xFFFFFF80)
        sr_row_base_top = cutlass.Int64(0)
        if cutlass.const_expr(sp):
            sr_in_tile_top = ((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | ((row & cutlass.Uint32(96)) >> cutlass.Uint32(3))
            sr_row_base_top = p_y_sr + cutlass.Int64(row >> cutlass.Uint32(7)) * cutlass.Int64(rk * 512) + cutlass.Int64(sr_in_tile_top)

        v8_ok_top = cutlass.Boolean(False)
        if cutlass.const_expr(sp and v8):
            chk_top = (
                (cutlass.Uint32(p_x) & cutlass.Uint32(31))
                | (cutlass.Uint32(p_w) & cutlass.Uint32(31))
                | (cutlass.Uint32(p_y) & cutlass.Uint32(31))
                | (cutlass.Uint32(p_y_qr) & cutlass.Uint32(31))
            )
            if cutlass.const_expr(do_add):
                chk_top = chk_top | (cutlass.Uint32(p_res) & cutlass.Uint32(31)) | (cutlass.Uint32(p_h) & cutlass.Uint32(31))
            if cutlass.const_expr(has_bias):
                chk_top = chk_top | (cutlass.Uint32(p_b) & cutlass.Uint32(31))
            v8_ok_top = chk_top == cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < m_pad:
            if row >= p_m:
                # Deterministic PAD_SR_ONLY zero-padding for rows M..ceil(M/128)*128
                if cutlass.const_expr(sp):
                    sr_row_base_pad = sr_row_base_top
                else:
                    sr_in_tile_pad = ((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | ((row & cutlass.Uint32(96)) >> cutlass.Uint32(3))
                    sr_row_base_pad = p_y_sr + cutlass.Int64(row >> cutlass.Uint32(7)) * cutlass.Int64(rk * 512) + cutlass.Int64(sr_in_tile_pad)
                if cutlass.const_expr(rk <= 32):
                    if lane < cutlass.Uint32(rk):
                        op.st_g_b32(sr_row_base_pad + (cutlass.Int64(lane) << cutlass.Int64(9)), cutlass.Uint32(0))
                else:
                    s_i = lane
                    while s_i < cutlass.Uint32(rk):
                        op.st_g_b32(sr_row_base_pad + (cutlass.Int64(s_i) << cutlass.Int64(9)), cutlass.Uint32(0))
                        s_i = s_i + cutlass.Uint32(32)
            else:
                v8_ok = v8_ok_top
                if cutlass.const_expr((not sp) and v8):
                    chk = (
                        cutlass.Uint32(p_x)
                        | cutlass.Uint32(p_w)
                        | cutlass.Uint32(p_y)
                        | cutlass.Uint32(p_y_qr)
                    )
                    if cutlass.const_expr(do_add):
                        chk = chk | cutlass.Uint32(p_res) | cutlass.Uint32(p_h)
                    if cutlass.const_expr(has_bias):
                        chk = chk | cutlass.Uint32(p_b)
                    v8_ok = (chk & cutlass.Uint32(31)) == cutlass.Uint32(0)

                row_bf16_lane = cutlass.Int64(row) * cutlass.Int64(di * 2) + cutlass.Int64(lane) * cutlass.Int64(lane_bf16_b)
                row_qr_lane = cutlass.Int64(0)
                p_w_lane = cutlass.Int64(0)
                p_b_lane = cutlass.Int64(0)
                if cutlass.const_expr(sp):
                    row_qr_lane = p_y_qr + cutlass.Int64(row) * cutlass.Int64(di) + cutlass.Int64(lane) * cutlass.Int64(lane_qr_b)
                    p_w_lane = p_w + cutlass.Int64(lane) * cutlass.Int64(lane_w_b)
                    p_b_lane = p_b + cutlass.Int64(lane) * cutlass.Int64(lane_b_b)
                hpk = cute.make_rmem_tensor((n_ur * n_iters if sp else 1,), cutlass.Uint32)
                zf = cutlass.Float32(0.0)
                acc1 = zf

                # ---- Pass 1: Load x (+ optional res -> store h) and accumulate ss / sum ----
                if cutlass.const_expr(sp):
                    for s_i in cutlass.range_constexpr(n_iters):
                        rem_i = min(blks_per_step, n_blocks - s_i * blks_per_step)
                        acc1 = _p1_step(p_x, p_res, p_h, row_bf16_lane, hpk, lane, cutlass.Uint32(s_i), v8_ok, rem_i < blks_per_step, rem_i, s_i, acc1)
                else:
                    if cutlass.const_expr(n_full > 0):
                        for step_i in cutlass.range(n_full, unroll=1):
                            acc1 = _p1_step(p_x, p_res, p_h, row_bf16_lane, hpk, lane, cutlass.Uint32(step_i), v8_ok, False, blks_per_step, -1, acc1)
                    if cutlass.const_expr(n_tail > 0):
                        acc1 = _p1_step(p_x, p_res, p_h, row_bf16_lane, hpk, lane, cutlass.Uint32(n_full), v8_ok, True, n_tail, n_full, acc1)

                acc1 = _warp_reduce_sum(op, acc1)
                inv_d = cutlass.Float32(inv_d_f)
                p_src_h = p_h if cutlass.const_expr(do_add) else p_x
                mu = zf
                rs = zf

                if cutlass.const_expr(is_ln):
                    mu = acc1 * inv_d
                    var = zf
                    if cutlass.const_expr(sp):
                        for s_i in cutlass.range_constexpr(n_iters):
                            rem_i = min(blks_per_step, n_blocks - s_i * blks_per_step)
                            var = _var_step(p_src_h, row_bf16_lane, hpk, lane, mu, cutlass.Uint32(s_i), v8_ok, rem_i < blks_per_step, rem_i, s_i, var)
                    else:
                        if cutlass.const_expr(n_full > 0):
                            for step_i in cutlass.range(n_full, unroll=1):
                                var = _var_step(p_src_h, row_bf16_lane, hpk, lane, mu, cutlass.Uint32(step_i), v8_ok, False, blks_per_step, -1, var)
                        if cutlass.const_expr(n_tail > 0):
                            var = _var_step(p_src_h, row_bf16_lane, hpk, lane, mu, cutlass.Uint32(n_full), v8_ok, True, n_tail, n_full, var)
                    var = _warp_reduce_sum(op, var)
                    rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(var, inv_d, p_eps)))
                else:
                    rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(acc1, inv_d, p_eps)))

                if cutlass.const_expr(do_stats):
                    if lane == cutlass.Uint32(0):
                        st_off = cutlass.Int64(row) << cutlass.Int64(2)
                        if cutlass.const_expr(is_ln):
                            op.st_g_f32(p_mean + st_off, mu)
                        op.st_g_f32(p_rstd + st_off, rs)

                # ---- Pass 2: Store y_bf16 + Row-MX8 (y_qr_u8 + y_sr_u8) ----
                if cutlass.const_expr(sp):
                    for s_i in cutlass.range_constexpr(n_iters):
                        rem_i = min(blks_per_step, n_blocks - s_i * blks_per_step)
                        _mx8_step_quant(
                            p_src_h, p_y, p_w_lane, p_b_lane, row_qr_lane, row_bf16_lane, sr_row_base_top,
                            hpk, lane, mu, rs, cutlass.Uint32(s_i), v8_ok, rem_i < blks_per_step, rem_i, s_i,
                        )
                else:
                    sr_in_tile = ((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | ((row & cutlass.Uint32(96)) >> cutlass.Uint32(3))
                    sr_row_base = p_y_sr + cutlass.Int64(row >> cutlass.Uint32(7)) * cutlass.Int64(rk * 512) + cutlass.Int64(sr_in_tile)
                    if cutlass.const_expr(n_full > 0):
                        for step_i in cutlass.range(n_full, unroll=1):
                            _mx8_step_quant(
                                p_src_h, p_y, p_w, p_b, p_y_qr, row_bf16_lane, sr_row_base,
                                hpk, lane, mu, rs, cutlass.Uint32(step_i), v8_ok, False, blks_per_step, -1,
                            )
                    if cutlass.const_expr(n_tail > 0):
                        _mx8_step_quant(
                            p_src_h, p_y, p_w, p_b, p_y_qr, row_bf16_lane, sr_row_base,
                            hpk, lane, mu, rs, cutlass.Uint32(n_full), v8_ok, True, n_tail, n_full,
                        )

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    meta = {
        "norm_kind": norm_kind, "d": di, "fused_add": do_add, "pdl": use_pdl,
        "dt_w": dt_w, "dt_b": dt_b, "save_stats": do_stats, "unit_offset": u_off,
        "use_v8": v8, "single_pass": sp,
    }
    z64 = cutlass.Int64(0)
    tail = (cutlass.Uint32(1), cutlass.Float32(1e-5), cutlass.Uint32(1), cuda_driver.CUstream(0))

    if not is_ln:
        # RMSNorm MX8: (p_x, [p_res], p_w, p_y, [p_h], p_y_qr, p_y_sr, [p_rstd], p_m, p_eps)
        if (not do_add) and (not do_stats):
            @cute.kernel
            def _kmr00(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
                _mx8_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
            @cute.jit
            def _lmr00(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kmr00(p_x, p_w, p_y, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
            return _lmr00, (z64, z64, z64, z64, z64, *tail), meta
        if (not do_add) and do_stats:
            @cute.kernel
            def _kmr01(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
                _mx8_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), p_y_qr, p_y_sr, cutlass.Int64(0), p_rstd, p_m, p_eps)
            @cute.jit
            def _lmr01(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kmr01(p_x, p_w, p_y, p_y_qr, p_y_sr, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
            return _lmr01, (z64, z64, z64, z64, z64, z64, *tail), meta
        if do_add and (not do_stats):
            @cute.kernel
            def _kmr10(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
                _mx8_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
            @cute.jit
            def _lmr10(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kmr10(p_x, p_res, p_w, p_y, p_h, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
            return _lmr10, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
        @cute.kernel
        def _kmr11(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, p_y_qr, p_y_sr, cutlass.Int64(0), p_rstd, p_m, p_eps)
        @cute.jit
        def _lmr11(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kmr11(p_x, p_res, p_w, p_y, p_h, p_y_qr, p_y_sr, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lmr11, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta

    # LayerNorm MX8: (p_x, [p_res], p_w, [p_b], p_y, [p_h], p_y_qr, p_y_sr, [p_mean, p_rstd], p_m, p_eps)
    if (not do_add) and (not has_bias) and (not do_stats):
        @cute.kernel
        def _kml000(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
        @cute.jit
        def _lml000(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml000(p_x, p_w, p_y, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml000, (z64, z64, z64, z64, z64, *tail), meta
    if (not do_add) and (not has_bias) and do_stats:
        @cute.kernel
        def _kml001(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, cutlass.Int64(0), p_w, cutlass.Int64(0), p_y, cutlass.Int64(0), p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps)
        @cute.jit
        def _lml001(p_x: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml001(p_x, p_w, p_y, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml001, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not do_add) and has_bias and (not do_stats):
        @cute.kernel
        def _kml010(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, cutlass.Int64(0), p_w, p_b, p_y, cutlass.Int64(0), p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
        @cute.jit
        def _lml010(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml010(p_x, p_w, p_b, p_y, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml010, (z64, z64, z64, z64, z64, z64, *tail), meta
    if (not do_add) and has_bias and do_stats:
        @cute.kernel
        def _kml011(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, cutlass.Int64(0), p_w, p_b, p_y, cutlass.Int64(0), p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps)
        @cute.jit
        def _lml011(p_x: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml011(p_x, p_w, p_b, p_y, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml011, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if do_add and (not has_bias) and (not do_stats):
        @cute.kernel
        def _kml100(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
        @cute.jit
        def _lml100(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml100(p_x, p_res, p_w, p_y, p_h, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml100, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if do_add and (not has_bias) and do_stats:
        @cute.kernel
        def _kml101(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, p_res, p_w, cutlass.Int64(0), p_y, p_h, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps)
        @cute.jit
        def _lml101(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml101(p_x, p_res, p_w, p_y, p_h, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml101, (z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if do_add and has_bias and (not do_stats):
        @cute.kernel
        def _kml110(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
            _mx8_body(p_x, p_res, p_w, p_b, p_y, p_h, p_y_qr, p_y_sr, cutlass.Int64(0), cutlass.Int64(0), p_m, p_eps)
        @cute.jit
        def _lml110(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kml110(p_x, p_res, p_w, p_b, p_y, p_h, p_y_qr, p_y_sr, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
        return _lml110, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    @cute.kernel
    def _kml111(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32):
        _mx8_body(p_x, p_res, p_w, p_b, p_y, p_h, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps)
    @cute.jit
    def _lml111(p_x: cutlass.Int64, p_res: cutlass.Int64, p_w: cutlass.Int64, p_b: cutlass.Int64, p_y: cutlass.Int64, p_h: cutlass.Int64, p_y_qr: cutlass.Int64, p_y_sr: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_m: cutlass.Uint32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
        _kml111(p_x, p_res, p_w, p_b, p_y, p_h, p_y_qr, p_y_sr, p_mean, p_rstd, p_m, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)
    return _lml111, (z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta


# =============================================================================
# 3. Unified Persistent-CTA [Add+]RMSNorm & [Add+]LayerNorm Backward
# =============================================================================


def make_norm_bwd(
    norm_kind: str = "rms",
    with_dh_in: bool = False,
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    two_dx_out: bool = False,
    need_dw: bool = True,
    need_db: bool = False,
    lanes_per_row: int = 96,
    n_blocks: int = 1,
    blk_elems: int = 8,
    max_d: int = 768,
    bx: int = 576,
    dt_grad: str = "bfloat16",
    dt_dx: str = "bfloat16",
    use_v8: bool = False,
    unit_offset: bool = False,
    min_blocks_per_mp: int = 0,
):
    """Unified CuTe DSL factory for persistent-CTA ``[Add+]RMSNorm`` and ``[Add+]LayerNorm`` backward.

    Covers all R110 modes (``q8v4``, ``h16v4``, ``w32v4``, ``g64v4``, ``g96v4``, ``g128v4``,
    ``c256v4x1/2``, ``c256v2x1/2/4``) AND all legacy 256T multirow/chunk modes
    (``60, 64, 124, 128, 252, 256, 508, 512, 1, 2, 4``).
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    nop = _norm_ops()
    is_ln = norm_kind == "ln"
    dhi = bool(with_dh_in)
    two_out = bool(two_dx_out)
    ndw = bool(need_dw)
    ndb = is_ln and bool(need_db)
    u_off = (not is_ln) and bool(unit_offset)
    lpr = int(lanes_per_row)
    n_blk = int(n_blocks)
    be = int(blk_elems)
    md = int(max_d)
    block_x = int(bx)
    min_ctas = int(min_blocks_per_mp)
    rows_per_cta = block_x // lpr
    is_subwarp = lpr < 32
    is_single_warp = lpr == 32
    is_multiwarp = lpr > 32
    is_multigroup = is_multiwarp and (rows_per_cta > 1)
    is_cta_row = rows_per_cta == 1
    warps_per_row = lpr // 32 if is_multiwarp else 1
    vec_elems = n_blk * be
    n_pairs_blk = be // 2
    cache_in_regs = n_blk == 1
    need_f32_off = (dt_grad == "float32") or (dt_dx == "float32")
    w_lowp = dt_w in _LOWP
    g_lowp = dt_grad in _LOWP
    dx_lowp = dt_dx in _LOWP
    cache_w_in_regs = cache_in_regs and not (is_cta_row and (not w_lowp) and (not g_lowp))
    stream_w_f32 = (not cache_w_in_regs) and (not w_lowp) and (not g_lowp)
    v8 = bool(use_v8)
    hoist_dh_in = bool(is_multigroup and dhi and cache_in_regs and g_lowp and dx_lowp and (be == 8))
    pipe_mg = bool((not is_ln) and is_multigroup and (not dhi) and cache_in_regs and g_lowp and (be == 8) and (rows_per_cta == 3))
    elem_stride_b = 16 if be == 8 else 8
    f32_stride_b = 32 if be == 8 else 16
    d_shift = 3 if be == 8 else 2

    mg_sm_slots = (rows_per_cta - 1) if is_multigroup else 0
    n_sm_slots = 8 if (not is_multiwarp) else mg_sm_slots
    sm_acc_elems = n_sm_slots * md
    sm_dot_elems = (128 if is_multigroup else 32) if is_ln else (64 if is_multigroup else 16)

    @cute.jit
    def _load_w(p_w, ci_idx, wpk, wf, w_v8_ok):
        if cutlass.const_expr(w_lowp):
            w_addr = p_w + cutlass.Int64(ci_idx) * cutlass.Int64(elem_stride_b)
            if cutlass.const_expr(be == 8):
                w4 = op.ld_g_v4_b32(w_addr, l2_256b=v8)
                for pi in cutlass.range_constexpr(4):
                    wpk[pi] = w4[pi]
            else:
                w2 = op.ld_g_v2_b32(w_addr, l2_256b=v8)
                wpk[0] = w2[0]
                wpk[1] = w2[1]
        else:
            w_addr = p_w + cutlass.Int64(ci_idx) * cutlass.Int64(f32_stride_b)
            if cutlass.const_expr(v8 and (be == 8)):
                if w_v8_ok:
                    w8 = op.ld_g_v8_f32(w_addr, l2_256b=True)
                    for ei in cutlass.range_constexpr(8):
                        wf[ei] = w8[ei]
                else:
                    w03 = op.ld_g_v4_f32(w_addr, l2_256b=True)
                    w47 = op.ld_g_v4_f32(w_addr + cutlass.Int64(16), l2_256b=True)
                    for ei in cutlass.range_constexpr(4):
                        wf[ei] = w03[ei]
                        wf[ei + 4] = w47[ei]
            else:
                w03 = op.ld_g_v4_f32(w_addr, l2_256b=v8)
                for ei in cutlass.range_constexpr(4):
                    wf[ei] = w03[ei]
                if cutlass.const_expr(be == 8):
                    w47 = op.ld_g_v4_f32(w_addr + cutlass.Int64(16), l2_256b=v8)
                    for ei in cutlass.range_constexpr(4):
                        wf[ei + 4] = w47[ei]

    @cute.jit
    def _load_and_accum_blk(
        p_h, p_dy, p_dh_in, p_w_blk, p_off_h, p_off_g, mn, rs, wpk, wf, hpk, dypk, dhipk, dw_reg, db_reg,
        elem_base_c: cutlass.Constexpr[int], cur_c1, cur_c2,
    ):
        one = cutlass.Float32(1.0)
        c1 = cur_c1
        c2 = cur_c2

        # Load h
        if cutlass.const_expr(be == 8):
            h4 = op.ld_g_v4_b32(p_h + p_off_h, l2_256b=v8)
            for pi in cutlass.range_constexpr(4):
                hpk[pi] = h4[pi]
        else:
            h2 = op.ld_g_v2_b32(p_h + p_off_h, l2_256b=v8)
            hpk[0] = h2[0]
            hpk[1] = h2[1]

        if cutlass.const_expr(not g_lowp):
            # FP32 dy: stream 4 floats at a time to keep register count low
            for sub_blk in cutlass.range_constexpr(be // 4):
                disp = cutlass.Int64(sub_blk * 16)
                dy4 = op.ld_g_v4_f32(p_dy + p_off_g + disp, l2_256b=v8)
                w4 = op.ld_g_v4_f32(p_w_blk + disp, l2_256b=v8) if cutlass.const_expr(stream_w_f32) else None
                for pi in cutlass.range_constexpr(2):
                    p_loc = 2 * sub_blk + pi
                    hv0, hv1 = _unpack_16x2(op, dt_x, hpk[p_loc])
                    if cutlass.const_expr(w_lowp):
                        wv0, wv1 = _unpack_16x2(op, dt_w, wpk[p_loc])
                    elif cutlass.const_expr(stream_w_f32):
                        wv0, wv1 = w4[2 * pi], w4[2 * pi + 1]
                    else:
                        wv0, wv1 = wf[4 * sub_blk + 2 * pi], wf[4 * sub_blk + 2 * pi + 1]
                    if cutlass.const_expr(u_off):
                        wv0 = wv0 + one
                        wv1 = wv1 + one
                    for sub in cutlass.range_constexpr(2):
                        j4 = 2 * pi + sub
                        e_idx = elem_base_c + 4 * sub_blk + j4
                        hv = hv0 if cutlass.const_expr(sub == 0) else hv1
                        wv = wv0 if cutlass.const_expr(sub == 0) else wv1
                        dyv = dy4[j4]
                        xh = (hv - mn) * rs if cutlass.const_expr(is_ln) else (hv * rs)
                        dyw = dyv * wv
                        if cutlass.const_expr(is_ln):
                            c1 = c1 + dyw
                            c2 = op.fma_rn_f32(dyw, xh, c2)
                        else:
                            c1 = op.fma_rn_f32(dyw, xh, c1)
                        if cutlass.const_expr(ndw):
                            dw_reg[e_idx] = op.fma_rn_f32(dyv, xh, dw_reg[e_idx])
                        if cutlass.const_expr(ndb):
                            db_reg[e_idx] = db_reg[e_idx] + dyv
        else:
            # Low-precision dy (+ hoisted dh_in before named barrier!)
            if cutlass.const_expr(be == 8):
                dy4 = op.ld_g_v4_b32(p_dy + p_off_g, l2_256b=v8)
                for pi in cutlass.range_constexpr(4):
                    dypk[pi] = dy4[pi]
                if cutlass.const_expr(hoist_dh_in):
                    di4 = op.ld_g_v4_b32(p_dh_in + p_off_g, l2_256b=v8)
                    for pi in cutlass.range_constexpr(4):
                        dhipk[pi] = di4[pi]
            else:
                dy2 = op.ld_g_v2_b32(p_dy + p_off_g, l2_256b=v8)
                dypk[0] = dy2[0]
                dypk[1] = dy2[1]

            if cutlass.const_expr(not is_ln):
                c1a = c1
                c1b = cutlass.Float32(0.0)
                for pi in cutlass.range_constexpr(n_pairs_blk):
                    hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                    dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                    if cutlass.const_expr(w_lowp):
                        wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                    else:
                        wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                    if cutlass.const_expr(u_off):
                        wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                    xh0, xh1 = cute.arch.mul_packed_f32x2((hv0, hv1), (rs, rs))
                    dyw0, dyw1 = cute.arch.mul_packed_f32x2((dy0, dy1), (wv0, wv1))
                    c1a, c1b = cute.arch.fma_packed_f32x2((dyw0, dyw1), (xh0, xh1), (c1a, c1b))
                    if cutlass.const_expr(ndw):
                        e0 = elem_base_c + 2 * pi
                        dw0, dw1 = cute.arch.fma_packed_f32x2((dy0, dy1), (xh0, xh1), (dw_reg[e0], dw_reg[e0 + 1]))
                        dw_reg[e0] = dw0
                        dw_reg[e0 + 1] = dw1
                c1 = c1a + c1b
            else:
                for pi in cutlass.range_constexpr(n_pairs_blk):
                    hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                    dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                    if cutlass.const_expr(w_lowp):
                        wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                    else:
                        wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                    for sub in cutlass.range_constexpr(2):
                        e_idx = elem_base_c + 2 * pi + sub
                        hv = hv0 if cutlass.const_expr(sub == 0) else hv1
                        wv = wv0 if cutlass.const_expr(sub == 0) else wv1
                        dyv = dy0 if cutlass.const_expr(sub == 0) else dy1
                        xh = (hv - mn) * rs
                        dyw = dyv * wv
                        c1 = c1 + dyw
                        c2 = op.fma_rn_f32(dyw, xh, c2)
                        if cutlass.const_expr(ndw):
                            dw_reg[e_idx] = op.fma_rn_f32(dyv, xh, dw_reg[e_idx])
                        if cutlass.const_expr(ndb):
                            db_reg[e_idx] = db_reg[e_idx] + dyv
        return c1, c2

    @cute.jit
    def _store_dx_blk(
        p_dy, p_dh_in, p_dx, p_dres, p_w_blk, p_off_g, p_off_dx, mn, rs, c1, c2, wpk, wf, hpk, dypk, dhipk,
    ):
        one = cutlass.Float32(1.0)
        gv = cute.make_rmem_tensor((4 if ((not g_lowp) or (not dx_lowp)) else 1,), cutlass.Float32)

        if cutlass.const_expr(not g_lowp):
            for sub_blk in cutlass.range_constexpr(be // 4):
                disp = cutlass.Int64(sub_blk * 16)
                dy4 = op.ld_g_v4_f32(p_dy + p_off_g + disp, l2_256b=v8)
                w4 = op.ld_g_v4_f32(p_w_blk + disp, l2_256b=v8) if cutlass.const_expr(stream_w_f32) else None
                for pi in cutlass.range_constexpr(2):
                    p_loc = 2 * sub_blk + pi
                    hv0, hv1 = _unpack_16x2(op, dt_x, hpk[p_loc])
                    if cutlass.const_expr(w_lowp):
                        wv0, wv1 = _unpack_16x2(op, dt_w, wpk[p_loc])
                    elif cutlass.const_expr(stream_w_f32):
                        wv0, wv1 = w4[2 * pi], w4[2 * pi + 1]
                    else:
                        wv0, wv1 = wf[4 * sub_blk + 2 * pi], wf[4 * sub_blk + 2 * pi + 1]
                    if cutlass.const_expr(u_off):
                        wv0 = wv0 + one
                        wv1 = wv1 + one
                    for sub in cutlass.range_constexpr(2):
                        j4 = 2 * pi + sub
                        hv = hv0 if cutlass.const_expr(sub == 0) else hv1
                        wv = wv0 if cutlass.const_expr(sub == 0) else wv1
                        xh = (hv - mn) * rs if cutlass.const_expr(is_ln) else (hv * rs)
                        dyw = dy4[j4] * wv
                        if cutlass.const_expr(is_ln):
                            dxv = op.fma_rn_f32(-xh, c2, dyw - c1) * rs
                        else:
                            dxv = op.fma_rn_f32(-xh, c1, dyw) * rs
                        gv[j4] = dxv
                if cutlass.const_expr(dhi):
                    di4 = op.ld_g_v4_f32(p_dh_in + p_off_g + disp, l2_256b=v8)
                    for j4 in cutlass.range_constexpr(4):
                        gv[j4] = gv[j4] + di4[j4]
                if cutlass.const_expr(not dx_lowp):
                    op.st_g_v4_f32(p_dx + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
                    if cutlass.const_expr(two_out):
                        op.st_g_v4_f32(p_dres + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
                else:
                    hpk[2 * sub_blk] = _pack_16x2(op, dt_dx, gv[0], gv[1])
                    hpk[2 * sub_blk + 1] = _pack_16x2(op, dt_dx, gv[2], gv[3])
            if cutlass.const_expr(dx_lowp):
                if cutlass.const_expr(be == 8):
                    op.st_g_v4_b32(p_dx + p_off_dx, hpk[0], hpk[1], hpk[2], hpk[3])
                    if cutlass.const_expr(two_out):
                        op.st_g_v4_b32(p_dres + p_off_dx, hpk[0], hpk[1], hpk[2], hpk[3])
                else:
                    op.st_g_v2_b32(p_dx + p_off_dx, hpk[0], hpk[1])
                    if cutlass.const_expr(two_out):
                        op.st_g_v2_b32(p_dres + p_off_dx, hpk[0], hpk[1])
        else:
            if cutlass.const_expr(dhi and (not hoist_dh_in)):
                if cutlass.const_expr(be == 8):
                    di4 = op.ld_g_v4_b32(p_dh_in + p_off_g, l2_256b=v8)
                    for pi in cutlass.range_constexpr(4):
                        dhipk[pi] = di4[pi]
                else:
                    di2 = op.ld_g_v2_b32(p_dh_in + p_off_g, l2_256b=v8)
                    dhipk[0] = di2[0]
                    dhipk[1] = di2[1]

            if cutlass.const_expr(not dx_lowp):
                if cutlass.const_expr(not is_ln):
                    # Factored 3-op packed f32x2 math for FP32 dx output (w2_ag_rmsnorm_2048x768_bwd):
                    # dx = fma(dy * rs, w, h * (-((c1 * rs) * rs))) -> depth 2, saves 8 FMULs/row!
                    neg_c1_rs2 = -((c1 * rs) * rs)
                    for sub_blk in cutlass.range_constexpr(be // 4):
                        disp = cutlass.Int64(sub_blk * 16)
                        for pi in cutlass.range_constexpr(2):
                            p_loc = 2 * sub_blk + pi
                            hv0, hv1 = _unpack_16x2(op, dt_x, hpk[p_loc])
                            dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[p_loc])
                            if cutlass.const_expr(w_lowp):
                                wv0, wv1 = _unpack_16x2(op, dt_w, wpk[p_loc])
                            else:
                                wv0, wv1 = wf[4 * sub_blk + 2 * pi], wf[4 * sub_blk + 2 * pi + 1]
                            if cutlass.const_expr(u_off):
                                wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                            dyr0, dyr1 = cute.arch.mul_packed_f32x2((dy0, dy1), (rs, rs))
                            hc0, hc1 = cute.arch.mul_packed_f32x2((hv0, hv1), (neg_c1_rs2, neg_c1_rs2))
                            dx0, dx1 = cute.arch.fma_packed_f32x2((dyr0, dyr1), (wv0, wv1), (hc0, hc1))
                            if cutlass.const_expr(dhi):
                                di0, di1 = _unpack_16x2(op, dt_grad, dhipk[p_loc])
                                dx0, dx1 = cute.arch.add_packed_f32x2((dx0, dx1), (di0, di1))
                            gv[2 * pi] = dx0
                            gv[2 * pi + 1] = dx1
                        op.st_g_v4_f32(p_dx + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
                        if cutlass.const_expr(two_out):
                            op.st_g_v4_f32(p_dres + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
                else:
                    for sub_blk in cutlass.range_constexpr(be // 4):
                        disp = cutlass.Int64(sub_blk * 16)
                        for pi in cutlass.range_constexpr(2):
                            p_loc = 2 * sub_blk + pi
                            hv0, hv1 = _unpack_16x2(op, dt_x, hpk[p_loc])
                            dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[p_loc])
                            if cutlass.const_expr(w_lowp):
                                wv0, wv1 = _unpack_16x2(op, dt_w, wpk[p_loc])
                            else:
                                wv0, wv1 = wf[4 * sub_blk + 2 * pi], wf[4 * sub_blk + 2 * pi + 1]
                            di0, di1 = _unpack_16x2(op, dt_grad, dhipk[p_loc]) if cutlass.const_expr(dhi) else (cutlass.Float32(0.0), cutlass.Float32(0.0))
                            for sub in cutlass.range_constexpr(2):
                                j4 = 2 * pi + sub
                                hv = hv0 if cutlass.const_expr(sub == 0) else hv1
                                wv = wv0 if cutlass.const_expr(sub == 0) else wv1
                                dyv = dy0 if cutlass.const_expr(sub == 0) else dy1
                                div = di0 if cutlass.const_expr(sub == 0) else di1
                                xh = (hv - mn) * rs
                                dyw = dyv * wv
                                dxv = op.fma_rn_f32(-xh, c2, dyw - c1) * rs
                                if cutlass.const_expr(dhi):
                                    dxv = dxv + div
                                gv[j4] = dxv
                        op.st_g_v4_f32(p_dx + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
                        if cutlass.const_expr(two_out):
                            op.st_g_v4_f32(p_dres + p_off_dx + disp, gv[0], gv[1], gv[2], gv[3])
            else:
                if cutlass.const_expr(not is_ln):
                    # Factor rs into scalar neg_c1_rs2 = -((c1 * rs) * rs):
                    # dx = fma(dy * rs, w, h * neg_c1_rs2) -> 3 ops (depth 2) instead of 4 serial ops!
                    neg_c1_rs2 = -((c1 * rs) * rs)
                    for pi in cutlass.range_constexpr(n_pairs_blk):
                        hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                        dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                        if cutlass.const_expr(w_lowp):
                            wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                        else:
                            wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                        if cutlass.const_expr(u_off):
                            wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                        dyr0, dyr1 = cute.arch.mul_packed_f32x2((dy0, dy1), (rs, rs))
                        hc0, hc1 = cute.arch.mul_packed_f32x2((hv0, hv1), (neg_c1_rs2, neg_c1_rs2))
                        dx0, dx1 = cute.arch.fma_packed_f32x2((dyr0, dyr1), (wv0, wv1), (hc0, hc1))
                        if cutlass.const_expr(dhi):
                            di0, di1 = _unpack_16x2(op, dt_grad, dhipk[pi])
                            dx0, dx1 = cute.arch.add_packed_f32x2((dx0, dx1), (di0, di1))
                        hpk[pi] = _pack_16x2(op, dt_dx, dx0, dx1)
                else:
                    for pi in cutlass.range_constexpr(n_pairs_blk):
                        hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                        dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                        if cutlass.const_expr(w_lowp):
                            wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                        else:
                            wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                        di0, di1 = _unpack_16x2(op, dt_grad, dhipk[pi]) if cutlass.const_expr(dhi) else (cutlass.Float32(0.0), cutlass.Float32(0.0))
                        xh0 = (hv0 - mn) * rs
                        xh1 = (hv1 - mn) * rs
                        dyw0 = dy0 * wv0
                        dyw1 = dy1 * wv1
                        dx0 = op.fma_rn_f32(-xh0, c2, dyw0 - c1) * rs
                        dx1 = op.fma_rn_f32(-xh1, c2, dyw1 - c1) * rs
                        if cutlass.const_expr(dhi):
                            dx0 = dx0 + di0
                            dx1 = dx1 + di1
                        hpk[pi] = _pack_16x2(op, dt_dx, dx0, dx1)
                if cutlass.const_expr(be == 8):
                    op.st_g_v4_b32(p_dx + p_off_dx, hpk[0], hpk[1], hpk[2], hpk[3])
                    if cutlass.const_expr(two_out):
                        op.st_g_v4_b32(p_dres + p_off_dx, hpk[0], hpk[1], hpk[2], hpk[3])
                else:
                    op.st_g_v2_b32(p_dx + p_off_dx, hpk[0], hpk[1])
                    if cutlass.const_expr(two_out):
                        op.st_g_v2_b32(p_dres + p_off_dx, hpk[0], hpk[1])

    @cute.jit
    def _cta_fold_and_store(p_part, acc_reg, sm_acc, tid, cta, warp, rlane, rsub, p_d, d4, d_lim):
        row_off_f32 = (cutlass.Int64(cta) * cutlass.Int64(p_d)) << cutlass.Int64(2)
        part_v8_ok = cutlass.Boolean(False)
        if cutlass.const_expr(v8 and (be == 8)):
            part_v8_ok = ((cutlass.Uint32(p_part) & cutlass.Uint32(31)) | (p_d & cutlass.Uint32(7))) == cutlass.Uint32(0)
        if cutlass.const_expr(is_cta_row):
            for bi in cutlass.range_constexpr(n_blk):
                ci = tid + cutlass.Uint32(256 * bi)
                if ci < d_lim:
                    addr = p_part + row_off_f32 + cutlass.Int64(ci) * cutlass.Int64(f32_stride_b)
                    b = bi * be
                    if cutlass.const_expr(v8 and (be == 8)):
                        if part_v8_ok:
                            op.st_g_v8_f32(
                                addr,
                                acc_reg[b], acc_reg[b + 1], acc_reg[b + 2], acc_reg[b + 3],
                                acc_reg[b + 4], acc_reg[b + 5], acc_reg[b + 6], acc_reg[b + 7],
                            )
                        else:
                            op.st_g_v4_f32(addr, acc_reg[b], acc_reg[b + 1], acc_reg[b + 2], acc_reg[b + 3])
                            op.st_g_v4_f32(
                                addr + cutlass.Int64(16),
                                acc_reg[b + 4], acc_reg[b + 5], acc_reg[b + 6], acc_reg[b + 7],
                            )
                    else:
                        op.st_g_v4_f32(addr, acc_reg[b], acc_reg[b + 1], acc_reg[b + 2], acc_reg[b + 3])
                        if cutlass.const_expr(be == 8):
                            op.st_g_v4_f32(addr + cutlass.Int64(16), acc_reg[b + 4], acc_reg[b + 5], acc_reg[b + 6], acc_reg[b + 7])
        elif cutlass.const_expr(is_multigroup):
            half_el = lpr * 4
            sm_lane = cutlass.Int32(rlane << cutlass.Uint32(2))
            for start_g in cutlass.range_constexpr(1, rows_per_cta, mg_sm_slots):
                cnt_g = min(mg_sm_slots, rows_per_cta - start_g)
                if cutlass.const_expr(start_g > 1):
                    cute.arch.sync_threads()
                if cutlass.const_expr(cnt_g == 1):
                    if rsub == cutlass.Uint32(start_g):
                        for j in cutlass.range_constexpr(4):
                            sm_acc[sm_lane + cutlass.Int32(j)] = acc_reg[j]
                        if cutlass.const_expr(be == 8):
                            for j in cutlass.range_constexpr(4):
                                sm_acc[sm_lane + cutlass.Int32(half_el + j)] = acc_reg[j + 4]
                else:
                    if (rsub >= cutlass.Uint32(start_g)) and (rsub < cutlass.Uint32(start_g + cnt_g)):
                        base_sm = cutlass.Int32((rsub - cutlass.Uint32(start_g)) * cutlass.Uint32(md)) + sm_lane
                        for j in cutlass.range_constexpr(4):
                            sm_acc[base_sm + cutlass.Int32(j)] = acc_reg[j]
                        if cutlass.const_expr(be == 8):
                            for j in cutlass.range_constexpr(4):
                                sm_acc[base_sm + cutlass.Int32(half_el + j)] = acc_reg[j + 4]
                cute.arch.sync_threads()
                if (rsub == cutlass.Uint32(0)) and (rlane < d_lim):
                    for si in cutlass.range_constexpr(cnt_g):
                        slot_b = sm_lane + cutlass.Int32(si * md)
                        for j in cutlass.range_constexpr(4):
                            acc_reg[j] = acc_reg[j] + sm_acc[slot_b + cutlass.Int32(j)]
                        if cutlass.const_expr(be == 8):
                            for j in cutlass.range_constexpr(4):
                                acc_reg[j + 4] = acc_reg[j + 4] + sm_acc[slot_b + cutlass.Int32(half_el + j)]
            if (rsub == cutlass.Uint32(0)) and (rlane < d_lim):
                addr = p_part + row_off_f32 + cutlass.Int64(rlane) * cutlass.Int64(f32_stride_b)
                if cutlass.const_expr(v8 and (be == 8)):
                    if part_v8_ok:
                        op.st_g_v8_f32(
                            addr,
                            acc_reg[0], acc_reg[1], acc_reg[2], acc_reg[3],
                            acc_reg[4], acc_reg[5], acc_reg[6], acc_reg[7],
                        )
                    else:
                        op.st_g_v4_f32(addr, acc_reg[0], acc_reg[1], acc_reg[2], acc_reg[3])
                        op.st_g_v4_f32(addr + cutlass.Int64(16), acc_reg[4], acc_reg[5], acc_reg[6], acc_reg[7])
                else:
                    op.st_g_v4_f32(addr, acc_reg[0], acc_reg[1], acc_reg[2], acc_reg[3])
                    if cutlass.const_expr(be == 8):
                        op.st_g_v4_f32(addr + cutlass.Int64(16), acc_reg[4], acc_reg[5], acc_reg[6], acc_reg[7])
        else:
            # Sub-warp (q8v4, h16v4, 60) or single-warp (w32v4, 124, 252) -> fold into 8 warp slots
            if cutlass.const_expr(is_subwarp):
                if cutlass.const_expr(lpr == 8):
                    for ei in cutlass.range_constexpr(vec_elems):
                        acc_reg[ei] = acc_reg[ei] + op.ao.shfl_bfly_mask(acc_reg[ei], 16)
                        acc_reg[ei] = acc_reg[ei] + op.ao.shfl_bfly_mask(acc_reg[ei], 8)
                else:
                    for ei in cutlass.range_constexpr(vec_elems):
                        acc_reg[ei] = acc_reg[ei] + op.ao.shfl_bfly_mask(acc_reg[ei], 16)
            if (not cutlass.const_expr(is_subwarp)) or (rsub == cutlass.Uint32(0)):
                w_base = cutlass.Int32(warp * cutlass.Uint32(md))
                for bi in cutlass.range_constexpr(n_blk):
                    c_off = cutlass.Int32((rlane + cutlass.Uint32(bi * lpr)) * cutlass.Uint32(be))
                    for j in cutlass.range_constexpr(be):
                        sm_acc[w_base + c_off + cutlass.Int32(j)] = acc_reg[bi * be + j]
            cute.arch.sync_threads()
            if tid < d4:
                t_off = cutlass.Int32(tid << cutlass.Uint32(2))
                g0 = sm_acc[t_off]
                g1 = sm_acc[t_off + cutlass.Int32(1)]
                g2 = sm_acc[t_off + cutlass.Int32(2)]
                g3 = sm_acc[t_off + cutlass.Int32(3)]
                for si in cutlass.range_constexpr(1, n_sm_slots):
                    sb = t_off + cutlass.Int32(si * md)
                    g0 = g0 + sm_acc[sb]
                    g1 = g1 + sm_acc[sb + cutlass.Int32(1)]
                    g2 = g2 + sm_acc[sb + cutlass.Int32(2)]
                    g3 = g3 + sm_acc[sb + cutlass.Int32(3)]
                op.st_g_v4_f32(p_part + row_off_f32 + (cutlass.Int64(tid) << cutlass.Int64(4)), g0, g1, g2, g3)

    @cute.jit
    def _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d, sm_dot, sm_acc):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        d4 = p_d >> cutlass.Uint32(2)
        d_lim = p_d >> cutlass.Uint32(d_shift)
        w_v8_ok = cutlass.Boolean(False)
        if cutlass.const_expr(v8 and (be == 8) and (not w_lowp) and (not stream_w_f32)):
            w_v8_ok = (cutlass.Uint32(p_w) & cutlass.Uint32(31)) == cutlass.Uint32(0)
        zf = cutlass.Float32(0.0)

        rlane = cutlass.Uint32(0)
        rsub = cutlass.Uint32(0)
        grp_w0 = cutlass.Uint32(0)
        bar_id = cutlass.Int32(1)
        row_base = cutlass.Uint32(0)
        row = cutlass.Uint32(0)
        row_step = cutlass.Uint32(0)
        ping = cutlass.Uint32(0)

        if cutlass.const_expr(is_subwarp):
            rlane = tid & cutlass.Uint32(lpr - 1)
            rsub = lane >> cutlass.Uint32(lpr.bit_length() - 1)
            rpw_sh = (32 // lpr).bit_length() - 1
            rpc_sh = rows_per_cta.bit_length() - 1
            row_base = (warp * p_gx + cta) << cutlass.Uint32(rpw_sh)
            row_step = p_gx << cutlass.Uint32(rpc_sh)
        elif cutlass.const_expr(is_single_warp):
            rlane = lane
            rsub = cutlass.Uint32(0)
            row = warp * p_gx + cta
            row_step = p_gx << cutlass.Uint32(3)
        elif cutlass.const_expr(is_cta_row):
            rlane = tid
            rsub = cutlass.Uint32(0)
            row = cta
            row_step = p_gx
        else:
            # is_multigroup
            if cutlass.const_expr((warps_per_row & (warps_per_row - 1)) == 0):
                rlane = tid & cutlass.Uint32(lpr - 1)
                rsub = tid >> cutlass.Uint32(lpr.bit_length() - 1)
                grp_w0 = rsub << cutlass.Uint32(warps_per_row.bit_length() - 1)
            else:
                rsub = warp // cutlass.Uint32(warps_per_row)
                grp_w0 = rsub * cutlass.Uint32(warps_per_row)
                rlane = ((warp - grp_w0) << cutlass.Uint32(5)) | lane
            bar_id = cutlass.Int32(rsub + cutlass.Uint32(1))
            row = rsub * p_gx + cta
            row_step = p_gx * cutlass.Uint32(rows_per_cta)

        wpk = cute.make_rmem_tensor((n_pairs_blk if w_lowp else 1,), cutlass.Uint32)
        wf = cute.make_rmem_tensor((be if ((not w_lowp) and (not stream_w_f32)) else 1,), cutlass.Float32)
        hpk = cute.make_rmem_tensor((n_pairs_blk,), cutlass.Uint32)
        dypk = cute.make_rmem_tensor((n_pairs_blk if g_lowp else 1,), cutlass.Uint32)
        dhipk = cute.make_rmem_tensor((n_pairs_blk if (dhi and g_lowp) else 1,), cutlass.Uint32)
        hpk_n = cute.make_rmem_tensor((4 if pipe_mg else 1,), cutlass.Uint32)
        dypk_n = cute.make_rmem_tensor((4 if pipe_mg else 1,), cutlass.Uint32)
        dw_reg = cute.make_rmem_tensor((vec_elems if ndw else 1,), cutlass.Float32)
        db_reg = cute.make_rmem_tensor((vec_elems if ndb else 1,), cutlass.Float32)

        if cutlass.const_expr(cache_w_in_regs):
            if cutlass.const_expr(w_lowp):
                for pi in cutlass.range_constexpr(n_pairs_blk):
                    wpk[pi] = cutlass.Uint32(0)
            else:
                for ei in cutlass.range_constexpr(be):
                    wf[ei] = zf
        if cutlass.const_expr(ndw):
            for ei in cutlass.range_constexpr(vec_elems):
                dw_reg[ei] = zf
        if cutlass.const_expr(ndb):
            for ei in cutlass.range_constexpr(vec_elems):
                db_reg[ei] = zf

        op.ao.griddepcontrol_wait()

        if cutlass.const_expr(cache_w_in_regs):
            if rlane < d_lim:
                _load_w(p_w, rlane, wpk, wf, w_v8_ok)

        # ---- Persistent CTA row loop ----
        if cutlass.const_expr(pipe_mg):
            # Software-pipelined multi-group RMSNorm backward (g96v4 288T): prefetches next row
            # h/dy/rstd BEFORE the per-group named barrier & dx stores to hide DRAM latency.
            one = cutlass.Float32(1.0)
            rlane_ok = rlane < d_lim
            step_el = cutlass.Int64(row_step) * cutlass.Int64(p_d)
            step_b16 = step_el << cutlass.Int64(1)
            step_dx = step_el << cutlass.Int64(1 if dx_lowp else 2)
            step_st = cutlass.Int64(row_step) << cutlass.Int64(2)
            row_el0 = cutlass.Int64(row) * cutlass.Int64(p_d)
            col_b16 = cutlass.Int64(rlane) << cutlass.Int64(4)
            col_dx = cutlass.Int64(rlane) << cutlass.Int64(4 if dx_lowp else 5)
            ptr_h = p_h + (row_el0 << cutlass.Int64(1)) + col_b16
            ptr_dy = p_dy + (row_el0 << cutlass.Int64(1)) + col_b16
            ptr_dx = p_dx + (row_el0 << cutlass.Int64(1 if dx_lowp else 2)) + col_dx
            ptr_dres = (p_dres + (row_el0 << cutlass.Int64(1 if dx_lowp else 2)) + col_dx) if cutlass.const_expr(two_out) else cutlass.Int64(0)
            ptr_rs = p_rstd + (cutlass.Int64(row) << cutlass.Int64(2))
            gv = cute.make_rmem_tensor((4 if (not dx_lowp) else 1,), cutlass.Float32)

            rs = zf
            if row < p_m:
                rs = op.ld_g_f32(ptr_rs)
                if rlane_ok:
                    h4 = op.ld_g_v4_b32(ptr_h, l2_256b=v8)
                    dy4 = op.ld_g_v4_b32(ptr_dy, l2_256b=v8)
                    for pi in cutlass.range_constexpr(4):
                        hpk[pi] = h4[pi]
                        dypk[pi] = dy4[pi]

            while row < p_m:
                next_row = row + row_step
                has_next = next_row < p_m
                c1a = zf
                c1b = zf
                if rlane_ok:
                    for pi in cutlass.range_constexpr(4):
                        hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                        dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                        if cutlass.const_expr(w_lowp):
                            wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                        else:
                            wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                        if cutlass.const_expr(u_off):
                            wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                        xh0, xh1 = cute.arch.mul_packed_f32x2((hv0, hv1), (rs, rs))
                        dyw0, dyw1 = cute.arch.mul_packed_f32x2((dy0, dy1), (wv0, wv1))
                        c1a, c1b = cute.arch.fma_packed_f32x2((dyw0, dyw1), (xh0, xh1), (c1a, c1b))
                        if cutlass.const_expr(ndw):
                            dw0, dw1 = cute.arch.fma_packed_f32x2((dy0, dy1), (xh0, xh1), (dw_reg[2 * pi], dw_reg[2 * pi + 1]))
                            dw_reg[2 * pi] = dw0
                            dw_reg[2 * pi + 1] = dw1
                c1 = c1a + c1b
                c1 = c1 + op.ao.shfl_bfly_mask(c1, 16)
                c1 = c1 + op.ao.shfl_bfly_mask(c1, 8)
                c1 = c1 + op.ao.shfl_bfly_mask(c1, 4)
                c1 = c1 + op.ao.shfl_bfly_mask(c1, 2)
                c1 = c1 + op.ao.shfl_bfly_mask(c1, 1)
                if lane == cutlass.Uint32(0):
                    sm_dot[cutlass.Int32(ping + warp)] = c1

                rs_n = zf
                if has_next:
                    rs_n = op.ld_g_f32(ptr_rs + step_st)
                    if rlane_ok:
                        nh4 = op.ld_g_v4_b32(ptr_h + step_b16, l2_256b=v8)
                        ndy4 = op.ld_g_v4_b32(ptr_dy + step_b16, l2_256b=v8)
                        for pi in cutlass.range_constexpr(4):
                            hpk_n[pi] = nh4[pi]
                            dypk_n[pi] = ndy4[pi]

                if rsub == cutlass.Uint32(0):
                    nop.bar_sync_const(1, lpr)
                elif rsub == cutlass.Uint32(1):
                    nop.bar_sync_const(2, lpr)
                else:
                    nop.bar_sync_const(3, lpr)

                base_r = cutlass.Int32(grp_w0 + ping)
                c1 = sm_dot[base_r]
                for wi in cutlass.range_constexpr(1, warps_per_row):
                    c1 = c1 + sm_dot[base_r + cutlass.Int32(wi)]
                ping = ping ^ cutlass.Uint32(32)
                c1 = c1 * p_inv_d

                if rlane_ok:
                    neg_c1_rs2 = -((c1 * rs) * rs)
                    if cutlass.const_expr(not dx_lowp):
                        for sub_blk in cutlass.range_constexpr(2):
                            disp = cutlass.Int64(sub_blk * 16)
                            for pi in cutlass.range_constexpr(2):
                                p_loc = 2 * sub_blk + pi
                                hv0, hv1 = _unpack_16x2(op, dt_x, hpk[p_loc])
                                dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[p_loc])
                                if cutlass.const_expr(w_lowp):
                                    wv0, wv1 = _unpack_16x2(op, dt_w, wpk[p_loc])
                                else:
                                    wv0, wv1 = wf[2 * p_loc], wf[2 * p_loc + 1]
                                if cutlass.const_expr(u_off):
                                    wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                                dyr0, dyr1 = cute.arch.mul_packed_f32x2((dy0, dy1), (rs, rs))
                                hc0, hc1 = cute.arch.mul_packed_f32x2((hv0, hv1), (neg_c1_rs2, neg_c1_rs2))
                                dx0, dx1 = cute.arch.fma_packed_f32x2((dyr0, dyr1), (wv0, wv1), (hc0, hc1))
                                gv[2 * pi] = dx0
                                gv[2 * pi + 1] = dx1
                            op.st_g_v4_f32(ptr_dx + disp, gv[0], gv[1], gv[2], gv[3])
                            if cutlass.const_expr(two_out):
                                op.st_g_v4_f32(ptr_dres + disp, gv[0], gv[1], gv[2], gv[3])
                    else:
                        for pi in cutlass.range_constexpr(4):
                            hv0, hv1 = _unpack_16x2(op, dt_x, hpk[pi])
                            dy0, dy1 = _unpack_16x2(op, dt_grad, dypk[pi])
                            if cutlass.const_expr(w_lowp):
                                wv0, wv1 = _unpack_16x2(op, dt_w, wpk[pi])
                            else:
                                wv0, wv1 = wf[2 * pi], wf[2 * pi + 1]
                            if cutlass.const_expr(u_off):
                                wv0, wv1 = cute.arch.add_packed_f32x2((wv0, wv1), (one, one))
                            dyr0, dyr1 = cute.arch.mul_packed_f32x2((dy0, dy1), (rs, rs))
                            hc0, hc1 = cute.arch.mul_packed_f32x2((hv0, hv1), (neg_c1_rs2, neg_c1_rs2))
                            dx0, dx1 = cute.arch.fma_packed_f32x2((dyr0, dyr1), (wv0, wv1), (hc0, hc1))
                            hpk[pi] = _pack_16x2(op, dt_dx, dx0, dx1)
                        op.st_g_v4_b32(ptr_dx, hpk[0], hpk[1], hpk[2], hpk[3])
                        if cutlass.const_expr(two_out):
                            op.st_g_v4_b32(ptr_dres, hpk[0], hpk[1], hpk[2], hpk[3])
                    for pi in cutlass.range_constexpr(4):
                        hpk[pi] = hpk_n[pi]
                        dypk[pi] = dypk_n[pi]
                rs = rs_n
                ptr_h = ptr_h + step_b16
                ptr_dy = ptr_dy + step_b16
                ptr_dx = ptr_dx + step_dx
                if cutlass.const_expr(two_out):
                    ptr_dres = ptr_dres + step_dx
                ptr_rs = ptr_rs + step_st
                row = next_row
        else:
            while (row_base < p_m) if cutlass.const_expr(is_subwarp) else (row < p_m):
                if cutlass.const_expr(is_subwarp):
                    cur_row = row_base + rsub
                    row_ok = cur_row < p_m
                else:
                    cur_row = row
                    row_ok = True

                c1 = zf
                c2 = zf
                mn = zf
                rs = zf
                row_off = cutlass.Int64(0)

                if (not cutlass.const_expr(is_subwarp)) or row_ok:
                    st_off = cutlass.Int64(cur_row) << cutlass.Int64(2)
                    if cutlass.const_expr(is_ln):
                        mn = op.ld_g_f32(p_mean + st_off)
                    rs = op.ld_g_f32(p_rstd + st_off)
                    row_off = (cutlass.Int64(cur_row) * cutlass.Int64(p_d)) << cutlass.Int64(1)

                    if cutlass.const_expr(n_blk == 1):
                        if rlane < d_lim:
                            p_off_h = row_off + cutlass.Int64(rlane) * cutlass.Int64(elem_stride_b)
                            g_ptr_off = ((row_off << cutlass.Int64(1)) + cutlass.Int64(rlane) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(not g_lowp) else p_off_h
                            p_w_blk = (p_w + cutlass.Int64(rlane) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(stream_w_f32) else cutlass.Int64(0)
                            if cutlass.const_expr((not cache_w_in_regs) and (not stream_w_f32)):
                                _load_w(p_w, rlane, wpk, wf, w_v8_ok)
                            c1, c2 = _load_and_accum_blk(
                                p_h, p_dy, p_dh_in, p_w_blk, p_off_h, g_ptr_off, mn, rs,
                                wpk, wf, hpk, dypk, dhipk, dw_reg, db_reg, 0, c1, c2,
                            )
                    else:
                        for bi in cutlass.range_constexpr(n_blk):
                            ci = rlane + cutlass.Uint32(lpr * bi)
                            if ci < d_lim:
                                p_off_h = row_off + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b)
                                g_ptr_off = ((row_off << cutlass.Int64(1)) + cutlass.Int64(ci) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(not g_lowp) else p_off_h
                                p_w_blk = (p_w + cutlass.Int64(ci) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(stream_w_f32) else cutlass.Int64(0)
                                if cutlass.const_expr(not stream_w_f32):
                                    _load_w(p_w, ci, wpk, wf, w_v8_ok)
                                c1, c2 = _load_and_accum_blk(
                                    p_h, p_dy, p_dh_in, p_w_blk, p_off_h, g_ptr_off, mn, rs,
                                    wpk, wf, hpk, dypk, dhipk, dw_reg, db_reg, bi * be, c1, c2,
                                )

                # ---- Row reduction for dot (RMS) or (c1, c2) (LN) ----
                shfl_max = min(lpr // 2, 16)
                if cutlass.const_expr(shfl_max >= 16):
                    c1 = c1 + op.ao.shfl_bfly_mask(c1, 16)
                    if cutlass.const_expr(is_ln):
                        c2 = c2 + op.ao.shfl_bfly_mask(c2, 16)
                if cutlass.const_expr(shfl_max >= 8):
                    c1 = c1 + op.ao.shfl_bfly_mask(c1, 8)
                    if cutlass.const_expr(is_ln):
                        c2 = c2 + op.ao.shfl_bfly_mask(c2, 8)
                if cutlass.const_expr(shfl_max >= 4):
                    c1 = c1 + op.ao.shfl_bfly_mask(c1, 4)
                    if cutlass.const_expr(is_ln):
                        c2 = c2 + op.ao.shfl_bfly_mask(c2, 4)
                if cutlass.const_expr(shfl_max >= 2):
                    c1 = c1 + op.ao.shfl_bfly_mask(c1, 2)
                    if cutlass.const_expr(is_ln):
                        c2 = c2 + op.ao.shfl_bfly_mask(c2, 2)
                if cutlass.const_expr(shfl_max >= 1):
                    c1 = c1 + op.ao.shfl_bfly_mask(c1, 1)
                    if cutlass.const_expr(is_ln):
                        c2 = c2 + op.ao.shfl_bfly_mask(c2, 1)

                if cutlass.const_expr(is_multiwarp):
                    c2_off = 32 if is_multigroup else 8
                    ping_xor = (64 if is_multigroup else 16) if is_ln else (32 if is_multigroup else 8)
                    if lane == cutlass.Uint32(0):
                        slot_w = cutlass.Int32(ping + warp)
                        sm_dot[slot_w] = c1
                        if cutlass.const_expr(is_ln):
                            sm_dot[slot_w + cutlass.Int32(c2_off)] = c2
                    if cutlass.const_expr(is_multigroup):
                        if cutlass.const_expr((not is_ln) and (rows_per_cta <= 7)):
                            # Static named barriers 1..rows_per_cta keep barrier 0 CTA-only and
                            # EIATTR_NUM_BARRIERS == rows_per_cta + 1 (<= 8), unlocking 2+ CTAs/SM
                            # (vs dynamic bar_id forcing EIATTR_NUM_BARRIERS = 16 -> 1 CTA/SM).
                            if cutlass.const_expr(rows_per_cta == 2):
                                if rsub == cutlass.Uint32(0):
                                    nop.bar_sync_const(1, lpr)
                                else:
                                    nop.bar_sync_const(2, lpr)
                            elif cutlass.const_expr(rows_per_cta == 3):
                                if rsub == cutlass.Uint32(0):
                                    nop.bar_sync_const(1, lpr)
                                elif rsub == cutlass.Uint32(1):
                                    nop.bar_sync_const(2, lpr)
                                else:
                                    nop.bar_sync_const(3, lpr)
                            elif cutlass.const_expr(rows_per_cta == 4):
                                if rsub == cutlass.Uint32(0):
                                    nop.bar_sync_const(1, lpr)
                                elif rsub == cutlass.Uint32(1):
                                    nop.bar_sync_const(2, lpr)
                                elif rsub == cutlass.Uint32(2):
                                    nop.bar_sync_const(3, lpr)
                                else:
                                    nop.bar_sync_const(4, lpr)
                            elif cutlass.const_expr(rows_per_cta == 6):
                                if rsub == cutlass.Uint32(0):
                                    nop.bar_sync_const(1, lpr)
                                elif rsub == cutlass.Uint32(1):
                                    nop.bar_sync_const(2, lpr)
                                elif rsub == cutlass.Uint32(2):
                                    nop.bar_sync_const(3, lpr)
                                elif rsub == cutlass.Uint32(3):
                                    nop.bar_sync_const(4, lpr)
                                elif rsub == cutlass.Uint32(4):
                                    nop.bar_sync_const(5, lpr)
                                else:
                                    nop.bar_sync_const(6, lpr)
                            else:
                                op.bar_sync_id_const(bar_id, lpr)
                        else:
                            op.bar_sync_id_const(bar_id, lpr)
                    else:
                        cute.arch.sync_threads()
                    base_r = cutlass.Int32(ping) if cutlass.const_expr(is_cta_row) else cutlass.Int32(grp_w0 + ping)
                    c1 = sm_dot[base_r]
                    if cutlass.const_expr(is_ln):
                        c2 = sm_dot[base_r + cutlass.Int32(c2_off)]
                    for wi in cutlass.range_constexpr(1, warps_per_row):
                        c1 = c1 + sm_dot[base_r + cutlass.Int32(wi)]
                        if cutlass.const_expr(is_ln):
                            c2 = c2 + sm_dot[base_r + cutlass.Int32(c2_off + wi)]
                    ping = ping ^ cutlass.Uint32(ping_xor)

                c1 = c1 * p_inv_d
                if cutlass.const_expr(is_ln):
                    c2 = c2 * p_inv_d

                # ---- Pass 2: Recompute and store dx (+ optional dres) ----
                if (not cutlass.const_expr(is_subwarp)) or row_ok:
                    if cutlass.const_expr(n_blk == 1):
                        if rlane < d_lim:
                            p_off_h2 = row_off + cutlass.Int64(rlane) * cutlass.Int64(elem_stride_b)
                            p_off_g2 = ((row_off << cutlass.Int64(1)) + cutlass.Int64(rlane) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(need_f32_off) else p_off_h2
                            g_ptr_off = p_off_g2 if cutlass.const_expr(not g_lowp) else p_off_h2
                            dx_ptr_off = p_off_g2 if cutlass.const_expr(not dx_lowp) else p_off_h2
                            p_w_blk = (p_w + cutlass.Int64(rlane) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(stream_w_f32) else cutlass.Int64(0)
                            if cutlass.const_expr((not cache_w_in_regs) and (not stream_w_f32)):
                                _load_w(p_w, rlane, wpk, wf, w_v8_ok)
                            _store_dx_blk(
                                p_dy, p_dh_in, p_dx, p_dres, p_w_blk, g_ptr_off, dx_ptr_off,
                                mn, rs, c1, c2, wpk, wf, hpk, dypk, dhipk,
                            )
                    else:
                        for bi in cutlass.range_constexpr(n_blk):
                            ci = rlane + cutlass.Uint32(lpr * bi)
                            if ci < d_lim:
                                p_off_h = row_off + cutlass.Int64(ci) * cutlass.Int64(elem_stride_b)
                                p_off_g = ((row_off << cutlass.Int64(1)) + cutlass.Int64(ci) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(need_f32_off) else p_off_h
                                g_ptr_off = p_off_g if cutlass.const_expr(not g_lowp) else p_off_h
                                dx_ptr_off = p_off_g if cutlass.const_expr(not dx_lowp) else p_off_h
                                p_w_blk = (p_w + cutlass.Int64(ci) * cutlass.Int64(f32_stride_b)) if cutlass.const_expr(stream_w_f32) else cutlass.Int64(0)
                                if cutlass.const_expr(not stream_w_f32):
                                    _load_w(p_w, ci, wpk, wf, w_v8_ok)
                                if cutlass.const_expr(be == 8):
                                    h4 = op.ld_g_v4_b32(p_h + p_off_h, l2_256b=v8)
                                    for pi in cutlass.range_constexpr(4):
                                        hpk[pi] = h4[pi]
                                    if cutlass.const_expr(g_lowp):
                                        dy4 = op.ld_g_v4_b32(p_dy + g_ptr_off, l2_256b=v8)
                                        for pi in cutlass.range_constexpr(4):
                                            dypk[pi] = dy4[pi]
                                else:
                                    h2 = op.ld_g_v2_b32(p_h + p_off_h, l2_256b=v8)
                                    hpk[0] = h2[0]
                                    hpk[1] = h2[1]
                                    if cutlass.const_expr(g_lowp):
                                        dy2 = op.ld_g_v2_b32(p_dy + g_ptr_off, l2_256b=v8)
                                        dypk[0] = dy2[0]
                                        dypk[1] = dy2[1]
                                _store_dx_blk(
                                    p_dy, p_dh_in, p_dx, p_dres, p_w_blk, g_ptr_off, dx_ptr_off,
                                    mn, rs, c1, c2, wpk, wf, hpk, dypk, dhipk,
                                )

                if cutlass.const_expr(is_subwarp):
                    row_base = row_base + row_step
                else:
                    row = row + row_step

        # ---- Deterministic CTA fold & global store of dw_part / db_part ----
        if cutlass.const_expr(ndw):
            _cta_fold_and_store(p_dw_part, dw_reg, sm_acc, tid, cta, warp, rlane, rsub, p_d, d4, d_lim)
        if cutlass.const_expr(ndw and ndb and (rows_per_cta > 1)):
            cute.arch.sync_threads()
        if cutlass.const_expr(ndb):
            _cta_fold_and_store(p_db_part, db_reg, sm_acc, tid, cta, warp, rlane, rsub, p_d, d4, d_lim)

        op.ao.griddepcontrol_launch_dependents()

    def _alloc_bwd_sm():
        need_sm_dot = is_multiwarp
        need_sm_acc = (rows_per_cta > 1) and (ndw or ndb)
        sd = (
            cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Float32, sm_dot_elems, alignment=16), cute.make_layout((sm_dot_elems,))
            )
            if need_sm_dot
            else None
        )
        sa = (
            cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Float32, sm_acc_elems, alignment=16), cute.make_layout((sm_acc_elems,))
            )
            if need_sm_acc
            else None
        )
        return sd, sa

    meta = {
        "norm_kind": norm_kind, "with_dh_in": dhi, "dt_x": dt_x, "dt_w": dt_w,
        "two_dx_out": two_out, "need_dw": ndw, "need_db": ndb, "lanes_per_row": lpr,
        "n_blocks": n_blk, "blk_elems": be, "max_d": md, "bx": block_x,
        "dt_grad": dt_grad, "dt_dx": dt_dx, "use_v8": v8, "unit_offset": u_off, "min_blocks_per_mp": min_ctas,
    }
    z64 = cutlass.Int64(0)
    tail = (cutlass.Uint32(1), cutlass.Uint32(8), cutlass.Uint32(1), cutlass.Float32(0.125), cutlass.Uint32(1), cuda_driver.CUstream(0))

    # Static conditional-param @cute.kernel / @cute.jit wrappers (required by FrontendNext AST source inspection)
    # RMSNorm bwd params: (p_h, p_w, p_dy, [p_dh_in], p_rstd, p_dx, [p_dres], [p_dw_part], p_m, p_d, p_gx, p_inv_d)
    if not is_ln:
        if (not dhi) and (not two_out) and (not ndw):
            @cute.kernel
            def _kbr000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr000(p_h, p_w, p_dy, p_rstd, p_dx, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr000, (z64, z64, z64, z64, z64, *tail), meta
        if (not dhi) and (not two_out) and ndw:
            @cute.kernel
            def _kbr001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), p_rstd, p_dx, cutlass.Int64(0), p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr001(p_h, p_w, p_dy, p_rstd, p_dx, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr001, (z64, z64, z64, z64, z64, z64, *tail), meta
        if (not dhi) and two_out and (not ndw):
            @cute.kernel
            def _kbr010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), p_rstd, p_dx, p_dres, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr010(p_h, p_w, p_dy, p_rstd, p_dx, p_dres, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr010, (z64, z64, z64, z64, z64, z64, *tail), meta
        if (not dhi) and two_out and ndw:
            @cute.kernel
            def _kbr011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), p_rstd, p_dx, p_dres, p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr011(p_h, p_w, p_dy, p_rstd, p_dx, p_dres, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr011, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
        if dhi and (not two_out) and (not ndw):
            @cute.kernel
            def _kbr100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, p_dh_in, cutlass.Int64(0), p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr100(p_h, p_w, p_dy, p_dh_in, p_rstd, p_dx, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr100, (z64, z64, z64, z64, z64, z64, *tail), meta
        if dhi and (not two_out) and ndw:
            @cute.kernel
            def _kbr101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, p_dh_in, cutlass.Int64(0), p_rstd, p_dx, cutlass.Int64(0), p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr101(p_h, p_w, p_dy, p_dh_in, p_rstd, p_dx, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr101, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
        if dhi and two_out and (not ndw):
            @cute.kernel
            def _kbr110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
                sd, sa = _alloc_bwd_sm()
                _bwd_body(p_h, p_w, p_dy, p_dh_in, cutlass.Int64(0), p_rstd, p_dx, p_dres, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
            @cute.jit
            def _lbr110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
                _kbr110(p_h, p_w, p_dy, p_dh_in, p_rstd, p_dx, p_dres, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
            return _lbr110, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
        @cute.kernel
        def _kbr111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, cutlass.Int64(0), p_rstd, p_dx, p_dres, p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbr111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbr111(p_h, p_w, p_dy, p_dh_in, p_rstd, p_dx, p_dres, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbr111, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta

    # LayerNorm bwd params: (p_h, p_w, p_dy, [p_dh_in], p_mean, p_rstd, p_dx, [p_dres], [p_dw_part], [p_db_part], p_m, p_d, p_gx, p_inv_d)
    if (not dhi) and (not two_out) and (not ndw) and (not ndb):
        @cute.kernel
        def _kbl0000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0000(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0000, (z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and (not two_out) and (not ndw) and ndb:
        @cute.kernel
        def _kbl0001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0001(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0001, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and (not two_out) and ndw and (not ndb):
        @cute.kernel
        def _kbl0010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, cutlass.Int64(0), p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0010(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0010, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and (not two_out) and ndw and ndb:
        @cute.kernel
        def _kbl0011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, cutlass.Int64(0), p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0011(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0011, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and two_out and (not ndw) and (not ndb):
        @cute.kernel
        def _kbl0100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, p_dres, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0100(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dres, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0100, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and two_out and (not ndw) and ndb:
        @cute.kernel
        def _kbl0101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, p_dres, cutlass.Int64(0), p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0101(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dres, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0101, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and two_out and ndw and (not ndb):
        @cute.kernel
        def _kbl0110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, p_dres, p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0110(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0110, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if (not dhi) and two_out and ndw and ndb:
        @cute.kernel
        def _kbl0111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, cutlass.Int64(0), p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl0111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl0111(p_h, p_w, p_dy, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl0111, (z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and (not two_out) and (not ndw) and (not ndb):
        @cute.kernel
        def _kbl1000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1000(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1000(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1000, (z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and (not two_out) and (not ndw) and ndb:
        @cute.kernel
        def _kbl1001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, cutlass.Int64(0), cutlass.Int64(0), p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1001(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1001(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1001, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and (not two_out) and ndw and (not ndb):
        @cute.kernel
        def _kbl1010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, cutlass.Int64(0), p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1010(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1010(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1010, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and (not two_out) and ndw and ndb:
        @cute.kernel
        def _kbl1011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, cutlass.Int64(0), p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1011(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1011(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1011, (z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and two_out and (not ndw) and (not ndb):
        @cute.kernel
        def _kbl1100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1100(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1100(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1100, (z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and two_out and (not ndw) and ndb:
        @cute.kernel
        def _kbl1101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, cutlass.Int64(0), p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1101(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1101(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1101, (z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    if dhi and two_out and ndw and (not ndb):
        @cute.kernel
        def _kbl1110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
            sd, sa = _alloc_bwd_sm()
            _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_dw_part, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, sd, sa)
        @cute.jit
        def _lbl1110(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _kbl1110(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
        return _lbl1110, (z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta
    @cute.kernel
    def _kbl1111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32):
        sd, sa = _alloc_bwd_sm()
        _bwd_body(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d, sd, sa)
    @cute.jit
    def _lbl1111(p_h: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dh_in: cutlass.Int64, p_mean: cutlass.Int64, p_rstd: cutlass.Int64, p_dx: cutlass.Int64, p_dres: cutlass.Int64, p_dw_part: cutlass.Int64, p_db_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
        _kbl1111(p_h, p_w, p_dy, p_dh_in, p_mean, p_rstd, p_dx, p_dres, p_dw_part, p_db_part, p_m, p_d, p_gx, p_inv_d).launch(grid=(gx, 1, 1), block=(block_x, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=min_ctas)
    return _lbl1111, (z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, *tail), meta


# =============================================================================
# 4. Multi-CTA 2D-Warp Deterministic Partial dW Reducer (32 cols x 8 row-warps)
# =============================================================================


def make_norm_dw_reduce(dt_out: str = "float32", pdl: bool = True):
    """CuTe DSL factory for multi-CTA deterministic ``dw_part[rows, D] -> dw[D]`` reduction.

    Launches ``grid = (ceil(D / 32), 1, 1), block = (256, 1, 1)`` where each CTA owns a
    32-column (128-byte coalesced) tile and splits the ``rows`` dimension across all 8 warps
    (4x-pipelined loads per warp + zero-bank-conflict SMEM fold), keeping 24-96 SMs active
    for ``D in [768, 3072]`` instead of 3-12 SMs.
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    use_pdl = bool(pdl)

    @cute.kernel
    def _norm_dw_reduce_kern(
        p_part: cutlass.Int64,
        p_out: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_d: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        col = (cta << cutlass.Uint32(5)) + lane
        sm = cute.make_tensor(
            cute.arch.alloc_smem(cutlass.Float32, 256, alignment=16),
            cute.make_layout((256,)),
        )
        stride1 = cutlass.Int64(p_d) << cutlass.Int64(2)
        stride8 = stride1 << cutlass.Int64(3)
        off = p_part + ((cutlass.Int64(warp) * cutlass.Int64(p_d) + cutlass.Int64(col)) << cutlass.Int64(2))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        acc = cutlass.Float32(0.0)
        if col < p_d:
            r = warp
            if p_rows > cutlass.Uint32(24):
                lim = p_rows - cutlass.Uint32(24)
                while r < lim:
                    v0 = op.ld_g_f32(off)
                    off = off + stride8
                    v1 = op.ld_g_f32(off)
                    off = off + stride8
                    v2 = op.ld_g_f32(off)
                    off = off + stride8
                    v3 = op.ld_g_f32(off)
                    off = off + stride8
                    acc = acc + v0
                    acc = acc + v1
                    acc = acc + v2
                    acc = acc + v3
                    r = r + cutlass.Uint32(32)
            while r < p_rows:
                v0 = op.ld_g_f32(off)
                acc = acc + v0
                off = off + stride8
                r = r + cutlass.Uint32(8)

        sm[cutlass.Int32(tid)] = acc
        cute.arch.sync_threads()

        if (warp == cutlass.Uint32(0)) and (col < p_d):
            li = cutlass.Int32(lane)
            s0 = sm[li]
            s1 = sm[li + cutlass.Int32(32)]
            s2 = sm[li + cutlass.Int32(64)]
            s3 = sm[li + cutlass.Int32(96)]
            s4 = sm[li + cutlass.Int32(128)]
            s5 = sm[li + cutlass.Int32(160)]
            s6 = sm[li + cutlass.Int32(192)]
            s7 = sm[li + cutlass.Int32(224)]
            a0, a1 = cute.arch.add_packed_f32x2((s0, s2), (s1, s3))
            b0, b1 = cute.arch.add_packed_f32x2((s4, s6), (s5, s7))
            c0, c1 = cute.arch.add_packed_f32x2((a0, b0), (a1, b1))
            tot = c0 + c1
            if cutlass.const_expr(dt_out in _LOWP):
                _st_elem(op, dt_out, p_out + (cutlass.Int64(col) << cutlass.Int64(1)), tot)
            else:
                op.st_g_f32(p_out + (cutlass.Int64(col) << cutlass.Int64(2)), tot)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part: cutlass.Int64,
        p_out: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_d: cutlass.Uint32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _norm_dw_reduce_kern(p_part, p_out, p_rows, p_d).launch(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dt_out": dt_out, "pdl": use_pdl}


# =============================================================================
# 5. Optimized Gated RMSNorm Backward (128-bit v4, cached gw, 1-NR rsqrt)
# =============================================================================


def make_rms_norm_gated_bwd(
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    dt_dz: str = "bfloat16",
    need_dx: bool = True,
    need_dz: bool = True,
    need_dw: bool = True,
    unit_offset: bool = False,
    mode: int | str = 1,
    pdl: bool = True,
    cache_gw_c2: bool = True,
):
    """CuTe DSL factory for ``rms_norm_gated`` backward (``mode in {1, 2, 4, 'generic'}``).

    For ``mode == 2`` with low-precision activations (``D <= 2048``), caches ``gw[0..7]`` in
    registers across Pass 2 -> Pass 3 (eliminating all Pass-3 ``z``/``dy``/``w`` reloads and
    8x ``silu(z)`` recomputations), uses 128-bit ``v4.b32`` vector loads whenever ``D % 8 == 0``
    and 16B-aligned, 1-NR ``rsqrt.approx.f32``, packed ``f32x2`` math, and factored ``dx`` math.
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    nop = _norm_ops()
    ndx = bool(need_dx)
    ndz = bool(need_dz)
    ndw = bool(need_dw)
    need_w = ndx or ndz
    u_off = bool(unit_offset)
    use_pdl = bool(pdl)
    is_gen = mode == "generic"
    n_chunks = 0 if is_gen else int(mode)
    x_lowp = dt_x in _LOWP
    w_lowp = dt_w in _LOWP
    dy_lowp = dt_dy in _LOWP
    bx_x, sh_x = _elem_bytes(dt_x), _elem_shift(dt_x)
    bx_w = _elem_bytes(dt_w)
    bx_dy, sh_dy = _elem_bytes(dt_dy), _elem_shift(dt_dy)
    bx_dx, sh_dx = _elem_bytes(dt_dx), _elem_shift(dt_dx)
    bx_dz, sh_dz = _elem_bytes(dt_dz), _elem_shift(dt_dz)
    fast_c2_v4 = (not is_gen) and (n_chunks == 2) and x_lowp and dy_lowp

    @cute.jit
    def _bwd_body(p_x, p_z, p_w, p_dy, p_dx, p_dz, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps, sm_red):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        ping = cutlass.Uint32(0)
        one = cutlass.Float32(1.0)
        zf = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if cutlass.const_expr(is_gen):
            dwp_row = p_dw_part + ((cutlass.Int64(cta) * cutlass.Int64(p_d)) << cutlass.Int64(2))
            if cutlass.const_expr(ndw):
                col = tid
                while col < p_d:
                    op.st_g_f32(dwp_row + (cutlass.Int64(col) << cutlass.Int64(2)), zf)
                    col = col + cutlass.Uint32(256)
            row = cta
            while row < p_m:
                row_el = cutlass.Int64(row) * cutlass.Int64(p_d)
                row_x = row_el << cutlass.Int64(sh_x)
                row_dy = row_el << cutlass.Int64(sh_dy)
                row_dx = row_el << cutlass.Int64(sh_dx)
                row_dz = row_el << cutlass.Int64(sh_dz)
                ss = zf
                col = tid
                while col < p_d:
                    xv = _ld_elem(op, dt_x, p_x + row_x + cutlass.Int64(col) * cutlass.Int64(bx_x))
                    ss = op.fma_rn_f32(xv, xv, ss)
                    col = col + cutlass.Uint32(256)
                ss, ping = _cta_pingpong_sum_256(op, cutlass, cute, ss, sm_red, lane, warp, ping)
                v_eps = op.fma_rn_f32(ss, p_inv_d, p_eps)
                rs = nop.rsqrt_1nr_f32(v_eps)
                dot = zf
                col = tid
                while col < p_d:
                    x_off = row_x + cutlass.Int64(col) * cutlass.Int64(bx_x)
                    xv = _ld_elem(op, dt_x, p_x + x_off)
                    zv = _ld_elem(op, dt_x, p_z + x_off)
                    dyv = _ld_elem(op, dt_dy, p_dy + row_dy + cutlass.Int64(col) * cutlass.Int64(bx_dy))
                    wv = one
                    if cutlass.const_expr(need_w):
                        wv = _ld_elem(op, dt_w, p_w + cutlass.Int64(col) * cutlass.Int64(bx_w))
                        if cutlass.const_expr(u_off):
                            wv = wv + one
                    xh = op.mul_rn_f32(xv, rs)
                    siluv, dsilu = _silu_bwd_scalar(op, cutlass, zv, ndz)
                    grms = op.mul_rn_f32(dyv, siluv)
                    if cutlass.const_expr(ndz):
                        out_z = op.mul_rn_f32(op.mul_rn_f32(dyv, op.mul_rn_f32(xh, wv)), dsilu)
                        _st_elem(op, dt_dz, p_dz + row_dz + cutlass.Int64(col) * cutlass.Int64(bx_dz), out_z)
                    if cutlass.const_expr(ndw):
                        ptr_dwp = dwp_row + (cutlass.Int64(col) << cutlass.Int64(2))
                        op.st_g_f32(ptr_dwp, op.fma_rn_f32(grms, xh, op.ld_g_f32(ptr_dwp)))
                    if cutlass.const_expr(ndx):
                        gw = op.mul_rn_f32(grms, wv)
                        dot = op.fma_rn_f32(gw, xh, dot)
                    col = col + cutlass.Uint32(256)
                if cutlass.const_expr(ndx):
                    dot, ping = _cta_pingpong_sum_256(op, cutlass, cute, dot, sm_red, lane, warp, ping)
                    dot = op.mul_rn_f32(dot, p_inv_d)
                    col = tid
                    while col < p_d:
                        x_off = row_x + cutlass.Int64(col) * cutlass.Int64(bx_x)
                        xv = _ld_elem(op, dt_x, p_x + x_off)
                        zv = _ld_elem(op, dt_x, p_z + x_off)
                        dyv = _ld_elem(op, dt_dy, p_dy + row_dy + cutlass.Int64(col) * cutlass.Int64(bx_dy))
                        wv = _ld_elem(op, dt_w, p_w + cutlass.Int64(col) * cutlass.Int64(bx_w))
                        if cutlass.const_expr(u_off):
                            wv = wv + one
                        xh = op.mul_rn_f32(xv, rs)
                        siluv, _ = _silu_bwd_scalar(op, cutlass, zv, False)
                        gw = op.mul_rn_f32(op.mul_rn_f32(dyv, siluv), wv)
                        out_x = op.mul_rn_f32(op.fma_rn_f32(-xh, dot, gw), rs)
                        _st_elem(op, dt_dx, p_dx + row_dx + cutlass.Int64(col) * cutlass.Int64(bx_dx), out_x)
                        col = col + cutlass.Uint32(256)
                row = row + p_gx
        else:
            d4 = p_d >> cutlass.Uint32(2)
            d8 = p_d >> cutlass.Uint32(3)
            cache_x_lowp = x_lowp
            cache_x_f32 = (not x_lowp) and (n_chunks == 1)
            cache_w_lowp = need_w and w_lowp
            cache_w_f32 = need_w and (not w_lowp) and (n_chunks <= 2)
            cache_gw = ndx and ((n_chunks == 1) or (n_chunks == 2 and x_lowp and bool(cache_gw_c2)))
            contig_c2 = n_chunks == 2

            v4_ok = cutlass.Boolean(False)
            if cutlass.const_expr(fast_c2_v4):
                chk = (
                    (p_d & cutlass.Uint32(7))
                    | (cutlass.Uint32(p_x) & cutlass.Uint32(15))
                    | (cutlass.Uint32(p_z) & cutlass.Uint32(15))
                    | (cutlass.Uint32(p_dy) & cutlass.Uint32(15))
                )
                v4_ok = chk == cutlass.Uint32(0)

            wpk = cute.make_rmem_tensor((2 * n_chunks,), cutlass.Uint32)
            wfc = cute.make_rmem_tensor((4 * n_chunks,), cutlass.Float32)
            dw_reg = cute.make_rmem_tensor((4 * n_chunks,), cutlass.Float32)
            for pi in cutlass.range_constexpr(2 * n_chunks):
                wpk[pi] = cutlass.Uint32(0)
            for ei in cutlass.range_constexpr(4 * n_chunks):
                wfc[ei] = zf
                dw_reg[ei] = zf

            if cutlass.const_expr(cache_w_lowp):
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                    if c4 < d4:
                        u0, u1 = op.ld_g_v2_b32(p_w + cutlass.Int64(c4) * cutlass.Int64(4 * bx_w))
                        wpk[2 * c] = u0
                        wpk[2 * c + 1] = u1
            elif cutlass.const_expr(cache_w_f32):
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                    if c4 < d4:
                        v0, v1, v2, v3 = op.ld_g_v4_f32(p_w + cutlass.Int64(c4) * cutlass.Int64(16))
                        if cutlass.const_expr(u_off):
                            v0, v1 = cute.arch.add_packed_f32x2((v0, v1), (one, one))
                            v2, v3 = cute.arch.add_packed_f32x2((v2, v3), (one, one))
                        wfc[4 * c] = v0
                        wfc[4 * c + 1] = v1
                        wfc[4 * c + 2] = v2
                        wfc[4 * c + 3] = v3

            def _get_w4(c: int, c4):
                if cutlass.const_expr(cache_w_lowp):
                    f0, f1 = _unpack_16x2(op, dt_w, wpk[2 * c])
                    f2, f3 = _unpack_16x2(op, dt_w, wpk[2 * c + 1])
                    if cutlass.const_expr(u_off):
                        f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (one, one))
                        f2, f3 = cute.arch.add_packed_f32x2((f2, f3), (one, one))
                    return f0, f1, f2, f3
                elif cutlass.const_expr(cache_w_f32):
                    return wfc[4 * c], wfc[4 * c + 1], wfc[4 * c + 2], wfc[4 * c + 3]
                else:
                    f0, f1, f2, f3 = _ld_4(op, dt_w, p_w + cutlass.Int64(c4) * cutlass.Int64(4 * bx_w))
                    if cutlass.const_expr(u_off):
                        f0, f1 = cute.arch.add_packed_f32x2((f0, f1), (one, one))
                        f2, f3 = cute.arch.add_packed_f32x2((f2, f3), (one, one))
                    return f0, f1, f2, f3

            xpk = cute.make_rmem_tensor((2 * n_chunks,), cutlass.Uint32)
            oz = cute.make_rmem_tensor((4,), cutlass.Float32)
            ox = cute.make_rmem_tensor((4,), cutlass.Float32)
            gws = cute.make_rmem_tensor(((4 * n_chunks) if cache_gw else 1,), cutlass.Float32)

            if cutlass.const_expr(fast_c2_v4 and cache_gw):
                if v4_ok:
                    # Hot branchless 128-bit v4 loop with hoisted stepping pointers & cached gw[0..7]
                    tid_ok = tid < d8
                    row = cta
                    step_el = cutlass.Int64(p_gx) * cutlass.Int64(p_d)
                    step_x = step_el << cutlass.Int64(1)
                    step_dx = step_el << cutlass.Int64(sh_dx)
                    step_dz = step_el << cutlass.Int64(sh_dz)
                    row_el0 = cutlass.Int64(row) * cutlass.Int64(p_d)
                    c_b16 = cutlass.Int64(tid) << cutlass.Int64(4)
                    c_dx = cutlass.Int64(tid) * cutlass.Int64(8 * bx_dx)
                    c_dz = cutlass.Int64(tid) * cutlass.Int64(8 * bx_dz)
                    ptr_x = p_x + (row_el0 << cutlass.Int64(1)) + c_b16
                    ptr_z = p_z + (row_el0 << cutlass.Int64(1)) + c_b16
                    ptr_dy = p_dy + (row_el0 << cutlass.Int64(1)) + c_b16
                    ptr_dx = p_dx + (row_el0 << cutlass.Int64(sh_dx)) + c_dx
                    ptr_dz = p_dz + (row_el0 << cutlass.Int64(sh_dz)) + c_dz
                    while row < p_m:
                        ssa = zf
                        ssb = zf
                        if tid_ok:
                            x4 = op.ld_g_v4_b32(ptr_x)
                            for pi in cutlass.range_constexpr(4):
                                xpk[pi] = x4[pi]
                                f0, f1 = _unpack_16x2(op, dt_x, x4[pi])
                                ssa, ssb = cute.arch.fma_packed_f32x2((f0, f1), (f0, f1), (ssa, ssb))
                        ss, ping = _cta_pingpong_sum_256(op, cutlass, cute, ssa + ssb, sm_red, lane, warp, ping)
                        v_eps = op.fma_rn_f32(ss, p_inv_d, p_eps)
                        rs = nop.rsqrt_1nr_f32(v_eps)
                        dota = zf
                        dotb = zf
                        if tid_ok:
                            z4 = op.ld_g_v4_b32(ptr_z)
                            dy4 = op.ld_g_v4_b32(ptr_dy)
                            for sub_blk in cutlass.range_constexpr(2):
                                w0, w1, w2, w3 = one, one, one, one
                                if cutlass.const_expr(need_w):
                                    w0, w1, w2, w3 = _get_w4(sub_blk, (tid << cutlass.Uint32(1)) + cutlass.Uint32(sub_blk))
                                ws_4 = (w0, w1, w2, w3)
                                for pi in cutlass.range_constexpr(2):
                                    p_loc = 2 * sub_blk + pi
                                    xv0, xv1 = _unpack_16x2(op, dt_x, xpk[p_loc])
                                    zv0, zv1 = _unpack_16x2(op, dt_x, z4[p_loc])
                                    dy0, dy1 = _unpack_16x2(op, dt_dy, dy4[p_loc])
                                    xh0, xh1 = cute.arch.mul_packed_f32x2((xv0, xv1), (rs, rs))
                                    s0, ds0 = _silu_bwd_scalar(op, cutlass, zv0, ndz)
                                    s1, ds1 = _silu_bwd_scalar(op, cutlass, zv1, ndz)
                                    g0, g1 = cute.arch.mul_packed_f32x2((dy0, dy1), (s0, s1))
                                    wv0, wv1 = ws_4[2 * pi], ws_4[2 * pi + 1]
                                    if cutlass.const_expr(ndz):
                                        xhw0, xhw1 = cute.arch.mul_packed_f32x2((xh0, xh1), (wv0, wv1))
                                        dxw0, dxw1 = cute.arch.mul_packed_f32x2((dy0, dy1), (xhw0, xhw1))
                                        oz0, oz1 = cute.arch.mul_packed_f32x2((dxw0, dxw1), (ds0, ds1))
                                        oz[2 * pi] = oz0
                                        oz[2 * pi + 1] = oz1
                                    if cutlass.const_expr(ndw):
                                        dw0, dw1 = cute.arch.fma_packed_f32x2((g0, g1), (xh0, xh1), (dw_reg[2 * p_loc], dw_reg[2 * p_loc + 1]))
                                        dw_reg[2 * p_loc] = dw0
                                        dw_reg[2 * p_loc + 1] = dw1
                                    gw0, gw1 = cute.arch.mul_packed_f32x2((g0, g1), (wv0, wv1))
                                    gws[2 * p_loc] = gw0
                                    gws[2 * p_loc + 1] = gw1
                                    dota, dotb = cute.arch.fma_packed_f32x2((gw0, gw1), (xh0, xh1), (dota, dotb))
                                if cutlass.const_expr(ndz):
                                    _st_4(op, dt_dz, ptr_dz + cutlass.Int64(sub_blk * 4 * bx_dz), oz[0], oz[1], oz[2], oz[3])
                        dot, ping = _cta_pingpong_sum_256(op, cutlass, cute, dota + dotb, sm_red, lane, warp, ping)
                        neg_dot_rs2 = -((op.mul_rn_f32(dot, p_inv_d) * rs) * rs)
                        if tid_ok:
                            for sub_blk in cutlass.range_constexpr(2):
                                for pi in cutlass.range_constexpr(2):
                                    p_loc = 2 * sub_blk + pi
                                    xv0, xv1 = _unpack_16x2(op, dt_x, xpk[p_loc])
                                    xc0, xc1 = cute.arch.mul_packed_f32x2((xv0, xv1), (neg_dot_rs2, neg_dot_rs2))
                                    ox0, ox1 = cute.arch.fma_packed_f32x2((gws[2 * p_loc], gws[2 * p_loc + 1]), (rs, rs), (xc0, xc1))
                                    ox[2 * pi] = ox0
                                    ox[2 * pi + 1] = ox1
                                _st_4(op, dt_dx, ptr_dx + cutlass.Int64(sub_blk * 4 * bx_dx), ox[0], ox[1], ox[2], ox[3])
                        ptr_x = ptr_x + step_x
                        ptr_z = ptr_z + step_x
                        ptr_dy = ptr_dy + step_x
                        ptr_dx = ptr_dx + step_dx
                        if cutlass.const_expr(ndz):
                            ptr_dz = ptr_dz + step_dz
                        row = row + p_gx
                else:
                    row = cta
                    while row < p_m:
                        row_el = cutlass.Int64(row) * cutlass.Int64(p_d)
                        row_x = row_el << cutlass.Int64(sh_x)
                        row_dy = row_el << cutlass.Int64(sh_dy)
                        row_dx = row_el << cutlass.Int64(sh_dx)
                        row_dz = row_el << cutlass.Int64(sh_dz)
                        ssa = zf
                        ssb = zf
                        for c in cutlass.range_constexpr(2):
                            c4 = (tid << cutlass.Uint32(1)) + cutlass.Uint32(c)
                            if c4 < d4:
                                u0, u1 = op.ld_g_v2_b32(p_x + row_x + (cutlass.Int64(c4) << cutlass.Int64(3)))
                                xpk[2 * c] = u0
                                xpk[2 * c + 1] = u1
                                x0, x1 = _unpack_16x2(op, dt_x, u0)
                                x2, x3 = _unpack_16x2(op, dt_x, u1)
                                ssa, ssb = cute.arch.fma_packed_f32x2((x0, x1), (x0, x1), (ssa, ssb))
                                ssa, ssb = cute.arch.fma_packed_f32x2((x2, x3), (x2, x3), (ssa, ssb))
                        ss, ping = _cta_pingpong_sum_256(op, cutlass, cute, ssa + ssb, sm_red, lane, warp, ping)
                        v_eps = op.fma_rn_f32(ss, p_inv_d, p_eps)
                        rs = nop.rsqrt_1nr_f32(v_eps)
                        dota = zf
                        for c in cutlass.range_constexpr(2):
                            c4 = (tid << cutlass.Uint32(1)) + cutlass.Uint32(c)
                            if c4 < d4:
                                x0, x1 = _unpack_16x2(op, dt_x, xpk[2 * c])
                                x2, x3 = _unpack_16x2(op, dt_x, xpk[2 * c + 1])
                                z0, z1, z2, z3 = _ld_4(op, dt_x, p_z + row_x + (cutlass.Int64(c4) << cutlass.Int64(3)))
                                dy0, dy1, dy2, dy3 = _ld_4(op, dt_dy, p_dy + row_dy + (cutlass.Int64(c4) << cutlass.Int64(3)))
                                w0, w1, w2, w3 = one, one, one, one
                                if cutlass.const_expr(need_w):
                                    w0, w1, w2, w3 = _get_w4(c, c4)
                                xs_4 = (x0, x1, x2, x3)
                                zs_4 = (z0, z1, z2, z3)
                                dys_4 = (dy0, dy1, dy2, dy3)
                                ws_4 = (w0, w1, w2, w3)
                                for j in cutlass.range_constexpr(4):
                                    xh = op.mul_rn_f32(xs_4[j], rs)
                                    siluv, dsilu = _silu_bwd_scalar(op, cutlass, zs_4[j], ndz)
                                    grms = op.mul_rn_f32(dys_4[j], siluv)
                                    if cutlass.const_expr(ndz):
                                        oz[j] = op.mul_rn_f32(op.mul_rn_f32(dys_4[j], op.mul_rn_f32(xh, ws_4[j])), dsilu)
                                    if cutlass.const_expr(ndw):
                                        dw_reg[4 * c + j] = op.fma_rn_f32(grms, xh, dw_reg[4 * c + j])
                                    gw_v = op.mul_rn_f32(grms, ws_4[j])
                                    dota = op.fma_rn_f32(gw_v, xh, dota)
                                    gws[4 * c + j] = gw_v
                                if cutlass.const_expr(ndz):
                                    _st_4(op, dt_dz, p_dz + row_dz + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dz), oz[0], oz[1], oz[2], oz[3])
                        dot, ping = _cta_pingpong_sum_256(op, cutlass, cute, dota, sm_red, lane, warp, ping)
                        neg_dot_rs2 = -((op.mul_rn_f32(dot, p_inv_d) * rs) * rs)
                        for c in cutlass.range_constexpr(2):
                            c4 = (tid << cutlass.Uint32(1)) + cutlass.Uint32(c)
                            if c4 < d4:
                                x0, x1 = _unpack_16x2(op, dt_x, xpk[2 * c])
                                x2, x3 = _unpack_16x2(op, dt_x, xpk[2 * c + 1])
                                xc0, xc1 = cute.arch.mul_packed_f32x2((x0, x1), (neg_dot_rs2, neg_dot_rs2))
                                xc2, xc3 = cute.arch.mul_packed_f32x2((x2, x3), (neg_dot_rs2, neg_dot_rs2))
                                ox0, ox1 = cute.arch.fma_packed_f32x2((gws[4 * c], gws[4 * c + 1]), (rs, rs), (xc0, xc1))
                                ox2, ox3 = cute.arch.fma_packed_f32x2((gws[4 * c + 2], gws[4 * c + 3]), (rs, rs), (xc2, xc3))
                                _st_4(op, dt_dx, p_dx + row_dx + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dx), ox0, ox1, ox2, ox3)
                        row = row + p_gx
            else:
                row = cta
                while row < p_m:
                    row_el = cutlass.Int64(row) * cutlass.Int64(p_d)
                    row_x = row_el << cutlass.Int64(sh_x)
                    row_dy = row_el << cutlass.Int64(sh_dy)
                    row_dx = row_el << cutlass.Int64(sh_dx)
                    row_dz = row_el << cutlass.Int64(sh_dz)
                    ssa = zf
                    ssb = zf
                    xf_c0, xf_c1, xf_c2, xf_c3 = zf, zf, zf, zf

                    # Pass 1: load x -> ss
                    for c in cutlass.range_constexpr(n_chunks):
                        c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                        if c4 < d4:
                            ptr_x = p_x + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x)
                            if cutlass.const_expr(cache_x_lowp):
                                u0, u1 = op.ld_g_v2_b32(ptr_x)
                                xpk[2 * c] = u0
                                xpk[2 * c + 1] = u1
                                x0, x1 = _unpack_16x2(op, dt_x, u0)
                                x2, x3 = _unpack_16x2(op, dt_x, u1)
                            else:
                                x0, x1, x2, x3 = _ld_4(op, dt_x, ptr_x)
                                if cutlass.const_expr(cache_x_f32):
                                    xf_c0, xf_c1, xf_c2, xf_c3 = x0, x1, x2, x3
                            ssa, ssb = cute.arch.fma_packed_f32x2((x0, x1), (x0, x1), (ssa, ssb))
                            ssa, ssb = cute.arch.fma_packed_f32x2((x2, x3), (x2, x3), (ssa, ssb))

                    ss, ping = _cta_pingpong_sum_256(op, cutlass, cute, ssa + ssb, sm_red, lane, warp, ping)
                    v_eps = op.fma_rn_f32(ss, p_inv_d, p_eps)
                    rs = nop.rsqrt_1nr_f32(v_eps)
                    dota = zf

                    # Pass 2: dz, dw_reg, dot (+ cache gw in registers)
                    for c in cutlass.range_constexpr(n_chunks):
                        c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                        if c4 < d4:
                            if cutlass.const_expr(cache_x_lowp):
                                x0, x1 = _unpack_16x2(op, dt_x, xpk[2 * c])
                                x2, x3 = _unpack_16x2(op, dt_x, xpk[2 * c + 1])
                            elif cutlass.const_expr(cache_x_f32):
                                x0, x1, x2, x3 = xf_c0, xf_c1, xf_c2, xf_c3
                            else:
                                x0, x1, x2, x3 = _ld_4(op, dt_x, p_x + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                            z0, z1, z2, z3 = _ld_4(op, dt_x, p_z + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                            dy0, dy1, dy2, dy3 = _ld_4(op, dt_dy, p_dy + row_dy + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dy))
                            w0, w1, w2, w3 = one, one, one, one
                            if cutlass.const_expr(need_w):
                                w0, w1, w2, w3 = _get_w4(c, c4)
                            xs_4 = (x0, x1, x2, x3)
                            zs_4 = (z0, z1, z2, z3)
                            dys_4 = (dy0, dy1, dy2, dy3)
                            ws_4 = (w0, w1, w2, w3)
                            for j in cutlass.range_constexpr(4):
                                xh = op.mul_rn_f32(xs_4[j], rs)
                                siluv, dsilu = _silu_bwd_scalar(op, cutlass, zs_4[j], ndz)
                                grms = op.mul_rn_f32(dys_4[j], siluv)
                                if cutlass.const_expr(ndz):
                                    oz[j] = op.mul_rn_f32(op.mul_rn_f32(dys_4[j], op.mul_rn_f32(xh, ws_4[j])), dsilu)
                                if cutlass.const_expr(ndw):
                                    dw_reg[4 * c + j] = op.fma_rn_f32(grms, xh, dw_reg[4 * c + j])
                                if cutlass.const_expr(ndx):
                                    gw_v = op.mul_rn_f32(grms, ws_4[j])
                                    dota = op.fma_rn_f32(gw_v, xh, dota)
                                    if cutlass.const_expr(cache_gw):
                                        gws[4 * c + j] = gw_v
                            if cutlass.const_expr(ndz):
                                _st_4(op, dt_dz, p_dz + row_dz + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dz), oz[0], oz[1], oz[2], oz[3])

                    # Pass 3: dx
                    if cutlass.const_expr(ndx):
                        dot, ping = _cta_pingpong_sum_256(op, cutlass, cute, dota, sm_red, lane, warp, ping)
                        neg_dot_rs2 = -((op.mul_rn_f32(dot, p_inv_d) * rs) * rs)
                        for c in cutlass.range_constexpr(n_chunks):
                            c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                            if c4 < d4:
                                if cutlass.const_expr(cache_x_lowp):
                                    x0, x1 = _unpack_16x2(op, dt_x, xpk[2 * c])
                                    x2, x3 = _unpack_16x2(op, dt_x, xpk[2 * c + 1])
                                elif cutlass.const_expr(cache_x_f32):
                                    x0, x1, x2, x3 = xf_c0, xf_c1, xf_c2, xf_c3
                                else:
                                    x0, x1, x2, x3 = _ld_4(op, dt_x, p_x + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                                if cutlass.const_expr(cache_gw):
                                    xc0, xc1 = cute.arch.mul_packed_f32x2((x0, x1), (neg_dot_rs2, neg_dot_rs2))
                                    xc2, xc3 = cute.arch.mul_packed_f32x2((x2, x3), (neg_dot_rs2, neg_dot_rs2))
                                    ox0, ox1 = cute.arch.fma_packed_f32x2((gws[4 * c], gws[4 * c + 1]), (rs, rs), (xc0, xc1))
                                    ox2, ox3 = cute.arch.fma_packed_f32x2((gws[4 * c + 2], gws[4 * c + 3]), (rs, rs), (xc2, xc3))
                                    _st_4(op, dt_dx, p_dx + row_dx + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dx), ox0, ox1, ox2, ox3)
                                else:
                                    z0, z1, z2, z3 = _ld_4(op, dt_x, p_z + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                                    dy0, dy1, dy2, dy3 = _ld_4(op, dt_dy, p_dy + row_dy + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dy))
                                    w0, w1, w2, w3 = _get_w4(c, c4)
                                    xs_4 = (x0, x1, x2, x3)
                                    zs_4 = (z0, z1, z2, z3)
                                    dys_4 = (dy0, dy1, dy2, dy3)
                                    ws_4 = (w0, w1, w2, w3)
                                    for j in cutlass.range_constexpr(4):
                                        siluv, _ = _silu_bwd_scalar(op, cutlass, zs_4[j], False)
                                        gw_v = op.mul_rn_f32(op.mul_rn_f32(dys_4[j], siluv), ws_4[j])
                                        ox[j] = op.fma_rn_f32(gw_v, rs, op.mul_rn_f32(xs_4[j], neg_dot_rs2))
                                    _st_4(op, dt_dx, p_dx + row_dx + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dx), ox[0], ox[1], ox[2], ox[3])

                    row = row + p_gx

            if cutlass.const_expr(ndw):
                dwp_row = p_dw_part + ((cutlass.Int64(cta) * cutlass.Int64(p_d)) << cutlass.Int64(2))
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = ((tid << cutlass.Uint32(1)) + cutlass.Uint32(c)) if cutlass.const_expr(contig_c2) else (tid + cutlass.Uint32(256 * c))
                    if c4 < d4:
                        op.st_g_v4_f32(
                            dwp_row + (cutlass.Int64(c4) << cutlass.Int64(4)),
                            dw_reg[4 * c],
                            dw_reg[4 * c + 1],
                            dw_reg[4 * c + 2],
                            dw_reg[4 * c + 3],
                        )

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    meta = {
        "dt_x": dt_x, "dt_w": dt_w, "dt_dy": dt_dy, "dt_dx": dt_dx, "dt_dz": dt_dz,
        "need_dx": ndx, "need_dz": ndz, "need_dw": ndw, "unit_offset": u_off,
        "mode": mode, "pdl": use_pdl, "cache_gw_c2": bool(cache_gw_c2),
    }
    z64 = cutlass.Int64(0)
    tail_fake = (
        cutlass.Uint32(1), cutlass.Uint32(4), cutlass.Uint32(1),
        cutlass.Float32(0.25), cutlass.Float32(1e-6), cutlass.Uint32(1), cuda_driver.CUstream(0),
    )

    if ndx and ndz and ndw:
        @cute.kernel
        def _k111(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dz: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, p_dx, p_dz, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l111(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dz: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k111(p_x, p_z, p_w, p_dy, p_dx, p_dz, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l111, (z64, z64, z64, z64, z64, z64, z64, *tail_fake), meta

    if ndx and ndz and not ndw:
        @cute.kernel
        def _k110(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dz: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, p_dx, p_dz, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l110(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dz: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k110(p_x, p_z, p_w, p_dy, p_dx, p_dz, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l110, (z64, z64, z64, z64, z64, z64, *tail_fake), meta

    if ndx and (not ndz) and ndw:
        @cute.kernel
        def _k101(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, p_dx, cutlass.Int64(0), p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l101(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k101(p_x, p_z, p_w, p_dy, p_dx, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l101, (z64, z64, z64, z64, z64, z64, *tail_fake), meta

    if ndx and (not ndz) and (not ndw):
        @cute.kernel
        def _k100(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, p_dx, cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l100(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dx: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k100(p_x, p_z, p_w, p_dy, p_dx, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l100, (z64, z64, z64, z64, z64, *tail_fake), meta

    if (not ndx) and ndz and ndw:
        @cute.kernel
        def _k011(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dz: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, cutlass.Int64(0), p_dz, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l011(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dz: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k011(p_x, p_z, p_w, p_dy, p_dz, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l011, (z64, z64, z64, z64, z64, z64, *tail_fake), meta

    if (not ndx) and ndz and (not ndw):
        @cute.kernel
        def _k010(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dz: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, cutlass.Int64(0), p_dz, cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l010(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dz: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k010(p_x, p_z, p_w, p_dy, p_dz, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l010, (z64, z64, z64, z64, z64, *tail_fake), meta

    if (not ndx) and (not ndz) and ndw:
        @cute.kernel
        def _k001(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
            op.keep_i64(p_w)
            sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
            _bwd_body(p_x, p_z, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

        @cute.jit
        def _l001(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_dw_part: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
            _k001(p_x, p_z, p_w, p_dy, p_dw_part, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        return _l001, (z64, z64, z64, z64, z64, *tail_fake), meta

    @cute.kernel
    def _k000(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32):
        op.keep_i64(p_w)
        op.keep_f32(p_inv_d)
        op.keep_f32(p_eps)
        sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16, alignment=16), cute.make_layout((16,)))
        _bwd_body(p_x, p_z, p_w, p_dy, cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), p_m, p_d, p_gx, p_inv_d, p_eps, sm_red)

    @cute.jit
    def _l000(p_x: cutlass.Int64, p_z: cutlass.Int64, p_w: cutlass.Int64, p_dy: cutlass.Int64, p_m: cutlass.Uint32, p_d: cutlass.Uint32, p_gx: cutlass.Uint32, p_inv_d: cutlass.Float32, p_eps: cutlass.Float32, gx: cutlass.Uint32, stream: cuda_driver.CUstream):
        _k000(p_x, p_z, p_w, p_dy, p_m, p_d, p_gx, p_inv_d, p_eps).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    return _l000, (z64, z64, z64, z64, *tail_fake), meta


__all__ = [
    "make_norm_bwd",
    "make_norm_dw_reduce",
    "make_norm_fwd",
    "make_norm_fwd_mx8",
    "make_rms_norm_gated_bwd",
]
