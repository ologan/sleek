# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Absorbed Paged MLA kernels (0 B spills, 7 consolidated .so variants).

Consolidates 54 legacy PTX permutations down to 7 dynamically parameterized CuTe AOT kernels:
  - ``make_mla_write_latent_kernel``: 1 variant (flat-slot view, runtime d_latent & d_rope)
  - ``make_mla_paged_decode_kernel(d_latent in {128, 256, 512}, d_rope in {32, 64})``: 6 variants
    (grid ``(H, B, 1)`` for L2 sharing across heads, single-pass ``ckv`` reuse for QK dot + FP32 V accum,
    hoisted block-outer/token-inner ``Uint64`` pointers, overlapped ``ckv`` + ``kpe`` loads,
    dynamic bshift/bmask/softcap/lse, 8-warp SMEM merge reusing accumulator registers)

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

import math

_LOG2E_F32 = 1.4426950408889634
_LN2_F32 = 0.6931471805599453
_VALID_D_LATENT = (128, 256, 512)
_VALID_D_ROPE = (32, 64)

_OPS_CACHE = None


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    @dsl_user_op
    def ld_g_i32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.u16 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u16(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.b32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_b32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.b32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v2.b32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint64(addr),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def st_s_v4_f32(sptr_u32, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(sptr_u32),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    # Pure math & conversions (ALL has_side_effects=False!)

    @dsl_user_op
    def unpack_bf16x2(u, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16_u16(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def fma_rn_f32(a, b, c, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def max_f32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "max.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ex2_ftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ex2.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def lg2_ftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "lg2.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def div_rn_f32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "div.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.ld_g_i32 = ld_g_i32
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.st_g_f32 = st_g_f32
    ns.ld_g_b32 = ld_g_b32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.fma_rn_f32 = fma_rn_f32
    ns.max_f32 = max_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.lg2_ftz_f32 = lg2_ftz_f32
    ns.div_rn_f32 = div_rn_f32

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Flat-Slot MLA Latent Scatter (1 consolidated .so for all shapes)
# ---------------------------------------------------------------------------


def make_mla_write_latent_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for flat-slot MLA latent scatter (1 warp/token, all dims)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _mla_write_latent_kernel(
        ckv_ptr: cutlass.Uint64,
        kpe_ptr: cutlass.Uint64,
        ckv_cache_ptr: cutlass.Uint64,
        kpe_cache_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        d_latent: cutlass.Uint32,
        d_rope: cutlass.Uint32,
        max_slots: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_i, _, _ = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        tok = cutlass.Uint32(tok_i)
        lane = cutlass.Uint32(lane_i)

        slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(tok) << cutlass.Uint64(2)))
        if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
            slot_u = cutlass.Uint32(slot_s)
            ckv_rb = cutlass.Uint64(d_latent) << cutlass.Uint64(1)
            ckv_s = ckv_ptr + cutlass.Uint64(tok) * ckv_rb
            ckv_d = ckv_cache_ptr + cutlass.Uint64(slot_u) * ckv_rb

            if d_latent == cutlass.Uint32(128):
                lb = cutlass.Uint64(lane) << cutlass.Uint64(3)
                c0, c1 = op.ld_g_v2_b32(ckv_s + lb)
                op.st_g_v2_b32(ckv_d + lb, c0, c1)
            elif d_latent == cutlass.Uint32(256):
                lb = cutlass.Uint64(lane) << cutlass.Uint64(4)
                c0, c1, c2, c3 = op.ld_g_v4_b32(ckv_s + lb)
                op.st_g_v4_b32(ckv_d + lb, c0, c1, c2, c3)
            else:
                lb = cutlass.Uint64(lane) << cutlass.Uint64(4)
                c0, c1, c2, c3 = op.ld_g_v4_b32(ckv_s + lb)
                c4, c5, c6, c7 = op.ld_g_v4_b32(ckv_s + lb + cutlass.Uint64(512))
                op.st_g_v4_b32(ckv_d + lb, c0, c1, c2, c3)
                op.st_g_v4_b32(ckv_d + lb + cutlass.Uint64(512), c4, c5, c6, c7)

            kpe_rb = cutlass.Uint64(d_rope) << cutlass.Uint64(1)
            kpe_s = kpe_ptr + cutlass.Uint64(tok) * kpe_rb
            kpe_d = kpe_cache_ptr + cutlass.Uint64(slot_u) * kpe_rb
            if d_rope == cutlass.Uint32(32):
                lb_k = cutlass.Uint64(lane) << cutlass.Uint64(1)
                hk = op.ld_g_u16(kpe_s + lb_k)
                op.st_g_u16(kpe_d + lb_k, hk)
            else:
                lb_k = cutlass.Uint64(lane) << cutlass.Uint64(2)
                rk = op.ld_g_b32(kpe_s + lb_k)
                op.st_g_b32(kpe_d + lb_k, rk)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        ckv_ptr: cutlass.Uint64,
        kpe_ptr: cutlass.Uint64,
        ckv_cache_ptr: cutlass.Uint64,
        kpe_cache_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        d_latent: cutlass.Uint32,
        d_rope: cutlass.Uint32,
        max_slots: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _mla_write_latent_kernel(
            ckv_ptr,
            kpe_ptr,
            ckv_cache_ptr,
            kpe_cache_ptr,
            slots_ptr,
            d_latent,
            d_rope,
            max_slots,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(512),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. 8-Warp Absorbed Paged MLA Decode (6 consolidated .so variants)
# ---------------------------------------------------------------------------


def make_mla_paged_decode_kernel(
    d_latent: int = 512,
    d_rope: int = 64,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build ``@cute.jit`` factory for 8-warp single-pass Absorbed Paged MLA Decode."""
    DL = int(d_latent)
    DR = int(d_rope)
    if DL not in _VALID_D_LATENT:
        raise ValueError(f"make_mla_paged_decode_kernel: d_latent must be in {_VALID_D_LATENT}, got {DL}")
    if DR not in _VALID_D_ROPE:
        raise ValueError(f"make_mla_paged_decode_kernel: d_rope must be in {_VALID_D_ROPE}, got {DR}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_dr64 = DR == 64
    ckv_lane_shift = 3 if DL == 128 else 4
    kpe_lane_shift = 2 if is_dr64 else 1
    smem_lane_shift = 4 if DL == 128 else (5 if DL == 256 else 6)
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _mla_paged_decode_kernel(
        qn_ptr: cutlass.Uint64,
        qpe_ptr: cutlass.Uint64,
        ckvc_ptr: cutlass.Uint64,
        kpec_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * DL), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Grid = (H, B, 1) so all heads of batch b share ckv/kpe pages concurrently in L2
        h_i, b_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        h = cutlass.Uint32(h_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
        kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
        max_cap = max_blocks << bshift
        kvl = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)

        bh = b * H + h
        lb_ckv = cutlass.Uint64(lane << cutlass.Uint32(ckv_lane_shift))
        lb_kpe = cutlass.Uint64(lane << cutlass.Uint32(kpe_lane_shift))
        bh_ckv_off = cutlass.Uint64(bh) * cutlass.Uint64(DL * 2)
        o_p = o_ptr + bh_ckv_off + lb_ckv

        if kvl == cutlass.Uint32(0):
            if warp == cutlass.Uint32(0):
                z0 = cutlass.Uint32(0)
                if cutlass.const_expr(DL == 128):
                    op.st_g_v2_b32(o_p, z0, z0)
                elif cutlass.const_expr(DL == 256):
                    op.st_g_v4_b32(o_p, z0, z0, z0, z0)
                else:
                    op.st_g_v4_b32(o_p, z0, z0, z0, z0)
                    op.st_g_v4_b32(o_p + cutlass.Uint64(512), z0, z0, z0, z0)
                if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                    op.st_g_f32(
                        lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)),
                        cutlass.Float32(-math.inf),
                    )
        else:
            qn_p = qn_ptr + bh_ckv_off + lb_ckv
            qpe_p = qpe_ptr + cutlass.Uint64(bh) * cutlass.Uint64(DR * 2) + lb_kpe

            qpe0 = cutlass.Float32(0.0)
            qpe1 = cutlass.Float32(0.0)
            if cutlass.const_expr(is_dr64):
                qpe0, qpe1 = op.unpack_bf16x2(op.ld_g_b32(qpe_p))
            else:
                qpe0 = op.unpack_bf16_u16(op.ld_g_u16(qpe_p))

            pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
            block_size = bmask + cutlass.Uint32(1)
            num_log_blks = (kvl + bmask) >> bshift
            ckv_step = cutlass.Uint64(8 * DL * 2)
            kpe_step = cutlass.Uint64(8 * DR * 2)
            sacc_base = op.smem_ptr_u32(s_acc.iterator)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)

            if cutlass.const_expr(DL == 512):
                rq0, rq1, rq2, rq3 = op.ld_g_v4_b32(qn_p)
                rq4, rq5, rq6, rq7 = op.ld_g_v4_b32(qn_p + cutlass.Uint64(512))

                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)
                a8 = cutlass.Float32(0.0)
                a9 = cutlass.Float32(0.0)
                a10 = cutlass.Float32(0.0)
                a11 = cutlass.Float32(0.0)
                a12 = cutlass.Float32(0.0)
                a13 = cutlass.Float32(0.0)
                a14 = cutlass.Float32(0.0)
                a15 = cutlass.Float32(0.0)

                blk_idx = cutlass.Uint32(0)
                while blk_idx < num_log_blks:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot0 = (cutlass.Uint32(pblk_s) << bshift) + boff
                            ckv_p = ckvc_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DL * 2) + lb_ckv
                            kpe_p = kpec_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DR * 2) + lb_kpe
                            while boff < tok_end:
                                rc0, rc1, rc2, rc3 = op.ld_g_v4_b32(ckv_p, nc=True, l2_256b=use_l2)
                                rc4, rc5, rc6, rc7 = op.ld_g_v4_b32(
                                    ckv_p + cutlass.Uint64(512), nc=True, l2_256b=use_l2
                                )
                                rpe_u32 = cutlass.Uint32(0)
                                rpe_u16 = cutlass.Uint16(0)
                                if cutlass.const_expr(is_dr64):
                                    rpe_u32 = op.ld_g_b32(kpe_p, nc=True)
                                else:
                                    rpe_u16 = op.ld_g_u16(kpe_p, nc=True)

                                fq0, fq1 = op.unpack_bf16x2(rq0)
                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                dot = fq0 * fc0
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq1)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq2)
                                fc0, fc1 = op.unpack_bf16x2(rc2)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq3)
                                fc0, fc1 = op.unpack_bf16x2(rc3)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq4)
                                fc0, fc1 = op.unpack_bf16x2(rc4)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq5)
                                fc0, fc1 = op.unpack_bf16x2(rc5)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq6)
                                fc0, fc1 = op.unpack_bf16x2(rc6)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq7)
                                fc0, fc1 = op.unpack_bf16x2(rc7)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)

                                if cutlass.const_expr(is_dr64):
                                    kp0, kp1 = op.unpack_bf16x2(rpe_u32)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)
                                    dot = op.fma_rn_f32(qpe1, kp1, dot)
                                else:
                                    kp0 = op.unpack_bf16_u16(rpe_u16)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot * scale
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                mnew = op.max_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                mw = mnew

                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                a0 = op.fma_rn_f32(p, fc0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, fc1, a1 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                a2 = op.fma_rn_f32(p, fc0, a2 * alpha)
                                a3 = op.fma_rn_f32(p, fc1, a3 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc2)
                                a4 = op.fma_rn_f32(p, fc0, a4 * alpha)
                                a5 = op.fma_rn_f32(p, fc1, a5 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc3)
                                a6 = op.fma_rn_f32(p, fc0, a6 * alpha)
                                a7 = op.fma_rn_f32(p, fc1, a7 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc4)
                                a8 = op.fma_rn_f32(p, fc0, a8 * alpha)
                                a9 = op.fma_rn_f32(p, fc1, a9 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc5)
                                a10 = op.fma_rn_f32(p, fc0, a10 * alpha)
                                a11 = op.fma_rn_f32(p, fc1, a11 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc6)
                                a12 = op.fma_rn_f32(p, fc0, a12 * alpha)
                                a13 = op.fma_rn_f32(p, fc1, a13 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc7)
                                a14 = op.fma_rn_f32(p, fc0, a14 * alpha)
                                a15 = op.fma_rn_f32(p, fc1, a15 * alpha)

                                ckv_p = ckv_p + ckv_step
                                kpe_p = kpe_p + kpe_step
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                op.st_s_v4_f32(sacc_p + cutlass.Uint32(16), a4, a5, a6, a7)
                op.st_s_v4_f32(sacc_p + cutlass.Uint32(32), a8, a9, a10, a11)
                op.st_s_v4_f32(sacc_p + cutlass.Uint32(48), a12, a13, a14, a15)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(8), kvl, cutlass.Uint32(8))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        mtot = op.max_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)
                    a8 = cutlass.Float32(0.0)
                    a9 = cutlass.Float32(0.0)
                    a10 = cutlass.Float32(0.0)
                    a11 = cutlass.Float32(0.0)
                    a12 = cutlass.Float32(0.0)
                    a13 = cutlass.Float32(0.0)
                    a14 = cutlass.Float32(0.0)
                    a15 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if sl > cutlass.Float32(0.0):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(v0, wsc, a0)
                            a1 = op.fma_rn_f32(v1, wsc, a1)
                            a2 = op.fma_rn_f32(v2, wsc, a2)
                            a3 = op.fma_rn_f32(v3, wsc, a3)
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp + cutlass.Uint32(16))
                            a4 = op.fma_rn_f32(v0, wsc, a4)
                            a5 = op.fma_rn_f32(v1, wsc, a5)
                            a6 = op.fma_rn_f32(v2, wsc, a6)
                            a7 = op.fma_rn_f32(v3, wsc, a7)
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp + cutlass.Uint32(32))
                            a8 = op.fma_rn_f32(v0, wsc, a8)
                            a9 = op.fma_rn_f32(v1, wsc, a9)
                            a10 = op.fma_rn_f32(v2, wsc, a10)
                            a11 = op.fma_rn_f32(v3, wsc, a11)
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp + cutlass.Uint32(48))
                            a12 = op.fma_rn_f32(v0, wsc, a12)
                            a13 = op.fma_rn_f32(v1, wsc, a13)
                            a14 = op.fma_rn_f32(v2, wsc, a14)
                            a15 = op.fma_rn_f32(v3, wsc, a15)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
                        z0 = cutlass.Uint32(0)
                        op.st_g_v4_b32(o_p, z0, z0, z0, z0)
                        op.st_g_v4_b32(o_p + cutlass.Uint64(512), z0, z0, z0, z0)
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                        op.st_g_v4_b32(
                            o_p,
                            op.pack_bf16x2(a0 * invl, a1 * invl),
                            op.pack_bf16x2(a2 * invl, a3 * invl),
                            op.pack_bf16x2(a4 * invl, a5 * invl),
                            op.pack_bf16x2(a6 * invl, a7 * invl),
                        )
                        op.st_g_v4_b32(
                            o_p + cutlass.Uint64(512),
                            op.pack_bf16x2(a8 * invl, a9 * invl),
                            op.pack_bf16x2(a10 * invl, a11 * invl),
                            op.pack_bf16x2(a12 * invl, a13 * invl),
                            op.pack_bf16x2(a14 * invl, a15 * invl),
                        )
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)), lse_val)
            elif cutlass.const_expr(DL == 256):
                rq0, rq1, rq2, rq3 = op.ld_g_v4_b32(qn_p)

                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)

                blk_idx = cutlass.Uint32(0)
                while blk_idx < num_log_blks:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot0 = (cutlass.Uint32(pblk_s) << bshift) + boff
                            ckv_p = ckvc_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DL * 2) + lb_ckv
                            kpe_p = kpec_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DR * 2) + lb_kpe
                            while boff < tok_end:
                                rc0, rc1, rc2, rc3 = op.ld_g_v4_b32(ckv_p, nc=True, l2_256b=use_l2)
                                rpe_u32 = cutlass.Uint32(0)
                                rpe_u16 = cutlass.Uint16(0)
                                if cutlass.const_expr(is_dr64):
                                    rpe_u32 = op.ld_g_b32(kpe_p, nc=True)
                                else:
                                    rpe_u16 = op.ld_g_u16(kpe_p, nc=True)

                                fq0, fq1 = op.unpack_bf16x2(rq0)
                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                dot = fq0 * fc0
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq1)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq2)
                                fc0, fc1 = op.unpack_bf16x2(rc2)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq3)
                                fc0, fc1 = op.unpack_bf16x2(rc3)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)

                                if cutlass.const_expr(is_dr64):
                                    kp0, kp1 = op.unpack_bf16x2(rpe_u32)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)
                                    dot = op.fma_rn_f32(qpe1, kp1, dot)
                                else:
                                    kp0 = op.unpack_bf16_u16(rpe_u16)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot * scale
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                mnew = op.max_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                mw = mnew

                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                a0 = op.fma_rn_f32(p, fc0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, fc1, a1 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                a2 = op.fma_rn_f32(p, fc0, a2 * alpha)
                                a3 = op.fma_rn_f32(p, fc1, a3 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc2)
                                a4 = op.fma_rn_f32(p, fc0, a4 * alpha)
                                a5 = op.fma_rn_f32(p, fc1, a5 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc3)
                                a6 = op.fma_rn_f32(p, fc0, a6 * alpha)
                                a7 = op.fma_rn_f32(p, fc1, a7 * alpha)

                                ckv_p = ckv_p + ckv_step
                                kpe_p = kpe_p + kpe_step
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                op.st_s_v4_f32(sacc_p + cutlass.Uint32(16), a4, a5, a6, a7)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(8), kvl, cutlass.Uint32(8))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        mtot = op.max_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if sl > cutlass.Float32(0.0):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(v0, wsc, a0)
                            a1 = op.fma_rn_f32(v1, wsc, a1)
                            a2 = op.fma_rn_f32(v2, wsc, a2)
                            a3 = op.fma_rn_f32(v3, wsc, a3)
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp + cutlass.Uint32(16))
                            a4 = op.fma_rn_f32(v0, wsc, a4)
                            a5 = op.fma_rn_f32(v1, wsc, a5)
                            a6 = op.fma_rn_f32(v2, wsc, a6)
                            a7 = op.fma_rn_f32(v3, wsc, a7)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
                        z0 = cutlass.Uint32(0)
                        op.st_g_v4_b32(o_p, z0, z0, z0, z0)
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                        op.st_g_v4_b32(
                            o_p,
                            op.pack_bf16x2(a0 * invl, a1 * invl),
                            op.pack_bf16x2(a2 * invl, a3 * invl),
                            op.pack_bf16x2(a4 * invl, a5 * invl),
                            op.pack_bf16x2(a6 * invl, a7 * invl),
                        )
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)), lse_val)
            else:
                # d_latent == 128
                rq0, rq1 = op.ld_g_v2_b32(qn_p)

                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)

                blk_idx = cutlass.Uint32(0)
                while blk_idx < num_log_blks:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot0 = (cutlass.Uint32(pblk_s) << bshift) + boff
                            ckv_p = ckvc_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DL * 2) + lb_ckv
                            kpe_p = kpec_ptr + cutlass.Uint64(slot0) * cutlass.Uint64(DR * 2) + lb_kpe
                            while boff < tok_end:
                                rc0, rc1 = op.ld_g_v2_b32(ckv_p, nc=True, l2_256b=use_l2)
                                rpe_u32 = cutlass.Uint32(0)
                                rpe_u16 = cutlass.Uint16(0)
                                if cutlass.const_expr(is_dr64):
                                    rpe_u32 = op.ld_g_b32(kpe_p, nc=True)
                                else:
                                    rpe_u16 = op.ld_g_u16(kpe_p, nc=True)

                                fq0, fq1 = op.unpack_bf16x2(rq0)
                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                dot = fq0 * fc0
                                dot = op.fma_rn_f32(fq1, fc1, dot)
                                fq0, fq1 = op.unpack_bf16x2(rq1)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                dot = op.fma_rn_f32(fq0, fc0, dot)
                                dot = op.fma_rn_f32(fq1, fc1, dot)

                                if cutlass.const_expr(is_dr64):
                                    kp0, kp1 = op.unpack_bf16x2(rpe_u32)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)
                                    dot = op.fma_rn_f32(qpe1, kp1, dot)
                                else:
                                    kp0 = op.unpack_bf16_u16(rpe_u16)
                                    dot = op.fma_rn_f32(qpe0, kp0, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot * scale
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                mnew = op.max_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                mw = mnew

                                fc0, fc1 = op.unpack_bf16x2(rc0)
                                a0 = op.fma_rn_f32(p, fc0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, fc1, a1 * alpha)
                                fc0, fc1 = op.unpack_bf16x2(rc1)
                                a2 = op.fma_rn_f32(p, fc0, a2 * alpha)
                                a3 = op.fma_rn_f32(p, fc1, a3 * alpha)

                                ckv_p = ckv_p + ckv_step
                                kpe_p = kpe_p + kpe_step
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(8), kvl, cutlass.Uint32(8))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        mtot = op.max_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if sl > cutlass.Float32(0.0):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(DL * 4) + (lane << cutlass.Uint32(smem_lane_shift))
                            v0, v1, v2, v3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(v0, wsc, a0)
                            a1 = op.fma_rn_f32(v1, wsc, a1)
                            a2 = op.fma_rn_f32(v2, wsc, a2)
                            a3 = op.fma_rn_f32(v3, wsc, a3)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
                        z0 = cutlass.Uint32(0)
                        op.st_g_v2_b32(o_p, z0, z0)
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                        op.st_g_v2_b32(
                            o_p,
                            op.pack_bf16x2(a0 * invl, a1 * invl),
                            op.pack_bf16x2(a2 * invl, a3 * invl),
                        )
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        qn_ptr: cutlass.Uint64,
        qpe_ptr: cutlass.Uint64,
        ckvc_ptr: cutlass.Uint64,
        kpec_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _mla_paged_decode_kernel(
            qn_ptr,
            qpe_ptr,
            ckvc_ptr,
            kpec_ptr,
            pt_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            H,
            max_blocks,
            bshift,
            bmask,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Float32(0.05),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(16),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"d_latent": DL, "d_rope": DR, "pdl": use_pdl, "l2_256b": use_l2}


__all__ = [
    "make_mla_paged_decode_kernel",
    "make_mla_write_latent_kernel",
]
