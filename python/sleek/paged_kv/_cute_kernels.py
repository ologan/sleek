# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Paged-KV kernels (0 B spills, 10 consolidated .so variants).

Consolidates 54 legacy PTX permutations down to 10 CuTe AOT kernels:
  - ``make_paged_kv_write_kernel(head_dim in {64, 128})``: 2 variants (flat-slot view, block_size-agnostic)
  - ``make_rope_and_write_paged_kv_kernel(head_dim in {64, 128}, interleaved in {False, True})``: 4 variants (flat-slot, zero branch overhead)
  - ``make_paged_kv_decode_kernel(head_dim in {64, 128})``: 2 variants (8 warps/CTA, hoisted block-outer/token-inner
    Uint64 pointers, dynamic bshift/bmask/causal/softcap/lse)
  - ``make_paged_kv_prefill_kernel(head_dim in {64, 128})``: 2 variants (4 warps/CTA, hoisted block-outer/token-inner
    Uint64 pointers, dynamic packed/bshift/bmask/causal/softcap/lse)

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

import math

_LOG2E_F32 = 1.4426950408889634
_LN2_F32 = 0.6931471805599453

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
    def ld_g_i32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.s32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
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
    def ld_g_f32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.f32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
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
    def ld_g_v2_f32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v2.f32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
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

    @dsl_user_op
    def st_s_v2_f32(sptr_u32, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v2_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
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
    def pack_bf16_u16(f, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.bf16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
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
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.ld_g_b32 = ld_g_b32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.st_s_v2_f32 = st_s_v2_f32
    ns.ld_s_v2_f32 = ld_s_v2_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.fma_rn_f32 = fma_rn_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.lg2_ftz_f32 = lg2_ftz_f32
    ns.div_rn_f32 = div_rn_f32

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Paged-KV Token Scatter Write (flat slot, block_size-agnostic)
# ---------------------------------------------------------------------------


def make_paged_kv_write_kernel(head_dim: int = 128, pdl: bool = True):
    """Build ``@cute.jit`` factory for flat-slot paged KV scatter (1 warp per ``(tok, hkv)``)."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_paged_kv_write_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    lane_shift = 3 if is_d128 else 2

    @cute.kernel
    def _paged_kv_write_kernel(
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        max_slots: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_i, hkv_i, _ = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        tok = cutlass.Uint32(tok_i)
        hkv = cutlass.Uint32(hkv_i)
        lane = cutlass.Uint32(lane_i)

        slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(tok) << cutlass.Uint64(2)))
        if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
            slot_u = cutlass.Uint32(slot_s)
            lbytes = cutlass.Uint64(lane << cutlass.Uint32(lane_shift))
            src_off = cutlass.Uint64(tok * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
            dst_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
            if cutlass.const_expr(is_d128):
                k0, k1 = op.ld_g_v2_b32(k_ptr + src_off)
                v0, v1 = op.ld_g_v2_b32(v_ptr + src_off)
                op.st_g_v2_b32(kc_ptr + dst_off, k0, k1)
                op.st_g_v2_b32(vc_ptr + dst_off, v0, v1)
            else:
                k0 = op.ld_g_b32(k_ptr + src_off)
                v0 = op.ld_g_b32(v_ptr + src_off)
                op.st_g_b32(kc_ptr + dst_off, k0)
                op.st_g_b32(vc_ptr + dst_off, v0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        max_slots: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _paged_kv_write_kernel(k_ptr, v_ptr, kc_ptr, vc_ptr, slots_ptr, Hkv, max_slots).launch(
            grid=(grid_x, grid_y, 1),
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
        cutlass.Uint32(2),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Fused RoPE(Q, K) + Flat-Slot Paged-KV Write (block_size-agnostic)
# ---------------------------------------------------------------------------


def make_rope_and_write_paged_kv_kernel(head_dim: int = 128, interleaved: bool = False, pdl: bool = True):
    """Build ``@cute.jit`` factory for fused RoPE(Q, K) + flat-slot paged KV scatter."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_rope_and_write_paged_kv_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    is_iv = bool(interleaved)

    @cute.kernel
    def _rope_write_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cs_ptr: cutlass.Uint64,
        pos_ptr: cutlass.Uint64,
        qout_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        max_slots: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_i, hy_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tok = cutlass.Uint32(tok_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        h = (cutlass.Uint32(hy_i) << cutlass.Uint32(2)) + warp

        if h < (Hq + Hkv):
            tok_b4 = cutlass.Uint64(tok) << cutlass.Uint64(2)
            pos_s = op.ld_g_i32(pos_ptr + tok_b4, nc=True)
            if (pos_s >= cutlass.Int32(0)) & (cutlass.Uint32(pos_s) < max_pos):
                cs_row = cs_ptr + cutlass.Uint64(cutlass.Uint32(pos_s)) * cutlass.Uint64(HD * 4)
                if h < Hq:
                    src_off = cutlass.Uint64(tok * Hq + h) * cutlass.Uint64(HD * 2)
                    src = q_ptr + src_off
                    dst = qout_ptr + src_off
                    if cutlass.const_expr(is_d128):
                        c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(3))
                        c0, c1 = op.ld_g_v2_f32(c_addr, nc=True)
                        s0, s1 = op.ld_g_v2_f32(c_addr + cutlass.Uint64(256), nc=True)
                        if cutlass.const_expr(not is_iv):
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            pk0 = op.ld_g_b32(src + lo_off)
                            pk1 = op.ld_g_b32(src + lo_off + cutlass.Uint64(128))
                            x0, x1 = op.unpack_bf16x2(pk0)
                            x2, x3 = op.unpack_bf16x2(pk1)
                            y0 = x0 * c0 - x2 * s0
                            y2 = x2 * c0 + x0 * s0
                            y1 = x1 * c1 - x3 * s1
                            y3 = x3 * c1 + x1 * s1
                            op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                            op.st_g_b32(dst + lo_off + cutlass.Uint64(128), op.pack_bf16x2(y2, y3))
                        else:
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                            pk0, pk1 = op.ld_g_v2_b32(src + lo_off)
                            x0, x1 = op.unpack_bf16x2(pk0)
                            x2, x3 = op.unpack_bf16x2(pk1)
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            y2 = x2 * c1 - x3 * s1
                            y3 = x3 * c1 + x2 * s1
                            op.st_g_v2_b32(dst + lo_off, op.pack_bf16x2(y0, y1), op.pack_bf16x2(y2, y3))
                    else:
                        c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(2))
                        c0 = op.ld_g_f32(c_addr, nc=True)
                        s0 = op.ld_g_f32(c_addr + cutlass.Uint64(128), nc=True)
                        if cutlass.const_expr(not is_iv):
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(1)
                            x0 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off))
                            x1 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off + cutlass.Uint64(64)))
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            op.st_g_u16(dst + lo_off, op.pack_bf16_u16(y0))
                            op.st_g_u16(dst + lo_off + cutlass.Uint64(64), op.pack_bf16_u16(y1))
                        else:
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                else:
                    slot_s = op.ld_g_i32(slots_ptr + tok_b4, nc=True)
                    if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
                        slot_u = cutlass.Uint32(slot_s)
                        hkv = h - Hq
                        src_off = cutlass.Uint64(tok * Hkv + hkv) * cutlass.Uint64(HD * 2)
                        dst_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * 2)
                        src = k_ptr + src_off
                        dst = kc_ptr + dst_off
                        if cutlass.const_expr(is_d128):
                            c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(3))
                            v_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                            c0, c1 = op.ld_g_v2_f32(c_addr, nc=True)
                            s0, s1 = op.ld_g_v2_f32(c_addr + cutlass.Uint64(256), nc=True)
                            v0, v1 = op.ld_g_v2_b32(v_ptr + src_off + v_off)
                            if cutlass.const_expr(not is_iv):
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                pk0 = op.ld_g_b32(src + lo_off)
                                pk1 = op.ld_g_b32(src + lo_off + cutlass.Uint64(128))
                                x0, x1 = op.unpack_bf16x2(pk0)
                                x2, x3 = op.unpack_bf16x2(pk1)
                                y0 = x0 * c0 - x2 * s0
                                y2 = x2 * c0 + x0 * s0
                                y1 = x1 * c1 - x3 * s1
                                y3 = x3 * c1 + x1 * s1
                                op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                                op.st_g_b32(dst + lo_off + cutlass.Uint64(128), op.pack_bf16x2(y2, y3))
                                op.st_g_v2_b32(vc_ptr + dst_off + v_off, v0, v1)
                            else:
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                                pk0, pk1 = op.ld_g_v2_b32(src + lo_off)
                                x0, x1 = op.unpack_bf16x2(pk0)
                                x2, x3 = op.unpack_bf16x2(pk1)
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                y2 = x2 * c1 - x3 * s1
                                y3 = x3 * c1 + x2 * s1
                                op.st_g_v2_b32(dst + lo_off, op.pack_bf16x2(y0, y1), op.pack_bf16x2(y2, y3))
                                op.st_g_v2_b32(vc_ptr + dst_off + v_off, v0, v1)
                        else:
                            c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(2))
                            v_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            c0 = op.ld_g_f32(c_addr, nc=True)
                            s0 = op.ld_g_f32(c_addr + cutlass.Uint64(128), nc=True)
                            v0 = op.ld_g_b32(v_ptr + src_off + v_off)
                            if cutlass.const_expr(not is_iv):
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(1)
                                x0 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off))
                                x1 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off + cutlass.Uint64(64)))
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                op.st_g_u16(dst + lo_off, op.pack_bf16_u16(y0))
                                op.st_g_u16(dst + lo_off + cutlass.Uint64(64), op.pack_bf16_u16(y1))
                                op.st_g_b32(vc_ptr + dst_off + v_off, v0)
                            else:
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                                op.st_g_b32(vc_ptr + dst_off + v_off, v0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cs_ptr: cutlass.Uint64,
        pos_ptr: cutlass.Uint64,
        qout_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        max_slots: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _rope_write_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            cs_ptr,
            pos_ptr,
            qout_ptr,
            kc_ptr,
            vc_ptr,
            slots_ptr,
            Hq,
            Hkv,
            max_pos,
            max_slots,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(128),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cutlass.Int32(10),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "interleaved": is_iv, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 3. 8-Warp Paged-KV Decode (dynamic bshift/bmask/causal/softcap/lse)
# ---------------------------------------------------------------------------


def make_paged_kv_decode_kernel(head_dim: int = 128, pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for 8-warp bit-deterministic Paged-KV GQA decode."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_paged_kv_decode_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_d128 = HD == 128
    lane_shift = 3 if is_d128 else 2
    lane_f32_shift = 4 if is_d128 else 3
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _paged_kv_decode_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, hq_i, tq_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        hq = cutlass.Uint32(hq_i)
        tq = cutlass.Uint32(tq_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
        kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
        max_cap = max_blocks << bshift
        kvl = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
        if causal != cutlass.Uint32(0):
            delta = (Tq - cutlass.Uint32(1)) - tq
            kvl = cutlass.select_(kvl > delta, kvl - delta, cutlass.Uint32(0))

        row_idx = (b * Hq + hq) * Tq + tq
        row_off = cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2)
        lbytes = cutlass.Uint64(lane << cutlass.Uint32(lane_shift))
        o_p = o_ptr + row_off + lbytes

        if kvl == cutlass.Uint32(0):
            if warp == cutlass.Uint32(0):
                if cutlass.const_expr(is_d128):
                    op.st_g_v2_b32(o_p, cutlass.Uint32(0), cutlass.Uint32(0))
                else:
                    op.st_g_b32(o_p, cutlass.Uint32(0))
                if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                    op.st_g_f32(
                        lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
                        cutlass.Float32(-math.inf),
                    )
        else:
            q_p = q_ptr + row_off + lbytes
            grp = Hq // Hkv
            hkv = hq // grp
            pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
            block_size = bmask + cutlass.Uint32(1)
            num_log_blks = (kvl + bmask) >> bshift
            step_bytes = cutlass.Uint64(cutlass.Uint32(8) * Hkv) * cutlass.Uint64(HD * 2)
            sacc_base = op.smem_ptr_u32(s_acc.iterator)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)

            if cutlass.const_expr(is_d128):
                qpk0, qpk1 = op.ld_g_v2_b32(q_p)
                q0, q1 = op.unpack_bf16x2(qpk0)
                q2, q3 = op.unpack_bf16x2(qpk1)
                q0 = q0 * scale
                q1 = q1 * scale
                q2 = q2 * scale
                q3 = q3 * scale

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
                            kv_off = cutlass.Uint64(slot0 * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
                            kp = kc_ptr + kv_off
                            vp = vc_ptr + kv_off
                            while boff < tok_end:
                                kpk0, kpk1 = op.ld_g_v2_b32(kp, nc=True, l2_256b=use_l2)
                                vpk0, vpk1 = op.ld_g_v2_b32(vp, nc=True, l2_256b=use_l2)
                                k0, k1 = op.unpack_bf16x2(kpk0)
                                k2, k3 = op.unpack_bf16x2(kpk1)
                                dot = q0 * k0
                                dot = op.fma_rn_f32(q1, k1, dot)
                                dot = op.fma_rn_f32(q2, k2, dot)
                                dot = op.fma_rn_f32(q3, k3, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                v0, v1 = op.unpack_bf16x2(vpk0)
                                v2, v3 = op.unpack_bf16x2(vpk1)

                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                a0 = op.fma_rn_f32(p, v0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, v1, a1 * alpha)
                                a2 = op.fma_rn_f32(p, v2, a2 * alpha)
                                a3 = op.fma_rn_f32(p, v3, a3 * alpha)
                                mw = mnew

                                kp = kp + step_bytes
                                vp = vp + step_bytes
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(8), kvl, cutlass.Uint32(8))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1, lv2, lv3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                            a2 = op.fma_rn_f32(lv2, wsc, a2)
                            a3 = op.fma_rn_f32(lv3, wsc, a3)
                        w = w + cutlass.Uint32(1)

                    if ltot == cutlass.Float32(0.0):
                        op.st_g_v2_b32(o_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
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
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)
            else:
                # head_dim == 64 (2 BF16 / lane -> 1 b32 load)
                qpk0 = op.ld_g_b32(q_p)
                q0, q1 = op.unpack_bf16x2(qpk0)
                q0 = q0 * scale
                q1 = q1 * scale

                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)

                blk_idx = cutlass.Uint32(0)
                while blk_idx < num_log_blks:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot0 = (cutlass.Uint32(pblk_s) << bshift) + boff
                            kv_off = cutlass.Uint64(slot0 * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
                            kp = kc_ptr + kv_off
                            vp = vc_ptr + kv_off
                            while boff < tok_end:
                                kpk0 = op.ld_g_b32(kp, nc=True, l2_256b=use_l2)
                                vpk0 = op.ld_g_b32(vp, nc=True, l2_256b=use_l2)
                                k0, k1 = op.unpack_bf16x2(kpk0)
                                dot = q0 * k0
                                dot = op.fma_rn_f32(q1, k1, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                v0, v1 = op.unpack_bf16x2(vpk0)

                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                a0 = op.fma_rn_f32(p, v0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, v1, a1 * alpha)
                                mw = mnew

                                kp = kp + step_bytes
                                vp = vp + step_bytes
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                op.st_s_v2_f32(sacc_p, a0, a1)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(8), kvl, cutlass.Uint32(8))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1 = op.ld_s_v2_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if ltot == cutlass.Float32(0.0):
                        op.st_g_b32(o_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                        op.st_g_b32(o_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _paged_kv_decode_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            pt_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            Hq,
            Hkv,
            Tq,
            max_blocks,
            bshift,
            bmask,
            causal,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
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
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(1),
        cutlass.Float32(0.1),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(1),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "pdl": use_pdl, "l2_256b": use_l2}


# ---------------------------------------------------------------------------
# 4. 4-Warp Paged-KV Prefill (dynamic packed/bshift/bmask/causal/softcap/lse)
# ---------------------------------------------------------------------------


def make_paged_kv_prefill_kernel(head_dim: int = 128, pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for 4-warp bit-deterministic Paged-KV Prefill (packed & padded)."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_paged_kv_prefill_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_d128 = HD == 128
    lane_shift = 3 if is_d128 else 2
    lane_f32_shift = 4 if is_d128 else 3
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _paged_kv_prefill_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ql_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        packed: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4), 16)
        s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bx_i, by_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        by = cutlass.Uint32(by_i)
        bz = cutlass.Uint32(bz_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        hq = by
        b = cutlass.Uint32(0)
        lq = cutlass.Uint32(0)
        ql = cutlass.Uint32(0)
        row_idx = cutlass.Uint32(0)
        valid_q = cutlass.Boolean(False)

        if packed != cutlass.Uint32(0):
            gtok = bx
            row_idx = gtok * Hq + hq
            acc = cutlass.Uint32(0)
            bi = cutlass.Uint32(0)
            found = cutlass.Boolean(False)
            while (bi < B) & (~found):
                s_ql = op.ld_g_i32(ql_ptr + (cutlass.Uint64(bi) << cutlass.Uint64(2)))
                c_ql = cutlass.select_(s_ql > cutlass.Int32(0), cutlass.Uint32(s_ql), cutlass.Uint32(0))
                nxt = acc + c_ql
                if gtok < nxt:
                    b = bi
                    ql = c_ql
                    lq = gtok - acc
                    found = cutlass.Boolean(True)
                else:
                    acc = nxt
                    bi = bi + cutlass.Uint32(1)
            valid_q = found
        else:
            b = bx
            lq = bz
            row_idx = (b * Hq + hq) * Tq + lq
            s_ql = op.ld_g_i32(ql_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            ql = cutlass.select_(s_ql > cutlass.Int32(0), cutlass.Uint32(s_ql), cutlass.Uint32(0))
            valid_q = lq < ql

        row_off = cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2)
        lbytes = cutlass.Uint64(lane << cutlass.Uint32(lane_shift))
        o_p = o_ptr + row_off + lbytes

        kvl = cutlass.Uint32(0)
        if valid_q:
            s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
            max_cap = max_blocks << bshift
            kvl = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
            if causal != cutlass.Uint32(0):
                delta = (ql - cutlass.Uint32(1)) - lq
                kvl = cutlass.select_(kvl > delta, kvl - delta, cutlass.Uint32(0))

        if kvl == cutlass.Uint32(0):
            if warp == cutlass.Uint32(0):
                if cutlass.const_expr(is_d128):
                    op.st_g_v2_b32(o_p, cutlass.Uint32(0), cutlass.Uint32(0))
                else:
                    op.st_g_b32(o_p, cutlass.Uint32(0))
                if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                    op.st_g_f32(
                        lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
                        cutlass.Float32(-math.inf),
                    )
        else:
            q_p = q_ptr + row_off + lbytes
            grp = Hq // Hkv
            hkv = hq // grp
            pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
            block_size = bmask + cutlass.Uint32(1)
            num_log_blks = (kvl + bmask) >> bshift
            step_bytes = cutlass.Uint64(cutlass.Uint32(4) * Hkv) * cutlass.Uint64(HD * 2)
            sacc_base = op.smem_ptr_u32(s_acc.iterator)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)

            if cutlass.const_expr(is_d128):
                qpk0, qpk1 = op.ld_g_v2_b32(q_p)
                q0, q1 = op.unpack_bf16x2(qpk0)
                q2, q3 = op.unpack_bf16x2(qpk1)
                q0 = q0 * scale
                q1 = q1 * scale
                q2 = q2 * scale
                q3 = q3 * scale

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
                            kv_off = cutlass.Uint64(slot0 * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
                            kp = kc_ptr + kv_off
                            vp = vc_ptr + kv_off
                            while boff < tok_end:
                                kpk0, kpk1 = op.ld_g_v2_b32(kp, nc=True, l2_256b=use_l2)
                                vpk0, vpk1 = op.ld_g_v2_b32(vp, nc=True, l2_256b=use_l2)
                                k0, k1 = op.unpack_bf16x2(kpk0)
                                k2, k3 = op.unpack_bf16x2(kpk1)
                                dot = q0 * k0
                                dot = op.fma_rn_f32(q1, k1, dot)
                                dot = op.fma_rn_f32(q2, k2, dot)
                                dot = op.fma_rn_f32(q3, k3, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                v0, v1 = op.unpack_bf16x2(vpk0)
                                v2, v3 = op.unpack_bf16x2(vpk1)

                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                a0 = op.fma_rn_f32(p, v0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, v1, a1 * alpha)
                                a2 = op.fma_rn_f32(p, v2, a2 * alpha)
                                a3 = op.fma_rn_f32(p, v3, a3 * alpha)
                                mw = mnew

                                kp = kp + step_bytes
                                vp = vp + step_bytes
                                boff = boff + cutlass.Uint32(4)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(4), kvl, cutlass.Uint32(4))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1, lv2, lv3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                            a2 = op.fma_rn_f32(lv2, wsc, a2)
                            a3 = op.fma_rn_f32(lv3, wsc, a3)
                        w = w + cutlass.Uint32(1)

                    if ltot == cutlass.Float32(0.0):
                        op.st_g_v2_b32(o_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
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
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)
            else:
                # head_dim == 64
                qpk0 = op.ld_g_b32(q_p)
                q0, q1 = op.unpack_bf16x2(qpk0)
                q0 = q0 * scale
                q1 = q1 * scale

                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)

                blk_idx = cutlass.Uint32(0)
                while blk_idx < num_log_blks:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot0 = (cutlass.Uint32(pblk_s) << bshift) + boff
                            kv_off = cutlass.Uint64(slot0 * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes
                            kp = kc_ptr + kv_off
                            vp = vc_ptr + kv_off
                            while boff < tok_end:
                                kpk0 = op.ld_g_b32(kp, nc=True, l2_256b=use_l2)
                                vpk0 = op.ld_g_b32(vp, nc=True, l2_256b=use_l2)
                                k0, k1 = op.unpack_bf16x2(kpk0)
                                dot = q0 * k0
                                dot = op.fma_rn_f32(q1, k1, dot)

                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                                score = dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)

                                v0, v1 = op.unpack_bf16x2(vpk0)

                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                a0 = op.fma_rn_f32(p, v0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, v1, a1 * alpha)
                                mw = mnew

                                kp = kp + step_bytes
                                vp = vp + step_bytes
                                boff = boff + cutlass.Uint32(4)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                op.st_s_v2_f32(sacc_p, a0, a1)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    actw = cutlass.select_(kvl < cutlass.Uint32(4), kvl, cutlass.Uint32(4))
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1 = op.ld_s_v2_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if ltot == cutlass.Float32(0.0):
                        op.st_g_b32(o_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                        op.st_g_b32(o_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ql_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        packed: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _paged_kv_prefill_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            pt_ptr,
            ql_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            B,
            Hq,
            Hkv,
            Tq,
            max_blocks,
            bshift,
            bmask,
            packed,
            causal,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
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
        cutlass.Uint32(2),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(16),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Float32(0.1),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "pdl": use_pdl, "l2_256b": use_l2}


__all__ = [
    "make_gather_paged_kv_kernel",
    "make_paged_kv_decode_ext_kernel",
    "make_paged_kv_decode_kernel",
    "make_paged_kv_decode_split_reduce_kernel",
    "make_paged_kv_prefill_ext_kernel",
    "make_paged_kv_prefill_kernel",
    "make_paged_kv_write_kernel",
    "make_paged_kv_write_quant_kernel",
    "make_rope_and_write_paged_kv_kernel",
    "make_rope_and_write_paged_kv_quant_kernel",
    "make_write_and_decode_paged_kv_kernel",
]


# ---------------------------------------------------------------------------
# Extended A1/A2 Helpers (FP8 E4M3 / INT8 / Asymmetric / E8M0 / Split-KV / Gather)
# ---------------------------------------------------------------------------

_DTYPE_CODE = {"bfloat16": 0, "float8_e4m3fn": 1, "int8": 2}
_DTYPE_TAG = {"bfloat16": "bf16", "float8_e4m3fn": "e4m3", "int8": "i8"}
_DTYPE_BYTES = {"bfloat16": 2, "float8_e4m3fn": 1, "int8": 1}
_DTYPE_QMAX = {"bfloat16": 0.0, "float8_e4m3fn": 448.0, "int8": 127.0}
_SCALE_KIND_TAG = {0: "ns", 1: "pthf32", 2: "pthe8m0", 3: "phf32"}
_EXT_OPS_CACHE = None


def _ext_ops():
    """Return cached extended Blackwell ``@dsl_user_op`` helpers (incl. two local INT8 ``cvt`` ops)."""
    global _EXT_OPS_CACHE
    if _EXT_OPS_CACHE is not None:
        return _EXT_OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    base = _ops()

    class _ExtNS:
        pass

    ns = _ExtNS()
    ns.base = base
    ns.ao = base.ao

    @dsl_user_op
    def ld_g_u8(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.u8 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u8(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u8 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_f32_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint64(addr),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def abs_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "abs.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # Local INT8 cvt helper #1: symmetric [-127, 127] round-to-nearest-even pack of 4 FP32 -> Uint32
    @dsl_user_op
    def cvt_f32x4_i8x4(x0, x1, x2, x3, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .s32 i0, i1, i2, i3; .reg .b32 t01, t23; "
            "cvt.rni.s32.f32 i0, {$r0}; cvt.rni.s32.f32 i1, {$r1}; "
            "cvt.rni.s32.f32 i2, {$r2}; cvt.rni.s32.f32 i3, {$r3}; "
            "max.s32 i0, i0, -127; min.s32 i0, i0, 127; "
            "max.s32 i1, i1, -127; min.s32 i1, i1, 127; "
            "max.s32 i2, i2, -127; min.s32 i2, i2, 127; "
            "max.s32 i3, i3, -127; min.s32 i3, i3, 127; "
            "prmt.b32 t01, i0, i1, 0x0040; prmt.b32 t23, i2, i3, 0x0040; "
            "prmt.b32 {$w0}, t01, t23, 0x5410; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[
                cutlass.Float32(x0),
                cutlass.Float32(x1),
                cutlass.Float32(x2),
                cutlass.Float32(x3),
            ],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # Local INT8 cvt helper #2: sign-extending unpack of 4 INT8 bytes in Uint32 -> 4 FP32
    @dsl_user_op
    def cvt_i8x4_f32x4(packed_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .s32 s0, s1, s2, s3; "
            "bfe.s32 s0, {$r0}, 0, 8; bfe.s32 s1, {$r0}, 8, 8; "
            "bfe.s32 s2, {$r0}, 16, 8; bfe.s32 s3, {$r0}, 24, 8; "
            "cvt.rn.f32.s32 {$w0}, s0; cvt.rn.f32.s32 {$w1}, s1; "
            "cvt.rn.f32.s32 {$w2}, s2; cvt.rn.f32.s32 {$w3}, s3; }",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(packed_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e8m0_to_f32(b_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 bits, masked; .reg .pred p0, pnan; "
            "and.b32 masked, {$r0}, 0xff; shl.b32 bits, masked, 23; "
            "setp.eq.u32 p0, masked, 0; selp.b32 bits, 0x00400000, bits, p0; "
            "setp.eq.u32 pnan, masked, 0xff; selp.b32 bits, 0x7fc00000, bits, pnan; "
            "mov.b32 {$w0}, bits; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(b_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e8m0_inv_f32(b_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 masked, invb, bits; .reg .pred p0, pnan; "
            "and.b32 masked, {$r0}, 0xff; sub.u32 invb, 254, masked; shl.b32 bits, invb, 23; "
            "setp.eq.u32 p0, invb, 0; selp.b32 bits, 0x00400000, bits, p0; "
            "setp.eq.u32 pnan, masked, 0xff; selp.b32 bits, 0x7fc00000, bits, pnan; "
            "mov.b32 {$w0}, bits; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(b_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def f32_to_e8m0_ceil(scale_f32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 u, abs_u, exp_b; .reg .pred p_nan, p_tiny, p_hi; "
            "mov.b32 u, {$r0}; and.b32 abs_u, u, 0x7fffffff; "
            "setp.gt.u32 p_nan, abs_u, 0x7f800000; "
            "setp.le.u32 p_tiny, abs_u, 0x00400000; "
            "add.u32 exp_b, abs_u, 0x007fffff; shr.u32 exp_b, exp_b, 23; "
            "setp.ge.u32 p_hi, abs_u, 0x7f000000; "
            "selp.b32 exp_b, 254, exp_b, p_hi; "
            "selp.b32 exp_b, 0, exp_b, p_tiny; "
            "selp.b32 {$w0}, 0xff, exp_b, p_nan; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(scale_f32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def safe_scale_and_inv_f32(amax, inv_qmax, eps, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p_nan; .reg .f32 am, sc, inv; "
            "setp.nan.f32 p_nan, {$r0}, {$r0}; "
            "max.f32 am, {$r0}, {$r2}; "
            "mul.f32 sc, am, {$r1}; "
            "div.rn.f32 inv, 0f3F800000, sc; "
            "selp.f32 {$w0}, 0f7FC00000, sc, p_nan; "
            "selp.f32 {$w1}, 0f7FC00000, inv, p_nan; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(amax), cutlass.Float32(inv_qmax), cutlass.Float32(eps)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.ld_g_u8 = ld_g_u8
    ns.st_g_u8 = st_g_u8
    ns.ld_g_u16_nc = ld_g_u16_nc
    ns.ld_g_v2_f32_nc = ld_g_v2_f32_nc
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.ld_g_v4_f32_nc = ld_g_v4_f32_nc
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.abs_f32 = abs_f32
    ns.unpack_f16x2 = unpack_f16x2
    ns.cvt_f32x4_i8x4 = cvt_f32x4_i8x4
    ns.cvt_i8x4_f32x4 = cvt_i8x4_f32x4
    ns.e8m0_to_f32 = e8m0_to_f32
    ns.e8m0_inv_f32 = e8m0_inv_f32
    ns.f32_to_e8m0_ceil = f32_to_e8m0_ceil
    ns.safe_scale_and_inv_f32 = safe_scale_and_inv_f32

    _EXT_OPS_CACHE = ns
    return ns


def _validate_ext_spec(head_dim: int, k_dtype: str, v_dtype: str, k_scale_kind: int, v_scale_kind: int):
    hd = int(head_dim)
    if hd not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128, got {hd}")
    if k_dtype not in _DTYPE_CODE:
        raise ValueError(f"unsupported k_dtype={k_dtype!r}")
    if v_dtype not in _DTYPE_CODE:
        raise ValueError(f"unsupported v_dtype={v_dtype!r}")
    ksk = int(k_scale_kind)
    vsk = int(v_scale_kind)
    if k_dtype == "bfloat16" and ksk != 0:
        raise ValueError(f"bfloat16 k_dtype requires k_scale_kind=0, got {ksk}")
    if k_dtype != "bfloat16" and ksk not in (1, 2, 3):
        raise ValueError(f"quantized k_dtype={k_dtype!r} requires k_scale_kind in (1,2,3), got {ksk}")
    if v_dtype == "bfloat16" and vsk != 0:
        raise ValueError(f"bfloat16 v_dtype requires v_scale_kind=0, got {vsk}")
    if v_dtype != "bfloat16" and vsk not in (1, 2, 3):
        raise ValueError(f"quantized v_dtype={v_dtype!r} requires v_scale_kind in (1,2,3), got {vsk}")
    return hd, _DTYPE_CODE[k_dtype], _DTYPE_CODE[v_dtype], ksk, vsk


def _kv_lane_shift(dt_code: int, is_d128: bool) -> int:
    # bytes per lane: d128 bf16=8 (<<3), 1B=4 (<<2); d64 bf16=4 (<<2), 1B=2 (<<1)
    if is_d128:
        return 3 if dt_code == 0 else 2
    return 2 if dt_code == 0 else 1


def _kv_elem_bytes(dt_code: int) -> int:
    return 2 if dt_code == 0 else 1


def _load_kv_d128(cutlass, ext, addr, dt_code: int, use_l2: bool):
    op = ext.base
    ao = ext.ao
    if cutlass.const_expr(dt_code == 0):
        pk0, pk1 = op.ld_g_v2_b32(addr, nc=True, l2_256b=use_l2)
        x0, x1 = op.unpack_bf16x2(pk0)
        x2, x3 = op.unpack_bf16x2(pk1)
        return x0, x1, x2, x3
    pk = op.ld_g_b32(addr, nc=True, l2_256b=use_l2)
    if cutlass.const_expr(dt_code == 1):
        f16_lo = ao.cvt_e4m3x2_f16x2(cutlass.Uint16(pk & cutlass.Uint32(0xFFFF)))
        f16_hi = ao.cvt_e4m3x2_f16x2(cutlass.Uint16(pk >> cutlass.Uint32(16)))
        x0, x1 = ext.unpack_f16x2(f16_lo)
        x2, x3 = ext.unpack_f16x2(f16_hi)
        return x0, x1, x2, x3
    return ext.cvt_i8x4_f32x4(pk)


def _load_kv_d64(cutlass, ext, addr, dt_code: int, use_l2: bool):
    op = ext.base
    ao = ext.ao
    if cutlass.const_expr(dt_code == 0):
        pk = op.ld_g_b32(addr, nc=True, l2_256b=use_l2)
        return op.unpack_bf16x2(pk)
    pk16 = ext.ld_g_u16_nc(addr)
    if cutlass.const_expr(dt_code == 1):
        return ext.unpack_f16x2(ao.cvt_e4m3x2_f16x2(pk16))
    x0, x1, _x2, _x3 = ext.cvt_i8x4_f32x4(cutlass.Uint32(pk16))
    return x0, x1


def _load_scale_val(cutlass, ext, sc_ptr, slot_u, hkv, Hkv, sc_kind: int):
    op = ext.base
    if cutlass.const_expr(sc_kind == 0):
        return cutlass.Float32(1.0)
    if cutlass.const_expr(sc_kind == 1):
        return op.ld_g_f32(sc_ptr + (cutlass.Uint64(slot_u * Hkv + hkv) << cutlass.Uint64(2)), nc=True)
    if cutlass.const_expr(sc_kind == 2):
        return ext.e8m0_to_f32(ext.ld_g_u8(sc_ptr + cutlass.Uint64(slot_u * Hkv + hkv), nc=True))
    return op.ld_g_f32(sc_ptr + (cutlass.Uint64(hkv) << cutlass.Uint64(2)), nc=True)


# ---------------------------------------------------------------------------
# 5. Quantized / Asymmetric Paged-KV Token Scatter Write
# ---------------------------------------------------------------------------


def make_paged_kv_write_quant_kernel(
    head_dim: int = 128,
    k_dtype: str = "float8_e4m3fn",
    v_dtype: str = "float8_e4m3fn",
    k_scale_kind: int = 1,
    v_scale_kind: int = 1,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for quantized/asymmetric flat-slot paged KV scatter."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    src_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    k_inv_qmax = 1.0 / _DTYPE_QMAX[k_dtype] if k_dc != 0 else 1.0
    v_inv_qmax = 1.0 / _DTYPE_QMAX[v_dtype] if v_dc != 0 else 1.0

    def _make_qstore_vec(dt_code: int, sc_kind: int, inv_qmax_v: float):
        @cute.jit
        def _fn(x0, x1, x2, x3, dst_addr, sc_ptr, slot_u, hkv, Hkv, lane):
            if cutlass.const_expr(dt_code == 0):
                if cutlass.const_expr(is_d128):
                    op.st_g_v2_b32(dst_addr, op.pack_bf16x2(x0, x1), op.pack_bf16x2(x2, x3))
                else:
                    op.st_g_b32(dst_addr, op.pack_bf16x2(x0, x1))
            else:
                inv_sc = cutlass.Float32(1.0)
                if cutlass.const_expr(sc_kind == 3):
                    sc_raw = op.ld_g_f32(sc_ptr + (cutlass.Uint64(hkv) << cutlass.Uint64(2)), nc=True)
                    _sc_f, inv_sc = ext.safe_scale_and_inv_f32(sc_raw, cutlass.Float32(1.0), cutlass.Float32(1e-12))
                else:
                    if cutlass.const_expr(is_d128):
                        amax = ao.max_nan_f32(
                            ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1)),
                            ao.max_nan_f32(ext.abs_f32(x2), ext.abs_f32(x3)),
                        )
                    else:
                        amax = ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(16)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(8)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(4)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(2)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
                    sc_lin, inv_lin = ext.safe_scale_and_inv_f32(
                        amax, cutlass.Float32(inv_qmax_v), cutlass.Float32(1e-12)
                    )
                    if cutlass.const_expr(sc_kind == 1):
                        inv_sc = inv_lin
                        if lane == cutlass.Uint32(0):
                            op.st_g_f32(sc_ptr + (cutlass.Uint64(slot_u * Hkv + hkv) << cutlass.Uint64(2)), sc_lin)
                    else:
                        eb = ext.f32_to_e8m0_ceil(sc_lin)
                        inv_sc = ext.e8m0_inv_f32(eb)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_u8(sc_ptr + cutlass.Uint64(slot_u * Hkv + hkv), eb)
                if cutlass.const_expr(is_d128):
                    if cutlass.const_expr(dt_code == 1):
                        p01 = ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc)
                        p23 = ao.cvt_f32x2_e4m3x2_sat(x2 * inv_sc, x3 * inv_sc)
                        op.st_g_b32(dst_addr, cutlass.Uint32(p01) | (cutlass.Uint32(p23) << cutlass.Uint32(16)))
                    else:
                        op.st_g_b32(dst_addr, ext.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, x2 * inv_sc, x3 * inv_sc))
                else:
                    if cutlass.const_expr(dt_code == 1):
                        op.st_g_u16(dst_addr, ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc))
                    else:
                        pk = ext.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, cutlass.Float32(0.0), cutlass.Float32(0.0))
                        op.st_g_u16(dst_addr, cutlass.Uint16(pk & cutlass.Uint32(0xFFFF)))

        return _fn

    _qstore_k = _make_qstore_vec(k_dc, k_sk, k_inv_qmax)
    _qstore_v = _make_qstore_vec(v_dc, v_sk, v_inv_qmax)

    @cute.kernel
    def _write_q_kernel(
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        max_slots: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_i, hkv_i, _ = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        tok = cutlass.Uint32(tok_i)
        hkv = cutlass.Uint32(hkv_i)
        lane = cutlass.Uint32(lane_i)

        slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(tok) << cutlass.Uint64(2)))
        if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
            slot_u = cutlass.Uint32(slot_s)
            src_base = cutlass.Uint64(tok * Hkv + hkv) * cutlass.Uint64(HD * 2) + cutlass.Uint64(
                lane << cutlass.Uint32(src_lshift)
            )
            kd_base = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * k_eb) + cutlass.Uint64(
                lane << cutlass.Uint32(k_lshift)
            )
            vd_base = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * v_eb) + cutlass.Uint64(
                lane << cutlass.Uint32(v_lshift)
            )
            if cutlass.const_expr(is_d128):
                kpk0, kpk1 = op.ld_g_v2_b32(k_ptr + src_base)
                vpk0, vpk1 = op.ld_g_v2_b32(v_ptr + src_base)
                k0, k1 = op.unpack_bf16x2(kpk0)
                k2, k3 = op.unpack_bf16x2(kpk1)
                v0, v1 = op.unpack_bf16x2(vpk0)
                v2, v3 = op.unpack_bf16x2(vpk1)
                _qstore_k(k0, k1, k2, k3, kc_ptr + kd_base, ks_ptr, slot_u, hkv, Hkv, lane)
                _qstore_v(v0, v1, v2, v3, vc_ptr + vd_base, vs_ptr, slot_u, hkv, Hkv, lane)
            else:
                k0, k1 = op.unpack_bf16x2(op.ld_g_b32(k_ptr + src_base))
                v0, v1 = op.unpack_bf16x2(op.ld_g_b32(v_ptr + src_base))
                z = cutlass.Float32(0.0)
                _qstore_k(k0, k1, z, z, kc_ptr + kd_base, ks_ptr, slot_u, hkv, Hkv, lane)
                _qstore_v(v0, v1, z, z, vc_ptr + vd_base, vs_ptr, slot_u, hkv, Hkv, lane)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        max_slots: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _write_q_kernel(k_ptr, v_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, slots_ptr, Hkv, max_slots).launch(
            grid=(grid_x, grid_y, 1),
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 6. Quantized / Asymmetric Fused RoPE(Q, K) + Paged-KV Write
# ---------------------------------------------------------------------------


def make_rope_and_write_paged_kv_quant_kernel(
    head_dim: int = 128,
    interleaved: bool = False,
    k_dtype: str = "float8_e4m3fn",
    v_dtype: str = "float8_e4m3fn",
    k_scale_kind: int = 1,
    v_scale_kind: int = 1,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for fused RoPE(Q, K) + quantized/asymmetric paged KV scatter."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    is_iv = bool(interleaved)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_inv_qmax = 1.0 / _DTYPE_QMAX[k_dtype] if k_dc != 0 else 1.0
    v_inv_qmax = 1.0 / _DTYPE_QMAX[v_dtype] if v_dc != 0 else 1.0

    def _make_compute_inv_sc(dt_code: int, sc_kind: int, inv_qmax_v: float):
        @cute.jit
        def _fn(x0, x1, x2, x3, sc_ptr, slot_u, hkv, Hkv, lane):
            inv_out = cutlass.Float32(1.0)
            if cutlass.const_expr(dt_code != 0):
                if cutlass.const_expr(sc_kind == 3):
                    sc_raw = op.ld_g_f32(sc_ptr + (cutlass.Uint64(hkv) << cutlass.Uint64(2)), nc=True)
                    _sc_f, inv_out = ext.safe_scale_and_inv_f32(sc_raw, cutlass.Float32(1.0), cutlass.Float32(1e-12))
                else:
                    if cutlass.const_expr(is_d128):
                        amax = ao.max_nan_f32(
                            ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1)),
                            ao.max_nan_f32(ext.abs_f32(x2), ext.abs_f32(x3)),
                        )
                    else:
                        amax = ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(16)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(8)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(4)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(2)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
                    sc_lin, inv_lin = ext.safe_scale_and_inv_f32(
                        amax, cutlass.Float32(inv_qmax_v), cutlass.Float32(1e-12)
                    )
                    if cutlass.const_expr(sc_kind == 1):
                        if lane == cutlass.Uint32(0):
                            op.st_g_f32(sc_ptr + (cutlass.Uint64(slot_u * Hkv + hkv) << cutlass.Uint64(2)), sc_lin)
                        inv_out = inv_lin
                    else:
                        eb = ext.f32_to_e8m0_ceil(sc_lin)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_u8(sc_ptr + cutlass.Uint64(slot_u * Hkv + hkv), eb)
                        inv_out = ext.e8m0_inv_f32(eb)
            return inv_out

        return _fn

    _compute_k_inv_sc = _make_compute_inv_sc(k_dc, k_sk, k_inv_qmax)
    _compute_v_inv_sc = _make_compute_inv_sc(v_dc, v_sk, v_inv_qmax)

    @cute.kernel
    def _rope_write_q_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cs_ptr: cutlass.Uint64,
        pos_ptr: cutlass.Uint64,
        qout_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        max_slots: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_i, hy_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tok = cutlass.Uint32(tok_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        h = (cutlass.Uint32(hy_i) << cutlass.Uint32(2)) + warp

        if h < (Hq + Hkv):
            tok_b4 = cutlass.Uint64(tok) << cutlass.Uint64(2)
            pos_s = op.ld_g_i32(pos_ptr + tok_b4, nc=True)
            if (pos_s >= cutlass.Int32(0)) & (cutlass.Uint32(pos_s) < max_pos):
                cs_row = cs_ptr + cutlass.Uint64(cutlass.Uint32(pos_s)) * cutlass.Uint64(HD * 4)
                if h < Hq:
                    src_off = cutlass.Uint64(tok * Hq + h) * cutlass.Uint64(HD * 2)
                    src = q_ptr + src_off
                    dst = qout_ptr + src_off
                    if cutlass.const_expr(is_d128):
                        c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(3))
                        c0, c1 = op.ld_g_v2_f32(c_addr, nc=True)
                        s0, s1 = op.ld_g_v2_f32(c_addr + cutlass.Uint64(256), nc=True)
                        if cutlass.const_expr(not is_iv):
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                            x2, x3 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off + cutlass.Uint64(128)))
                            y0 = x0 * c0 - x2 * s0
                            y2 = x2 * c0 + x0 * s0
                            y1 = x1 * c1 - x3 * s1
                            y3 = x3 * c1 + x1 * s1
                            op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                            op.st_g_b32(dst + lo_off + cutlass.Uint64(128), op.pack_bf16x2(y2, y3))
                        else:
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                            pk0, pk1 = op.ld_g_v2_b32(src + lo_off)
                            x0, x1 = op.unpack_bf16x2(pk0)
                            x2, x3 = op.unpack_bf16x2(pk1)
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            y2 = x2 * c1 - x3 * s1
                            y3 = x3 * c1 + x2 * s1
                            op.st_g_v2_b32(dst + lo_off, op.pack_bf16x2(y0, y1), op.pack_bf16x2(y2, y3))
                    else:
                        c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(2))
                        c0 = op.ld_g_f32(c_addr, nc=True)
                        s0 = op.ld_g_f32(c_addr + cutlass.Uint64(128), nc=True)
                        if cutlass.const_expr(not is_iv):
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(1)
                            x0 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off))
                            x1 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off + cutlass.Uint64(64)))
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            op.st_g_u16(dst + lo_off, op.pack_bf16_u16(y0))
                            op.st_g_u16(dst + lo_off + cutlass.Uint64(64), op.pack_bf16_u16(y1))
                        else:
                            lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                            y0 = x0 * c0 - x1 * s0
                            y1 = x1 * c0 + x0 * s0
                            op.st_g_b32(dst + lo_off, op.pack_bf16x2(y0, y1))
                else:
                    slot_s = op.ld_g_i32(slots_ptr + tok_b4, nc=True)
                    if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
                        slot_u = cutlass.Uint32(slot_s)
                        hkv = h - Hq
                        src_off = cutlass.Uint64(tok * Hkv + hkv) * cutlass.Uint64(HD * 2)
                        kd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * k_eb)
                        vd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * v_eb)
                        src = k_ptr + src_off
                        kdst = kc_ptr + kd_off
                        vdst = vc_ptr + vd_off
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(3))
                            c0, c1 = op.ld_g_v2_f32(c_addr, nc=True)
                            s0, s1 = op.ld_g_v2_f32(c_addr + cutlass.Uint64(256), nc=True)
                            v_src_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                            vpk0, vpk1 = op.ld_g_v2_b32(v_ptr + src_off + v_src_off)
                            v0, v1 = op.unpack_bf16x2(vpk0)
                            v2, v3 = op.unpack_bf16x2(vpk1)
                            v_inv = _compute_v_inv_sc(v0, v1, v2, v3, vs_ptr, slot_u, hkv, Hkv, lane)
                            v_dst_p = vdst + cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
                            if cutlass.const_expr(v_dc == 0):
                                op.st_g_v2_b32(v_dst_p, vpk0, vpk1)
                            elif cutlass.const_expr(v_dc == 1):
                                p01 = ao.cvt_f32x2_e4m3x2_sat(v0 * v_inv, v1 * v_inv)
                                p23 = ao.cvt_f32x2_e4m3x2_sat(v2 * v_inv, v3 * v_inv)
                                op.st_g_b32(v_dst_p, cutlass.Uint32(p01) | (cutlass.Uint32(p23) << cutlass.Uint32(16)))
                            else:
                                op.st_g_b32(v_dst_p, ext.cvt_f32x4_i8x4(v0 * v_inv, v1 * v_inv, v2 * v_inv, v3 * v_inv))

                            if cutlass.const_expr(not is_iv):
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                                x2, x3 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off + cutlass.Uint64(128)))
                                y0 = x0 * c0 - x2 * s0
                                y2 = x2 * c0 + x0 * s0
                                y1 = x1 * c1 - x3 * s1
                                y3 = x3 * c1 + x1 * s1
                                k_inv = _compute_k_inv_sc(y0, y1, y2, y3, ks_ptr, slot_u, hkv, Hkv, lane)
                                if cutlass.const_expr(k_dc == 0):
                                    op.st_g_b32(kdst + lo_off, op.pack_bf16x2(y0, y1))
                                    op.st_g_b32(kdst + lo_off + cutlass.Uint64(128), op.pack_bf16x2(y2, y3))
                                elif cutlass.const_expr(k_dc == 1):
                                    ko = cutlass.Uint64(lane) << cutlass.Uint64(1)
                                    op.st_g_u16(kdst + ko, ao.cvt_f32x2_e4m3x2_sat(y0 * k_inv, y1 * k_inv))
                                    op.st_g_u16(kdst + ko + cutlass.Uint64(64), ao.cvt_f32x2_e4m3x2_sat(y2 * k_inv, y3 * k_inv))
                                else:
                                    ko = cutlass.Uint64(lane) << cutlass.Uint64(1)
                                    pk_lo = ext.cvt_f32x4_i8x4(y0 * k_inv, y1 * k_inv, z, z)
                                    pk_hi = ext.cvt_f32x4_i8x4(y2 * k_inv, y3 * k_inv, z, z)
                                    op.st_g_u16(kdst + ko, cutlass.Uint16(pk_lo & cutlass.Uint32(0xFFFF)))
                                    op.st_g_u16(kdst + ko + cutlass.Uint64(64), cutlass.Uint16(pk_hi & cutlass.Uint32(0xFFFF)))
                            else:
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(3)
                                pk0, pk1 = op.ld_g_v2_b32(src + lo_off)
                                x0, x1 = op.unpack_bf16x2(pk0)
                                x2, x3 = op.unpack_bf16x2(pk1)
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                y2 = x2 * c1 - x3 * s1
                                y3 = x3 * c1 + x2 * s1
                                k_inv = _compute_k_inv_sc(y0, y1, y2, y3, ks_ptr, slot_u, hkv, Hkv, lane)
                                if cutlass.const_expr(k_dc == 0):
                                    op.st_g_v2_b32(kdst + lo_off, op.pack_bf16x2(y0, y1), op.pack_bf16x2(y2, y3))
                                elif cutlass.const_expr(k_dc == 1):
                                    ko = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                    p01 = ao.cvt_f32x2_e4m3x2_sat(y0 * k_inv, y1 * k_inv)
                                    p23 = ao.cvt_f32x2_e4m3x2_sat(y2 * k_inv, y3 * k_inv)
                                    op.st_g_b32(kdst + ko, cutlass.Uint32(p01) | (cutlass.Uint32(p23) << cutlass.Uint32(16)))
                                else:
                                    ko = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                    op.st_g_b32(kdst + ko, ext.cvt_f32x4_i8x4(y0 * k_inv, y1 * k_inv, y2 * k_inv, y3 * k_inv))
                        else:
                            c_addr = cs_row + (cutlass.Uint64(lane) << cutlass.Uint64(2))
                            c0 = op.ld_g_f32(c_addr, nc=True)
                            s0 = op.ld_g_f32(c_addr + cutlass.Uint64(128), nc=True)
                            v_src_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                            vpk0 = op.ld_g_b32(v_ptr + src_off + v_src_off)
                            v0, v1 = op.unpack_bf16x2(vpk0)
                            v_inv = _compute_v_inv_sc(v0, v1, z, z, vs_ptr, slot_u, hkv, Hkv, lane)
                            v_dst_p = vdst + cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
                            if cutlass.const_expr(v_dc == 0):
                                op.st_g_b32(v_dst_p, vpk0)
                            elif cutlass.const_expr(v_dc == 1):
                                op.st_g_u16(v_dst_p, ao.cvt_f32x2_e4m3x2_sat(v0 * v_inv, v1 * v_inv))
                            else:
                                pk_v = ext.cvt_f32x4_i8x4(v0 * v_inv, v1 * v_inv, z, z)
                                op.st_g_u16(v_dst_p, cutlass.Uint16(pk_v & cutlass.Uint32(0xFFFF)))

                            if cutlass.const_expr(not is_iv):
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(1)
                                x0 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off))
                                x1 = op.unpack_bf16_u16(op.ld_g_u16(src + lo_off + cutlass.Uint64(64)))
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                k_inv = _compute_k_inv_sc(y0, y1, z, z, ks_ptr, slot_u, hkv, Hkv, lane)
                                if cutlass.const_expr(k_dc == 0):
                                    op.st_g_u16(kdst + lo_off, op.pack_bf16_u16(y0))
                                    op.st_g_u16(kdst + lo_off + cutlass.Uint64(64), op.pack_bf16_u16(y1))
                                elif cutlass.const_expr(k_dc == 1):
                                    ko = cutlass.Uint64(lane)
                                    p01 = ao.cvt_f32x2_e4m3x2_sat(y0 * k_inv, y1 * k_inv)
                                    ext.st_g_u8(kdst + ko, cutlass.Uint32(p01) & cutlass.Uint32(0xFF))
                                    ext.st_g_u8(kdst + ko + cutlass.Uint64(32), cutlass.Uint32(p01) >> cutlass.Uint32(8))
                                else:
                                    ko = cutlass.Uint64(lane)
                                    pk_k = ext.cvt_f32x4_i8x4(y0 * k_inv, y1 * k_inv, z, z)
                                    ext.st_g_u8(kdst + ko, pk_k & cutlass.Uint32(0xFF))
                                    ext.st_g_u8(kdst + ko + cutlass.Uint64(32), (pk_k >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF))
                            else:
                                lo_off = cutlass.Uint64(lane) << cutlass.Uint64(2)
                                x0, x1 = op.unpack_bf16x2(op.ld_g_b32(src + lo_off))
                                y0 = x0 * c0 - x1 * s0
                                y1 = x1 * c0 + x0 * s0
                                k_inv = _compute_k_inv_sc(y0, y1, z, z, ks_ptr, slot_u, hkv, Hkv, lane)
                                if cutlass.const_expr(k_dc == 0):
                                    op.st_g_b32(kdst + lo_off, op.pack_bf16x2(y0, y1))
                                elif cutlass.const_expr(k_dc == 1):
                                    op.st_g_u16(kdst + (cutlass.Uint64(lane) << cutlass.Uint64(1)), ao.cvt_f32x2_e4m3x2_sat(y0 * k_inv, y1 * k_inv))
                                else:
                                    pk_k = ext.cvt_f32x4_i8x4(y0 * k_inv, y1 * k_inv, z, z)
                                    op.st_g_u16(kdst + (cutlass.Uint64(lane) << cutlass.Uint64(1)), cutlass.Uint16(pk_k & cutlass.Uint32(0xFFFF)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cs_ptr: cutlass.Uint64,
        pos_ptr: cutlass.Uint64,
        qout_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        max_slots: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _rope_write_q_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            cs_ptr,
            pos_ptr,
            qout_ptr,
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            slots_ptr,
            Hq,
            Hkv,
            max_pos,
            max_slots,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(128),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cutlass.Int32(10),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "interleaved": is_iv,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 7. Extended Paged-KV Decode (Quant/Asym, Split-KV Stage-1, Multi-Q Shared-KV, BTHD)
# ---------------------------------------------------------------------------


def make_paged_kv_decode_ext_kernel(
    head_dim: int = 128,
    k_dtype: str = "bfloat16",
    v_dtype: str = "bfloat16",
    k_scale_kind: int = 0,
    v_scale_kind: int = 0,
    split_kv: bool = False,
    multi_q: bool = False,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build ``@cute.jit`` factory for extended Paged-KV Decode (quant, split-KV, shared-KV ``Tq in 2..8``, BTHD)."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    use_split = bool(split_kv)
    use_mq = bool(multi_q)
    is_d128 = HD == 128
    q_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    lane_f32_shift = 4 if is_d128 else 3
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _decode_ext_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(use_mq):
            s_k = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)
            s_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)
        else:
            s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
            s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
            s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, hq_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        hq = cutlass.Uint32(hq_i)
        bz = cutlass.Uint32(bz_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        grp = Hq // Hkv
        hkv = hq // grp
        k_ph_sc = _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk) if cutlass.const_expr(k_sk == 3) else cutlass.Float32(1.0)
        v_ph_sc = _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk) if cutlass.const_expr(v_sk == 3) else cutlass.Float32(1.0)
        q_sc_eff = scale * k_ph_sc if cutlass.const_expr(k_sk == 3) else scale

        s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
        kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
        max_cap = max_blocks << bshift
        kvl_raw = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
        pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
        block_size = bmask + cutlass.Uint32(1)
        lbytes_q = cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
        lbytes_k = cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
        lbytes_v = cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
        lbytes_f32 = cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))

        if cutlass.const_expr(use_mq):
            split_idx = bz if cutlass.const_expr(use_split) else cutlass.Uint32(0)
            num_log_blks = (kvl_raw + bmask) >> bshift
            if cutlass.const_expr(use_split):
                bps = (num_log_blks + n_splits - cutlass.Uint32(1)) // n_splits
                blk_start = split_idx * bps
                blk_end_raw = blk_start + bps
                blk_end = cutlass.select_(blk_end_raw < num_log_blks, blk_end_raw, num_log_blks)
            else:
                blk_start = cutlass.Uint32(0)
                blk_end = num_log_blks

            active_q = warp < Tq
            tq_w = warp
            delta_w = cutlass.select_(tq_w < Tq, (Tq - cutlass.Uint32(1)) - tq_w, cutlass.Uint32(0))
            eff_kvl_w = cutlass.select_(
                causal != cutlass.Uint32(0),
                cutlass.select_(kvl_raw > delta_w, kvl_raw - delta_w, cutlass.Uint32(0)),
                kvl_raw,
            )
            row_bhsd = (b * Hq + hq) * Tq + tq_w
            row_bthd = (b * Tq + tq_w) * Hq + hq
            row_idx = cutlass.select_(q_is_bthd != cutlass.Uint32(0), row_bthd, row_bhsd)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)
            q0 = cutlass.Float32(0.0)
            q1 = cutlass.Float32(0.0)
            q2 = cutlass.Float32(0.0)
            q3 = cutlass.Float32(0.0)
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            if active_q & (blk_start < blk_end) & (eff_kvl_w > cutlass.Uint32(0)):
                qp = q_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                if cutlass.const_expr(is_d128):
                    qpk0, qpk1 = op.ld_g_v2_b32(qp)
                    q0, q1 = op.unpack_bf16x2(qpk0)
                    q2, q3 = op.unpack_bf16x2(qpk1)
                    q0 = q0 * q_sc_eff
                    q1 = q1 * q_sc_eff
                    q2 = q2 * q_sc_eff
                    q3 = q3 * q_sc_eff
                else:
                    q0, q1 = op.unpack_bf16x2(op.ld_g_b32(qp))
                    q0 = q0 * q_sc_eff
                    q1 = q1 * q_sc_eff

            sk_base = op.smem_ptr_u32(s_k.iterator)
            sv_base = op.smem_ptr_u32(s_v.iterator)
            blk_idx = blk_start
            while blk_idx < blk_end:
                pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                blk_base = blk_idx << bshift
                rem_toks = kvl_raw - blk_base
                tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                t_base = cutlass.Uint32(0)
                while t_base < tok_end:
                    boff = t_base + warp
                    if valid_blk & (boff < tok_end):
                        slot_u = (cutlass.Uint32(pblk_s) << bshift) + boff
                        kv_idx = slot_u * Hkv + hkv
                        kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                        vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                        k_sc = _load_scale_val(cutlass, ext, ks_ptr, slot_u, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk in (1, 2)) else cutlass.Float32(1.0)
                        v_sc = _load_scale_val(cutlass, ext, vs_ptr, slot_u, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk in (1, 2)) else cutlass.Float32(1.0)
                        sw_off = warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                            lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                            if cutlass.const_expr(k_sk in (1, 2)):
                                lk0 = lk0 * k_sc
                                lk1 = lk1 * k_sc
                                lk2 = lk2 * k_sc
                                lk3 = lk3 * k_sc
                            if cutlass.const_expr(v_sk in (1, 2)):
                                lv0 = lv0 * v_sc
                                lv1 = lv1 * v_sc
                                lv2 = lv2 * v_sc
                                lv3 = lv3 * v_sc
                            op.st_s_v4_f32(sk_base + sw_off, lk0, lk1, lk2, lk3)
                            op.st_s_v4_f32(sv_base + sw_off, lv0, lv1, lv2, lv3)
                        else:
                            lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                            lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                            if cutlass.const_expr(k_sk in (1, 2)):
                                lk0 = lk0 * k_sc
                                lk1 = lk1 * k_sc
                            if cutlass.const_expr(v_sk in (1, 2)):
                                lv0 = lv0 * v_sc
                                lv1 = lv1 * v_sc
                            op.st_s_v2_f32(sk_base + sw_off, lk0, lk1)
                            op.st_s_v2_f32(sv_base + sw_off, lv0, lv1)
                    cute.arch.barrier()

                    rem_tile = tok_end - t_base
                    t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(8), rem_tile, cutlass.Uint32(8))
                    if valid_blk & active_q & (eff_kvl_w > cutlass.Uint32(0)):
                        t_loc = cutlass.Uint32(0)
                        while t_loc < t_cnt:
                            if (blk_base + t_base + t_loc) < eff_kvl_w:
                                sr_off = t_loc * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                                if cutlass.const_expr(is_d128):
                                    sk0, sk1, sk2, sk3 = op.ld_s_v4_f32(sk_base + sr_off)
                                    sv0, sv1, sv2, sv3 = op.ld_s_v4_f32(sv_base + sr_off)
                                    dot = q0 * sk0
                                    dot = op.fma_rn_f32(q1, sk1, dot)
                                    dot = op.fma_rn_f32(q2, sk2, dot)
                                    dot = op.fma_rn_f32(q3, sk3, dot)
                                else:
                                    sk0, sk1 = op.ld_s_v2_f32(sk_base + sr_off)
                                    sv0, sv1 = op.ld_s_v2_f32(sv_base + sr_off)
                                    dot = q0 * sk0
                                    dot = op.fma_rn_f32(q1, sk1, dot)
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                                score = dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                a0 = op.fma_rn_f32(p, sv0, a0 * alpha)
                                a1 = op.fma_rn_f32(p, sv1, a1 * alpha)
                                if cutlass.const_expr(is_d128):
                                    a2 = op.fma_rn_f32(p, sv2, a2 * alpha)
                                    a3 = op.fma_rn_f32(p, sv3, a3 * alpha)
                                mw = mnew
                            t_loc = t_loc + cutlass.Uint32(1)
                    cute.arch.barrier()
                    t_base = t_base + cutlass.Uint32(8)
                blk_idx = blk_idx + cutlass.Uint32(1)

            if active_q:
                if cutlass.const_expr(use_split):
                    sp_row = ((b * Hq + hq) * Tq + tq_w) * n_splits + split_idx
                    po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                    pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                    if cutlass.const_expr(v_sk == 3):
                        a0 = a0 * v_ph_sc
                        a1 = a1 * v_ph_sc
                        if cutlass.const_expr(is_d128):
                            a2 = a2 * v_ph_sc
                            a3 = a3 * v_ph_sc
                    if lw == cutlass.Float32(0.0):
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                        else:
                            ext.st_g_v2_f32(po_p, a0, a1)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, mw, lw)
                else:
                    op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                    if lw == cutlass.Float32(0.0):
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                        if cutlass.const_expr(v_sk == 3):
                            invl = invl * v_ph_sc
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
                        else:
                            op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)
        else:
            # Single-query 8-warp KV-parallel path (supports arbitrary Tq and n_splits)
            if cutlass.const_expr(use_split):
                tq = bz // n_splits
                split_idx = bz - tq * n_splits
            else:
                tq = bz
                split_idx = cutlass.Uint32(0)

            kvl = kvl_raw
            if causal != cutlass.Uint32(0):
                delta = (Tq - cutlass.Uint32(1)) - tq
                kvl = cutlass.select_(kvl > delta, kvl - delta, cutlass.Uint32(0))

            row_bhsd = (b * Hq + hq) * Tq + tq
            row_bthd = (b * Tq + tq) * Hq + hq
            row_idx = cutlass.select_(q_is_bthd != cutlass.Uint32(0), row_bthd, row_bhsd)
            num_log_blks = (kvl + bmask) >> bshift
            if cutlass.const_expr(use_split):
                bps = (num_log_blks + n_splits - cutlass.Uint32(1)) // n_splits
                blk_start = split_idx * bps
                blk_end_raw = blk_start + bps
                blk_end = cutlass.select_(blk_end_raw < num_log_blks, blk_end_raw, num_log_blks)
            else:
                blk_start = cutlass.Uint32(0)
                blk_end = num_log_blks

            if blk_start >= blk_end:
                if warp == cutlass.Uint32(0):
                    if cutlass.const_expr(use_split):
                        sp_row = ((b * Hq + hq) * Tq + tq) * n_splits + split_idx
                        po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
            else:
                qp = q_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                step_k_bytes = cutlass.Uint64(cutlass.Uint32(8) * Hkv) * cutlass.Uint64(HD * k_eb)
                step_v_bytes = cutlass.Uint64(cutlass.Uint32(8) * Hkv) * cutlass.Uint64(HD * v_eb)
                sacc_base = op.smem_ptr_u32(s_acc.iterator)
                mw = cutlass.Float32(-math.inf)
                lw = cutlass.Float32(0.0)
                if cutlass.const_expr(is_d128):
                    qpk0, qpk1 = op.ld_g_v2_b32(qp)
                    q0, q1 = op.unpack_bf16x2(qpk0)
                    q2, q3 = op.unpack_bf16x2(qpk1)
                    q0 = q0 * q_sc_eff
                    q1 = q1 * q_sc_eff
                    q2 = q2 * q_sc_eff
                    q3 = q3 * q_sc_eff
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                else:
                    q0, q1 = op.unpack_bf16x2(op.ld_g_b32(qp))
                    q0 = q0 * q_sc_eff
                    q1 = q1 * q_sc_eff
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)

                blk_idx = blk_start
                while blk_idx < blk_end:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            slot_u = (cutlass.Uint32(pblk_s) << bshift) + boff
                            kv_idx = slot_u * Hkv + hkv
                            kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                            vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                            while boff < tok_end:
                                k_sc = _load_scale_val(cutlass, ext, ks_ptr, slot_u, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk in (1, 2)) else cutlass.Float32(1.0)
                                v_sc = _load_scale_val(cutlass, ext, vs_ptr, slot_u, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk in (1, 2)) else cutlass.Float32(1.0)
                                if cutlass.const_expr(is_d128):
                                    lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                                    lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                                    dot = q0 * lk0
                                    dot = op.fma_rn_f32(q1, lk1, dot)
                                    dot = op.fma_rn_f32(q2, lk2, dot)
                                    dot = op.fma_rn_f32(q3, lk3, dot)
                                else:
                                    lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                                    lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                                    dot = q0 * lk0
                                    dot = op.fma_rn_f32(q1, lk1, dot)
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                                score = dot * k_sc if cutlass.const_expr(k_sk in (1, 2)) else dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                pv = p * v_sc if cutlass.const_expr(v_sk in (1, 2)) else p
                                a0 = op.fma_rn_f32(pv, lv0, a0 * alpha)
                                a1 = op.fma_rn_f32(pv, lv1, a1 * alpha)
                                if cutlass.const_expr(is_d128):
                                    a2 = op.fma_rn_f32(pv, lv2, a2 * alpha)
                                    a3 = op.fma_rn_f32(pv, lv3, a3 * alpha)
                                mw = mnew
                                kp = kp + step_k_bytes
                                vp = vp + step_v_bytes
                                slot_u = slot_u + cutlass.Uint32(8)
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                if cutlass.const_expr(is_d128):
                    op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                else:
                    op.st_s_v2_f32(sacc_p, a0, a1)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < cutlass.Uint32(8):
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)
                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < cutlass.Uint32(8):
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            if cutlass.const_expr(is_d128):
                                rv0, rv1, rv2, rv3 = op.ld_s_v4_f32(rp)
                                a0 = op.fma_rn_f32(rv0, wsc, a0)
                                a1 = op.fma_rn_f32(rv1, wsc, a1)
                                a2 = op.fma_rn_f32(rv2, wsc, a2)
                                a3 = op.fma_rn_f32(rv3, wsc, a3)
                            else:
                                rv0, rv1 = op.ld_s_v2_f32(rp)
                                a0 = op.fma_rn_f32(rv0, wsc, a0)
                                a1 = op.fma_rn_f32(rv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if cutlass.const_expr(use_split):
                        sp_row = ((b * Hq + hq) * Tq + tq) * n_splits + split_idx
                        po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        if cutlass.const_expr(v_sk == 3):
                            a0 = a0 * v_ph_sc
                            a1 = a1 * v_ph_sc
                            if cutlass.const_expr(is_d128):
                                a2 = a2 * v_ph_sc
                                a3 = a3 * v_ph_sc
                        if ltot == cutlass.Float32(0.0):
                            z = cutlass.Float32(0.0)
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, z, z, z, z)
                            else:
                                ext.st_g_v2_f32(po_p, z, z)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                        else:
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                            else:
                                ext.st_g_v2_f32(po_p, a0, a1)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, mtot, ltot)
                    else:
                        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                        if ltot == cutlass.Float32(0.0):
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                            else:
                                op.st_g_b32(op_p, cutlass.Uint32(0))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
                        else:
                            invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                            if cutlass.const_expr(v_sk == 3):
                                invl = invl * v_ph_sc
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
                            else:
                                op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _decode_ext_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            pt_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            Hq,
            Hkv,
            Tq,
            max_blocks,
            bshift,
            bmask,
            causal,
            q_is_bthd,
            n_splits,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(256, 1, 1),
            min_blocks_per_mp=4,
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
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(4 if use_mq else 1),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint32(2 if use_split else 1),
        cutlass.Float32(0.1),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(1),
        cutlass.Int32(8),
        cutlass.Int32(2 if use_split else 1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "split_kv": use_split,
        "multi_q": use_mq,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }


# ---------------------------------------------------------------------------
# 8. Split-KV Stage-2 Deterministic Online-Softmax Merge
# ---------------------------------------------------------------------------


def make_paged_kv_decode_split_reduce_kernel(head_dim: int = 128, pdl: bool = True):
    """Build ``@cute.jit`` factory for deterministic Stage-2 Split-KV merge."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_paged_kv_decode_split_reduce_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    q_lshift = 3 if is_d128 else 2
    lane_f32_shift = 4 if is_d128 else 3
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _split_reduce_kernel(
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Tq: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, hq_i, tq_i = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        hq = cutlass.Uint32(hq_i)
        tq = cutlass.Uint32(tq_i)
        lane = cutlass.Uint32(lane_i)

        sp_base = ((b * Hq + hq) * Tq + tq) * n_splits
        row_bhsd = (b * Hq + hq) * Tq + tq
        row_bthd = (b * Tq + tq) * Hq + hq
        row_idx = cutlass.select_(q_is_bthd != cutlass.Uint32(0), row_bthd, row_bhsd)
        lbytes_q = cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
        lbytes_f32 = cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))

        mtot = cutlass.Float32(-math.inf)
        s = cutlass.Uint32(0)
        while s < n_splits:
            sm, sl = ext.ld_g_v2_f32_nc(part_ml_ptr + (cutlass.Uint64(sp_base + s) << cutlass.Uint64(3)))
            if ~(sl == cutlass.Float32(0.0)):
                mtot = ao.max_nan_f32(mtot, sm)
            s = s + cutlass.Uint32(1)

        ltot = cutlass.Float32(0.0)
        a0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        s = cutlass.Uint32(0)
        while s < n_splits:
            sp_idx = sp_base + s
            sm, sl = ext.ld_g_v2_f32_nc(part_ml_ptr + (cutlass.Uint64(sp_idx) << cutlass.Uint64(3)))
            if ~(sl == cutlass.Float32(0.0)):
                wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                ltot = op.fma_rn_f32(sl, wsc, ltot)
                po_p = part_o_ptr + cutlass.Uint64(sp_idx) * cutlass.Uint64(HD * 4) + lbytes_f32
                if cutlass.const_expr(is_d128):
                    v0, v1, v2, v3 = ext.ld_g_v4_f32_nc(po_p)
                    a0 = op.fma_rn_f32(v0, wsc, a0)
                    a1 = op.fma_rn_f32(v1, wsc, a1)
                    a2 = op.fma_rn_f32(v2, wsc, a2)
                    a3 = op.fma_rn_f32(v3, wsc, a3)
                else:
                    v0, v1 = ext.ld_g_v2_f32_nc(po_p)
                    a0 = op.fma_rn_f32(v0, wsc, a0)
                    a1 = op.fma_rn_f32(v1, wsc, a1)
            s = s + cutlass.Uint32(1)

        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
        if ltot == cutlass.Float32(0.0):
            if cutlass.const_expr(is_d128):
                op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
            else:
                op.st_g_b32(op_p, cutlass.Uint32(0))
            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
        else:
            invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
            if cutlass.const_expr(is_d128):
                op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
            else:
                op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Tq: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _split_reduce_kernel(part_o_ptr, part_ml_ptr, o_ptr, lse_ptr, Hq, Tq, n_splits, q_is_bthd).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 9. Fused NoPE write_and_decode_paged_kv (Tq in 1..8, slot_mapping=None, Split-KV Race-Free)
# ---------------------------------------------------------------------------


def make_write_and_decode_paged_kv_kernel(
    head_dim: int = 128,
    k_dtype: str = "bfloat16",
    v_dtype: str = "bfloat16",
    k_scale_kind: int = 0,
    v_scale_kind: int = 0,
    split_kv: bool = False,
    multi_q: bool = False,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build ``@cute.jit`` factory for fused NoPE write + paged-KV decode (race-free under Split-KV)."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    use_split = bool(split_kv)
    use_mq = bool(multi_q)
    is_d128 = HD == 128
    q_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    lane_f32_shift = 4 if is_d128 else 3
    k_inv_qmax = 1.0 / _DTYPE_QMAX[k_dtype] if k_dc != 0 else 1.0
    v_inv_qmax = 1.0 / _DTYPE_QMAX[v_dtype] if v_dc != 0 else 1.0
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    def _make_quant_dequant_vec(dt_code: int, sc_kind: int, inv_qmax_v: float):
        @cute.jit
        def _fn(x0, x1, x2, x3, dst_addr, sc_ptr, slot_u, hkv, Hkv, lane, do_write, do_dequant):
            r0 = x0
            r1 = x1
            r2 = x2
            r3 = x3
            if cutlass.const_expr(dt_code == 0):
                if do_write:
                    if cutlass.const_expr(is_d128):
                        op.st_g_v2_b32(dst_addr, op.pack_bf16x2(x0, x1), op.pack_bf16x2(x2, x3))
                    else:
                        op.st_g_b32(dst_addr, op.pack_bf16x2(x0, x1))
            else:
                sc_f = cutlass.Float32(1.0)
                inv_sc = cutlass.Float32(1.0)
                if cutlass.const_expr(sc_kind == 3):
                    sc_raw = op.ld_g_f32(sc_ptr + (cutlass.Uint64(hkv) << cutlass.Uint64(2)), nc=True)
                    sc_f, inv_sc = ext.safe_scale_and_inv_f32(sc_raw, cutlass.Float32(1.0), cutlass.Float32(1e-12))
                else:
                    if cutlass.const_expr(is_d128):
                        amax = ao.max_nan_f32(
                            ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1)),
                            ao.max_nan_f32(ext.abs_f32(x2), ext.abs_f32(x3)),
                        )
                    else:
                        amax = ao.max_nan_f32(ext.abs_f32(x0), ext.abs_f32(x1))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(16)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(8)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(4)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(2)))
                    amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
                    sc_lin, inv_lin = ext.safe_scale_and_inv_f32(
                        amax, cutlass.Float32(inv_qmax_v), cutlass.Float32(1e-12)
                    )
                    if cutlass.const_expr(sc_kind == 1):
                        sc_f = sc_lin
                        inv_sc = inv_lin
                        if do_write & (lane == cutlass.Uint32(0)):
                            op.st_g_f32(sc_ptr + (cutlass.Uint64(slot_u * Hkv + hkv) << cutlass.Uint64(2)), sc_f)
                    else:
                        eb = ext.f32_to_e8m0_ceil(sc_lin)
                        sc_f = ext.e8m0_to_f32(eb)
                        inv_sc = ext.e8m0_inv_f32(eb)
                        if do_write & (lane == cutlass.Uint32(0)):
                            ext.st_g_u8(sc_ptr + cutlass.Uint64(slot_u * Hkv + hkv), eb)

                if cutlass.const_expr(is_d128):
                    if cutlass.const_expr(dt_code == 1):
                        p01 = ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc)
                        p23 = ao.cvt_f32x2_e4m3x2_sat(x2 * inv_sc, x3 * inv_sc)
                        if do_write:
                            op.st_g_b32(dst_addr, cutlass.Uint32(p01) | (cutlass.Uint32(p23) << cutlass.Uint32(16)))
                        if do_dequant:
                            d0, d1 = ext.unpack_f16x2(ao.cvt_e4m3x2_f16x2(p01))
                            d2, d3 = ext.unpack_f16x2(ao.cvt_e4m3x2_f16x2(p23))
                            r0 = d0 * sc_f
                            r1 = d1 * sc_f
                            r2 = d2 * sc_f
                            r3 = d3 * sc_f
                    else:
                        pk = ext.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, x2 * inv_sc, x3 * inv_sc)
                        if do_write:
                            op.st_g_b32(dst_addr, pk)
                        if do_dequant:
                            d0, d1, d2, d3 = ext.cvt_i8x4_f32x4(pk)
                            r0 = d0 * sc_f
                            r1 = d1 * sc_f
                            r2 = d2 * sc_f
                            r3 = d3 * sc_f
                else:
                    if cutlass.const_expr(dt_code == 1):
                        p01 = ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc)
                        if do_write:
                            op.st_g_u16(dst_addr, p01)
                        if do_dequant:
                            d0, d1 = ext.unpack_f16x2(ao.cvt_e4m3x2_f16x2(p01))
                            r0 = d0 * sc_f
                            r1 = d1 * sc_f
                            r2 = cutlass.Float32(0.0)
                            r3 = cutlass.Float32(0.0)
                    else:
                        pk = ext.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, cutlass.Float32(0.0), cutlass.Float32(0.0))
                        if do_write:
                            op.st_g_u16(dst_addr, cutlass.Uint16(pk & cutlass.Uint32(0xFFFF)))
                        if do_dequant:
                            d0, d1, _d2, _d3 = ext.cvt_i8x4_f32x4(pk)
                            r0 = d0 * sc_f
                            r1 = d1 * sc_f
                            r2 = cutlass.Float32(0.0)
                            r3 = cutlass.Float32(0.0)
            return r0, r1, r2, r3

        return _fn

    _qd_k = _make_quant_dequant_vec(k_dc, k_sk, k_inv_qmax)
    _qd_v = _make_quant_dequant_vec(v_dc, v_sk, v_inv_qmax)

    @cute.kernel
    def _wad_kernel(
        q_ptr: cutlass.Uint64,
        knew_ptr: cutlass.Uint64,
        vnew_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        k_is_bthd: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(use_mq):
            s_k = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)
            s_v = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)
            s_valid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), 16)
        else:
            s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
            s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
            s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, hq_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        hq = cutlass.Uint32(hq_i)
        split_idx = cutlass.Uint32(bz_i) if cutlass.const_expr(use_split) else cutlass.Uint32(0)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        grp = Hq // Hkv
        hkv = hq // grp
        is_leader = ((hq - hkv * grp) == cutlass.Uint32(0)) & (split_idx == cutlass.Uint32(0))
        s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
        kvl_nonneg = s_kvl >= cutlass.Int32(0)
        max_cap = max_blocks << bshift
        kvl_pos = cutlass.select_(kvl_nonneg, cutlass.Uint32(s_kvl), cutlass.Uint32(0))
        kvl_hist = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
        if cutlass.const_expr(use_split):
            owns_new = cutlass.select_(
                kvl_hist == cutlass.Uint32(0),
                split_idx == cutlass.Uint32(0),
                split_idx == (n_splits - cutlass.Uint32(1)),
            )
        else:
            owns_new = cutlass.Boolean(True)

        pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
        block_size = bmask + cutlass.Uint32(1)
        max_slots = num_blocks << bshift
        lbytes_q = cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
        lbytes_k = cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
        lbytes_v = cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
        lbytes_f32 = cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))

        k_ph_sc = _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk) if cutlass.const_expr(k_sk == 3) else cutlass.Float32(1.0)
        v_ph_sc = _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk) if cutlass.const_expr(v_sk == 3) else cutlass.Float32(1.0)
        # Note: for in-register new tokens we store already-scaled dequant values when per_head,
        # so keep q_sc_eff = scale when new tokens are dequantized with sc_f, OR divide new tokens by k_ph_sc?
        # Simpler & exact: keep raw scale in q0..q3 and multiply historical dots by k_ph_sc and historical a by v_ph_sc!
        # Wait: even cleaner: multiply q0..q3 by scale only; for historical per_head k_sk==3, multiply dot * k_ph_sc!
        # And for per_head v_sk==3, multiply historical pv = p * v_ph_sc (or store unscaled d_v in s_v and multiply final!).
        # Actually, new tokens return d_k * sc_f and d_v * sc_f directly, so multiplying historical k by k_ph_sc and v by v_ph_sc gives 100% uniform semantics!
        # For per_head, sc_f == k_ph_sc / v_ph_sc, so historical & new tokens are IDENTICAL in scale!

        num_log_blks = (kvl_hist + bmask) >> bshift
        if cutlass.const_expr(use_split):
            bps = (num_log_blks + n_splits - cutlass.Uint32(1)) // n_splits
            blk_start = split_idx * bps
            blk_end_raw = blk_start + bps
            blk_end = cutlass.select_(blk_end_raw < num_log_blks, blk_end_raw, num_log_blks)
        else:
            blk_start = cutlass.Uint32(0)
            blk_end = num_log_blks

        if cutlass.const_expr(use_mq):
            tq_w = warp
            active_q = tq_w < Tq
            slot_ok = cutlass.Boolean(False)
            slot_u = cutlass.Uint32(0)
            if active_q & kvl_nonneg:
                if slots_ptr != cutlass.Uint64(0):
                    slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(b * Tq + tq_w) << cutlass.Uint64(2)))
                    if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
                        slot_u = cutlass.Uint32(slot_s)
                        slot_ok = cutlass.Boolean(True)
                else:
                    pos_s = s_kvl + cutlass.Int32(tq_w)
                    if pos_s >= cutlass.Int32(0):
                        pos_u = cutlass.Uint32(pos_s)
                        lblk = pos_u >> bshift
                        if lblk < max_blocks:
                            pblk_d = op.ld_g_i32(pt_row + (cutlass.Uint64(lblk) << cutlass.Uint64(2)))
                            if (pblk_d >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_d) < num_blocks):
                                slot_u = (cutlass.Uint32(pblk_d) << bshift) | (pos_u & bmask)
                                slot_ok = cutlass.Boolean(True)

            row_bhsd = (b * Hq + hq) * Tq + tq_w
            row_bthd = (b * Tq + tq_w) * Hq + hq
            row_idx = cutlass.select_(q_is_bthd != cutlass.Uint32(0), row_bthd, row_bhsd)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)
            q0 = cutlass.Float32(0.0)
            q1 = cutlass.Float32(0.0)
            q2 = cutlass.Float32(0.0)
            q3 = cutlass.Float32(0.0)
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            if slot_ok:
                qp = q_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                if cutlass.const_expr(is_d128):
                    qpk0, qpk1 = op.ld_g_v2_b32(qp)
                    q0, q1 = op.unpack_bf16x2(qpk0)
                    q2, q3 = op.unpack_bf16x2(qpk1)
                    q0 = q0 * scale
                    q1 = q1 * scale
                    q2 = q2 * scale
                    q3 = q3 * scale
                else:
                    q0, q1 = op.unpack_bf16x2(op.ld_g_b32(qp))
                    q0 = q0 * scale
                    q1 = q1 * scale

            sk_base = op.smem_ptr_u32(s_k.iterator)
            sv_base = op.smem_ptr_u32(s_v.iterator)

            # Historical KV loop (1x HBM load per token across all Tq queries; SLK-BAR-002 clean!)
            blk_idx = blk_start
            while blk_idx < blk_end:
                pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                rem_toks = kvl_hist - (blk_idx << bshift)
                tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                t_base = cutlass.Uint32(0)
                while t_base < tok_end:
                    boff = t_base + warp
                    if valid_blk & (boff < tok_end):
                        hslot = (cutlass.Uint32(pblk_s) << bshift) + boff
                        kv_idx = hslot * Hkv + hkv
                        kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                        vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                        k_sc = _load_scale_val(cutlass, ext, ks_ptr, hslot, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk in (1, 2)) else (k_ph_sc if cutlass.const_expr(k_sk == 3) else cutlass.Float32(1.0))
                        v_sc = _load_scale_val(cutlass, ext, vs_ptr, hslot, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk in (1, 2)) else (v_ph_sc if cutlass.const_expr(v_sk == 3) else cutlass.Float32(1.0))
                        sw_off = warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                            lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                            if cutlass.const_expr(k_sk != 0):
                                lk0 = lk0 * k_sc
                                lk1 = lk1 * k_sc
                                lk2 = lk2 * k_sc
                                lk3 = lk3 * k_sc
                            if cutlass.const_expr(v_sk != 0):
                                lv0 = lv0 * v_sc
                                lv1 = lv1 * v_sc
                                lv2 = lv2 * v_sc
                                lv3 = lv3 * v_sc
                            op.st_s_v4_f32(sk_base + sw_off, lk0, lk1, lk2, lk3)
                            op.st_s_v4_f32(sv_base + sw_off, lv0, lv1, lv2, lv3)
                        else:
                            lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                            lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                            if cutlass.const_expr(k_sk != 0):
                                lk0 = lk0 * k_sc
                                lk1 = lk1 * k_sc
                            if cutlass.const_expr(v_sk != 0):
                                lv0 = lv0 * v_sc
                                lv1 = lv1 * v_sc
                            op.st_s_v2_f32(sk_base + sw_off, lk0, lk1)
                            op.st_s_v2_f32(sv_base + sw_off, lv0, lv1)
                    cute.arch.barrier()

                    rem_tile = tok_end - t_base
                    t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(8), rem_tile, cutlass.Uint32(8))
                    if valid_blk & slot_ok:
                        t_loc = cutlass.Uint32(0)
                        while t_loc < t_cnt:
                            sr_off = t_loc * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            if cutlass.const_expr(is_d128):
                                sk0, sk1, sk2, sk3 = op.ld_s_v4_f32(sk_base + sr_off)
                                sv0, sv1, sv2, sv3 = op.ld_s_v4_f32(sv_base + sr_off)
                                dot = q0 * sk0
                                dot = op.fma_rn_f32(q1, sk1, dot)
                                dot = op.fma_rn_f32(q2, sk2, dot)
                                dot = op.fma_rn_f32(q3, sk3, dot)
                            else:
                                sk0, sk1 = op.ld_s_v2_f32(sk_base + sr_off)
                                sv0, sv1 = op.ld_s_v2_f32(sv_base + sr_off)
                                dot = q0 * sk0
                                dot = op.fma_rn_f32(q1, sk1, dot)
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                            score = dot
                            if softcap > cutlass.Float32(0.0):
                                score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                            mnew = ao.max_nan_f32(mw, score)
                            alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                            p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                            lw = op.fma_rn_f32(lw, alpha, p)
                            a0 = op.fma_rn_f32(p, sv0, a0 * alpha)
                            a1 = op.fma_rn_f32(p, sv1, a1 * alpha)
                            if cutlass.const_expr(is_d128):
                                a2 = op.fma_rn_f32(p, sv2, a2 * alpha)
                                a3 = op.fma_rn_f32(p, sv3, a3 * alpha)
                            mw = mnew
                            t_loc = t_loc + cutlass.Uint32(1)
                    cute.arch.barrier()
                    t_base = t_base + cutlass.Uint32(8)
                blk_idx = blk_idx + cutlass.Uint32(1)

            # New tokens: write (leader only) + stage dequantized values in s_k/s_v (if owns_new)
            if lane == cutlass.Uint32(0):
                s_valid[cutlass.Int32(warp)] = cutlass.select_(slot_ok, cutlass.Int32(1), cutlass.Int32(0))
            if slot_ok & (is_leader | owns_new):
                kv_new_bthd = (b * Tq + tq_w) * Hkv + hkv
                kv_new_bhsd = (b * Hkv + hkv) * Tq + tq_w
                kv_new_idx = cutlass.select_(k_is_bthd != cutlass.Uint32(0), kv_new_bthd, kv_new_bhsd)
                knew_off = cutlass.Uint64(kv_new_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                kd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * k_eb) + lbytes_k
                vd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * v_eb) + lbytes_v
                z = cutlass.Float32(0.0)
                if cutlass.const_expr(is_d128):
                    sw_off = warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                    knpk0, knpk1 = op.ld_g_v2_b32(knew_ptr + knew_off)
                    kn0, kn1 = op.unpack_bf16x2(knpk0)
                    kn2, kn3 = op.unpack_bf16x2(knpk1)
                    dk0, dk1, dk2, dk3 = _qd_k(
                        kn0, kn1, kn2, kn3, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                    )
                    if owns_new:
                        op.st_s_v4_f32(sk_base + sw_off, dk0, dk1, dk2, dk3)
                    vnpk0, vnpk1 = op.ld_g_v2_b32(vnew_ptr + knew_off)
                    vn0, vn1 = op.unpack_bf16x2(vnpk0)
                    vn2, vn3 = op.unpack_bf16x2(vnpk1)
                    dv0, dv1, dv2, dv3 = _qd_v(
                        vn0, vn1, vn2, vn3, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                    )
                    if owns_new:
                        op.st_s_v4_f32(sv_base + sw_off, dv0, dv1, dv2, dv3)
                else:
                    sw_off = warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                    kn0, kn1 = op.unpack_bf16x2(op.ld_g_b32(knew_ptr + knew_off))
                    dk0, dk1, _dk2, _dk3 = _qd_k(
                        kn0, kn1, z, z, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                    )
                    if owns_new:
                        op.st_s_v2_f32(sk_base + sw_off, dk0, dk1)
                    vn0, vn1 = op.unpack_bf16x2(op.ld_g_b32(vnew_ptr + knew_off))
                    dv0, dv1, _dv2, _dv3 = _qd_v(
                        vn0, vn1, z, z, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                    )
                    if owns_new:
                        op.st_s_v2_f32(sv_base + sw_off, dv0, dv1)
            cute.arch.barrier()

            if owns_new & slot_ok:
                t_new_end = cutlass.select_(causal != cutlass.Uint32(0), tq_w + cutlass.Uint32(1), Tq)
                t_loc = cutlass.Uint32(0)
                while t_loc < t_new_end:
                    if s_valid[cutlass.Int32(t_loc)] != cutlass.Int32(0):
                        sr_off = t_loc * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            sk0, sk1, sk2, sk3 = op.ld_s_v4_f32(sk_base + sr_off)
                            sv0, sv1, sv2, sv3 = op.ld_s_v4_f32(sv_base + sr_off)
                            dot = q0 * sk0
                            dot = op.fma_rn_f32(q1, sk1, dot)
                            dot = op.fma_rn_f32(q2, sk2, dot)
                            dot = op.fma_rn_f32(q3, sk3, dot)
                        else:
                            sk0, sk1 = op.ld_s_v2_f32(sk_base + sr_off)
                            sv0, sv1 = op.ld_s_v2_f32(sv_base + sr_off)
                            dot = q0 * sk0
                            dot = op.fma_rn_f32(q1, sk1, dot)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                        score = dot
                        if softcap > cutlass.Float32(0.0):
                            score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                        mnew = ao.max_nan_f32(mw, score)
                        alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                        p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                        lw = op.fma_rn_f32(lw, alpha, p)
                        a0 = op.fma_rn_f32(p, sv0, a0 * alpha)
                        a1 = op.fma_rn_f32(p, sv1, a1 * alpha)
                        if cutlass.const_expr(is_d128):
                            a2 = op.fma_rn_f32(p, sv2, a2 * alpha)
                            a3 = op.fma_rn_f32(p, sv3, a3 * alpha)
                        mw = mnew
                    t_loc = t_loc + cutlass.Uint32(1)

            if active_q:
                if cutlass.const_expr(use_split):
                    sp_row = ((b * Hq + hq) * Tq + tq_w) * n_splits + split_idx
                    po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                    pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                    if (~slot_ok) | (lw == cutlass.Float32(0.0)):
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                        else:
                            ext.st_g_v2_f32(po_p, a0, a1)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, mw, lw)
                else:
                    op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                    if (~slot_ok) | (lw == cutlass.Float32(0.0)):
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
                        else:
                            op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)
        else:
            # Tq == 1: 8-warp KV-parallel fused write + decode
            slot_ok = cutlass.Boolean(False)
            slot_u = cutlass.Uint32(0)
            if kvl_nonneg:
                if slots_ptr != cutlass.Uint64(0):
                    slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
                    if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
                        slot_u = cutlass.Uint32(slot_s)
                        slot_ok = cutlass.Boolean(True)
                else:
                    lblk = cutlass.Uint32(s_kvl) >> bshift
                    if lblk < max_blocks:
                        pblk_d = op.ld_g_i32(pt_row + (cutlass.Uint64(lblk) << cutlass.Uint64(2)))
                        if (pblk_d >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_d) < num_blocks):
                            slot_u = (cutlass.Uint32(pblk_d) << bshift) | (cutlass.Uint32(s_kvl) & bmask)
                            slot_ok = cutlass.Boolean(True)

            row_idx = b * Hq + hq
            if ~slot_ok:
                if warp == cutlass.Uint32(0):
                    if cutlass.const_expr(use_split):
                        sp_row = row_idx * n_splits + split_idx
                        po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
            else:
                qp = q_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                step_k_bytes = cutlass.Uint64(cutlass.Uint32(8) * Hkv) * cutlass.Uint64(HD * k_eb)
                step_v_bytes = cutlass.Uint64(cutlass.Uint32(8) * Hkv) * cutlass.Uint64(HD * v_eb)
                sacc_base = op.smem_ptr_u32(s_acc.iterator)
                mw = cutlass.Float32(-math.inf)
                lw = cutlass.Float32(0.0)
                if cutlass.const_expr(is_d128):
                    qpk0, qpk1 = op.ld_g_v2_b32(qp)
                    q0, q1 = op.unpack_bf16x2(qpk0)
                    q2, q3 = op.unpack_bf16x2(qpk1)
                    q0 = q0 * scale
                    q1 = q1 * scale
                    q2 = q2 * scale
                    q3 = q3 * scale
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                else:
                    q0, q1 = op.unpack_bf16x2(op.ld_g_b32(qp))
                    q0 = q0 * scale
                    q1 = q1 * scale
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)

                # Historical KV loop
                blk_idx = blk_start
                while blk_idx < blk_end:
                    pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(blk_idx) << cutlass.Uint64(2)))
                    if (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                        rem_toks = kvl_hist - (blk_idx << bshift)
                        tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                        boff = warp
                        if boff < tok_end:
                            hslot = (cutlass.Uint32(pblk_s) << bshift) + boff
                            kv_idx = hslot * Hkv + hkv
                            kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                            vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                            while boff < tok_end:
                                k_sc = _load_scale_val(cutlass, ext, ks_ptr, hslot, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk in (1, 2)) else (k_ph_sc if cutlass.const_expr(k_sk == 3) else cutlass.Float32(1.0))
                                v_sc = _load_scale_val(cutlass, ext, vs_ptr, hslot, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk in (1, 2)) else (v_ph_sc if cutlass.const_expr(v_sk == 3) else cutlass.Float32(1.0))
                                if cutlass.const_expr(is_d128):
                                    lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                                    lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                                    dot = q0 * lk0
                                    dot = op.fma_rn_f32(q1, lk1, dot)
                                    dot = op.fma_rn_f32(q2, lk2, dot)
                                    dot = op.fma_rn_f32(q3, lk3, dot)
                                else:
                                    lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                                    lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                                    dot = q0 * lk0
                                    dot = op.fma_rn_f32(q1, lk1, dot)
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                                dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                                score = dot * k_sc if cutlass.const_expr(k_sk != 0) else dot
                                if softcap > cutlass.Float32(0.0):
                                    score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                                mnew = ao.max_nan_f32(mw, score)
                                alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                                p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                                lw = op.fma_rn_f32(lw, alpha, p)
                                pv = p * v_sc if cutlass.const_expr(v_sk != 0) else p
                                a0 = op.fma_rn_f32(pv, lv0, a0 * alpha)
                                a1 = op.fma_rn_f32(pv, lv1, a1 * alpha)
                                if cutlass.const_expr(is_d128):
                                    a2 = op.fma_rn_f32(pv, lv2, a2 * alpha)
                                    a3 = op.fma_rn_f32(pv, lv3, a3 * alpha)
                                mw = mnew
                                kp = kp + step_k_bytes
                                vp = vp + step_v_bytes
                                hslot = hslot + cutlass.Uint32(8)
                                boff = boff + cutlass.Uint32(8)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                # Warp 0 writes (if leader) and attends (if owns_new) the single new token
                if (warp == cutlass.Uint32(0)) & (is_leader | owns_new):
                    knew_off = cutlass.Uint64(b * Hkv + hkv) * cutlass.Uint64(HD * 2) + lbytes_q
                    kd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * k_eb) + lbytes_k
                    vd_off = cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * v_eb) + lbytes_v
                    z = cutlass.Float32(0.0)
                    dot = z
                    if cutlass.const_expr(is_d128):
                        knpk0, knpk1 = op.ld_g_v2_b32(knew_ptr + knew_off)
                        kn0, kn1 = op.unpack_bf16x2(knpk0)
                        kn2, kn3 = op.unpack_bf16x2(knpk1)
                        dk0, dk1, dk2, dk3 = _qd_k(
                            kn0, kn1, kn2, kn3, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                        )
                        if owns_new:
                            dot = q0 * dk0
                            dot = op.fma_rn_f32(q1, dk1, dot)
                            dot = op.fma_rn_f32(q2, dk2, dot)
                            dot = op.fma_rn_f32(q3, dk3, dot)
                    else:
                        kn0, kn1 = op.unpack_bf16x2(op.ld_g_b32(knew_ptr + knew_off))
                        dk0, dk1, _dk2, _dk3 = _qd_k(
                            kn0, kn1, z, z, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                        )
                        if owns_new:
                            dot = q0 * dk0
                            dot = op.fma_rn_f32(q1, dk1, dot)
                    score = z
                    alpha = z
                    p = z
                    if owns_new:
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                        score = dot
                        if softcap > cutlass.Float32(0.0):
                            score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                        mnew = ao.max_nan_f32(mw, score)
                        alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                        p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                        lw = op.fma_rn_f32(lw, alpha, p)
                        mw = mnew
                    if cutlass.const_expr(is_d128):
                        vnpk0, vnpk1 = op.ld_g_v2_b32(vnew_ptr + knew_off)
                        vn0, vn1 = op.unpack_bf16x2(vnpk0)
                        vn2, vn3 = op.unpack_bf16x2(vnpk1)
                        dv0, dv1, dv2, dv3 = _qd_v(
                            vn0, vn1, vn2, vn3, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                        )
                        if owns_new:
                            a0 = op.fma_rn_f32(p, dv0, a0 * alpha)
                            a1 = op.fma_rn_f32(p, dv1, a1 * alpha)
                            a2 = op.fma_rn_f32(p, dv2, a2 * alpha)
                            a3 = op.fma_rn_f32(p, dv3, a3 * alpha)
                    else:
                        vn0, vn1 = op.unpack_bf16x2(op.ld_g_b32(vnew_ptr + knew_off))
                        dv0, dv1, _dv2, _dv3 = _qd_v(
                            vn0, vn1, z, z, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, is_leader, owns_new
                        )
                        if owns_new:
                            a0 = op.fma_rn_f32(p, dv0, a0 * alpha)
                            a1 = op.fma_rn_f32(p, dv1, a1 * alpha)

                if lane == cutlass.Uint32(0):
                    s_m[cutlass.Int32(warp)] = mw
                    s_l[cutlass.Int32(warp)] = lw
                sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                if cutlass.const_expr(is_d128):
                    op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                else:
                    op.st_s_v2_f32(sacc_p, a0, a1)
                cute.arch.barrier()

                if warp == cutlass.Uint32(0):
                    mtot = cutlass.Float32(-math.inf)
                    w = cutlass.Uint32(0)
                    while w < cutlass.Uint32(8):
                        if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                            mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)
                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < cutlass.Uint32(8):
                        sl = s_l[cutlass.Int32(w)]
                        if ~(sl == cutlass.Float32(0.0)):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            if cutlass.const_expr(is_d128):
                                rv0, rv1, rv2, rv3 = op.ld_s_v4_f32(rp)
                                a0 = op.fma_rn_f32(rv0, wsc, a0)
                                a1 = op.fma_rn_f32(rv1, wsc, a1)
                                a2 = op.fma_rn_f32(rv2, wsc, a2)
                                a3 = op.fma_rn_f32(rv3, wsc, a3)
                            else:
                                rv0, rv1 = op.ld_s_v2_f32(rp)
                                a0 = op.fma_rn_f32(rv0, wsc, a0)
                                a1 = op.fma_rn_f32(rv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if cutlass.const_expr(use_split):
                        sp_row = row_idx * n_splits + split_idx
                        po_p = o_ptr + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4) + lbytes_f32
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        if ltot == cutlass.Float32(0.0):
                            z = cutlass.Float32(0.0)
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, z, z, z, z)
                            else:
                                ext.st_g_v2_f32(po_p, z, z)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                        else:
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                            else:
                                ext.st_g_v2_f32(po_p, a0, a1)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, mtot, ltot)
                    else:
                        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
                        if ltot == cutlass.Float32(0.0):
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                            else:
                                op.st_g_b32(op_p, cutlass.Uint32(0))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
                        else:
                            invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
                            else:
                                op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        knew_ptr: cutlass.Uint64,
        vnew_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        slots_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        k_is_bthd: cutlass.Uint32,
        n_splits: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _wad_kernel(
            q_ptr,
            knew_ptr,
            vnew_ptr,
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            slots_ptr,
            pt_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            Hq,
            Hkv,
            Tq,
            max_blocks,
            bshift,
            bmask,
            causal,
            q_is_bthd,
            k_is_bthd,
            n_splits,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(256, 1, 1),
            min_blocks_per_mp=4,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(4 if use_mq else 1),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cutlass.Uint32(2 if use_split else 1),
        cutlass.Float32(0.1),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(1),
        cutlass.Int32(8),
        cutlass.Int32(2 if use_split else 1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "split_kv": use_split,
        "multi_q": use_mq,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }


# ---------------------------------------------------------------------------
# 10. Extended 4-Warp Paged-KV Prefill (Quant/Asymmetric + q_layout="bthd")
# ---------------------------------------------------------------------------


def make_paged_kv_prefill_ext_kernel(
    head_dim: int = 128,
    k_dtype: str = "bfloat16",
    v_dtype: str = "bfloat16",
    k_scale_kind: int = 0,
    v_scale_kind: int = 0,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build ``@cute.jit`` factory for 4-warp extended Paged-KV Prefill (quant, asymmetric, ``bthd``)."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_d128 = HD == 128
    q_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    lane_f32_shift = 4 if is_d128 else 3
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    @cute.kernel
    def _prefill_ext_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ql_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        packed: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4), 16)
        s_acc = smem.allocate_tensor(cutlass.Float32, cute.make_layout(4 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bx_i, by_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        by = cutlass.Uint32(by_i)
        bz = cutlass.Uint32(bz_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        hq = by
        b = cutlass.Uint32(0)
        lq = cutlass.Uint32(0)
        ql = cutlass.Uint32(0)
        row_idx = cutlass.Uint32(0)
        valid_q = cutlass.Boolean(False)

        if packed != cutlass.Uint32(0):
            gtok = bx
            row_idx = gtok * Hq + hq
            acc = cutlass.Uint32(0)
            bi = cutlass.Uint32(0)
            found = cutlass.Boolean(False)
            while (bi < B) & (~found):
                s_ql = op.ld_g_i32(ql_ptr + (cutlass.Uint64(bi) << cutlass.Uint64(2)))
                c_ql = cutlass.select_(s_ql > cutlass.Int32(0), cutlass.Uint32(s_ql), cutlass.Uint32(0))
                nxt = acc + c_ql
                if gtok < nxt:
                    b = bi
                    ql = c_ql
                    lq = gtok - acc
                    found = cutlass.Boolean(True)
                else:
                    acc = nxt
                    bi = bi + cutlass.Uint32(1)
            valid_q = found
        else:
            b = bx
            lq = bz
            row_bhsd = (b * Hq + hq) * Tq + lq
            row_bthd = (b * Tq + lq) * Hq + hq
            row_idx = cutlass.select_(q_is_bthd != cutlass.Uint32(0), row_bthd, row_bhsd)
            s_ql = op.ld_g_i32(ql_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            ql = cutlass.select_(s_ql > cutlass.Int32(0), cutlass.Uint32(s_ql), cutlass.Uint32(0))
            valid_q = lq < ql

        lbytes_q = cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
        lbytes_k = cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
        lbytes_v = cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
        op_p = o_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q

        kvl = cutlass.Uint32(0)
        if valid_q:
            s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
            max_cap = max_blocks << bshift
            kvl = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
            if causal != cutlass.Uint32(0):
                delta = (ql - cutlass.Uint32(1)) - lq
                kvl = cutlass.select_(kvl > delta, kvl - delta, cutlass.Uint32(0))

        if kvl == cutlass.Uint32(0):
            if warp == cutlass.Uint32(0):
                if cutlass.const_expr(is_d128):
                    op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                else:
                    op.st_g_b32(op_p, cutlass.Uint32(0))
                if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                    op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
        else:
            qp = q_ptr + cutlass.Uint64(row_idx) * cutlass.Uint64(HD * 2) + lbytes_q
            grp = Hq // Hkv
            hkv = hq // grp
            k_ph_sc = _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk) if cutlass.const_expr(k_sk == 3) else cutlass.Float32(1.0)
            v_ph_sc = _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk) if cutlass.const_expr(v_sk == 3) else cutlass.Float32(1.0)
            q_sc_eff = scale * k_ph_sc if cutlass.const_expr(k_sk == 3) else scale
            pt_row = pt_ptr + (cutlass.Uint64(b * max_blocks) << cutlass.Uint64(2))
            block_size = bmask + cutlass.Uint32(1)
            num_log_blks = (kvl + bmask) >> bshift
            step_k_bytes = cutlass.Uint64(cutlass.Uint32(4) * Hkv) * cutlass.Uint64(HD * k_eb)
            step_v_bytes = cutlass.Uint64(cutlass.Uint32(4) * Hkv) * cutlass.Uint64(HD * v_eb)
            sacc_base = op.smem_ptr_u32(s_acc.iterator)
            mw = cutlass.Float32(-math.inf)
            lw = cutlass.Float32(0.0)
            if cutlass.const_expr(is_d128):
                qpk0, qpk1 = op.ld_g_v2_b32(qp)
                q0, q1 = op.unpack_bf16x2(qpk0)
                q2, q3 = op.unpack_bf16x2(qpk1)
                q0 = q0 * q_sc_eff
                q1 = q1 * q_sc_eff
                q2 = q2 * q_sc_eff
                q3 = q3 * q_sc_eff
            else:
                q0, q1 = op.unpack_bf16x2(op.ld_g_b32(qp))
                q0 = q0 * q_sc_eff
                q1 = q1 * q_sc_eff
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
                        slot_u = (cutlass.Uint32(pblk_s) << bshift) + boff
                        kv_idx = slot_u * Hkv + hkv
                        kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                        vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                        while boff < tok_end:
                            k_sc = _load_scale_val(cutlass, ext, ks_ptr, slot_u, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk in (1, 2)) else cutlass.Float32(1.0)
                            v_sc = _load_scale_val(cutlass, ext, vs_ptr, slot_u, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk in (1, 2)) else cutlass.Float32(1.0)
                            if cutlass.const_expr(is_d128):
                                lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                                lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                                dot = q0 * lk0
                                dot = op.fma_rn_f32(q1, lk1, dot)
                                dot = op.fma_rn_f32(q2, lk2, dot)
                                dot = op.fma_rn_f32(q3, lk3, dot)
                            else:
                                lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                                lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                                dot = q0 * lk0
                                dot = op.fma_rn_f32(q1, lk1, dot)
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(16))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                            dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))
                            score = dot * k_sc if cutlass.const_expr(k_sk in (1, 2)) else dot
                            if softcap > cutlass.Float32(0.0):
                                score = softcap * ao.tanh_approx_f32(score * inv_softcap)
                            mnew = ao.max_nan_f32(mw, score)
                            alpha = op.ex2_ftz_f32((mw - mnew) * cutlass.Float32(log2e))
                            p = op.ex2_ftz_f32((score - mnew) * cutlass.Float32(log2e))
                            lw = op.fma_rn_f32(lw, alpha, p)
                            pv = p * v_sc if cutlass.const_expr(v_sk in (1, 2)) else p
                            a0 = op.fma_rn_f32(pv, lv0, a0 * alpha)
                            a1 = op.fma_rn_f32(pv, lv1, a1 * alpha)
                            if cutlass.const_expr(is_d128):
                                a2 = op.fma_rn_f32(pv, lv2, a2 * alpha)
                                a3 = op.fma_rn_f32(pv, lv3, a3 * alpha)
                            mw = mnew
                            kp = kp + step_k_bytes
                            vp = vp + step_v_bytes
                            slot_u = slot_u + cutlass.Uint32(4)
                            boff = boff + cutlass.Uint32(4)
                blk_idx = blk_idx + cutlass.Uint32(1)

            if lane == cutlass.Uint32(0):
                s_m[cutlass.Int32(warp)] = mw
                s_l[cutlass.Int32(warp)] = lw
            sacc_p = sacc_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
            if cutlass.const_expr(is_d128):
                op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
            else:
                op.st_s_v2_f32(sacc_p, a0, a1)
            cute.arch.barrier()

            if warp == cutlass.Uint32(0):
                actw = cutlass.select_(kvl < cutlass.Uint32(4), kvl, cutlass.Uint32(4))
                mtot = cutlass.Float32(-math.inf)
                w = cutlass.Uint32(0)
                while w < actw:
                    if ~(s_l[cutlass.Int32(w)] == cutlass.Float32(0.0)):
                        mtot = ao.max_nan_f32(mtot, s_m[cutlass.Int32(w)])
                    w = w + cutlass.Uint32(1)
                ltot = cutlass.Float32(0.0)
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                w = cutlass.Uint32(0)
                while w < actw:
                    sl = s_l[cutlass.Int32(w)]
                    if ~(sl == cutlass.Float32(0.0)):
                        sm = s_m[cutlass.Int32(w)]
                        wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                        ltot = op.fma_rn_f32(sl, wsc, ltot)
                        rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            rv0, rv1, rv2, rv3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(rv0, wsc, a0)
                            a1 = op.fma_rn_f32(rv1, wsc, a1)
                            a2 = op.fma_rn_f32(rv2, wsc, a2)
                            a3 = op.fma_rn_f32(rv3, wsc, a3)
                        else:
                            rv0, rv1 = op.ld_s_v2_f32(rp)
                            a0 = op.fma_rn_f32(rv0, wsc, a0)
                            a1 = op.fma_rn_f32(rv1, wsc, a1)
                    w = w + cutlass.Uint32(1)

                if ltot == cutlass.Float32(0.0):
                    if cutlass.const_expr(is_d128):
                        op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                    else:
                        op.st_g_b32(op_p, cutlass.Uint32(0))
                    if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                        op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), cutlass.Float32(-math.inf))
                else:
                    invl = op.div_rn_f32(cutlass.Float32(1.0), ltot)
                    if cutlass.const_expr(v_sk == 3):
                        invl = invl * v_ph_sc
                    if cutlass.const_expr(is_d128):
                        op.st_g_v2_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl), op.pack_bf16x2(a2 * invl, a3 * invl))
                    else:
                        op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                    if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                        lse_val = op.fma_rn_f32(op.lg2_ftz_f32(ltot), cutlass.Float32(ln2), mtot)
                        op.st_g_f32(lse_ptr + (cutlass.Uint64(row_idx) << cutlass.Uint64(2)), lse_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ql_ptr: cutlass.Uint64,
        kvl_ptr: cutlass.Uint64,
        o_ptr: cutlass.Uint64,
        lse_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        Hq: cutlass.Uint32,
        Hkv: cutlass.Uint32,
        Tq: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        packed: cutlass.Uint32,
        causal: cutlass.Uint32,
        q_is_bthd: cutlass.Uint32,
        scale: cutlass.Float32,
        softcap: cutlass.Float32,
        inv_softcap: cutlass.Float32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _prefill_ext_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            pt_ptr,
            ql_ptr,
            kvl_ptr,
            o_ptr,
            lse_ptr,
            B,
            Hq,
            Hkv,
            Tq,
            max_blocks,
            bshift,
            bmask,
            packed,
            causal,
            q_is_bthd,
            scale,
            softcap,
            inv_softcap,
            num_blocks,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            min_blocks_per_mp=8,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(16),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Float32(0.1),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(16),
        cutlass.Int32(16),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }


# ---------------------------------------------------------------------------
# 11. Dequant-Gather Paged KV -> Contiguous BF16 (num_tokens, Hkv * D)
# ---------------------------------------------------------------------------


def make_gather_paged_kv_kernel(
    head_dim: int = 128,
    k_dtype: str = "bfloat16",
    v_dtype: str = "bfloat16",
    k_scale_kind: int = 0,
    v_scale_kind: int = 0,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build ``@cute.jit`` factory for 4-warp dequant-gather of paged KV into contiguous BF16."""
    HD, k_dc, v_dc, k_sk, v_sk = _validate_ext_spec(head_dim, k_dtype, v_dtype, k_scale_kind, v_scale_kind)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_d128 = HD == 128
    dst_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)

    @cute.kernel
    def _gather_kernel(
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ok_ptr: cutlass.Uint64,
        ov_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        seq_idx: cutlass.Uint32,
        num_tokens: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        num_blocks: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bx_i, hkv_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        tok = (cutlass.Uint32(bx_i) << cutlass.Uint32(2)) + warp
        hkv = cutlass.Uint32(hkv_i)

        if tok < num_tokens:
            dst_off = cutlass.Uint64(tok * Hkv + hkv) * cutlass.Uint64(HD * 2) + cutlass.Uint64(
                lane << cutlass.Uint32(dst_lshift)
            )
            lblk = tok >> bshift
            boff = tok & bmask
            valid = lblk < max_blocks
            pblk_s = cutlass.Int32(-1)
            if valid:
                pt_row = pt_ptr + (cutlass.Uint64(seq_idx * max_blocks) << cutlass.Uint64(2))
                pblk_s = op.ld_g_i32(pt_row + (cutlass.Uint64(lblk) << cutlass.Uint64(2)), nc=True)
            if valid & (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks):
                slot_u = (cutlass.Uint32(pblk_s) << bshift) + boff
                kv_idx = slot_u * Hkv + hkv
                kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + cutlass.Uint64(
                    lane << cutlass.Uint32(k_lshift)
                )
                vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + cutlass.Uint64(
                    lane << cutlass.Uint32(v_lshift)
                )
                k_sc = _load_scale_val(cutlass, ext, ks_ptr, slot_u, hkv, Hkv, k_sk) if cutlass.const_expr(k_sk != 0) else cutlass.Float32(1.0)
                v_sc = _load_scale_val(cutlass, ext, vs_ptr, slot_u, hkv, Hkv, v_sk) if cutlass.const_expr(v_sk != 0) else cutlass.Float32(1.0)
                if cutlass.const_expr(is_d128):
                    if cutlass.const_expr(k_dc == 0):
                        kpk0, kpk1 = op.ld_g_v2_b32(kp, nc=True, l2_256b=use_l2)
                        op.st_g_v2_b32(ok_ptr + dst_off, kpk0, kpk1)
                    else:
                        lk0, lk1, lk2, lk3 = _load_kv_d128(cutlass, ext, kp, k_dc, use_l2)
                        lk0 = lk0 * k_sc
                        lk1 = lk1 * k_sc
                        lk2 = lk2 * k_sc
                        lk3 = lk3 * k_sc
                        op.st_g_v2_b32(ok_ptr + dst_off, op.pack_bf16x2(lk0, lk1), op.pack_bf16x2(lk2, lk3))
                    if cutlass.const_expr(v_dc == 0):
                        vpk0, vpk1 = op.ld_g_v2_b32(vp, nc=True, l2_256b=use_l2)
                        op.st_g_v2_b32(ov_ptr + dst_off, vpk0, vpk1)
                    else:
                        lv0, lv1, lv2, lv3 = _load_kv_d128(cutlass, ext, vp, v_dc, use_l2)
                        lv0 = lv0 * v_sc
                        lv1 = lv1 * v_sc
                        lv2 = lv2 * v_sc
                        lv3 = lv3 * v_sc
                        op.st_g_v2_b32(ov_ptr + dst_off, op.pack_bf16x2(lv0, lv1), op.pack_bf16x2(lv2, lv3))
                else:
                    if cutlass.const_expr(k_dc == 0):
                        op.st_g_b32(ok_ptr + dst_off, op.ld_g_b32(kp, nc=True, l2_256b=use_l2))
                    else:
                        lk0, lk1 = _load_kv_d64(cutlass, ext, kp, k_dc, use_l2)
                        op.st_g_b32(ok_ptr + dst_off, op.pack_bf16x2(lk0 * k_sc, lk1 * k_sc))
                    if cutlass.const_expr(v_dc == 0):
                        op.st_g_b32(ov_ptr + dst_off, op.ld_g_b32(vp, nc=True, l2_256b=use_l2))
                    else:
                        lv0, lv1 = _load_kv_d64(cutlass, ext, vp, v_dc, use_l2)
                        op.st_g_b32(ov_ptr + dst_off, op.pack_bf16x2(lv0 * v_sc, lv1 * v_sc))
            else:
                if cutlass.const_expr(is_d128):
                    op.st_g_v2_b32(ok_ptr + dst_off, cutlass.Uint32(0), cutlass.Uint32(0))
                    op.st_g_v2_b32(ov_ptr + dst_off, cutlass.Uint32(0), cutlass.Uint32(0))
                else:
                    op.st_g_b32(ok_ptr + dst_off, cutlass.Uint32(0))
                    op.st_g_b32(ov_ptr + dst_off, cutlass.Uint32(0))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        pt_ptr: cutlass.Uint64,
        ok_ptr: cutlass.Uint64,
        ov_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        seq_idx: cutlass.Uint32,
        num_tokens: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        num_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gather_kernel(
            kc_ptr,
            vc_ptr,
            ks_ptr,
            vs_ptr,
            pt_ptr,
            ok_ptr,
            ov_ptr,
            Hkv,
            seq_idx,
            num_tokens,
            max_blocks,
            bshift,
            bmask,
            num_blocks,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2),
        cutlass.Uint32(0),
        cutlass.Uint32(16),
        cutlass.Uint32(4),
        cutlass.Uint32(5),
        cutlass.Uint32(31),
        cutlass.Uint32(16),
        cutlass.Int32(4),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "head_dim": HD,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "k_scale_kind": k_sk,
        "v_scale_kind": v_sk,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }
