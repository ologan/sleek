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

    @dsl_user_op
    def pack_f16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v2_b32(sptr_u32, v0, v1, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        _arch.inline_ptx(
            f"st.shared.v2.b32 [{{$r0}}{off}], {{ {{$r1}}, {{$r2}} }};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v2_b32(sptr_u32, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        return _arch.inline_ptx(
            f"ld.shared.v2.b32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}{off}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_b32(sptr_u32, val, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        _arch.inline_ptx(
            f"st.shared.b32 [{{$r0}}{off}], {{$r1}};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_b32(sptr_u32, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        return _arch.inline_ptx(
            f"ld.shared.b32 {{$w0}}, [{{$r0}}{off}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f32(sptr_u32, val, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        _arch.inline_ptx(
            f"st.shared.f32 [{{$r0}}{off}], {{$r1}};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_f32(sptr_u32, *, imm_off: int = 0, loc=None, ip=None):
        off = f"+{int(imm_off)}" if int(imm_off) else ""
        return _arch.inline_ptx(
            f"ld.shared.f32 {{$w0}}, [{{$r0}}{off}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_idx_mask(val, src_lane, mask=0xFFFFFFFF, mask_and_clamp=31, *, loc=None, ip=None):
        return _arch.shuffle_sync(
            val, cutlass.Int32(src_lane), mask=mask, mask_and_clamp=mask_and_clamp, loc=loc, ip=ip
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

    # Local INT8 cvt helper #3: low-reg lossless unpack of 4 INT8 bytes -> two packed BF16x2 Uint32s
    # (every INT8 in [-128, 127] has <= 6 mantissa bits, so low 16 bits of FP32 are identically 0;
    #  copy {$r0} into local x first to avoid early-clobber between {$w0} and {$r0})
    @dsl_user_op
    def cvt_i8x4_bf16x2x2(packed_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 x, b0, b1; .reg .s32 s0, s1; .reg .f32 f0, f1; "
            "mov.b32 x, {$r0}; "
            "bfe.s32 s0, x, 0, 8; bfe.s32 s1, x, 8, 8; "
            "cvt.rn.f32.s32 f0, s0; cvt.rn.f32.s32 f1, s1; "
            "mov.b32 b0, f0; mov.b32 b1, f1; prmt.b32 {$w0}, b0, b1, 0x7632; "
            "bfe.s32 s0, x, 16, 8; bfe.s32 s1, x, 24, 8; "
            "cvt.rn.f32.s32 f0, s0; cvt.rn.f32.s32 f1, s1; "
            "mov.b32 b0, f0; mov.b32 b1, f1; prmt.b32 {$w1}, b0, b1, 0x7632; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(packed_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # Lossless E4M3FNx2 -> BF16x2 via hardware cvt.rn.f16x2.e4m3x2 + pure full-rate INT32 SIMD
    # (every non-zero finite E4M3FN value incl. subnormals is a normal FP16 with low 7 bits == 0;
    #  mask 0x7ff87ff8 clears hardware NaN low bits [2:0] so shr.u32 by 3 never bleeds across lanes)
    @dsl_user_op
    def cvt_e4m3x2_bf16x2(packed_u16, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 u, m, s, n, c0, c1; .reg .pred p0, p1, q0, q1; "
            "cvt.rn.f16x2.e4m3x2 u, {$r0}; "
            "and.b32 s, u, 0x80008000; "
            "and.b32 m, u, 0x7ff87ff8; "
            "shr.u32 n, m, 3; "
            "add.u32 n, n, 0x38003800; "
            "and.b32 c0, m, 0xffff; "
            "setp.eq.u32 p0, c0, 0; "
            "setp.ge.u32 q0, c0, 0x7c00; "
            "@p0 and.b32 n, n, 0xffff0000; "
            "@q0 or.b32 n, n, 0x00007fc0; "
            "shr.u32 c1, m, 16; "
            "setp.eq.u32 p1, c1, 0; "
            "setp.ge.u32 q1, c1, 0x7c00; "
            "@p1 and.b32 n, n, 0x0000ffff; "
            "@q1 or.b32 n, n, 0x7fc00000; "
            "or.b32 {$w0}, n, s; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint16(packed_u16)],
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
    ns.pack_f16x2 = pack_f16x2
    ns.st_s_v2_b32 = st_s_v2_b32
    ns.ld_s_v2_b32 = ld_s_v2_b32
    ns.st_s_b32 = st_s_b32
    ns.ld_s_b32 = ld_s_b32
    ns.st_s_f32 = st_s_f32
    ns.ld_s_f32 = ld_s_f32
    ns.shfl_idx_mask = shfl_idx_mask
    ns.cvt_f32x4_i8x4 = cvt_f32x4_i8x4
    ns.cvt_i8x4_f32x4 = cvt_i8x4_f32x4
    ns.cvt_i8x4_bf16x2x2 = cvt_i8x4_bf16x2x2
    ns.cvt_e4m3x2_bf16x2 = cvt_e4m3x2_bf16x2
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


def _make_load_kv_tile_to_smem_32(
    HD: int,
    k_dc: int,
    v_dc: int,
    k_sk: int,
    v_sk: int,
    use_l2: bool,
):
    """Build shared ``@cute.jit`` cooperative 32-token 2-byte SMEM KV+scale loader (single SMEM base, 0-way conflicts)."""
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    is_d128 = HD == 128
    s_lshift = 3 if is_d128 else 2
    k_lshift = _kv_lane_shift(k_dc, is_d128)
    v_lshift = _kv_lane_shift(v_dc, is_d128)
    k_eb = _kv_elem_bytes(k_dc)
    v_eb = _kv_elem_bytes(v_dc)
    row_bytes = HD * 2
    sv_off = 32 * row_bytes
    sksc_off = 64 * row_bytes
    svsc_off = sksc_off + 128

    @cute.jit
    def _load_kv_tile_to_smem_32(
        kc_ptr,
        vc_ptr,
        ks_ptr,
        vs_ptr,
        smem_base,
        pblk_u,
        t_base,
        t_cnt,
        hkv,
        Hkv,
        bshift,
        warp,
        lane,
    ):
        lbytes_k = cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
        lbytes_v = cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
        lbytes_s = lane << cutlass.Uint32(s_lshift)
        if t_cnt == cutlass.Uint32(32):
            # 4x-overlapped full-tile fast path (1 HBM round-trip + warp-parallel 32-lane scale loads)
            tok_base = (pblk_u << bshift) + t_base
            kv0 = (tok_base + warp) * Hkv + hkv
            kv_step = Hkv << cutlass.Uint32(3)
            k_step_b = cutlass.Uint64(kv_step) * cutlass.Uint64(HD * k_eb)
            v_step_b = cutlass.Uint64(kv_step) * cutlass.Uint64(HD * v_eb)
            kp0 = kc_ptr + cutlass.Uint64(kv0) * cutlass.Uint64(HD * k_eb) + lbytes_k
            vp0 = vc_ptr + cutlass.Uint64(kv0) * cutlass.Uint64(HD * v_eb) + lbytes_v
            smem_off = smem_base + warp * cutlass.Uint32(row_bytes) + lbytes_s

            # Warp-parallel 32-lane scale loads (issued alongside K/V loads; 1 warp op instead of 32 serial lane-0 ops)
            k_sc_w = cutlass.Float32(1.0)
            v_sc_w = cutlass.Float32(1.0)
            if cutlass.const_expr(k_sk in (1, 2)):
                if warp == cutlass.Uint32(0):
                    sc_idx_k = (tok_base + lane) * Hkv + hkv
                    if cutlass.const_expr(k_sk == 1):
                        k_sc_w = op.ld_g_f32(ks_ptr + (cutlass.Uint64(sc_idx_k) << cutlass.Uint64(2)), nc=True)
                    else:
                        k_sc_w = ext.e8m0_to_f32(ext.ld_g_u8(ks_ptr + cutlass.Uint64(sc_idx_k), nc=True))
            if cutlass.const_expr(v_sk in (1, 2)):
                if warp == cutlass.Uint32(1):
                    sc_idx_v = (tok_base + lane) * Hkv + hkv
                    if cutlass.const_expr(v_sk == 1):
                        v_sc_w = op.ld_g_f32(vs_ptr + (cutlass.Uint64(sc_idx_v) << cutlass.Uint64(2)), nc=True)
                    else:
                        v_sc_w = ext.e8m0_to_f32(ext.ld_g_u8(vs_ptr + cutlass.Uint64(sc_idx_v), nc=True))

            if cutlass.const_expr((k_dc != 0) and (v_dc != 0)):
                # 1B x 1B quant: issue all 4 K + all 4 V loads simultaneously (4x MLP in only 8 regs!)
                if cutlass.const_expr(is_d128):
                    k0 = op.ld_g_b32(kp0, nc=True, l2_256b=use_l2)
                    k1 = op.ld_g_b32(kp0 + k_step_b, nc=True, l2_256b=use_l2)
                    k2 = op.ld_g_b32(kp0 + (k_step_b << cutlass.Uint64(1)), nc=True, l2_256b=use_l2)
                    k3 = op.ld_g_b32(kp0 + k_step_b * cutlass.Uint64(3), nc=True, l2_256b=use_l2)
                    v0 = op.ld_g_b32(vp0, nc=True, l2_256b=use_l2)
                    v1 = op.ld_g_b32(vp0 + v_step_b, nc=True, l2_256b=use_l2)
                    v2 = op.ld_g_b32(vp0 + (v_step_b << cutlass.Uint64(1)), nc=True, l2_256b=use_l2)
                    v3 = op.ld_g_b32(vp0 + v_step_b * cutlass.Uint64(3), nc=True, l2_256b=use_l2)

                    if cutlass.const_expr(k_sk in (1, 2)):
                        if warp == cutlass.Uint32(0):
                            ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), k_sc_w, imm_off=sksc_off)
                    if cutlass.const_expr(v_sk in (1, 2)):
                        if warp == cutlass.Uint32(1):
                            ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), v_sc_w, imm_off=svsc_off)

                    for ki, kv_val in ((0, k0), (1, k1), (2, k2), (3, k3)):
                        if cutlass.const_expr(k_dc == 1):
                            kb01 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kv_val & cutlass.Uint32(0xFFFF)))
                            kb23 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kv_val >> cutlass.Uint32(16)))
                        else:
                            kb01, kb23 = ext.cvt_i8x4_bf16x2x2(kv_val)
                        ext.st_s_v2_b32(smem_off, kb01, kb23, imm_off=ki * 8 * row_bytes)
                    for vi, vv_val in ((0, v0), (1, v1), (2, v2), (3, v3)):
                        if cutlass.const_expr(v_dc == 1):
                            vb01 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vv_val & cutlass.Uint32(0xFFFF)))
                            vb23 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vv_val >> cutlass.Uint32(16)))
                        else:
                            vb01, vb23 = ext.cvt_i8x4_bf16x2x2(vv_val)
                        ext.st_s_v2_b32(smem_off, vb01, vb23, imm_off=sv_off + vi * 8 * row_bytes)
                else:
                    k0 = ext.ld_g_u16_nc(kp0)
                    k1 = ext.ld_g_u16_nc(kp0 + k_step_b)
                    k2 = ext.ld_g_u16_nc(kp0 + (k_step_b << cutlass.Uint64(1)))
                    k3 = ext.ld_g_u16_nc(kp0 + k_step_b * cutlass.Uint64(3))
                    v0 = ext.ld_g_u16_nc(vp0)
                    v1 = ext.ld_g_u16_nc(vp0 + v_step_b)
                    v2 = ext.ld_g_u16_nc(vp0 + (v_step_b << cutlass.Uint64(1)))
                    v3 = ext.ld_g_u16_nc(vp0 + v_step_b * cutlass.Uint64(3))

                    if cutlass.const_expr(k_sk in (1, 2)):
                        if warp == cutlass.Uint32(0):
                            ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), k_sc_w, imm_off=sksc_off)
                    if cutlass.const_expr(v_sk in (1, 2)):
                        if warp == cutlass.Uint32(1):
                            ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), v_sc_w, imm_off=svsc_off)

                    for ki, kv_val in ((0, k0), (1, k1), (2, k2), (3, k3)):
                        if cutlass.const_expr(k_dc == 1):
                            kb01 = ext.cvt_e4m3x2_bf16x2(kv_val)
                        else:
                            kb01, _kb23 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(kv_val))
                        ext.st_s_b32(smem_off, kb01, imm_off=ki * 8 * row_bytes)
                    for vi, vv_val in ((0, v0), (1, v1), (2, v2), (3, v3)):
                        if cutlass.const_expr(v_dc == 1):
                            vb01 = ext.cvt_e4m3x2_bf16x2(vv_val)
                        else:
                            vb01, _vb23 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(vv_val))
                        ext.st_s_b32(smem_off, vb01, imm_off=sv_off + vi * 8 * row_bytes)
            else:
                # BF16 or asymmetric BF16+1B: 2x-overlapped unrolled (keeps regs <= 64 with 2x MLP!)
                if cutlass.const_expr(k_sk in (1, 2)):
                    if warp == cutlass.Uint32(0):
                        ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), k_sc_w, imm_off=sksc_off)
                if cutlass.const_expr(v_sk in (1, 2)):
                    if warp == cutlass.Uint32(1):
                        ext.st_s_f32(smem_base + (lane << cutlass.Uint32(2)), v_sc_w, imm_off=svsc_off)
                for grp_i in cutlass.range_constexpr(2):
                    kp_a = kp0 + k_step_b * cutlass.Uint64(2 * grp_i)
                    kp_b = kp0 + k_step_b * cutlass.Uint64(2 * grp_i + 1)
                    vp_a = vp0 + v_step_b * cutlass.Uint64(2 * grp_i)
                    vp_b = vp0 + v_step_b * cutlass.Uint64(2 * grp_i + 1)
                    off_a = (2 * grp_i) * 8 * row_bytes
                    off_b = (2 * grp_i + 1) * 8 * row_bytes
                    if cutlass.const_expr(is_d128):
                        if cutlass.const_expr(k_dc == 0):
                            ka0, ka1 = op.ld_g_v2_b32(kp_a, nc=True, l2_256b=use_l2)
                            kb0, kb1 = op.ld_g_v2_b32(kp_b, nc=True, l2_256b=use_l2)
                        else:
                            ka0 = op.ld_g_b32(kp_a, nc=True, l2_256b=use_l2)
                            kb0 = op.ld_g_b32(kp_b, nc=True, l2_256b=use_l2)
                            ka1 = cutlass.Uint32(0)
                            kb1 = cutlass.Uint32(0)
                        if cutlass.const_expr(v_dc == 0):
                            va0, va1 = op.ld_g_v2_b32(vp_a, nc=True, l2_256b=use_l2)
                            vb0, vb1 = op.ld_g_v2_b32(vp_b, nc=True, l2_256b=use_l2)
                        else:
                            va0 = op.ld_g_b32(vp_a, nc=True, l2_256b=use_l2)
                            vb0 = op.ld_g_b32(vp_b, nc=True, l2_256b=use_l2)
                            va1 = cutlass.Uint32(0)
                            vb1 = cutlass.Uint32(0)
                        if cutlass.const_expr(k_dc == 0):
                            ext.st_s_v2_b32(smem_off, ka0, ka1, imm_off=off_a)
                            ext.st_s_v2_b32(smem_off, kb0, kb1, imm_off=off_b)
                        elif cutlass.const_expr(k_dc == 1):
                            ext.st_s_v2_b32(
                                smem_off,
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(ka0 & cutlass.Uint32(0xFFFF))),
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(ka0 >> cutlass.Uint32(16))),
                                imm_off=off_a,
                            )
                            ext.st_s_v2_b32(
                                smem_off,
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kb0 & cutlass.Uint32(0xFFFF))),
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kb0 >> cutlass.Uint32(16))),
                                imm_off=off_b,
                            )
                        else:
                            r0, r1 = ext.cvt_i8x4_bf16x2x2(ka0)
                            ext.st_s_v2_b32(smem_off, r0, r1, imm_off=off_a)
                            r2, r3 = ext.cvt_i8x4_bf16x2x2(kb0)
                            ext.st_s_v2_b32(smem_off, r2, r3, imm_off=off_b)
                        if cutlass.const_expr(v_dc == 0):
                            ext.st_s_v2_b32(smem_off, va0, va1, imm_off=sv_off + off_a)
                            ext.st_s_v2_b32(smem_off, vb0, vb1, imm_off=sv_off + off_b)
                        elif cutlass.const_expr(v_dc == 1):
                            ext.st_s_v2_b32(
                                smem_off,
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(va0 & cutlass.Uint32(0xFFFF))),
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(va0 >> cutlass.Uint32(16))),
                                imm_off=sv_off + off_a,
                            )
                            ext.st_s_v2_b32(
                                smem_off,
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vb0 & cutlass.Uint32(0xFFFF))),
                                ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vb0 >> cutlass.Uint32(16))),
                                imm_off=sv_off + off_b,
                            )
                        else:
                            r0, r1 = ext.cvt_i8x4_bf16x2x2(va0)
                            ext.st_s_v2_b32(smem_off, r0, r1, imm_off=sv_off + off_a)
                            r2, r3 = ext.cvt_i8x4_bf16x2x2(vb0)
                            ext.st_s_v2_b32(smem_off, r2, r3, imm_off=sv_off + off_b)
                    else:
                        if cutlass.const_expr(k_dc == 0):
                            ka0 = op.ld_g_b32(kp_a, nc=True, l2_256b=use_l2)
                            kb0 = op.ld_g_b32(kp_b, nc=True, l2_256b=use_l2)
                            ka16 = cutlass.Uint16(0)
                            kb16 = cutlass.Uint16(0)
                        else:
                            ka0 = cutlass.Uint32(0)
                            kb0 = cutlass.Uint32(0)
                            ka16 = ext.ld_g_u16_nc(kp_a)
                            kb16 = ext.ld_g_u16_nc(kp_b)
                        if cutlass.const_expr(v_dc == 0):
                            va0 = op.ld_g_b32(vp_a, nc=True, l2_256b=use_l2)
                            vb0 = op.ld_g_b32(vp_b, nc=True, l2_256b=use_l2)
                            va16 = cutlass.Uint16(0)
                            vb16 = cutlass.Uint16(0)
                        else:
                            va0 = cutlass.Uint32(0)
                            vb0 = cutlass.Uint32(0)
                            va16 = ext.ld_g_u16_nc(vp_a)
                            vb16 = ext.ld_g_u16_nc(vp_b)
                        if cutlass.const_expr(k_dc == 0):
                            ext.st_s_b32(smem_off, ka0, imm_off=off_a)
                            ext.st_s_b32(smem_off, kb0, imm_off=off_b)
                        elif cutlass.const_expr(k_dc == 1):
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(ka16), imm_off=off_a)
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(kb16), imm_off=off_b)
                        else:
                            r0, _r1 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(ka16))
                            ext.st_s_b32(smem_off, r0, imm_off=off_a)
                            r2, _r3 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(kb16))
                            ext.st_s_b32(smem_off, r2, imm_off=off_b)
                        if cutlass.const_expr(v_dc == 0):
                            ext.st_s_b32(smem_off, va0, imm_off=sv_off + off_a)
                            ext.st_s_b32(smem_off, vb0, imm_off=sv_off + off_b)
                        elif cutlass.const_expr(v_dc == 1):
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(va16), imm_off=sv_off + off_a)
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(vb16), imm_off=sv_off + off_b)
                        else:
                            r0, _r1 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(va16))
                            ext.st_s_b32(smem_off, r0, imm_off=sv_off + off_a)
                            r2, _r3 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(vb16))
                            ext.st_s_b32(smem_off, r2, imm_off=sv_off + off_b)
        else:
            t_loc = warp
            if t_loc < t_cnt:
                kv_idx = ((pblk_u << bshift) + t_base + t_loc) * Hkv + hkv
                kv_step = Hkv << cutlass.Uint32(3)
                smem_off = smem_base + t_loc * cutlass.Uint32(row_bytes) + lbytes_s
                while t_loc < t_cnt:
                    kp = kc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * k_eb) + lbytes_k
                    vp = vc_ptr + cutlass.Uint64(kv_idx) * cutlass.Uint64(HD * v_eb) + lbytes_v
                    if cutlass.const_expr(is_d128):
                        if cutlass.const_expr(k_dc == 0):
                            kpk0, kpk1 = op.ld_g_v2_b32(kp, nc=True, l2_256b=use_l2)
                        else:
                            kpk0 = op.ld_g_b32(kp, nc=True, l2_256b=use_l2)
                            kpk1 = cutlass.Uint32(0)
                        if cutlass.const_expr(v_dc == 0):
                            vpk0, vpk1 = op.ld_g_v2_b32(vp, nc=True, l2_256b=use_l2)
                        else:
                            vpk0 = op.ld_g_b32(vp, nc=True, l2_256b=use_l2)
                            vpk1 = cutlass.Uint32(0)
                    else:
                        if cutlass.const_expr(k_dc == 0):
                            kpk0 = op.ld_g_b32(kp, nc=True, l2_256b=use_l2)
                            kpk16 = cutlass.Uint16(0)
                        else:
                            kpk0 = cutlass.Uint32(0)
                            kpk16 = ext.ld_g_u16_nc(kp)
                        if cutlass.const_expr(v_dc == 0):
                            vpk0 = op.ld_g_b32(vp, nc=True, l2_256b=use_l2)
                            vpk16 = cutlass.Uint16(0)
                        else:
                            vpk0 = cutlass.Uint32(0)
                            vpk16 = ext.ld_g_u16_nc(vp)

                    if cutlass.const_expr(k_sk in (1, 2)):
                        if lane == cutlass.Uint32(0):
                            if cutlass.const_expr(k_sk == 1):
                                k_sc = op.ld_g_f32(ks_ptr + (cutlass.Uint64(kv_idx) << cutlass.Uint64(2)), nc=True)
                            else:
                                k_sc = ext.e8m0_to_f32(ext.ld_g_u8(ks_ptr + cutlass.Uint64(kv_idx), nc=True))
                            ext.st_s_f32(smem_base + (t_loc << cutlass.Uint32(2)), k_sc, imm_off=sksc_off)
                    if cutlass.const_expr(v_sk in (1, 2)):
                        if lane == cutlass.Uint32(0):
                            if cutlass.const_expr(v_sk == 1):
                                v_sc = op.ld_g_f32(vs_ptr + (cutlass.Uint64(kv_idx) << cutlass.Uint64(2)), nc=True)
                            else:
                                v_sc = ext.e8m0_to_f32(ext.ld_g_u8(vs_ptr + cutlass.Uint64(kv_idx), nc=True))
                            ext.st_s_f32(smem_base + (t_loc << cutlass.Uint32(2)), v_sc, imm_off=svsc_off)

                    if cutlass.const_expr(is_d128):
                        if cutlass.const_expr(k_dc == 0):
                            ext.st_s_v2_b32(smem_off, kpk0, kpk1)
                        elif cutlass.const_expr(k_dc == 1):
                            kb01 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kpk0 & cutlass.Uint32(0xFFFF)))
                            kb23 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(kpk0 >> cutlass.Uint32(16)))
                            ext.st_s_v2_b32(smem_off, kb01, kb23)
                        else:
                            kb01, kb23 = ext.cvt_i8x4_bf16x2x2(kpk0)
                            ext.st_s_v2_b32(smem_off, kb01, kb23)

                        if cutlass.const_expr(v_dc == 0):
                            ext.st_s_v2_b32(smem_off, vpk0, vpk1, imm_off=sv_off)
                        elif cutlass.const_expr(v_dc == 1):
                            vb01 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vpk0 & cutlass.Uint32(0xFFFF)))
                            vb23 = ext.cvt_e4m3x2_bf16x2(cutlass.Uint16(vpk0 >> cutlass.Uint32(16)))
                            ext.st_s_v2_b32(smem_off, vb01, vb23, imm_off=sv_off)
                        else:
                            vb01, vb23 = ext.cvt_i8x4_bf16x2x2(vpk0)
                            ext.st_s_v2_b32(smem_off, vb01, vb23, imm_off=sv_off)
                    else:
                        if cutlass.const_expr(k_dc == 0):
                            ext.st_s_b32(smem_off, kpk0)
                        elif cutlass.const_expr(k_dc == 1):
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(kpk16))
                        else:
                            kb01, _kb23 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(kpk16))
                            ext.st_s_b32(smem_off, kb01)

                        if cutlass.const_expr(v_dc == 0):
                            ext.st_s_b32(smem_off, vpk0, imm_off=sv_off)
                        elif cutlass.const_expr(v_dc == 1):
                            ext.st_s_b32(smem_off, ext.cvt_e4m3x2_bf16x2(vpk16), imm_off=sv_off)
                        else:
                            vb01, _vb23 = ext.cvt_i8x4_bf16x2x2(cutlass.Uint32(vpk16))
                            ext.st_s_b32(smem_off, vb01, imm_off=sv_off)

                    kv_idx = kv_idx + kv_step
                    smem_off = smem_off + cutlass.Uint32(8 * row_bytes)
                    t_loc = t_loc + cutlass.Uint32(8)

    return _load_kv_tile_to_smem_32


def _make_attend_smem_tile_4tok(
    HD: int,
    k_dc: int,
    v_dc: int,
    k_sk: int,
    v_sk: int,
):
    """Build shared ``@cute.jit`` 4-token butterfly-transpose tile online softmax accumulator."""
    import cutlass
    import cutlass.cute as cute

    ext = _ext_ops()
    op = ext.base
    ao = ext.ao
    is_d128 = HD == 128
    s_lshift = 3 if is_d128 else 2
    row_bytes = HD * 2
    sv_off = 32 * row_bytes
    sksc_off = 64 * row_bytes
    svsc_off = sksc_off + 128
    log2e = _LOG2E_F32

    @cute.jit
    def _dot_one(smem_addr, imm_off: cutlass.Constexpr[int], q0, q1, q2, q3):
        if cutlass.const_expr(is_d128):
            pk0, pk1 = ext.ld_s_v2_b32(smem_addr, imm_off=imm_off)
            k0, k1 = op.unpack_bf16x2(pk0)
            k2, k3 = op.unpack_bf16x2(pk1)
            d = q0 * k0
            d = op.fma_rn_f32(q1, k1, d)
            d = op.fma_rn_f32(q2, k2, d)
            return op.fma_rn_f32(q3, k3, d)
        else:
            pk0 = ext.ld_s_b32(smem_addr, imm_off=imm_off)
            k0, k1 = op.unpack_bf16x2(pk0)
            d = q0 * k0
            return op.fma_rn_f32(q1, k1, d)

    @cute.jit
    def _pv_one(smem_addr, imm_off: cutlass.Constexpr[int], pv, a0, a1, a2, a3):
        if cutlass.const_expr(is_d128):
            pk0, pk1 = ext.ld_s_v2_b32(smem_addr, imm_off=imm_off)
            v0, v1 = op.unpack_bf16x2(pk0)
            v2, v3 = op.unpack_bf16x2(pk1)
            a0 = op.fma_rn_f32(pv, v0, a0)
            a1 = op.fma_rn_f32(pv, v1, a1)
            a2 = op.fma_rn_f32(pv, v2, a2)
            a3 = op.fma_rn_f32(pv, v3, a3)
            return a0, a1, a2, a3
        else:
            pk0 = ext.ld_s_b32(smem_addr, imm_off=imm_off)
            v0, v1 = op.unpack_bf16x2(pk0)
            a0 = op.fma_rn_f32(pv, v0, a0)
            a1 = op.fma_rn_f32(pv, v1, a1)
            return a0, a1, a2, a3

    @cute.jit
    def _attend_smem_tile_4tok(
        smem_base,
        t_eff_w,
        t_start_w,
        t_step_w,
        lane,
        q0,
        q1,
        q2,
        q3,
        a0,
        a1,
        a2,
        a3,
        mw,
        lw,
        k_ph_sc,
        v_ph_sc,
        softcap,
        inv_softcap,
        apply_per_head_in_loop: cutlass.Constexpr[bool],
    ):
        lbytes_s = lane << cutlass.Uint32(s_lshift)
        p_odd = (lane & cutlass.Uint32(1)) != cutlass.Uint32(0)
        p_hi2 = (lane & cutlass.Uint32(2)) != cutlass.Uint32(0)
        lane_mod4 = lane & cutlass.Uint32(3)
        for t_sub_i in cutlass.range(
            cutlass.Int32(t_start_w),
            cutlass.Int32(t_eff_w),
            cutlass.Int32(t_step_w),
            unroll=1,
        ):
            t_sub = cutlass.Uint32(t_sub_i)
            rem_sub = t_eff_w - t_sub
            k_row0 = smem_base + t_sub * cutlass.Uint32(row_bytes) + lbytes_s
            d0 = cutlass.Float32(0.0)
            d1 = cutlass.Float32(0.0)
            d2 = cutlass.Float32(0.0)
            d3 = cutlass.Float32(0.0)
            if rem_sub >= cutlass.Uint32(4):
                # 2-deep LDS.64 pipeline hides 28-cycle SMEM latency with zero inner branches
                if cutlass.const_expr(is_d128):
                    p00, p01 = ext.ld_s_v2_b32(k_row0, imm_off=0)
                    p10, p11 = ext.ld_s_v2_b32(k_row0, imm_off=row_bytes)
                    k0, k1 = op.unpack_bf16x2(p00)
                    k2, k3 = op.unpack_bf16x2(p01)
                    d0 = op.fma_rn_f32(q3, k3, op.fma_rn_f32(q2, k2, op.fma_rn_f32(q1, k1, q0 * k0)))
                    p20, p21 = ext.ld_s_v2_b32(k_row0, imm_off=2 * row_bytes)
                    k0, k1 = op.unpack_bf16x2(p10)
                    k2, k3 = op.unpack_bf16x2(p11)
                    d1 = op.fma_rn_f32(q3, k3, op.fma_rn_f32(q2, k2, op.fma_rn_f32(q1, k1, q0 * k0)))
                    p30, p31 = ext.ld_s_v2_b32(k_row0, imm_off=3 * row_bytes)
                    k0, k1 = op.unpack_bf16x2(p20)
                    k2, k3 = op.unpack_bf16x2(p21)
                    d2 = op.fma_rn_f32(q3, k3, op.fma_rn_f32(q2, k2, op.fma_rn_f32(q1, k1, q0 * k0)))
                    k0, k1 = op.unpack_bf16x2(p30)
                    k2, k3 = op.unpack_bf16x2(p31)
                    d3 = op.fma_rn_f32(q3, k3, op.fma_rn_f32(q2, k2, op.fma_rn_f32(q1, k1, q0 * k0)))
                else:
                    p00 = ext.ld_s_b32(k_row0, imm_off=0)
                    p10 = ext.ld_s_b32(k_row0, imm_off=row_bytes)
                    p20 = ext.ld_s_b32(k_row0, imm_off=2 * row_bytes)
                    p30 = ext.ld_s_b32(k_row0, imm_off=3 * row_bytes)
                    k0, k1 = op.unpack_bf16x2(p00)
                    d0 = op.fma_rn_f32(q1, k1, q0 * k0)
                    k0, k1 = op.unpack_bf16x2(p10)
                    d1 = op.fma_rn_f32(q1, k1, q0 * k0)
                    k0, k1 = op.unpack_bf16x2(p20)
                    d2 = op.fma_rn_f32(q1, k1, q0 * k0)
                    k0, k1 = op.unpack_bf16x2(p30)
                    d3 = op.fma_rn_f32(q1, k1, q0 * k0)
            else:
                d0 = _dot_one(k_row0, 0, q0, q1, q2, q3)
                if rem_sub > cutlass.Uint32(1):
                    d1 = _dot_one(k_row0, row_bytes, q0, q1, q2, q3)
                if rem_sub > cutlass.Uint32(2):
                    d2 = _dot_one(k_row0, 2 * row_bytes, q0, q1, q2, q3)

            # 4-dot butterfly-transpose reduction (6 shuffles instead of 20)
            v01 = cutlass.select_(p_odd, d1, d0) + ao.shfl_bfly_mask(
                cutlass.select_(p_odd, d0, d1), cutlass.Int32(1)
            )
            v23 = cutlass.select_(p_odd, d3, d2) + ao.shfl_bfly_mask(
                cutlass.select_(p_odd, d2, d3), cutlass.Int32(1)
            )
            v = cutlass.select_(p_hi2, v23, v01) + ao.shfl_bfly_mask(
                cutlass.select_(p_hi2, v01, v23), cutlass.Int32(2)
            )
            v = v + ao.shfl_bfly_mask(v, cutlass.Int32(4))
            v = v + ao.shfl_bfly_mask(v, cutlass.Int32(8))
            v = v + ao.shfl_bfly_mask(v, cutlass.Int32(16))

            # 4-lane-parallel tile online softmax (2 ex2s total for 4 tokens)
            t_lane = t_sub + lane_mod4
            valid_lane = t_lane < t_eff_w
            if cutlass.const_expr(k_sk in (1, 2)):
                k_sc_l = cutlass.Float32(1.0)
                if valid_lane:
                    k_sc_l = ext.ld_s_f32(smem_base + (t_lane << cutlass.Uint32(2)), imm_off=sksc_off)
                score = v * k_sc_l
            elif cutlass.const_expr(apply_per_head_in_loop and (k_sk == 3)):
                score = v * k_ph_sc
            else:
                score = v
            if softcap > cutlass.Float32(0.0):
                score = softcap * ao.tanh_approx_f32(score * inv_softcap)
            score = cutlass.select_(valid_lane, score, cutlass.Float32(-math.inf))

            m_tile = ao.max_nan_f32(score, ao.shfl_bfly_mask(score, cutlass.Int32(1)))
            m_tile = ao.max_nan_f32(m_tile, ao.shfl_bfly_mask(m_tile, cutlass.Int32(2)))
            m_new = ao.max_nan_f32(mw, m_tile)
            alpha = op.ex2_ftz_f32((mw - m_new) * cutlass.Float32(log2e))
            p_raw = op.ex2_ftz_f32((score - m_new) * cutlass.Float32(log2e))
            p_lane = cutlass.select_(valid_lane, p_raw, cutlass.Float32(0.0))

            l_tile = p_lane + ao.shfl_bfly_mask(p_lane, cutlass.Int32(1))
            l_tile = l_tile + ao.shfl_bfly_mask(l_tile, cutlass.Int32(2))
            lw = op.fma_rn_f32(lw, alpha, l_tile)
            mw = m_new

            if cutlass.const_expr(v_sk in (1, 2)):
                v_sc_l = cutlass.Float32(0.0)
                if valid_lane:
                    v_sc_l = ext.ld_s_f32(smem_base + (t_lane << cutlass.Uint32(2)), imm_off=svsc_off)
                pv_lane = p_lane * v_sc_l
            elif cutlass.const_expr(apply_per_head_in_loop and (v_sk == 3)):
                pv_lane = p_lane * v_ph_sc
            else:
                pv_lane = p_lane

            a0 = a0 * alpha
            a1 = a1 * alpha
            if cutlass.const_expr(is_d128):
                a2 = a2 * alpha
                a3 = a3 * alpha

            pv0 = ext.shfl_idx_mask(pv_lane, cutlass.Int32(0))
            pv1 = ext.shfl_idx_mask(pv_lane, cutlass.Int32(1))
            pv2 = ext.shfl_idx_mask(pv_lane, cutlass.Int32(2))
            pv3 = ext.shfl_idx_mask(pv_lane, cutlass.Int32(3))
            if rem_sub >= cutlass.Uint32(4):
                if cutlass.const_expr(is_d128):
                    p00, p01 = ext.ld_s_v2_b32(k_row0, imm_off=sv_off)
                    p10, p11 = ext.ld_s_v2_b32(k_row0, imm_off=sv_off + row_bytes)
                    v0, v1 = op.unpack_bf16x2(p00)
                    v2, v3 = op.unpack_bf16x2(p01)
                    a0 = op.fma_rn_f32(pv0, v0, a0)
                    a1 = op.fma_rn_f32(pv0, v1, a1)
                    a2 = op.fma_rn_f32(pv0, v2, a2)
                    a3 = op.fma_rn_f32(pv0, v3, a3)
                    p20, p21 = ext.ld_s_v2_b32(k_row0, imm_off=sv_off + 2 * row_bytes)
                    v0, v1 = op.unpack_bf16x2(p10)
                    v2, v3 = op.unpack_bf16x2(p11)
                    a0 = op.fma_rn_f32(pv1, v0, a0)
                    a1 = op.fma_rn_f32(pv1, v1, a1)
                    a2 = op.fma_rn_f32(pv1, v2, a2)
                    a3 = op.fma_rn_f32(pv1, v3, a3)
                    p30, p31 = ext.ld_s_v2_b32(k_row0, imm_off=sv_off + 3 * row_bytes)
                    v0, v1 = op.unpack_bf16x2(p20)
                    v2, v3 = op.unpack_bf16x2(p21)
                    a0 = op.fma_rn_f32(pv2, v0, a0)
                    a1 = op.fma_rn_f32(pv2, v1, a1)
                    a2 = op.fma_rn_f32(pv2, v2, a2)
                    a3 = op.fma_rn_f32(pv2, v3, a3)
                    v0, v1 = op.unpack_bf16x2(p30)
                    v2, v3 = op.unpack_bf16x2(p31)
                    a0 = op.fma_rn_f32(pv3, v0, a0)
                    a1 = op.fma_rn_f32(pv3, v1, a1)
                    a2 = op.fma_rn_f32(pv3, v2, a2)
                    a3 = op.fma_rn_f32(pv3, v3, a3)
                else:
                    p00 = ext.ld_s_b32(k_row0, imm_off=sv_off)
                    p10 = ext.ld_s_b32(k_row0, imm_off=sv_off + row_bytes)
                    p20 = ext.ld_s_b32(k_row0, imm_off=sv_off + 2 * row_bytes)
                    p30 = ext.ld_s_b32(k_row0, imm_off=sv_off + 3 * row_bytes)
                    v0, v1 = op.unpack_bf16x2(p00)
                    a0 = op.fma_rn_f32(pv0, v0, a0)
                    a1 = op.fma_rn_f32(pv0, v1, a1)
                    v0, v1 = op.unpack_bf16x2(p10)
                    a0 = op.fma_rn_f32(pv1, v0, a0)
                    a1 = op.fma_rn_f32(pv1, v1, a1)
                    v0, v1 = op.unpack_bf16x2(p20)
                    a0 = op.fma_rn_f32(pv2, v0, a0)
                    a1 = op.fma_rn_f32(pv2, v1, a1)
                    v0, v1 = op.unpack_bf16x2(p30)
                    a0 = op.fma_rn_f32(pv3, v0, a0)
                    a1 = op.fma_rn_f32(pv3, v1, a1)
            else:
                a0, a1, a2, a3 = _pv_one(k_row0, sv_off, pv0, a0, a1, a2, a3)
                if rem_sub > cutlass.Uint32(1):
                    a0, a1, a2, a3 = _pv_one(k_row0, sv_off + row_bytes, pv1, a0, a1, a2, a3)
                if rem_sub > cutlass.Uint32(2):
                    a0, a1, a2, a3 = _pv_one(k_row0, sv_off + 2 * row_bytes, pv2, a0, a1, a2, a3)
        return a0, a1, a2, a3, mw, lw

    return _attend_smem_tile_4tok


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
    """Build ``@cute.jit`` factory for GQA-grouped extended Paged-KV Decode (quant, split-KV, multi-Q, BTHD)."""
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
    lane_f32_shift = 4 if is_d128 else 3
    row_bytes = HD * 2
    smem_aux0_off = 64 * row_bytes + 256
    smem_aux1_off = smem_aux0_off + 32
    smem_u32_words = (smem_aux1_off + 32) // 4
    log2e = _LOG2E_F32
    ln2 = _LN2_F32

    _load_kv_tile_to_smem_32 = _make_load_kv_tile_to_smem_32(HD, k_dc, v_dc, k_sk, v_sk, use_l2)
    _attend_smem_tile_4tok = _make_attend_smem_tile_4tok(HD, k_dc, v_dc, k_sk, v_sk)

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
        s_buf = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(smem_u32_words), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, by_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        by = cutlass.Uint32(by_i)
        bz = cutlass.Uint32(bz_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        grp = Hq // Hkv
        smem_base = op.smem_ptr_u32(s_buf.iterator)

        s_kvl = op.ld_g_i32(kvl_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
        kvl_pos = cutlass.select_(s_kvl > cutlass.Int32(0), cutlass.Uint32(s_kvl), cutlass.Uint32(0))
        max_cap = max_blocks << bshift
        kvl_raw = cutlass.select_(kvl_pos < max_cap, kvl_pos, max_cap)
        block_size = bmask + cutlass.Uint32(1)

        if cutlass.const_expr(use_mq):
            split_idx = bz if cutlass.const_expr(use_split) else cutlass.Uint32(0)
            q_pairs = grp * Tq
            q_tiles = (q_pairs + cutlass.Uint32(7)) >> cutlass.Uint32(3)
            hkv = by // q_tiles
            q_tile = by - hkv * q_tiles
            q_per_tile = (q_pairs + q_tiles - cutlass.Uint32(1)) // q_tiles
            q_pair = q_tile * q_per_tile + warp
            active_q = (warp < q_per_tile) & (q_pair < q_pairs)
            g_loc_p = cutlass.select_(active_q, q_pair // Tq, cutlass.Uint32(0))
            tq_w_p = cutlass.select_(active_q, q_pair - g_loc_p * Tq, cutlass.Uint32(0))
            hq_p = hkv * grp + g_loc_p
            row_idx_p = cutlass.select_(
                q_is_bthd != cutlass.Uint32(0),
                (b * Tq + tq_w_p) * Hq + hq_p,
                (b * Hq + hq_p) * Tq + tq_w_p,
            )
            if cutlass.const_expr(use_split):
                out_row = ((b * Hq + hq_p) * Tq + tq_w_p) * n_splits + split_idx
            else:
                out_row = row_idx_p

            k_ph_sc = (
                _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk)
                if cutlass.const_expr(k_sk == 3)
                else cutlass.Float32(1.0)
            )
            v_ph_sc = (
                _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk)
                if cutlass.const_expr(v_sk == 3)
                else cutlass.Float32(1.0)
            )
            q_sc_eff = scale * k_ph_sc if cutlass.const_expr(k_sk == 3) else scale

            num_log_blks = (kvl_raw + bmask) >> bshift
            if cutlass.const_expr(use_split):
                bps = (num_log_blks + n_splits - cutlass.Uint32(1)) // n_splits
                blk_start = split_idx * bps
                blk_end_raw = blk_start + bps
                blk_end = cutlass.select_(blk_end_raw < num_log_blks, blk_end_raw, num_log_blks)
            else:
                blk_start = cutlass.Uint32(0)
                blk_end = num_log_blks

            delta_w = cutlass.select_(tq_w_p < Tq, (Tq - cutlass.Uint32(1)) - tq_w_p, cutlass.Uint32(0))
            eff_kvl_w = cutlass.select_(
                causal != cutlass.Uint32(0),
                cutlass.select_(kvl_raw > delta_w, kvl_raw - delta_w, cutlass.Uint32(0)),
                kvl_raw,
            )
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
                qp = (
                    q_ptr
                    + cutlass.Uint64(row_idx_p) * cutlass.Uint64(HD * 2)
                    + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                )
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

            b_mb = b * max_blocks
            blk_idx = blk_start
            while blk_idx < blk_end:
                pblk_s = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + blk_idx) << cutlass.Uint64(2)))
                valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                blk_base = blk_idx << bshift
                rem_toks = kvl_raw - blk_base
                tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                t_base = cutlass.Uint32(0)
                while t_base < tok_end:
                    rem_tile = tok_end - t_base
                    t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(32), rem_tile, cutlass.Uint32(32))
                    if valid_blk:
                        _load_kv_tile_to_smem_32(
                            kc_ptr,
                            vc_ptr,
                            ks_ptr,
                            vs_ptr,
                            smem_base,
                            cutlass.Uint32(pblk_s),
                            t_base,
                            t_cnt,
                            hkv,
                            Hkv,
                            bshift,
                            warp,
                            lane,
                        )
                    cute.arch.barrier()

                    tile_start = blk_base + t_base
                    rem_w = cutlass.select_(eff_kvl_w > tile_start, eff_kvl_w - tile_start, cutlass.Uint32(0))
                    t_eff_w = cutlass.select_(rem_w < t_cnt, rem_w, t_cnt)
                    if valid_blk & active_q & (t_eff_w > cutlass.Uint32(0)):
                        a0, a1, a2, a3, mw, lw = _attend_smem_tile_4tok(
                            smem_base,
                            t_eff_w,
                            cutlass.Uint32(0),
                            cutlass.Uint32(4),
                            lane,
                            q0,
                            q1,
                            q2,
                            q3,
                            a0,
                            a1,
                            a2,
                            a3,
                            mw,
                            lw,
                            k_ph_sc,
                            v_ph_sc,
                            softcap,
                            inv_softcap,
                            False,
                        )
                    cute.arch.barrier()
                    t_base = t_base + cutlass.Uint32(32)
                blk_idx = blk_idx + cutlass.Uint32(1)

            if active_q:
                if cutlass.const_expr(use_split):
                    po_p = (
                        o_ptr
                        + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 4)
                        + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                    )
                    pm_p = lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(3))
                    if lw == cutlass.Float32(0.0):
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        if cutlass.const_expr(v_sk == 3):
                            a0 = a0 * v_ph_sc
                            a1 = a1 * v_ph_sc
                            if cutlass.const_expr(is_d128):
                                a2 = a2 * v_ph_sc
                                a3 = a3 * v_ph_sc
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                        else:
                            ext.st_g_v2_f32(po_p, a0, a1)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, mw, lw)
                else:
                    op_p = (
                        o_ptr
                        + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 2)
                        + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                    )
                    if lw == cutlass.Float32(0.0):
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                        if cutlass.const_expr(v_sk == 3):
                            invl = invl * v_ph_sc
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(
                                op_p,
                                op.pack_bf16x2(a0 * invl, a1 * invl),
                                op.pack_bf16x2(a2 * invl, a3 * invl),
                            )
                        else:
                            op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)), lse_val)
        else:
            # GQA-grouped single-query path (supports arbitrary Tq, grp, and n_splits)
            if cutlass.const_expr(use_split):
                tq = bz // n_splits
                split_idx = bz - tq * n_splits
            else:
                tq = bz
                split_idx = cutlass.Uint32(0)

            g_tiles = (grp + cutlass.Uint32(7)) >> cutlass.Uint32(3)
            hkv = by // g_tiles
            g_tile = by - hkv * g_tiles
            g_base = hkv * grp + (g_tile << cutlass.Uint32(3))
            rem_g = grp - (g_tile << cutlass.Uint32(3))
            g_cnt = cutlass.select_(rem_g < cutlass.Uint32(8), rem_g, cutlass.Uint32(8))
            kv_shift = cutlass.select_(
                g_cnt == cutlass.Uint32(1),
                cutlass.Uint32(3),
                cutlass.select_(
                    g_cnt == cutlass.Uint32(2),
                    cutlass.Uint32(2),
                    cutlass.select_(g_cnt <= cutlass.Uint32(4), cutlass.Uint32(1), cutlass.Uint32(0)),
                ),
            )
            n_kv_warps = cutlass.Uint32(1) << kv_shift
            active_c = warp < (g_cnt << kv_shift)

            k_ph_sc = (
                _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk)
                if cutlass.const_expr(k_sk == 3)
                else cutlass.Float32(1.0)
            )
            v_ph_sc = (
                _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk)
                if cutlass.const_expr(v_sk == 3)
                else cutlass.Float32(1.0)
            )
            q_sc_eff = scale * k_ph_sc if cutlass.const_expr(k_sk == 3) else scale

            kvl = kvl_raw
            if causal != cutlass.Uint32(0):
                delta = (Tq - cutlass.Uint32(1)) - tq
                kvl = cutlass.select_(kvl > delta, kvl - delta, cutlass.Uint32(0))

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
                if warp < g_cnt:
                    hq_exit = g_base + warp
                    if cutlass.const_expr(use_split):
                        sp_row = ((b * Hq + hq_exit) * Tq + tq) * n_splits + split_idx
                        po_p = (
                            o_ptr
                            + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4)
                            + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                        )
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        row_exit = cutlass.select_(
                            q_is_bthd != cutlass.Uint32(0),
                            (b * Tq + tq) * Hq + hq_exit,
                            (b * Hq + hq_exit) * Tq + tq,
                        )
                        op_p = (
                            o_ptr
                            + cutlass.Uint64(row_exit) * cutlass.Uint64(HD * 2)
                            + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                        )
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_exit) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
            else:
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
                out_row = cutlass.Uint32(0)
                if active_c:
                    hq_p = g_base + (warp >> kv_shift)
                    row_idx_p = cutlass.select_(
                        q_is_bthd != cutlass.Uint32(0),
                        (b * Tq + tq) * Hq + hq_p,
                        (b * Hq + hq_p) * Tq + tq,
                    )
                    if cutlass.const_expr(use_split):
                        out_row = ((b * Hq + hq_p) * Tq + tq) * n_splits + split_idx
                    else:
                        out_row = row_idx_p
                    qp = (
                        q_ptr
                        + cutlass.Uint64(row_idx_p) * cutlass.Uint64(HD * 2)
                        + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                    )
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

                t_start_w = (warp & (n_kv_warps - cutlass.Uint32(1))) << cutlass.Uint32(2)
                t_step_w = n_kv_warps << cutlass.Uint32(2)
                b_mb = b * max_blocks
                blk_idx = blk_start
                while blk_idx < blk_end:
                    pblk_s = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + blk_idx) << cutlass.Uint64(2)))
                    valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                    rem_toks = kvl - (blk_idx << bshift)
                    tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                    t_base = cutlass.Uint32(0)
                    while t_base < tok_end:
                        rem_tile = tok_end - t_base
                        t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(32), rem_tile, cutlass.Uint32(32))
                        if valid_blk:
                            _load_kv_tile_to_smem_32(
                                kc_ptr,
                                vc_ptr,
                                ks_ptr,
                                vs_ptr,
                                smem_base,
                                cutlass.Uint32(pblk_s),
                                t_base,
                                t_cnt,
                                hkv,
                                Hkv,
                                bshift,
                                warp,
                                lane,
                            )
                        cute.arch.barrier()

                        if valid_blk & active_c:
                            a0, a1, a2, a3, mw, lw = _attend_smem_tile_4tok(
                                smem_base,
                                t_cnt,
                                t_start_w,
                                t_step_w,
                                lane,
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                mw,
                                lw,
                                k_ph_sc,
                                v_ph_sc,
                                softcap,
                                inv_softcap,
                                False,
                            )
                        cute.arch.barrier()
                        t_base = t_base + cutlass.Uint32(32)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                # Epilogue: reuse dead s_k as FP32 s_acc[8, HD] only when n_kv_warps > 1
                if t_step_w > cutlass.Uint32(4):
                    if active_c:
                        if lane == cutlass.Uint32(0):
                            ext.st_s_f32(smem_base + (warp << cutlass.Uint32(2)), mw, imm_off=smem_aux0_off)
                            ext.st_s_f32(smem_base + (warp << cutlass.Uint32(2)), lw, imm_off=smem_aux1_off)
                        sacc_p = smem_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                        else:
                            op.st_s_v2_f32(sacc_p, a0, a1)
                    cute.arch.barrier()

                    if active_c & (t_start_w == cutlass.Uint32(0)):
                        w_start = warp
                        w_end = w_start + (t_step_w >> cutlass.Uint32(2))
                        mtot = cutlass.Float32(-math.inf)
                        for w_i in cutlass.range(cutlass.Int32(w_start), cutlass.Int32(w_end), unroll=1):
                            w = cutlass.Uint32(w_i)
                            sl_m = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux1_off)
                            if ~(sl_m == cutlass.Float32(0.0)):
                                sm_m = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                                mtot = ao.max_nan_f32(mtot, sm_m)
                        ltot = cutlass.Float32(0.0)
                        a0 = cutlass.Float32(0.0)
                        a1 = cutlass.Float32(0.0)
                        a2 = cutlass.Float32(0.0)
                        a3 = cutlass.Float32(0.0)
                        for w_i in cutlass.range(cutlass.Int32(w_start), cutlass.Int32(w_end), unroll=1):
                            w = cutlass.Uint32(w_i)
                            sl = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux1_off)
                            if ~(sl == cutlass.Float32(0.0)):
                                sm = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                                wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                                ltot = op.fma_rn_f32(sl, wsc, ltot)
                                rp = smem_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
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
                        mw = mtot
                        lw = ltot

                if active_c & (t_start_w == cutlass.Uint32(0)):
                    if cutlass.const_expr(use_split):
                        po_p = (
                            o_ptr
                            + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 4)
                            + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                        )
                        pm_p = lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(3))
                        if lw == cutlass.Float32(0.0):
                            z = cutlass.Float32(0.0)
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, z, z, z, z)
                            else:
                                ext.st_g_v2_f32(po_p, z, z)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                        else:
                            if cutlass.const_expr(v_sk == 3):
                                a0 = a0 * v_ph_sc
                                a1 = a1 * v_ph_sc
                                if cutlass.const_expr(is_d128):
                                    a2 = a2 * v_ph_sc
                                    a3 = a3 * v_ph_sc
                            if cutlass.const_expr(is_d128):
                                ext.st_g_v4_f32(po_p, a0, a1, a2, a3)
                            else:
                                ext.st_g_v2_f32(po_p, a0, a1)
                            if lane == cutlass.Uint32(0):
                                ext.st_g_v2_f32(pm_p, mw, lw)
                    else:
                        op_p = (
                            o_ptr
                            + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 2)
                            + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                        )
                        if lw == cutlass.Float32(0.0):
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                            else:
                                op.st_g_b32(op_p, cutlass.Uint32(0))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                op.st_g_f32(
                                    lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)),
                                    cutlass.Float32(-math.inf),
                                )
                        else:
                            invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                            if cutlass.const_expr(v_sk == 3):
                                invl = invl * v_ph_sc
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(
                                    op_p,
                                    op.pack_bf16x2(a0 * invl, a1 * invl),
                                    op.pack_bf16x2(a2 * invl, a3 * invl),
                                )
                            else:
                                op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)), lse_val)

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
        if cutlass.const_expr(is_d128):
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
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=use_pdl,
            )
        else:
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
        cutlass.Int32(4 if use_mq else 2),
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
    _load_kv_tile_to_smem_32 = _make_load_kv_tile_to_smem_32(HD, k_dc, v_dc, k_sk, v_sk, use_l2)
    _attend_smem_tile_4tok = _make_attend_smem_tile_4tok(HD, k_dc, v_dc, k_sk, v_sk)
    row_bytes = HD * 2
    sv_off = 32 * row_bytes
    smem_aux0_off = 64 * row_bytes + 256
    smem_aux1_off = smem_aux0_off + 32
    smem_u32_words = (smem_aux1_off + 32) // 4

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
        s_buf = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(smem_u32_words), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, by_i, bz_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        by = cutlass.Uint32(by_i)
        split_idx = cutlass.Uint32(bz_i) if cutlass.const_expr(use_split) else cutlass.Uint32(0)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        grp = Hq // Hkv
        smem_base = op.smem_ptr_u32(s_buf.iterator)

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

        block_size = bmask + cutlass.Uint32(1)
        max_slots = num_blocks << bshift
        b_mb = b * max_blocks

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
            q_pairs = grp * Tq
            q_tiles = (q_pairs + cutlass.Uint32(7)) >> cutlass.Uint32(3)
            hkv = by // q_tiles
            q_tile = by - hkv * q_tiles
            q_per_tile = (q_pairs + q_tiles - cutlass.Uint32(1)) // q_tiles
            q_pair = q_tile * q_per_tile + warp
            active_q = (warp < q_per_tile) & (q_pair < q_pairs)
            g_loc_p = cutlass.select_(active_q, q_pair // Tq, cutlass.Uint32(0))
            tq_w_p = cutlass.select_(active_q, q_pair - g_loc_p * Tq, cutlass.Uint32(0))
            hq_p = hkv * grp + g_loc_p
            row_idx_p = cutlass.select_(
                q_is_bthd != cutlass.Uint32(0),
                (b * Tq + tq_w_p) * Hq + hq_p,
                (b * Hq + hq_p) * Tq + tq_w_p,
            )
            if cutlass.const_expr(use_split):
                out_row = ((b * Hq + hq_p) * Tq + tq_w_p) * n_splits + split_idx
            else:
                out_row = row_idx_p
            kv_new_idx = cutlass.select_(
                k_is_bthd != cutlass.Uint32(0),
                (b * Tq + warp) * Hkv + hkv,
                (b * Hkv + hkv) * Tq + warp,
            )
            t_new_end = cutlass.select_(causal != cutlass.Uint32(0), tq_w_p + cutlass.Uint32(1), Tq)
            is_leader = (q_tile == cutlass.Uint32(0)) & (split_idx == cutlass.Uint32(0))
            new_flags = cutlass.select_(is_leader, cutlass.Uint32(1), cutlass.Uint32(0)) | cutlass.select_(
                owns_new, cutlass.Uint32(2), cutlass.Uint32(0)
            )

            k_ph_sc = (
                _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk)
                if cutlass.const_expr(k_sk == 3)
                else cutlass.Float32(1.0)
            )
            v_ph_sc = (
                _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk)
                if cutlass.const_expr(v_sk == 3)
                else cutlass.Float32(1.0)
            )

            # Prologue: warps w < Tq derive slot & validity for new token w into s_valid[8] / s_slot[8]
            tok_ok_p = cutlass.Boolean(False)
            tok_slot_p = cutlass.Uint32(0)
            if (warp < Tq) & kvl_nonneg:
                if slots_ptr != cutlass.Uint64(0):
                    slot_s = op.ld_g_i32(slots_ptr + (cutlass.Uint64(b * Tq + warp) << cutlass.Uint64(2)))
                    if (slot_s >= cutlass.Int32(0)) & (cutlass.Uint32(slot_s) < max_slots):
                        tok_slot_p = cutlass.Uint32(slot_s)
                        tok_ok_p = cutlass.Boolean(True)
                else:
                    pos_s = s_kvl + cutlass.Int32(warp)
                    if pos_s >= cutlass.Int32(0):
                        pos_u = cutlass.Uint32(pos_s)
                        lblk = pos_u >> bshift
                        if lblk < max_blocks:
                            pblk_d = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + lblk) << cutlass.Uint64(2)))
                            if (pblk_d >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_d) < num_blocks):
                                tok_slot_p = (cutlass.Uint32(pblk_d) << bshift) | (pos_u & bmask)
                                tok_ok_p = cutlass.Boolean(True)
            if lane == cutlass.Uint32(0):
                meta_pack = (
                    cutlass.select_(tok_ok_p, cutlass.Uint32(1), cutlass.Uint32(0))
                    | (t_new_end << cutlass.Uint32(1))
                    | (new_flags << cutlass.Uint32(5))
                    | cutlass.select_(active_q, cutlass.Uint32(128), cutlass.Uint32(0))
                    | (Tq << cutlass.Uint32(8))
                )
                ext.st_s_b32(smem_base + (warp << cutlass.Uint32(2)), meta_pack, imm_off=smem_aux0_off)
                ext.st_s_b32(smem_base + (warp << cutlass.Uint32(2)), tok_slot_p, imm_off=smem_aux1_off)
            cute.arch.barrier()

            q_valid = active_q & (
                (
                    ext.ld_s_b32(smem_base + (tq_w_p << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                    & cutlass.Uint32(1)
                )
                != cutlass.Uint32(0)
            )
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
            if q_valid:
                qp = (
                    q_ptr
                    + cutlass.Uint64(row_idx_p) * cutlass.Uint64(HD * 2)
                    + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                )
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

            # Historical KV loop (shared 32-token 2B SMEM + 4-token tile softmax; SLK-BAR-002 clean!)
            blk_idx = blk_start
            while blk_idx < blk_end:
                pblk_s = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + blk_idx) << cutlass.Uint64(2)))
                valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                rem_toks = kvl_hist - (blk_idx << bshift)
                tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                t_base = cutlass.Uint32(0)
                while t_base < tok_end:
                    rem_tile = tok_end - t_base
                    t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(32), rem_tile, cutlass.Uint32(32))
                    if valid_blk:
                        _load_kv_tile_to_smem_32(
                            kc_ptr,
                            vc_ptr,
                            ks_ptr,
                            vs_ptr,
                            smem_base,
                            cutlass.Uint32(pblk_s),
                            t_base,
                            t_cnt,
                            hkv,
                            Hkv,
                            bshift,
                            warp,
                            lane,
                        )
                    cute.arch.barrier()

                    if valid_blk & q_valid:
                        a0, a1, a2, a3, mw, lw = _attend_smem_tile_4tok(
                            smem_base,
                            t_cnt,
                            cutlass.Uint32(0),
                            cutlass.Uint32(4),
                            lane,
                            q0,
                            q1,
                            q2,
                            q3,
                            a0,
                            a1,
                            a2,
                            a3,
                            mw,
                            lw,
                            k_ph_sc,
                            v_ph_sc,
                            softcap,
                            inv_softcap,
                            True,
                        )
                    cute.arch.barrier()
                    t_base = t_base + cutlass.Uint32(32)
                blk_idx = blk_idx + cutlass.Uint32(1)

            # New tokens: unpack per-warp post-loop metadata from s_valid[warp] (0 extra regs across KV loop!)
            meta_w = ext.ld_s_b32(smem_base + (warp << cutlass.Uint32(2)), imm_off=smem_aux0_off)
            tq_post = (meta_w >> cutlass.Uint32(8)) & cutlass.Uint32(15)
            nf_post = (meta_w >> cutlass.Uint32(5)) & cutlass.Uint32(3)
            do_lead_w = (nf_post & cutlass.Uint32(1)) != cutlass.Uint32(0)
            do_own_w = (nf_post & cutlass.Uint32(2)) != cutlass.Uint32(0)
            tok_ok_w = (warp < tq_post) & ((meta_w & cutlass.Uint32(1)) != cutlass.Uint32(0))
            if tok_ok_w & (nf_post != cutlass.Uint32(0)):
                tok_slot_w = ext.ld_s_b32(smem_base + (warp << cutlass.Uint32(2)), imm_off=smem_aux1_off)
                knew_off = (
                    cutlass.Uint64(kv_new_idx) * cutlass.Uint64(HD * 2)
                    + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                )
                kd_off = (
                    cutlass.Uint64(tok_slot_w * Hkv + hkv) * cutlass.Uint64(HD * k_eb)
                    + cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
                )
                vd_off = (
                    cutlass.Uint64(tok_slot_w * Hkv + hkv) * cutlass.Uint64(HD * v_eb)
                    + cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
                )
                sw_off = smem_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                z = cutlass.Float32(0.0)
                if cutlass.const_expr(is_d128):
                    knpk0, knpk1 = op.ld_g_v2_b32(knew_ptr + knew_off)
                    kn0, kn1 = op.unpack_bf16x2(knpk0)
                    kn2, kn3 = op.unpack_bf16x2(knpk1)
                    dk0, dk1, dk2, dk3 = _qd_k(
                        kn0, kn1, kn2, kn3, kc_ptr + kd_off, ks_ptr, tok_slot_w, hkv, Hkv, lane, do_lead_w, do_own_w
                    )
                    if do_own_w:
                        op.st_s_v4_f32(sw_off, dk0, dk1, dk2, dk3)
                    vnpk0, vnpk1 = op.ld_g_v2_b32(vnew_ptr + knew_off)
                    vn0, vn1 = op.unpack_bf16x2(vnpk0)
                    vn2, vn3 = op.unpack_bf16x2(vnpk1)
                    dv0, dv1, dv2, dv3 = _qd_v(
                        vn0, vn1, vn2, vn3, vc_ptr + vd_off, vs_ptr, tok_slot_w, hkv, Hkv, lane, do_lead_w, do_own_w
                    )
                    if do_own_w:
                        op.st_s_v4_f32(sw_off + cutlass.Uint32(sv_off), dv0, dv1, dv2, dv3)
                else:
                    kn0, kn1 = op.unpack_bf16x2(op.ld_g_b32(knew_ptr + knew_off))
                    dk0, dk1, _dk2, _dk3 = _qd_k(
                        kn0, kn1, z, z, kc_ptr + kd_off, ks_ptr, tok_slot_w, hkv, Hkv, lane, do_lead_w, do_own_w
                    )
                    if do_own_w:
                        op.st_s_v2_f32(sw_off, dk0, dk1)
                    vn0, vn1 = op.unpack_bf16x2(op.ld_g_b32(vnew_ptr + knew_off))
                    dv0, dv1, _dv2, _dv3 = _qd_v(
                        vn0, vn1, z, z, vc_ptr + vd_off, vs_ptr, tok_slot_w, hkv, Hkv, lane, do_lead_w, do_own_w
                    )
                    if do_own_w:
                        op.st_s_v2_f32(sw_off + cutlass.Uint32(sv_off), dv0, dv1)
            cute.arch.barrier()

            if do_own_w & q_valid:
                t_new_end_post = (meta_w >> cutlass.Uint32(1)) & cutlass.Uint32(15)
                for t_loc_i in cutlass.range(cutlass.Int32(0), cutlass.Int32(t_new_end_post), unroll=1):
                    t_loc = cutlass.Uint32(t_loc_i)
                    if (
                        (
                            ext.ld_s_b32(smem_base + (t_loc << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                            & cutlass.Uint32(1)
                        )
                        != cutlass.Uint32(0)
                    ):
                        sr_off = smem_base + t_loc * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            sk0, sk1, sk2, sk3 = op.ld_s_v4_f32(sr_off)
                            sv0, sv1, sv2, sv3 = op.ld_s_v4_f32(sr_off + cutlass.Uint32(sv_off))
                            dot = q0 * sk0
                            dot = op.fma_rn_f32(q1, sk1, dot)
                            dot = op.fma_rn_f32(q2, sk2, dot)
                            dot = op.fma_rn_f32(q3, sk3, dot)
                        else:
                            sk0, sk1 = op.ld_s_v2_f32(sr_off)
                            sv0, sv1 = op.ld_s_v2_f32(sr_off + cutlass.Uint32(sv_off))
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

            if (meta_w & cutlass.Uint32(128)) != cutlass.Uint32(0):
                if cutlass.const_expr(use_split):
                    po_p = (
                        o_ptr
                        + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 4)
                        + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                    )
                    pm_p = lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(3))
                    if (~q_valid) | (lw == cutlass.Float32(0.0)):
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
                    op_p = (
                        o_ptr
                        + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 2)
                        + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                    )
                    if (~q_valid) | (lw == cutlass.Float32(0.0)):
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
                    else:
                        invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(
                                op_p,
                                op.pack_bf16x2(a0 * invl, a1 * invl),
                                op.pack_bf16x2(a2 * invl, a3 * invl),
                            )
                        else:
                            op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                            op.st_g_f32(lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)), lse_val)
        else:
            # Tq == 1: GQA-grouped 32-token SMEM + 4-token tile softmax fused write + decode
            g_tiles = (grp + cutlass.Uint32(7)) >> cutlass.Uint32(3)
            hkv = by // g_tiles
            g_tile = by - hkv * g_tiles
            g_base = hkv * grp + (g_tile << cutlass.Uint32(3))
            rem_g = grp - (g_tile << cutlass.Uint32(3))
            g_cnt = cutlass.select_(rem_g < cutlass.Uint32(8), rem_g, cutlass.Uint32(8))
            kv_shift = cutlass.select_(
                g_cnt == cutlass.Uint32(1),
                cutlass.Uint32(3),
                cutlass.select_(
                    g_cnt == cutlass.Uint32(2),
                    cutlass.Uint32(2),
                    cutlass.select_(g_cnt <= cutlass.Uint32(4), cutlass.Uint32(1), cutlass.Uint32(0)),
                ),
            )
            n_kv_warps = cutlass.Uint32(1) << kv_shift
            active_c = warp < (g_cnt << kv_shift)
            is_leader = (g_tile == cutlass.Uint32(0)) & (split_idx == cutlass.Uint32(0))

            k_ph_sc = (
                _load_scale_val(cutlass, ext, ks_ptr, cutlass.Uint32(0), hkv, Hkv, k_sk)
                if cutlass.const_expr(k_sk == 3)
                else cutlass.Float32(1.0)
            )
            v_ph_sc = (
                _load_scale_val(cutlass, ext, vs_ptr, cutlass.Uint32(0), hkv, Hkv, v_sk)
                if cutlass.const_expr(v_sk == 3)
                else cutlass.Float32(1.0)
            )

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
                        pblk_d = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + lblk) << cutlass.Uint64(2)))
                        if (pblk_d >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_d) < num_blocks):
                            slot_u = (cutlass.Uint32(pblk_d) << bshift) | (cutlass.Uint32(s_kvl) & bmask)
                            slot_ok = cutlass.Boolean(True)

            if ~slot_ok:
                if warp < g_cnt:
                    row_exit = b * Hq + (g_base + warp)
                    if cutlass.const_expr(use_split):
                        sp_row = row_exit * n_splits + split_idx
                        po_p = (
                            o_ptr
                            + cutlass.Uint64(sp_row) * cutlass.Uint64(HD * 4)
                            + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                        )
                        pm_p = lse_ptr + (cutlass.Uint64(sp_row) << cutlass.Uint64(3))
                        z = cutlass.Float32(0.0)
                        if cutlass.const_expr(is_d128):
                            ext.st_g_v4_f32(po_p, z, z, z, z)
                        else:
                            ext.st_g_v2_f32(po_p, z, z)
                        if lane == cutlass.Uint32(0):
                            ext.st_g_v2_f32(pm_p, cutlass.Float32(-math.inf), z)
                    else:
                        op_p = (
                            o_ptr
                            + cutlass.Uint64(row_exit) * cutlass.Uint64(HD * 2)
                            + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                        )
                        if cutlass.const_expr(is_d128):
                            op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                        else:
                            op.st_g_b32(op_p, cutlass.Uint32(0))
                        if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                            op.st_g_f32(
                                lse_ptr + (cutlass.Uint64(row_exit) << cutlass.Uint64(2)),
                                cutlass.Float32(-math.inf),
                            )
            else:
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
                new_flags = cutlass.select_(is_leader, cutlass.Uint32(1), cutlass.Uint32(0)) | cutlass.select_(
                    owns_new, cutlass.Uint32(2), cutlass.Uint32(0)
                )
                out_row = cutlass.Uint32(0)
                if active_c:
                    row_idx_p = b * Hq + (g_base + (warp >> kv_shift))
                    if cutlass.const_expr(use_split):
                        out_row = row_idx_p * n_splits + split_idx
                    else:
                        out_row = row_idx_p
                    qp = (
                        q_ptr
                        + cutlass.Uint64(row_idx_p) * cutlass.Uint64(HD * 2)
                        + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                    )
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

                # Historical KV loop (shared 32-token 2B SMEM + 4-token tile softmax; SLK-BAR-002 clean!)
                t_start_w = (warp & (n_kv_warps - cutlass.Uint32(1))) << cutlass.Uint32(2)
                t_step_w = n_kv_warps << cutlass.Uint32(2)
                blk_idx = blk_start
                while blk_idx < blk_end:
                    pblk_s = op.ld_g_i32(pt_ptr + (cutlass.Uint64(b_mb + blk_idx) << cutlass.Uint64(2)))
                    valid_blk = (pblk_s >= cutlass.Int32(0)) & (cutlass.Uint32(pblk_s) < num_blocks)
                    rem_toks = kvl_hist - (blk_idx << bshift)
                    tok_end = cutlass.select_(rem_toks < block_size, rem_toks, block_size)
                    t_base = cutlass.Uint32(0)
                    while t_base < tok_end:
                        rem_tile = tok_end - t_base
                        t_cnt = cutlass.select_(rem_tile < cutlass.Uint32(32), rem_tile, cutlass.Uint32(32))
                        if valid_blk:
                            _load_kv_tile_to_smem_32(
                                kc_ptr,
                                vc_ptr,
                                ks_ptr,
                                vs_ptr,
                                smem_base,
                                cutlass.Uint32(pblk_s),
                                t_base,
                                t_cnt,
                                hkv,
                                Hkv,
                                bshift,
                                warp,
                                lane,
                            )
                        cute.arch.barrier()

                        if valid_blk & active_c:
                            a0, a1, a2, a3, mw, lw = _attend_smem_tile_4tok(
                                smem_base,
                                t_cnt,
                                t_start_w,
                                t_step_w,
                                lane,
                                q0,
                                q1,
                                q2,
                                q3,
                                a0,
                                a1,
                                a2,
                                a3,
                                mw,
                                lw,
                                k_ph_sc,
                                v_ph_sc,
                                softcap,
                                inv_softcap,
                                True,
                            )
                        cute.arch.barrier()
                        t_base = t_base + cutlass.Uint32(32)
                    blk_idx = blk_idx + cutlass.Uint32(1)

                # Warp 0 writes new token (if leader) and stages exact FP32 dequantized K/V into s_k[0]/s_v[0]
                do_lead_w = (new_flags & cutlass.Uint32(1)) != cutlass.Uint32(0)
                do_own_w = (new_flags & cutlass.Uint32(2)) != cutlass.Uint32(0)
                if (warp == cutlass.Uint32(0)) & (new_flags != cutlass.Uint32(0)):
                    knew_off = (
                        cutlass.Uint64(b * Hkv + hkv) * cutlass.Uint64(HD * 2)
                        + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                    )
                    kd_off = (
                        cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * k_eb)
                        + cutlass.Uint64(lane << cutlass.Uint32(k_lshift))
                    )
                    vd_off = (
                        cutlass.Uint64(slot_u * Hkv + hkv) * cutlass.Uint64(HD * v_eb)
                        + cutlass.Uint64(lane << cutlass.Uint32(v_lshift))
                    )
                    sw_off = smem_base + (lane << cutlass.Uint32(lane_f32_shift))
                    z = cutlass.Float32(0.0)
                    if cutlass.const_expr(is_d128):
                        knpk0, knpk1 = op.ld_g_v2_b32(knew_ptr + knew_off)
                        kn0, kn1 = op.unpack_bf16x2(knpk0)
                        kn2, kn3 = op.unpack_bf16x2(knpk1)
                        dk0, dk1, dk2, dk3 = _qd_k(
                            kn0, kn1, kn2, kn3, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, do_lead_w, do_own_w
                        )
                        if do_own_w:
                            op.st_s_v4_f32(sw_off, dk0, dk1, dk2, dk3)
                        vnpk0, vnpk1 = op.ld_g_v2_b32(vnew_ptr + knew_off)
                        vn0, vn1 = op.unpack_bf16x2(vnpk0)
                        vn2, vn3 = op.unpack_bf16x2(vnpk1)
                        dv0, dv1, dv2, dv3 = _qd_v(
                            vn0, vn1, vn2, vn3, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, do_lead_w, do_own_w
                        )
                        if do_own_w:
                            op.st_s_v4_f32(sw_off + cutlass.Uint32(sv_off), dv0, dv1, dv2, dv3)
                    else:
                        kn0, kn1 = op.unpack_bf16x2(op.ld_g_b32(knew_ptr + knew_off))
                        dk0, dk1, _dk2, _dk3 = _qd_k(
                            kn0, kn1, z, z, kc_ptr + kd_off, ks_ptr, slot_u, hkv, Hkv, lane, do_lead_w, do_own_w
                        )
                        if do_own_w:
                            op.st_s_v2_f32(sw_off, dk0, dk1)
                        vn0, vn1 = op.unpack_bf16x2(op.ld_g_b32(vnew_ptr + knew_off))
                        dv0, dv1, _dv2, _dv3 = _qd_v(
                            vn0, vn1, z, z, vc_ptr + vd_off, vs_ptr, slot_u, hkv, Hkv, lane, do_lead_w, do_own_w
                        )
                        if do_own_w:
                            op.st_s_v2_f32(sw_off + cutlass.Uint32(sv_off), dv0, dv1)
                cute.arch.barrier()

                # All g_cnt head-leader warps fold the 1 new token in parallel
                if do_own_w & active_c & (t_start_w == cutlass.Uint32(0)):
                    sr_off = smem_base + (lane << cutlass.Uint32(lane_f32_shift))
                    if cutlass.const_expr(is_d128):
                        sk0, sk1, sk2, sk3 = op.ld_s_v4_f32(sr_off)
                        sv0, sv1, sv2, sv3 = op.ld_s_v4_f32(sr_off + cutlass.Uint32(sv_off))
                        dot = q0 * sk0
                        dot = op.fma_rn_f32(q1, sk1, dot)
                        dot = op.fma_rn_f32(q2, sk2, dot)
                        dot = op.fma_rn_f32(q3, sk3, dot)
                    else:
                        sk0, sk1 = op.ld_s_v2_f32(sr_off)
                        sv0, sv1 = op.ld_s_v2_f32(sr_off + cutlass.Uint32(sv_off))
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

                # Parallel epilogue reduction (0 extra barriers when n_kv_warps == 1!)
                if t_step_w > cutlass.Uint32(4):
                    cute.arch.barrier()
                    if active_c:
                        if lane == cutlass.Uint32(0):
                            ext.st_s_f32(smem_base + (warp << cutlass.Uint32(2)), mw, imm_off=smem_aux0_off)
                            ext.st_s_f32(smem_base + (warp << cutlass.Uint32(2)), lw, imm_off=smem_aux1_off)
                        sacc_p = smem_base + warp * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                        if cutlass.const_expr(is_d128):
                            op.st_s_v4_f32(sacc_p, a0, a1, a2, a3)
                        else:
                            op.st_s_v2_f32(sacc_p, a0, a1)
                    cute.arch.barrier()

                    if active_c & (t_start_w == cutlass.Uint32(0)):
                        w_start = warp
                        w_end = w_start + (t_step_w >> cutlass.Uint32(2))
                        mtot = cutlass.Float32(-math.inf)
                        for w_i in cutlass.range(cutlass.Int32(w_start), cutlass.Int32(w_end), unroll=1):
                            w = cutlass.Uint32(w_i)
                            sl_m = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux1_off)
                            if ~(sl_m == cutlass.Float32(0.0)):
                                sm_m = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                                mtot = ao.max_nan_f32(mtot, sm_m)
                        ltot = cutlass.Float32(0.0)
                        a0 = cutlass.Float32(0.0)
                        a1 = cutlass.Float32(0.0)
                        a2 = cutlass.Float32(0.0)
                        a3 = cutlass.Float32(0.0)
                        for w_i in cutlass.range(cutlass.Int32(w_start), cutlass.Int32(w_end), unroll=1):
                            w = cutlass.Uint32(w_i)
                            sl = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux1_off)
                            if ~(sl == cutlass.Float32(0.0)):
                                sm = ext.ld_s_f32(smem_base + (w << cutlass.Uint32(2)), imm_off=smem_aux0_off)
                                wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                                ltot = op.fma_rn_f32(sl, wsc, ltot)
                                rp = smem_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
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
                        mw = mtot
                        lw = ltot

                if active_c & (t_start_w == cutlass.Uint32(0)):
                    if cutlass.const_expr(use_split):
                        po_p = (
                            o_ptr
                            + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 4)
                            + cutlass.Uint64(lane << cutlass.Uint32(lane_f32_shift))
                        )
                        pm_p = lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(3))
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
                        op_p = (
                            o_ptr
                            + cutlass.Uint64(out_row) * cutlass.Uint64(HD * 2)
                            + cutlass.Uint64(lane << cutlass.Uint32(q_lshift))
                        )
                        if lw == cutlass.Float32(0.0):
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(op_p, cutlass.Uint32(0), cutlass.Uint32(0))
                            else:
                                op.st_g_b32(op_p, cutlass.Uint32(0))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                op.st_g_f32(
                                    lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)),
                                    cutlass.Float32(-math.inf),
                                )
                        else:
                            invl = op.div_rn_f32(cutlass.Float32(1.0), lw)
                            if cutlass.const_expr(is_d128):
                                op.st_g_v2_b32(
                                    op_p,
                                    op.pack_bf16x2(a0 * invl, a1 * invl),
                                    op.pack_bf16x2(a2 * invl, a3 * invl),
                                )
                            else:
                                op.st_g_b32(op_p, op.pack_bf16x2(a0 * invl, a1 * invl))
                            if (lane == cutlass.Uint32(0)) & (lse_ptr != cutlass.Uint64(0)):
                                lse_val = op.fma_rn_f32(op.lg2_ftz_f32(lw), cutlass.Float32(ln2), mw)
                                op.st_g_f32(lse_ptr + (cutlass.Uint64(out_row) << cutlass.Uint64(2)), lse_val)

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
        if cutlass.const_expr(is_d128):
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
                preferred_smem_carveout=100,
                stream=stream,
                use_pdl=use_pdl,
            )
        else:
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
        cutlass.Int32(4 if use_mq else 2),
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
