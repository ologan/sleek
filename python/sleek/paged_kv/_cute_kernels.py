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
    ns.max_f32 = max_f32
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

                                mnew = op.max_f32(mw, score)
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
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1, lv2, lv3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                            a2 = op.fma_rn_f32(lv2, wsc, a2)
                            a3 = op.fma_rn_f32(lv3, wsc, a3)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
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

                                mnew = op.max_f32(mw, score)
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
                        mtot = op.max_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if sl > cutlass.Float32(0.0):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1 = op.ld_s_v2_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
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

                                mnew = op.max_f32(mw, score)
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
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1, lv2, lv3 = op.ld_s_v4_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                            a2 = op.fma_rn_f32(lv2, wsc, a2)
                            a3 = op.fma_rn_f32(lv3, wsc, a3)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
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

                                mnew = op.max_f32(mw, score)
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
                        mtot = op.max_f32(mtot, s_m[cutlass.Int32(w)])
                        w = w + cutlass.Uint32(1)

                    ltot = cutlass.Float32(0.0)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    w = cutlass.Uint32(0)
                    while w < actw:
                        sl = s_l[cutlass.Int32(w)]
                        if sl > cutlass.Float32(0.0):
                            sm = s_m[cutlass.Int32(w)]
                            wsc = op.ex2_ftz_f32((sm - mtot) * cutlass.Float32(log2e))
                            ltot = op.fma_rn_f32(sl, wsc, ltot)
                            rp = sacc_base + w * cutlass.Uint32(HD * 4) + (lane << cutlass.Uint32(lane_f32_shift))
                            lv0, lv1 = op.ld_s_v2_f32(rp)
                            a0 = op.fma_rn_f32(lv0, wsc, a0)
                            a1 = op.fma_rn_f32(lv1, wsc, a1)
                        w = w + cutlass.Uint32(1)

                    if ltot <= cutlass.Float32(0.0):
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
    "make_paged_kv_decode_kernel",
    "make_paged_kv_prefill_kernel",
    "make_paged_kv_write_kernel",
    "make_rope_and_write_paged_kv_kernel",
]
