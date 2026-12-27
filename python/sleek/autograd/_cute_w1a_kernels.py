# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (FrontendNext) factories for Wave 1A autograd kernels.

Covers:
  - DDP gradient bucket pack / unpack-scale (``_ddp.py``)
  - Layout kernels: ``gqa_fold_dkv``, ``qkv_split_transpose_{fwd,bwd}``, ``transpose_4d_12`` (``_layout.py``)
  - GELU-tanh fwd / bwd / Row-MX8 (``_gelu.py``)
  - Gated activations (SwiGLU / GeGLU, unpacked & packed) fwd / bwd / Row-MX8 (``_gated_act.py``)
  - RoPE & fused QK-Norm+RoPE fwd / bwd (``_rope.py``)

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0
``FrontendNext`` resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
All ``cutlass`` / ``cuda.bindings`` imports are strictly lazy inside functions.
"""

_OPS_CACHE = None


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute import arch as _arch
    from cutlass.cutlass_dsl import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    # ---- Global memory loads/stores (has_side_effects=True, widths {16, 32, 64}) ----

    @dsl_user_op
    def ld_g_u16(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u16(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Int64(addr), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.b32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_b32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.b32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Int64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, nc: bool = False, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.f32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Int64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_b32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v2.b32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Int64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_f32(addr, *, l2_256b: bool = False, nc: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v2.f32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Int64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, l2_256b: bool = False, l1_na: bool = False, nc: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L1::no_allocate" if l1_na else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Int64(addr),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, l2_256b: bool = False, l1_na: bool = False, nc: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L1::no_allocate" if l1_na else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Int64(addr),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v8_b32(addr, *, l2_256b: bool = True, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v8.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32] * 8,
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v8_f32(addr, *, l2_256b: bool = True, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v8.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32] * 8,
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    # ---- Pure conversions & packed arithmetic (ALL has_side_effects=False!) ----

    @dsl_user_op
    def f32_to_u32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def u32_to_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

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
            "{ .reg .b32 t; cvt.u32.u16 t, {$r0}; shl.b32 t, t, 16; mov.b32 {$w0}, t; }",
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
    def unpack_f16x2(u, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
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
    def unpack_f16_u16(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.f32.f16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_f16_u16(f, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.f16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_u16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, { {$r0}, {$r1} };",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint16(lo), cutlass.Uint16(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def rcp_approx_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "rcp.approx.ftz.f32 {$w0}, {$r0};",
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
    def mul_rn_f32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mul.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_hi_u32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mul.hi.u32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
            has_side_effects=False,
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
    def max_nan_bf16x2(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "max.NaN.bf16x2 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_rp_ue8m0_u32(amax_scaled, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0; cvt.rp.ue8m0x2.f32 h0, {$r0}, {$r0}; cvt.u32.u16 {$w0}, h0; and.b32 {$w0}, {$w0}, 255; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(amax_scaled)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ue8m0_inv_scale_f32(b_sc, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .u32 t0; .reg .pred p_nan; sub.u32 t0, 254, {$r0}; shl.b32 t0, t0, 23; setp.eq.u32 p_nan, {$r0}, 255; selp.b32 t0, 0x7FC00000, t0, p_nan; mov.b32 {$w0}, t0; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(b_sc)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_e4m3x4(f0, f1, f2, f3, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; cvt.rn.satfinite.e4m3x2.f32 h0, {$r1}, {$r0}; cvt.rn.satfinite.e4m3x2.f32 h1, {$r3}, {$r2}; mov.b32 {$w0}, {h0, h1}; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[
                cutlass.Float32(f0),
                cutlass.Float32(f1),
                cutlass.Float32(f2),
                cutlass.Float32(f3),
            ],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def zero_if_eq_zero(val, cond, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.eq.f32 p, {$r1}, 0f00000000; selp.f32 {$w0}, 0f00000000, {$r0}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val), cutlass.Float32(cond)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def selp_ge_zero(cond_x, val_ge, val_lt, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.ge.f32 p, {$r0}, 0f00000000; selp.f32 {$w0}, {$r1}, {$r2}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(cond_x), cutlass.Float32(val_ge), cutlass.Float32(val_lt)],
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

    class _OpsNS:
        pass

    ns = _OpsNS()
    ns.ao = ao
    ns.cute = cute
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_b32 = ld_g_b32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.ld_g_v8_b32 = ld_g_v8_b32
    ns.ld_g_v8_f32 = ld_g_v8_f32
    ns.st_g_v8_b32 = ao.st_global_v8_b32
    ns.st_g_v8_f32 = ao.st_global_v8_f32
    ns.f32_to_u32 = f32_to_u32
    ns.u32_to_f32 = u32_to_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.unpack_f16x2 = unpack_f16x2
    ns.pack_f16x2 = pack_f16x2
    ns.unpack_f16_u16 = unpack_f16_u16
    ns.pack_f16_u16 = pack_f16_u16
    ns.pack_u16x2 = pack_u16x2
    ns.rcp_approx_f32 = rcp_approx_f32
    ns.div_rn_f32 = div_rn_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.mul_rn_f32 = mul_rn_f32
    ns.mul_hi_u32 = mul_hi_u32
    ns.abs_f32 = abs_f32
    ns.max_nan_bf16x2 = max_nan_bf16x2
    ns.cvt_rp_ue8m0_u32 = cvt_rp_ue8m0_u32
    ns.ue8m0_inv_scale_f32 = ue8m0_inv_scale_f32
    ns.pack_e4m3x4 = pack_e4m3x4
    ns.zero_if_eq_zero = zero_if_eq_zero
    ns.selp_ge_zero = selp_ge_zero
    ns.ex2_ftz_f32 = ex2_ftz_f32
    _OPS_CACHE = ns
    return ns


# =============================================================================
# 1. DDP gradient pack / unpack-scale (_ddp.py)
# =============================================================================


def make_ddp_pack_grad_to_f32(dt_grad: str = "float32"):
    """CuTe DSL factory for ``pack_grad_to_f32`` (FP32 / BF16 / FP16 -> FP32)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_f32 = dt_grad == "float32"
    is_bf16 = dt_grad == "bfloat16"
    is_f16 = dt_grad == "float16"
    if not (is_f32 or is_bf16 or is_f16):
        raise ValueError(f"Unsupported dt_grad={dt_grad!r}")

    @cute.kernel
    def _ddp_pack_kern(src_ptr: cutlass.Int64, dst_ptr: cutlass.Int64, numel: cutlass.Int64):
        tid = cutlass.Int64(cute.arch.thread_idx()[0]) + cutlass.Int64(cute.arch.block_idx()[0]) * cutlass.Int64(
            cute.arch.block_dim()[0]
        )
        stride = cutlass.Int64(cute.arch.grid_dim()[0]) * cutlass.Int64(cute.arch.block_dim()[0])
        # Vectorized 4-elem path when both base pointers satisfy alignment
        if cutlass.const_expr(is_f32):
            aligned = ((src_ptr & cutlass.Int64(15)) == cutlass.Int64(0)) and (
                (dst_ptr & cutlass.Int64(15)) == cutlass.Int64(0)
            )
        else:
            aligned = ((src_ptr & cutlass.Int64(7)) == cutlass.Int64(0)) and (
                (dst_ptr & cutlass.Int64(15)) == cutlass.Int64(0)
            )
        if aligned:
            n_vec = numel >> cutlass.Int64(2)
            idx4 = tid
            while idx4 < n_vec:
                off_d = idx4 << cutlass.Int64(4)
                if cutlass.const_expr(is_f32):
                    v0, v1, v2, v3 = op.ld_g_v4_f32(src_ptr + off_d)
                    op.st_g_v4_f32(dst_ptr + off_d, v0, v1, v2, v3)
                else:
                    off_s = idx4 << cutlass.Int64(3)
                    u0, u1 = op.ld_g_v2_b32(src_ptr + off_s)
                    if cutlass.const_expr(is_bf16):
                        f0, f1 = op.unpack_bf16x2(u0)
                        f2, f3 = op.unpack_bf16x2(u1)
                    else:
                        f0, f1 = op.unpack_f16x2(u0)
                        f2, f3 = op.unpack_f16x2(u1)
                    op.st_g_v4_f32(dst_ptr + off_d, f0, f1, f2, f3)
                idx4 = idx4 + stride
            base_tail = n_vec << cutlass.Int64(2)
            rem = numel - base_tail
            if tid < rem:
                tail_i = base_tail + tid
                off_d = tail_i << cutlass.Int64(2)
                if cutlass.const_expr(is_f32):
                    op.st_g_f32(dst_ptr + off_d, op.ld_g_f32(src_ptr + off_d))
                elif cutlass.const_expr(is_bf16):
                    h = op.ld_g_u16(src_ptr + (tail_i << cutlass.Int64(1)))
                    op.st_g_f32(dst_ptr + off_d, op.unpack_bf16_u16(h))
                else:
                    h = op.ld_g_u16(src_ptr + (tail_i << cutlass.Int64(1)))
                    op.st_g_f32(dst_ptr + off_d, op.unpack_f16_u16(h))
        else:
            idx = tid
            while idx < numel:
                off_d = idx << cutlass.Int64(2)
                if cutlass.const_expr(is_f32):
                    op.st_g_f32(dst_ptr + off_d, op.ld_g_f32(src_ptr + off_d))
                elif cutlass.const_expr(is_bf16):
                    h = op.ld_g_u16(src_ptr + (idx << cutlass.Int64(1)))
                    op.st_g_f32(dst_ptr + off_d, op.unpack_bf16_u16(h))
                else:
                    h = op.ld_g_u16(src_ptr + (idx << cutlass.Int64(1)))
                    op.st_g_f32(dst_ptr + off_d, op.unpack_f16_u16(h))
                idx = idx + stride

    @cute.jit
    def _launch(
        src_ptr: cutlass.Int64,
        dst_ptr: cutlass.Int64,
        numel: cutlass.Int64,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ddp_pack_kern(src_ptr, dst_ptr, numel).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_ddp_unpack_f32_scale_to_grad(dt_grad: str = "float32"):
    """CuTe DSL factory for ``unpack_f32_scale_to_grad`` (FP32 * scale -> FP32 / BF16 / FP16)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_f32 = dt_grad == "float32"
    is_bf16 = dt_grad == "bfloat16"
    is_f16 = dt_grad == "float16"
    if not (is_f32 or is_bf16 or is_f16):
        raise ValueError(f"Unsupported dt_grad={dt_grad!r}")

    @cute.kernel
    def _ddp_unpack_kern(
        src_ptr: cutlass.Int64,
        dst_ptr: cutlass.Int64,
        numel: cutlass.Int64,
        scale: cutlass.Float32,
    ):
        tid = cutlass.Int64(cute.arch.thread_idx()[0]) + cutlass.Int64(cute.arch.block_idx()[0]) * cutlass.Int64(
            cute.arch.block_dim()[0]
        )
        stride = cutlass.Int64(cute.arch.grid_dim()[0]) * cutlass.Int64(cute.arch.block_dim()[0])
        if cutlass.const_expr(is_f32):
            aligned = ((src_ptr & cutlass.Int64(15)) == cutlass.Int64(0)) and (
                (dst_ptr & cutlass.Int64(15)) == cutlass.Int64(0)
            )
        else:
            aligned = ((src_ptr & cutlass.Int64(15)) == cutlass.Int64(0)) and (
                (dst_ptr & cutlass.Int64(7)) == cutlass.Int64(0)
            )
        if aligned:
            n_vec = numel >> cutlass.Int64(2)
            idx4 = tid
            while idx4 < n_vec:
                off_s = idx4 << cutlass.Int64(4)
                v0, v1, v2, v3 = op.ld_g_v4_f32(src_ptr + off_s)
                p01 = cute.arch.mul_packed_f32x2((v0, v1), (scale, scale))
                p23 = cute.arch.mul_packed_f32x2((v2, v3), (scale, scale))
                if cutlass.const_expr(is_f32):
                    op.st_g_v4_f32(dst_ptr + off_s, p01[0], p01[1], p23[0], p23[1])
                else:
                    off_d = idx4 << cutlass.Int64(3)
                    if cutlass.const_expr(is_bf16):
                        u0 = op.pack_bf16x2(p01[0], p01[1])
                        u1 = op.pack_bf16x2(p23[0], p23[1])
                    else:
                        u0 = op.pack_f16x2(p01[0], p01[1])
                        u1 = op.pack_f16x2(p23[0], p23[1])
                    op.st_g_v2_b32(dst_ptr + off_d, u0, u1)
                idx4 = idx4 + stride
            base_tail = n_vec << cutlass.Int64(2)
            rem = numel - base_tail
            if tid < rem:
                tail_i = base_tail + tid
                v = op.mul_rn_f32(op.ld_g_f32(src_ptr + (tail_i << cutlass.Int64(2))), scale)
                if cutlass.const_expr(is_f32):
                    op.st_g_f32(dst_ptr + (tail_i << cutlass.Int64(2)), v)
                elif cutlass.const_expr(is_bf16):
                    op.st_g_u16(dst_ptr + (tail_i << cutlass.Int64(1)), op.pack_bf16_u16(v))
                else:
                    op.st_g_u16(dst_ptr + (tail_i << cutlass.Int64(1)), op.pack_f16_u16(v))
        else:
            idx = tid
            while idx < numel:
                v = op.mul_rn_f32(op.ld_g_f32(src_ptr + (idx << cutlass.Int64(2))), scale)
                if cutlass.const_expr(is_f32):
                    op.st_g_f32(dst_ptr + (idx << cutlass.Int64(2)), v)
                elif cutlass.const_expr(is_bf16):
                    op.st_g_u16(dst_ptr + (idx << cutlass.Int64(1)), op.pack_bf16_u16(v))
                else:
                    op.st_g_u16(dst_ptr + (idx << cutlass.Int64(1)), op.pack_f16_u16(v))
                idx = idx + stride

    @cute.jit
    def _launch(
        src_ptr: cutlass.Int64,
        dst_ptr: cutlass.Int64,
        numel: cutlass.Int64,
        scale: cutlass.Float32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ddp_unpack_kern(src_ptr, dst_ptr, numel, scale).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream)

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# 2. Layout kernels (_layout.py)
# =============================================================================


def make_gqa_fold_dkv(pdl: bool = False):
    """CuTe DSL factory for deterministic BF16 GQA dK/dV fold ``[B, H_q, T, D] -> [B, H_kv, T, D]``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()

    @cute.kernel
    def _gqa_fold_kern(
        dk_in: cutlass.Int64,
        dv_in: cutlass.Int64,
        dk_out: cutlass.Int64,
        dv_out: cutlass.Int64,
        td4: cutlass.Uint32,
        gqa_ratio: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid = cutlass.Uint32(cute.arch.thread_idx()[0]) + cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(256)
        if tid < td4:
            bhkv = cutlass.Int64(cute.arch.block_idx()[1])
            head_stride = cutlass.Int64(td4) << cutlass.Int64(3)
            g_cnt = cutlass.Int64(gqa_ratio)
            elem_off = cutlass.Int64(tid) << cutlass.Int64(3)
            out_off = bhkv * head_stride + elem_off
            in_base = bhkv * g_cnt * head_stride + elem_off

            k0 = cutlass.Float32(0.0)
            k1 = cutlass.Float32(0.0)
            k2 = cutlass.Float32(0.0)
            k3 = cutlass.Float32(0.0)
            v0 = cutlass.Float32(0.0)
            v1 = cutlass.Float32(0.0)
            v2 = cutlass.Float32(0.0)
            v3 = cutlass.Float32(0.0)

            g = cutlass.Uint32(0)
            while g < gqa_ratio:
                off = in_base + cutlass.Int64(g) * head_stride
                ku0, ku1 = op.ld_g_v2_b32(dk_in + off)
                vu0, vu1 = op.ld_g_v2_b32(dv_in + off)
                ka0, ka1 = op.unpack_bf16x2(ku0)
                ka2, ka3 = op.unpack_bf16x2(ku1)
                va0, va1 = op.unpack_bf16x2(vu0)
                va2, va3 = op.unpack_bf16x2(vu1)
                k0, k1 = cute.arch.add_packed_f32x2((k0, k1), (ka0, ka1))
                k2, k3 = cute.arch.add_packed_f32x2((k2, k3), (ka2, ka3))
                v0, v1 = cute.arch.add_packed_f32x2((v0, v1), (va0, va1))
                v2, v3 = cute.arch.add_packed_f32x2((v2, v3), (va2, va3))
                g = g + cutlass.Uint32(1)

            op.st_g_v2_b32(dk_out + out_off, op.pack_bf16x2(k0, k1), op.pack_bf16x2(k2, k3))
            op.st_g_v2_b32(dv_out + out_off, op.pack_bf16x2(v0, v1), op.pack_bf16x2(v2, v3))
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dk_in: cutlass.Int64,
        dv_in: cutlass.Int64,
        dk_out: cutlass.Int64,
        dv_out: cutlass.Int64,
        td4: cutlass.Uint32,
        gqa_ratio: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gqa_fold_kern(dk_in, dv_in, dk_out, dv_out, td4, gqa_ratio).launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def _copy_cast_scalar(op, cutlass, src_addr, dst_addr, dt_in: str, dt_out: str):
    """Copy or cast 1 element from ``src_addr`` to ``dst_addr``."""
    if cutlass.const_expr(dt_in == dt_out):
        if cutlass.const_expr(dt_out == "float32"):
            op.st_g_b32(dst_addr, op.ld_g_b32(src_addr))
        else:
            op.st_g_u16(dst_addr, op.ld_g_u16(src_addr))
        return

    if cutlass.const_expr(dt_in == "float32"):
        f = op.ld_g_f32(src_addr)
    elif cutlass.const_expr(dt_in == "bfloat16"):
        f = op.unpack_bf16_u16(op.ld_g_u16(src_addr))
    else:
        f = op.unpack_f16_u16(op.ld_g_u16(src_addr))
    if cutlass.const_expr(dt_out == "float32"):
        op.st_g_f32(dst_addr, f)
    elif cutlass.const_expr(dt_out == "bfloat16"):
        op.st_g_u16(dst_addr, op.pack_bf16_u16(f))
    else:
        op.st_g_u16(dst_addr, op.pack_f16_u16(f))


def _copy_cast_vec4(op, cutlass, src_addr, dst_addr, dt_in: str, dt_out: str, l2_256b: bool):
    """Copy 16B (when ``dt_in == dt_out``) or cast 4 elements (when mixed)."""
    if cutlass.const_expr(dt_in == dt_out):
        u0, u1, u2, u3 = op.ld_g_v4_b32(src_addr, l2_256b=l2_256b)
        op.st_g_v4_b32(dst_addr, u0, u1, u2, u3)
        return

    if cutlass.const_expr(dt_in == "float32"):
        f0, f1, f2, f3 = op.ld_g_v4_f32(src_addr, l2_256b=l2_256b)
        if cutlass.const_expr(dt_out == "bfloat16"):
            op.st_g_v2_b32(dst_addr, op.pack_bf16x2(f0, f1), op.pack_bf16x2(f2, f3))
        else:
            op.st_g_v2_b32(dst_addr, op.pack_f16x2(f0, f1), op.pack_f16x2(f2, f3))
        return

    u0, u1 = op.ld_g_v2_b32(src_addr, l2_256b=l2_256b)
    if cutlass.const_expr(dt_in == "bfloat16"):
        f0, f1 = op.unpack_bf16x2(u0)
        f2, f3 = op.unpack_bf16x2(u1)
    else:
        f0, f1 = op.unpack_f16x2(u0)
        f2, f3 = op.unpack_f16x2(u1)
    if cutlass.const_expr(dt_out == "float32"):
        op.st_g_v4_f32(dst_addr, f0, f1, f2, f3)
    elif cutlass.const_expr(dt_out == "bfloat16"):
        op.st_g_v2_b32(dst_addr, op.pack_bf16x2(f0, f1), op.pack_bf16x2(f2, f3))
    else:
        op.st_g_v2_b32(dst_addr, op.pack_f16x2(f0, f1), op.pack_f16x2(f2, f3))


def _copy_cast_vec8(op, cutlass, src_addr, dst_addr, dt_in: str, dt_out: str):
    """Copy 32B (when ``dt_in == dt_out``) or cast 8 elements (when mixed) via sm_10x 256-bit v8."""
    if cutlass.const_expr(dt_in == dt_out):
        u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(src_addr, l2_256b=True)
        op.st_g_v8_b32(dst_addr, u0, u1, u2, u3, u4, u5, u6, u7)
        return

    if cutlass.const_expr(dt_in == "float32"):
        f0, f1, f2, f3, f4, f5, f6, f7 = op.ld_g_v8_f32(src_addr, l2_256b=True)
        if cutlass.const_expr(dt_out == "bfloat16"):
            op.st_g_v4_b32(
                dst_addr,
                op.pack_bf16x2(f0, f1),
                op.pack_bf16x2(f2, f3),
                op.pack_bf16x2(f4, f5),
                op.pack_bf16x2(f6, f7),
            )
        else:
            op.st_g_v4_b32(
                dst_addr,
                op.pack_f16x2(f0, f1),
                op.pack_f16x2(f2, f3),
                op.pack_f16x2(f4, f5),
                op.pack_f16x2(f6, f7),
            )
        return

    u0, u1, u2, u3 = op.ld_g_v4_b32(src_addr, l2_256b=True)
    if cutlass.const_expr(dt_in == "bfloat16"):
        f0, f1 = op.unpack_bf16x2(u0)
        f2, f3 = op.unpack_bf16x2(u1)
        f4, f5 = op.unpack_bf16x2(u2)
        f6, f7 = op.unpack_bf16x2(u3)
    else:
        f0, f1 = op.unpack_f16x2(u0)
        f2, f3 = op.unpack_f16x2(u1)
        f4, f5 = op.unpack_f16x2(u2)
        f6, f7 = op.unpack_f16x2(u3)
    if cutlass.const_expr(dt_out == "float32"):
        op.st_g_v8_f32(dst_addr, f0, f1, f2, f3, f4, f5, f6, f7)
    elif cutlass.const_expr(dt_out == "bfloat16"):
        op.st_g_v4_b32(
            dst_addr,
            op.pack_bf16x2(f0, f1),
            op.pack_bf16x2(f2, f3),
            op.pack_bf16x2(f4, f5),
            op.pack_bf16x2(f6, f7),
        )
    else:
        op.st_g_v4_b32(
            dst_addr,
            op.pack_f16x2(f0, f1),
            op.pack_f16x2(f2, f3),
            op.pack_f16x2(f4, f5),
            op.pack_f16x2(f6, f7),
        )


def _zero_store_scalar(op, cutlass, dst_addr, dt_out: str):
    if cutlass.const_expr(dt_out == "float32"):
        op.st_g_b32(dst_addr, cutlass.Uint32(0))
    else:
        op.st_g_u16(dst_addr, cutlass.Uint16(0))


def _zero_store_vec4(op, cutlass, dst_addr, dt_in: str, dt_out: str):
    z = cutlass.Uint32(0)
    if cutlass.const_expr(dt_in == dt_out or dt_out == "float32"):
        op.st_g_v4_b32(dst_addr, z, z, z, z)
    else:
        op.st_g_v2_b32(dst_addr, z, z)


def _zero_store_vec8(op, cutlass, dst_addr, dt_in: str, dt_out: str):
    z = cutlass.Uint32(0)
    if cutlass.const_expr(dt_in == dt_out or dt_out == "float32"):
        op.st_g_v8_b32(dst_addr, z, z, z, z, z, z, z, z)
    else:
        op.st_g_v4_b32(dst_addr, z, z, z, z)


def make_qkv_split_transpose_fwd(dt: str = "bfloat16", pdl: bool = True, use_v8: bool = False):
    """CuTe DSL factory for ``qkv_split_transpose_fwd``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    es = 2 if dt == "float32" else 1
    eb = 4 if dt == "float32" else 2

    @cute.kernel
    def _qkv_split_fwd_kern(
        qkv_ptr: cutlass.Int64,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        use_v4: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid_x = cutlass.Uint32(cute.arch.thread_idx()[0])
        tid_y = cutlass.Uint32(cute.arch.thread_idx()[1])
        ntid_x = cutlass.Uint32(cute.arch.block_dim()[0])
        ntid_y = cutlass.Uint32(cute.arch.block_dim()[1])
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])
        cta_y = cutlass.Uint32(cute.arch.block_idx()[1])
        cta_z = cutlass.Uint32(cute.arch.block_idx()[2])
        ncta_y = cutlass.Uint32(cute.arch.grid_dim()[1])
        ncta_z = cutlass.Uint32(cute.arch.grid_dim()[2])

        t_idx = cta_x * ntid_y + tid_y
        if t_idx < t_dim:
            hq_hkv = hq + hkv
            total_h = hq_hkv + hkv
            d_bytes = cutlass.Int64(d_dim) << cutlass.Int64(es)
            d_vec4 = (d_dim << cutlass.Uint32(es)) >> cutlass.Uint32(4)
            d_vec8 = (d_dim << cutlass.Uint32(es)) >> cutlass.Uint32(5)
            b_idx = cta_z
            while b_idx < b_dim:
                h_all = cta_y
                while h_all < total_h:
                    dst_base = v_ptr
                    h_loc = h_all - hq_hkv
                    h_cnt = hkv
                    if h_all < hq:
                        dst_base = q_ptr
                        h_loc = h_all
                        h_cnt = hq
                    elif h_all < hq_hkv:
                        dst_base = k_ptr
                        h_loc = h_all - hq
                        h_cnt = hkv
                    src_row = ((cutlass.Int64(b_idx) * cutlass.Int64(t_dim) + cutlass.Int64(t_idx)) * cutlass.Int64(total_h)) + cutlass.Int64(h_all)
                    dst_row = ((cutlass.Int64(b_idx) * cutlass.Int64(h_cnt) + cutlass.Int64(h_loc)) * cutlass.Int64(t_dim)) + cutlass.Int64(t_idx)
                    src_ptr = qkv_ptr + src_row * d_bytes
                    dst_ptr = dst_base + dst_row * d_bytes

                    k = tid_x
                    if cutlass.const_expr(use_v8):
                        if use_v4 == cutlass.Uint32(2):
                            while k < d_vec8:
                                off = cutlass.Int64(k) << cutlass.Int64(5)
                                u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(src_ptr + off, l2_256b=True)
                                op.st_g_v8_b32(dst_ptr + off, u0, u1, u2, u3, u4, u5, u6, u7)
                                k = k + ntid_x
                        elif use_v4 != cutlass.Uint32(0):
                            while k < d_vec4:
                                off = cutlass.Int64(k) << cutlass.Int64(4)
                                u0, u1, u2, u3 = op.ld_g_v4_b32(src_ptr + off, l2_256b=True)
                                op.st_g_v4_b32(dst_ptr + off, u0, u1, u2, u3)
                                k = k + ntid_x
                        else:
                            while k < d_dim:
                                off = cutlass.Int64(k) * cutlass.Int64(eb)
                                if cutlass.const_expr(dt == "float32"):
                                    op.st_g_b32(dst_ptr + off, op.ld_g_b32(src_ptr + off))
                                else:
                                    op.st_g_u16(dst_ptr + off, op.ld_g_u16(src_ptr + off))
                                k = k + ntid_x
                    else:
                        if use_v4 != cutlass.Uint32(0):
                            while k < d_vec4:
                                off = cutlass.Int64(k) << cutlass.Int64(4)
                                u0, u1, u2, u3 = op.ld_g_v4_b32(src_ptr + off, l2_256b=False)
                                op.st_g_v4_b32(dst_ptr + off, u0, u1, u2, u3)
                                k = k + ntid_x
                        else:
                            while k < d_dim:
                                off = cutlass.Int64(k) * cutlass.Int64(eb)
                                if cutlass.const_expr(dt == "float32"):
                                    op.st_g_b32(dst_ptr + off, op.ld_g_b32(src_ptr + off))
                                else:
                                    op.st_g_u16(dst_ptr + off, op.ld_g_u16(src_ptr + off))
                                k = k + ntid_x
                    h_all = h_all + ncta_y
                b_idx = b_idx + ncta_z
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        qkv_ptr: cutlass.Int64,
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        use_v4: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        gz: cutlass.Int32,
        bx: cutlass.Int32,
        by: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _qkv_split_fwd_kern(qkv_ptr, q_ptr, k_ptr, v_ptr, b_dim, t_dim, hq, hkv, d_dim, use_v4).launch(
            grid=(gx, gy, gz),
            block=(bx, by, 1),
            stream=stream,
            use_pdl=pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(16),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_qkv_split_transpose_bwd(
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    pdl: bool = True,
    use_v8: bool = False,
):
    """CuTe DSL factory for ``qkv_split_transpose_bwd`` (nullable dQ/dK/dV + mixed dtype cast)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_es = 2 if dt_in == "float32" else 1
    out_es = 2 if dt_out == "float32" else 1
    in_eb = 4 if dt_in == "float32" else 2
    out_eb = 4 if dt_out == "float32" else 2
    same_dt = dt_in == dt_out
    v4_in_b = 16 if same_dt else (4 * in_eb)
    v4_out_b = 16 if same_dt else (4 * out_eb)
    v8_in_b = 32 if same_dt else (8 * in_eb)
    v8_out_b = 32 if same_dt else (8 * out_eb)

    @cute.kernel
    def _qkv_split_bwd_kern(
        dq_ptr: cutlass.Int64,
        dk_ptr: cutlass.Int64,
        dv_ptr: cutlass.Int64,
        dqkv_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        use_v4: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid_x = cutlass.Uint32(cute.arch.thread_idx()[0])
        tid_y = cutlass.Uint32(cute.arch.thread_idx()[1])
        ntid_x = cutlass.Uint32(cute.arch.block_dim()[0])
        ntid_y = cutlass.Uint32(cute.arch.block_dim()[1])
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])
        cta_y = cutlass.Uint32(cute.arch.block_idx()[1])
        cta_z = cutlass.Uint32(cute.arch.block_idx()[2])
        ncta_y = cutlass.Uint32(cute.arch.grid_dim()[1])
        ncta_z = cutlass.Uint32(cute.arch.grid_dim()[2])

        t_idx = cta_x * ntid_y + tid_y
        if t_idx < t_dim:
            hq_hkv = hq + hkv
            total_h = hq_hkv + hkv
            d_in_b = cutlass.Int64(d_dim) << cutlass.Int64(in_es)
            d_out_b = cutlass.Int64(d_dim) << cutlass.Int64(out_es)
            if cutlass.const_expr(same_dt):
                d_vec4 = (d_dim << cutlass.Uint32(out_es)) >> cutlass.Uint32(4)
                d_vec8 = (d_dim << cutlass.Uint32(out_es)) >> cutlass.Uint32(5)
            else:
                d_vec4 = d_dim >> cutlass.Uint32(2)
                d_vec8 = d_dim >> cutlass.Uint32(3)

            b_idx = cta_z
            while b_idx < b_dim:
                h_all = cta_y
                while h_all < total_h:
                    src_base = dv_ptr
                    h_loc = h_all - hq_hkv
                    h_cnt = hkv
                    if h_all < hq:
                        src_base = dq_ptr
                        h_loc = h_all
                        h_cnt = hq
                    elif h_all < hq_hkv:
                        src_base = dk_ptr
                        h_loc = h_all - hq
                        h_cnt = hkv
                    is_null = src_base == cutlass.Int64(0)
                    dst_row = ((cutlass.Int64(b_idx) * cutlass.Int64(t_dim) + cutlass.Int64(t_idx)) * cutlass.Int64(total_h)) + cutlass.Int64(h_all)
                    src_row = ((cutlass.Int64(b_idx) * cutlass.Int64(h_cnt) + cutlass.Int64(h_loc)) * cutlass.Int64(t_dim)) + cutlass.Int64(t_idx)
                    dst_ptr = dqkv_ptr + dst_row * d_out_b
                    src_ptr = src_base + src_row * d_in_b

                    k = tid_x
                    if is_null:
                        if cutlass.const_expr(use_v8):
                            if use_v4 == cutlass.Uint32(2):
                                while k < d_vec8:
                                    _zero_store_vec8(op, cutlass, dst_ptr + cutlass.Int64(k) * cutlass.Int64(v8_out_b), dt_in, dt_out)
                                    k = k + ntid_x
                            elif use_v4 != cutlass.Uint32(0):
                                while k < d_vec4:
                                    _zero_store_vec4(op, cutlass, dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b), dt_in, dt_out)
                                    k = k + ntid_x
                            else:
                                while k < d_dim:
                                    _zero_store_scalar(op, cutlass, dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb), dt_out)
                                    k = k + ntid_x
                        else:
                            if use_v4 != cutlass.Uint32(0):
                                while k < d_vec4:
                                    _zero_store_vec4(op, cutlass, dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b), dt_in, dt_out)
                                    k = k + ntid_x
                            else:
                                while k < d_dim:
                                    _zero_store_scalar(op, cutlass, dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb), dt_out)
                                    k = k + ntid_x
                    else:
                        if cutlass.const_expr(use_v8):
                            if use_v4 == cutlass.Uint32(2):
                                while k < d_vec8:
                                    p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v8_in_b)
                                    p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v8_out_b)
                                    _copy_cast_vec8(op, cutlass, p0, p1, dt_in, dt_out)
                                    k = k + ntid_x
                            elif use_v4 != cutlass.Uint32(0):
                                while k < d_vec4:
                                    p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v4_in_b)
                                    p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b)
                                    _copy_cast_vec4(op, cutlass, p0, p1, dt_in, dt_out, True)
                                    k = k + ntid_x
                            else:
                                while k < d_dim:
                                    p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(in_eb)
                                    p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb)
                                    _copy_cast_scalar(op, cutlass, p0, p1, dt_in, dt_out)
                                    k = k + ntid_x
                        else:
                            if use_v4 != cutlass.Uint32(0):
                                while k < d_vec4:
                                    p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v4_in_b)
                                    p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b)
                                    _copy_cast_vec4(op, cutlass, p0, p1, dt_in, dt_out, False)
                                    k = k + ntid_x
                            else:
                                while k < d_dim:
                                    p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(in_eb)
                                    p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb)
                                    _copy_cast_scalar(op, cutlass, p0, p1, dt_in, dt_out)
                                    k = k + ntid_x
                    h_all = h_all + ncta_y
                b_idx = b_idx + ncta_z
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dq_ptr: cutlass.Int64,
        dk_ptr: cutlass.Int64,
        dv_ptr: cutlass.Int64,
        dqkv_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        use_v4: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        gz: cutlass.Int32,
        bx: cutlass.Int32,
        by: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _qkv_split_bwd_kern(dq_ptr, dk_ptr, dv_ptr, dqkv_ptr, b_dim, t_dim, hq, hkv, d_dim, use_v4).launch(
            grid=(gx, gy, gz),
            block=(bx, by, 1),
            stream=stream,
            use_pdl=pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(16),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_transpose_4d_12(
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    pdl: bool = True,
    use_v8: bool = False,
):
    """CuTe DSL factory for ``transpose_4d_12`` swapping dims (1, 2) of ``[B, D1, D2, D3]``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_es = 2 if dt_in == "float32" else 1
    out_es = 2 if dt_out == "float32" else 1
    in_eb = 4 if dt_in == "float32" else 2
    out_eb = 4 if dt_out == "float32" else 2
    same_dt = dt_in == dt_out
    v4_in_b = 16 if same_dt else (4 * in_eb)
    v4_out_b = 16 if same_dt else (4 * out_eb)
    v8_in_b = 32 if same_dt else (8 * in_eb)
    v8_out_b = 32 if same_dt else (8 * out_eb)

    @cute.kernel
    def _transpose_4d_12_kern(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        d1: cutlass.Uint32,
        d2: cutlass.Uint32,
        d3: cutlass.Uint32,
        use_v4: cutlass.Uint32,
        tile_d1: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid_x = cutlass.Uint32(cute.arch.thread_idx()[0])
        tid_y = cutlass.Uint32(cute.arch.thread_idx()[1])
        ntid_x = cutlass.Uint32(cute.arch.block_dim()[0])
        ntid_y = cutlass.Uint32(cute.arch.block_dim()[1])
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])
        cta_y = cutlass.Uint32(cute.arch.block_idx()[1])
        cta_z = cutlass.Uint32(cute.arch.block_idx()[2])
        ncta_y = cutlass.Uint32(cute.arch.grid_dim()[1])
        ncta_z = cutlass.Uint32(cute.arch.grid_dim()[2])

        tile_idx = cta_x * ntid_y + tid_y
        tile_lim = d1 if tile_d1 != cutlass.Uint32(0) else d2
        loop_lim = d2 if tile_d1 != cutlass.Uint32(0) else d1
        if tile_idx < tile_lim:
            d3_in_b = cutlass.Int64(d3) << cutlass.Int64(in_es)
            d3_out_b = cutlass.Int64(d3) << cutlass.Int64(out_es)
            if cutlass.const_expr(same_dt):
                d_vec4 = (d3 << cutlass.Uint32(out_es)) >> cutlass.Uint32(4)
                d_vec8 = (d3 << cutlass.Uint32(out_es)) >> cutlass.Uint32(5)
            else:
                d_vec4 = d3 >> cutlass.Uint32(2)
                d_vec8 = d3 >> cutlass.Uint32(3)

            b_idx = cta_z
            while b_idx < b_dim:
                l_idx = cta_y
                while l_idx < loop_lim:
                    i1 = tile_idx if tile_d1 != cutlass.Uint32(0) else l_idx
                    i2 = l_idx if tile_d1 != cutlass.Uint32(0) else tile_idx
                    src_row = ((cutlass.Int64(b_idx) * cutlass.Int64(d1) + cutlass.Int64(i1)) * cutlass.Int64(d2)) + cutlass.Int64(i2)
                    dst_row = ((cutlass.Int64(b_idx) * cutlass.Int64(d2) + cutlass.Int64(i2)) * cutlass.Int64(d1)) + cutlass.Int64(i1)
                    src_ptr = x_ptr + src_row * d3_in_b
                    dst_ptr = y_ptr + dst_row * d3_out_b

                    k = tid_x
                    if cutlass.const_expr(use_v8):
                        if use_v4 == cutlass.Uint32(2):
                            while k < d_vec8:
                                p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v8_in_b)
                                p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v8_out_b)
                                _copy_cast_vec8(op, cutlass, p0, p1, dt_in, dt_out)
                                k = k + ntid_x
                        elif use_v4 != cutlass.Uint32(0):
                            while k < d_vec4:
                                p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v4_in_b)
                                p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b)
                                _copy_cast_vec4(op, cutlass, p0, p1, dt_in, dt_out, True)
                                k = k + ntid_x
                        else:
                            while k < d3:
                                p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(in_eb)
                                p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb)
                                _copy_cast_scalar(op, cutlass, p0, p1, dt_in, dt_out)
                                k = k + ntid_x
                    else:
                        if use_v4 != cutlass.Uint32(0):
                            while k < d_vec4:
                                p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(v4_in_b)
                                p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(v4_out_b)
                                _copy_cast_vec4(op, cutlass, p0, p1, dt_in, dt_out, False)
                                k = k + ntid_x
                        else:
                            while k < d3:
                                p0 = src_ptr + cutlass.Int64(k) * cutlass.Int64(in_eb)
                                p1 = dst_ptr + cutlass.Int64(k) * cutlass.Int64(out_eb)
                                _copy_cast_scalar(op, cutlass, p0, p1, dt_in, dt_out)
                                k = k + ntid_x
                    l_idx = l_idx + ncta_y
                b_idx = b_idx + ncta_z
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        b_dim: cutlass.Uint32,
        d1: cutlass.Uint32,
        d2: cutlass.Uint32,
        d3: cutlass.Uint32,
        use_v4: cutlass.Uint32,
        tile_d1: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        gz: cutlass.Int32,
        bx: cutlass.Int32,
        by: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _transpose_4d_12_kern(x_ptr, y_ptr, b_dim, d1, d2, d3, use_v4, tile_d1).launch(
            grid=(gx, gy, gz),
            block=(bx, by, 1),
            stream=stream,
            use_pdl=pdl,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(16),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# 3. Activation helpers & GELU-tanh (_gelu.py)
# =============================================================================

_GELU_C_F = 0.7978845608028654  # sqrt(2 / pi)
_GELU_CK_F = _GELU_C_F * 0.044715
_GELU_HC_F = 0.5 * _GELU_C_F
_GELU_H3CK_F = 1.5 * _GELU_C_F * 0.044715
_NEG_LOG2_E_F = -1.4426950408889634  # -1 / ln(2)
_RCP_448_F = 1.0 / 448.0


def _ld_act_vec(op, dt: str, vec: int, addr, l2_256b: bool, l1_na: bool = False, nc: bool = False):
    """Load ``vec`` elements as packed ``Uint32`` words (for 16b) or ``Float32`` scalars (for f32)."""
    if dt == "float32":
        if vec == 8:
            return op.ld_g_v8_f32(addr, l2_256b=l2_256b)
        return op.ld_g_v4_f32(addr, l2_256b=l2_256b, l1_na=l1_na, nc=nc)
    n_pk = vec // 2
    if n_pk == 8:
        return op.ld_g_v8_b32(addr, l2_256b=l2_256b)
    if n_pk == 4:
        return op.ld_g_v4_b32(addr, l2_256b=l2_256b, l1_na=l1_na, nc=nc)
    return op.ld_g_v2_b32(addr, l2_256b=l2_256b)


def _st_act_vec(op, dt: str, vec: int, addr, vals):
    """Store ``vec`` elements from packed ``Uint32`` words (16b) or ``Float32`` scalars (f32)."""
    if dt == "float32":
        if vec == 8:
            op.st_g_v8_f32(addr, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7])
        else:
            op.st_g_v4_f32(addr, vals[0], vals[1], vals[2], vals[3])
        return
    n_pk = vec // 2
    if n_pk == 8:
        op.st_g_v8_b32(addr, vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7])
    elif n_pk == 4:
        op.st_g_v4_b32(addr, vals[0], vals[1], vals[2], vals[3])
    else:
        op.st_g_v2_b32(addr, vals[0], vals[1])


def _get_pair_f32(op, dt: str, vec_vals, pair_idx: int):
    if dt == "float32":
        return vec_vals[2 * pair_idx], vec_vals[2 * pair_idx + 1]
    if dt == "bfloat16":
        return op.unpack_bf16x2(vec_vals[pair_idx])
    return op.unpack_f16x2(vec_vals[pair_idx])


def _put_pair_out(op, dt: str, out_list: list, f0, f1):
    if dt == "float32":
        out_list.append(f0)
        out_list.append(f1)
    elif dt == "bfloat16":
        out_list.append(op.pack_bf16x2(f0, f1))
    else:
        out_list.append(op.pack_f16x2(f0, f1))


def _ld_act_scalar(op, dt: str, addr):
    if dt == "float32":
        return op.ld_g_f32(addr)
    if dt == "bfloat16":
        return op.unpack_bf16_u16(op.ld_g_u16(addr))
    return op.unpack_f16_u16(op.ld_g_u16(addr))


def _st_act_scalar(op, dt: str, addr, val):
    if dt == "float32":
        op.st_g_f32(addr, val)
    elif dt == "bfloat16":
        op.st_g_u16(addr, op.pack_bf16_u16(val))
    else:
        op.st_g_u16(addr, op.pack_f16_u16(val))


def _gelu_fwd_pair(op, cutlass, cute, x0, x1):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    half = cutlass.Float32(0.5)
    v2 = cute.arch.mul_packed_f32x2((x0, x1), (x0, x1))
    pin = cute.arch.fma_packed_f32x2(v2, (ck, ck), (c, c))
    pin = cute.arch.mul_packed_f32x2(pin, (x0, x1))
    t0 = op.ao.tanh_approx_f32(pin[0])
    t1 = op.ao.tanh_approx_f32(pin[1])
    pt = cute.arch.fma_packed_f32x2((t0, t1), (half, half), (half, half))
    return cute.arch.mul_packed_f32x2((x0, x1), pt)


def _gelu_fwd_scalar(op, cutlass, x):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    half = cutlass.Float32(0.5)
    v2 = op.mul_rn_f32(x, x)
    inner = op.mul_rn_f32(op.fma_rn_f32(v2, ck, c), x)
    t = op.ao.tanh_approx_f32(inner)
    return op.mul_rn_f32(x, op.fma_rn_f32(t, half, half))


def _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    hc = cutlass.Float32(_GELU_HC_F)
    h3ck = cutlass.Float32(_GELU_H3CK_F)
    half = cutlass.Float32(0.5)
    one = cutlass.Float32(1.0)
    v2 = cute.arch.mul_packed_f32x2((x0, x1), (x0, x1))
    pin = cute.arch.fma_packed_f32x2(v2, (ck, ck), (c, c))
    pin = cute.arch.mul_packed_f32x2(pin, (x0, x1))
    t0 = op.ao.tanh_approx_f32(pin[0])
    t1 = op.ao.tanh_approx_f32(pin[1])
    sech = cute.arch.fma_packed_f32x2((-t0, -t1), (t0, t1), (one, one))
    din = cute.arch.fma_packed_f32x2(v2, (h3ck, h3ck), (hc, hc))
    tmp = cute.arch.mul_packed_f32x2((x0, x1), din)
    tmp0 = op.zero_if_eq_zero(tmp[0], sech[0])
    tmp1 = op.zero_if_eq_zero(tmp[1], sech[1])
    p1 = cute.arch.fma_packed_f32x2((t0, t1), (half, half), (half, half))
    deriv = cute.arch.fma_packed_f32x2((tmp0, tmp1), sech, p1)
    return cute.arch.mul_packed_f32x2((dy0, dy1), deriv)


def _gelu_bwd_scalar(op, cutlass, x, dy):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    hc = cutlass.Float32(_GELU_HC_F)
    h3ck = cutlass.Float32(_GELU_H3CK_F)
    half = cutlass.Float32(0.5)
    one = cutlass.Float32(1.0)
    v2 = op.mul_rn_f32(x, x)
    inner = op.mul_rn_f32(op.fma_rn_f32(v2, ck, c), x)
    t = op.ao.tanh_approx_f32(inner)
    sech2 = op.fma_rn_f32(-t, t, one)
    din = op.fma_rn_f32(v2, h3ck, hc)
    tmp = op.zero_if_eq_zero(op.mul_rn_f32(x, din), sech2)
    p1 = op.fma_rn_f32(t, half, half)
    deriv = op.fma_rn_f32(tmp, sech2, p1)
    return op.mul_rn_f32(dy, deriv)


def _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1):
    nl2e = cutlass.Float32(_NEG_LOG2_E_F)
    one = cutlass.Float32(1.0)
    p1 = cute.arch.mul_packed_f32x2((g0, g1), (nl2e, nl2e))
    e0 = op.ex2_ftz_f32(p1[0])
    e1 = op.ex2_ftz_f32(p1[1])
    d = cute.arch.add_packed_f32x2((e0, e1), (one, one))
    r0 = op.rcp_approx_f32(d[0])
    r1 = op.rcp_approx_f32(d[1])
    silu = cute.arch.mul_packed_f32x2((g0, g1), (r0, r1))
    return cute.arch.mul_packed_f32x2(silu, (u0, u1))


def _swiglu_fwd_scalar(op, cutlass, g, u):
    nl2e = cutlass.Float32(_NEG_LOG2_E_F)
    one = cutlass.Float32(1.0)
    e = op.ex2_ftz_f32(op.mul_rn_f32(g, nl2e))
    inv = op.rcp_approx_f32(e + one)
    return op.mul_rn_f32(op.mul_rn_f32(g, inv), u)


def _swiglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, need_dg: bool, need_du: bool):
    nl2e = cutlass.Float32(_NEG_LOG2_E_F)
    one = cutlass.Float32(1.0)
    ag0 = op.abs_f32(g0)
    ag1 = op.abs_f32(g1)
    pa = cute.arch.mul_packed_f32x2((ag0, ag1), (nl2e, nl2e))
    e0 = op.ex2_ftz_f32(pa[0])
    e1 = op.ex2_ftz_f32(pa[1])
    den = cute.arch.add_packed_f32x2((e0, e1), (one, one))
    inv0 = op.rcp_approx_f32(den[0])
    inv1 = op.rcp_approx_f32(den[1])
    se = cute.arch.mul_packed_f32x2((e0, e1), (inv0, inv1))
    s0 = op.selp_ge_zero(g0, inv0, se[0])
    s1 = op.selp_ge_zero(g1, inv1, se[1])
    dg = None
    du = None
    if need_dg:
        s1ms = cute.arch.mul_packed_f32x2((inv0, inv1), se)
        dsilu = cute.arch.fma_packed_f32x2((g0, g1), s1ms, (s0, s1))
        dyu = cute.arch.mul_packed_f32x2((dy0, dy1), (u0, u1))
        dg = cute.arch.mul_packed_f32x2(dyu, dsilu)
    if need_du:
        silu = cute.arch.mul_packed_f32x2((g0, g1), (s0, s1))
        du = cute.arch.mul_packed_f32x2((dy0, dy1), silu)
    return dg, du


def _swiglu_bwd_scalar(op, cutlass, g, u, dy, need_dg: bool, need_du: bool):
    nl2e = cutlass.Float32(_NEG_LOG2_E_F)
    one = cutlass.Float32(1.0)
    e = op.ex2_ftz_f32(op.mul_rn_f32(op.abs_f32(g), nl2e))
    inv = op.rcp_approx_f32(e + one)
    se = op.mul_rn_f32(e, inv)
    s = op.selp_ge_zero(g, inv, se)
    dg = None
    du = None
    if need_dg:
        dsilu = op.fma_rn_f32(g, op.mul_rn_f32(inv, se), s)
        dg = op.mul_rn_f32(op.mul_rn_f32(dy, u), dsilu)
    if need_du:
        du = op.mul_rn_f32(dy, op.mul_rn_f32(g, s))
    return dg, du


def _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1):
    act = _gelu_fwd_pair(op, cutlass, cute, g0, g1)
    return cute.arch.mul_packed_f32x2(act, (u0, u1))


def _geglu_fwd_scalar(op, cutlass, g, u):
    return op.mul_rn_f32(_gelu_fwd_scalar(op, cutlass, g), u)


def _geglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, need_dg: bool, need_du: bool):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    hc = cutlass.Float32(_GELU_HC_F)
    h3ck = cutlass.Float32(_GELU_H3CK_F)
    half = cutlass.Float32(0.5)
    one = cutlass.Float32(1.0)
    v2 = cute.arch.mul_packed_f32x2((g0, g1), (g0, g1))
    pin = cute.arch.fma_packed_f32x2(v2, (ck, ck), (c, c))
    pin = cute.arch.mul_packed_f32x2(pin, (g0, g1))
    t0 = op.ao.tanh_approx_f32(pin[0])
    t1 = op.ao.tanh_approx_f32(pin[1])
    p1 = cute.arch.fma_packed_f32x2((t0, t1), (half, half), (half, half))
    dg = None
    du = None
    if need_dg:
        sech = cute.arch.fma_packed_f32x2((-t0, -t1), (t0, t1), (one, one))
        din = cute.arch.fma_packed_f32x2(v2, (h3ck, h3ck), (hc, hc))
        tmp = cute.arch.mul_packed_f32x2((g0, g1), din)
        tmp0 = op.zero_if_eq_zero(tmp[0], sech[0])
        tmp1 = op.zero_if_eq_zero(tmp[1], sech[1])
        deriv = cute.arch.fma_packed_f32x2((tmp0, tmp1), sech, p1)
        dyu = cute.arch.mul_packed_f32x2((dy0, dy1), (u0, u1))
        dg = cute.arch.mul_packed_f32x2(dyu, deriv)
    if need_du:
        act = cute.arch.mul_packed_f32x2((g0, g1), p1)
        du = cute.arch.mul_packed_f32x2((dy0, dy1), act)
    return dg, du


def _geglu_bwd_scalar(op, cutlass, g, u, dy, need_dg: bool, need_du: bool):
    c = cutlass.Float32(_GELU_C_F)
    ck = cutlass.Float32(_GELU_CK_F)
    hc = cutlass.Float32(_GELU_HC_F)
    h3ck = cutlass.Float32(_GELU_H3CK_F)
    half = cutlass.Float32(0.5)
    one = cutlass.Float32(1.0)
    v2 = op.mul_rn_f32(g, g)
    inner = op.mul_rn_f32(op.fma_rn_f32(v2, ck, c), g)
    t = op.ao.tanh_approx_f32(inner)
    p1 = op.fma_rn_f32(t, half, half)
    dg = None
    du = None
    if need_dg:
        sech2 = op.fma_rn_f32(-t, t, one)
        din = op.fma_rn_f32(v2, h3ck, hc)
        tmp = op.zero_if_eq_zero(op.mul_rn_f32(g, din), sech2)
        deriv = op.fma_rn_f32(tmp, sech2, p1)
        dg = op.mul_rn_f32(op.mul_rn_f32(dy, u), deriv)
    if need_du:
        du = op.mul_rn_f32(dy, op.mul_rn_f32(g, p1))
    return dg, du


def _mx8_lane_absmax_v4(op, cutlass, u0, u1, u2, u3):
    m = cutlass.Uint32(0x7FFF7FFF)
    a0 = u0 & m
    a1 = u1 & m
    a2 = u2 & m
    a3 = u3 & m
    return op.max_nan_bf16x2(op.max_nan_bf16x2(a0, a1), op.max_nan_bf16x2(a2, a3))


def _mx8_lane_absmax_v8(op, cutlass, u0, u1, u2, u3, u4, u5, u6, u7):
    m0 = _mx8_lane_absmax_v4(op, cutlass, u0, u1, u2, u3)
    m1 = _mx8_lane_absmax_v4(op, cutlass, u4, u5, u6, u7)
    return op.max_nan_bf16x2(m0, m1)


def _mx8_reduce_and_quant_v4(op, cutlass, cute, mp, u0, u1, u2, u3):
    """Convergent 4-lane Row-MX8 scale pack + E4M3 quant + 2-lane gather -> ``(sf_pk, q0, q1, q2, q3)``."""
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


def _mx8_reduce_and_quant_v8(op, cutlass, cute, mp, u0, u1, u2, u3, u4, u5, u6, u7):
    """Convergent 2-lane Row-MX8 scale pack + E4M3 quant + 2-lane gather -> ``(sf_pk, q0..q7)``."""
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


def make_gelu_tanh_fwd(dt_in: str = "bfloat16", dt_out: str = "bfloat16", use_v8: bool = False, pdl: bool = True):
    """CuTe DSL factory for vectorized ``gelu(approximate='tanh')`` forward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    all_16 = dt_in in ("bfloat16", "float16") and dt_out in ("bfloat16", "float16")
    # On sm_120a (use_v8=False) with 16-bit I/O, issue 2x 128-bit v4 loads (16 elems/thr) upfront
    # to halve CTA launch overhead and double per-warp MLP while keeping 0 256-bit SASS ops.
    dual_v4 = (not use_v8) and all_16
    vec = 16 if (all_16 and (use_v8 or dual_v4)) else (8 if (all_16 or use_v8) else 4)
    vec_shift = vec.bit_length() - 1
    in_b = 4 if dt_in == "float32" else 2
    out_b = 4 if dt_out == "float32" else 2
    in_aln = (15 if dual_v4 else ((vec * in_b) - 1))
    out_aln = (15 if dual_v4 else ((vec * out_b) - 1))
    n_pairs = vec // 2

    @cute.kernel
    def _gelu_fwd_kern(x_ptr: cutlass.Int64, y_ptr: cutlass.Int64, numel: cutlass.Uint32):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(dual_v4):
            # Two full-CTA contiguous 256x8 (4096 B) coalesced strips per CTA
            idx0 = ((cta << cutlass.Uint32(9)) + tid) << cutlass.Uint32(3)
            idx1 = idx0 + cutlass.Uint32(2048)
            aligned = ((x_ptr & cutlass.Int64(15)) == cutlass.Int64(0)) and (
                (y_ptr & cutlass.Int64(15)) == cutlass.Int64(0)
            )
            if (idx1 < numel) and ((numel - idx1) >= cutlass.Uint32(8)) and aligned:
                x_a0 = x_ptr + (cutlass.Int64(idx0) << cutlass.Int64(1))
                y_a0 = y_ptr + (cutlass.Int64(idx0) << cutlass.Int64(1))
                xv0 = _ld_act_vec(op, dt_in, 8, x_a0, False, nc=True)
                xv1 = _ld_act_vec(op, dt_in, 8, x_a0 + cutlass.Int64(4096), False, nc=True)
                yv0 = []
                for pi in cutlass.range_constexpr(4):
                    x0, x1 = _get_pair_f32(op, dt_in, xv0, pi)
                    y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                    _put_pair_out(op, dt_out, yv0, y0, y1)
                _st_act_vec(op, dt_out, 8, y_a0, yv0)
                yv1 = []
                for pi in cutlass.range_constexpr(4):
                    x0, x1 = _get_pair_f32(op, dt_in, xv1, pi)
                    y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                    _put_pair_out(op, dt_out, yv1, y0, y1)
                _st_act_vec(op, dt_out, 8, y_a0 + cutlass.Int64(4096), yv1)
            else:
                if idx0 < numel:
                    rem0 = numel - idx0
                    if (rem0 >= cutlass.Uint32(8)) and aligned:
                        xv0 = _ld_act_vec(op, dt_in, 8, x_ptr + (cutlass.Int64(idx0) << cutlass.Int64(1)), False, nc=True)
                        yv0 = []
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = _get_pair_f32(op, dt_in, xv0, pi)
                            y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                            _put_pair_out(op, dt_out, yv0, y0, y1)
                        _st_act_vec(op, dt_out, 8, y_ptr + (cutlass.Int64(idx0) << cutlass.Int64(1)), yv0)
                    else:
                        steps0 = cutlass.Uint32(8) if rem0 >= cutlass.Uint32(8) else rem0
                        for si in cutlass.range(cutlass.Int32(steps0), unroll=1):
                            k = idx0 + cutlass.Uint32(si)
                            xval = _ld_act_scalar(op, dt_in, x_ptr + (cutlass.Int64(k) << cutlass.Int64(1)))
                            yval = _gelu_fwd_scalar(op, cutlass, xval)
                            _st_act_scalar(op, dt_out, y_ptr + (cutlass.Int64(k) << cutlass.Int64(1)), yval)
                if idx1 < numel:
                    rem1 = numel - idx1
                    if (rem1 >= cutlass.Uint32(8)) and aligned:
                        xv1 = _ld_act_vec(op, dt_in, 8, x_ptr + (cutlass.Int64(idx1) << cutlass.Int64(1)), False, nc=True)
                        yv1 = []
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = _get_pair_f32(op, dt_in, xv1, pi)
                            y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                            _put_pair_out(op, dt_out, yv1, y0, y1)
                        _st_act_vec(op, dt_out, 8, y_ptr + (cutlass.Int64(idx1) << cutlass.Int64(1)), yv1)
                    else:
                        steps1 = cutlass.Uint32(8) if rem1 >= cutlass.Uint32(8) else rem1
                        for si in cutlass.range(cutlass.Int32(steps1), unroll=1):
                            k = idx1 + cutlass.Uint32(si)
                            xval = _ld_act_scalar(op, dt_in, x_ptr + (cutlass.Int64(k) << cutlass.Int64(1)))
                            yval = _gelu_fwd_scalar(op, cutlass, xval)
                            _st_act_scalar(op, dt_out, y_ptr + (cutlass.Int64(k) << cutlass.Int64(1)), yval)
        else:
            g = (cta << cutlass.Uint32(8)) + tid
            idx = g << cutlass.Uint32(vec_shift)
            if idx < numel:
                rem = numel - idx
                aligned = ((x_ptr & cutlass.Int64(in_aln)) == cutlass.Int64(0)) and (
                    (y_ptr & cutlass.Int64(out_aln)) == cutlass.Int64(0)
                )
                if (rem >= cutlass.Uint32(vec)) and aligned:
                    xv = _ld_act_vec(op, dt_in, vec, x_ptr + cutlass.Int64(idx) * cutlass.Int64(in_b), use_v8)
                    yv = []
                    for pi in cutlass.range_constexpr(n_pairs):
                        x0, x1 = _get_pair_f32(op, dt_in, xv, pi)
                        y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                        _put_pair_out(op, dt_out, yv, y0, y1)
                    _st_act_vec(op, dt_out, vec, y_ptr + cutlass.Int64(idx) * cutlass.Int64(out_b), yv)
                else:
                    steps = cutlass.Uint32(vec) if rem >= cutlass.Uint32(vec) else rem
                    for si in cutlass.range(cutlass.Int32(steps), unroll=1):
                        k = idx + cutlass.Uint32(si)
                        xval = _ld_act_scalar(op, dt_in, x_ptr + cutlass.Int64(k) * cutlass.Int64(in_b))
                        yval = _gelu_fwd_scalar(op, cutlass, xval)
                        _st_act_scalar(op, dt_out, y_ptr + cutlass.Int64(k) * cutlass.Int64(out_b), yval)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        numel: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gelu_fwd_kern(x_ptr, y_ptr, numel).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl)

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_gelu_tanh_bwd(
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for vectorized ``gelu(approximate='tanh')`` backward (0*inf guarded, LDG-first)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    all_16 = dt_x in ("bfloat16", "float16") and dt_dy in ("bfloat16", "float16") and dt_dx in ("bfloat16", "float16")
    dual_v4 = (not use_v8) and all_16
    vec = 16 if (all_16 and (use_v8 or dual_v4)) else (8 if (all_16 or use_v8) else 4)
    vec_shift = vec.bit_length() - 1
    xb = 4 if dt_x == "float32" else 2
    dyb = 4 if dt_dy == "float32" else 2
    dxb = 4 if dt_dx == "float32" else 2
    x_aln = 15 if dual_v4 else ((vec * xb) - 1)
    dy_aln = 15 if dual_v4 else ((vec * dyb) - 1)
    dx_aln = 15 if dual_v4 else ((vec * dxb) - 1)
    n_pairs = vec // 2

    @cute.kernel
    def _gelu_bwd_kern(x_ptr: cutlass.Int64, dy_ptr: cutlass.Int64, dx_ptr: cutlass.Int64, numel: cutlass.Uint32):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        if cutlass.const_expr(dual_v4):
            # Two full-CTA contiguous 256x8 (4096 B) coalesced strips per CTA
            idx0 = ((cta << cutlass.Uint32(9)) + tid) << cutlass.Uint32(3)
            idx1 = idx0 + cutlass.Uint32(2048)
            aligned = (
                ((x_ptr & cutlass.Int64(15)) == cutlass.Int64(0))
                and ((dy_ptr & cutlass.Int64(15)) == cutlass.Int64(0))
                and ((dx_ptr & cutlass.Int64(15)) == cutlass.Int64(0))
            )
            if (idx1 < numel) and ((numel - idx1) >= cutlass.Uint32(8)) and aligned:
                off0 = cutlass.Int64(idx0) << cutlass.Int64(1)
                x_a0 = x_ptr + off0
                dy_a0 = dy_ptr + off0
                dx_a0 = dx_ptr + off0
                # Issue strip-0 global loads before first MUFU.TANH
                xv0 = _ld_act_vec(op, dt_x, 8, x_a0, False, nc=True)
                dyv0 = _ld_act_vec(op, dt_dy, 8, dy_a0, False, nc=True)
                xv1 = _ld_act_vec(op, dt_x, 8, x_a0 + cutlass.Int64(4096), False, nc=True)
                dyv1 = _ld_act_vec(op, dt_dy, 8, dy_a0 + cutlass.Int64(4096), False, nc=True)
                dxv0 = []
                for pi in cutlass.range_constexpr(4):
                    x0, x1 = _get_pair_f32(op, dt_x, xv0, pi)
                    dy0, dy1 = _get_pair_f32(op, dt_dy, dyv0, pi)
                    dx0, dx1 = _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1)
                    _put_pair_out(op, dt_dx, dxv0, dx0, dx1)
                _st_act_vec(op, dt_dx, 8, dx_a0, dxv0)
                dxv1 = []
                for pi in cutlass.range_constexpr(4):
                    x0, x1 = _get_pair_f32(op, dt_x, xv1, pi)
                    dy0, dy1 = _get_pair_f32(op, dt_dy, dyv1, pi)
                    dx0, dx1 = _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1)
                    _put_pair_out(op, dt_dx, dxv1, dx0, dx1)
                _st_act_vec(op, dt_dx, 8, dx_a0 + cutlass.Int64(4096), dxv1)
            else:
                if idx0 < numel:
                    rem0 = numel - idx0
                    if (rem0 >= cutlass.Uint32(8)) and aligned:
                        off0 = cutlass.Int64(idx0) << cutlass.Int64(1)
                        xv0 = _ld_act_vec(op, dt_x, 8, x_ptr + off0, False, nc=True)
                        dyv0 = _ld_act_vec(op, dt_dy, 8, dy_ptr + off0, False, nc=True)
                        dxv0 = []
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = _get_pair_f32(op, dt_x, xv0, pi)
                            dy0, dy1 = _get_pair_f32(op, dt_dy, dyv0, pi)
                            dx0, dx1 = _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1)
                            _put_pair_out(op, dt_dx, dxv0, dx0, dx1)
                        _st_act_vec(op, dt_dx, 8, dx_ptr + off0, dxv0)
                    else:
                        steps0 = cutlass.Uint32(8) if rem0 >= cutlass.Uint32(8) else rem0
                        for si in cutlass.range(cutlass.Int32(steps0), unroll=1):
                            k = idx0 + cutlass.Uint32(si)
                            offk = cutlass.Int64(k) << cutlass.Int64(1)
                            xval = _ld_act_scalar(op, dt_x, x_ptr + offk)
                            dyval = _ld_act_scalar(op, dt_dy, dy_ptr + offk)
                            dxval = _gelu_bwd_scalar(op, cutlass, xval, dyval)
                            _st_act_scalar(op, dt_dx, dx_ptr + offk, dxval)
                if idx1 < numel:
                    rem1 = numel - idx1
                    if (rem1 >= cutlass.Uint32(8)) and aligned:
                        off1 = cutlass.Int64(idx1) << cutlass.Int64(1)
                        xv1 = _ld_act_vec(op, dt_x, 8, x_ptr + off1, False, nc=True)
                        dyv1 = _ld_act_vec(op, dt_dy, 8, dy_ptr + off1, False, nc=True)
                        dxv1 = []
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = _get_pair_f32(op, dt_x, xv1, pi)
                            dy0, dy1 = _get_pair_f32(op, dt_dy, dyv1, pi)
                            dx0, dx1 = _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1)
                            _put_pair_out(op, dt_dx, dxv1, dx0, dx1)
                        _st_act_vec(op, dt_dx, 8, dx_ptr + off1, dxv1)
                    else:
                        steps1 = cutlass.Uint32(8) if rem1 >= cutlass.Uint32(8) else rem1
                        for si in cutlass.range(cutlass.Int32(steps1), unroll=1):
                            k = idx1 + cutlass.Uint32(si)
                            offk = cutlass.Int64(k) << cutlass.Int64(1)
                            xval = _ld_act_scalar(op, dt_x, x_ptr + offk)
                            dyval = _ld_act_scalar(op, dt_dy, dy_ptr + offk)
                            dxval = _gelu_bwd_scalar(op, cutlass, xval, dyval)
                            _st_act_scalar(op, dt_dx, dx_ptr + offk, dxval)
        else:
            g = (cta << cutlass.Uint32(8)) + tid
            idx = g << cutlass.Uint32(vec_shift)
            if idx < numel:
                rem = numel - idx
                aligned = (
                    ((x_ptr & cutlass.Int64(x_aln)) == cutlass.Int64(0))
                    and ((dy_ptr & cutlass.Int64(dy_aln)) == cutlass.Int64(0))
                    and ((dx_ptr & cutlass.Int64(dx_aln)) == cutlass.Int64(0))
                )
                if (rem >= cutlass.Uint32(vec)) and aligned:
                    # Issue BOTH global vector loads before the first MUFU.TANH
                    xv = _ld_act_vec(op, dt_x, vec, x_ptr + cutlass.Int64(idx) * cutlass.Int64(xb), use_v8)
                    dyv = _ld_act_vec(op, dt_dy, vec, dy_ptr + cutlass.Int64(idx) * cutlass.Int64(dyb), use_v8)
                    dxv = []
                    for pi in cutlass.range_constexpr(n_pairs):
                        x0, x1 = _get_pair_f32(op, dt_x, xv, pi)
                        dy0, dy1 = _get_pair_f32(op, dt_dy, dyv, pi)
                        dx0, dx1 = _gelu_bwd_pair(op, cutlass, cute, x0, x1, dy0, dy1)
                        _put_pair_out(op, dt_dx, dxv, dx0, dx1)
                    _st_act_vec(op, dt_dx, vec, dx_ptr + cutlass.Int64(idx) * cutlass.Int64(dxb), dxv)
                else:
                    steps = cutlass.Uint32(vec) if rem >= cutlass.Uint32(vec) else rem
                    for si in cutlass.range(cutlass.Int32(steps), unroll=1):
                        k = idx + cutlass.Uint32(si)
                        xval = _ld_act_scalar(op, dt_x, x_ptr + cutlass.Int64(k) * cutlass.Int64(xb))
                        dyval = _ld_act_scalar(op, dt_dy, dy_ptr + cutlass.Int64(k) * cutlass.Int64(dyb))
                        dxval = _gelu_bwd_scalar(op, cutlass, xval, dyval)
                        _st_act_scalar(op, dt_dx, dx_ptr + cutlass.Int64(k) * cutlass.Int64(dxb), dxval)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        dy_ptr: cutlass.Int64,
        dx_ptr: cutlass.Int64,
        numel: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gelu_bwd_kern(x_ptr, dy_ptr, dx_ptr, numel).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl, min_blocks_per_mp=5
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_gelu_tanh_fwd_mx8(use_v8: bool = False, pdl: bool = True):
    """Dynamic-``D`` CuTe DSL factory for fused ``gelu_tanh -> BF16 + Row-MX8 (E4M3 + UE8M0 128x4)``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    blks_per_step = 16 if use_v8 else 8
    lanes_per_blk = 2 if use_v8 else 4
    bf16_lane_bytes = 32 if use_v8 else 16
    bf16_step_bytes = 1024 if use_v8 else 512
    qr_lane_bytes = 16 if use_v8 else 8
    qr_step_bytes = 512 if use_v8 else 256

    @cute.kernel
    def _gelu_mx8_kern(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        qr_ptr: cutlass.Int64,
        sr_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        row = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(8) + warp

        n_blocks = d_dim >> cutlass.Uint32(5)
        rk = (n_blocks + cutlass.Uint32(3)) >> cutlass.Uint32(2)
        sr_row_base = (
            sr_ptr
            + cutlass.Int64(row >> cutlass.Uint32(7)) * cutlass.Int64(rk) * cutlass.Int64(512)
            + cutlass.Int64(((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | ((row & cutlass.Uint32(96)) >> cutlass.Uint32(3)))
        )

        if row >= m_dim:
            s = lane
            while s < rk:
                op.st_g_b32(sr_row_base + cutlass.Int64(s) * cutlass.Int64(512), cutlass.Uint32(0))
                s = s + cutlass.Uint32(32)
        else:
            row_bf16 = cutlass.Int64(row) * cutlass.Int64(d_dim) * cutlass.Int64(2) + cutlass.Int64(lane) * cutlass.Int64(bf16_lane_bytes)
            row_qr = qr_ptr + cutlass.Int64(row) * cutlass.Int64(d_dim) + cutlass.Int64(lane) * cutlass.Int64(qr_lane_bytes)
            n_full = n_blocks // cutlass.Uint32(blks_per_step)
            n_rem = n_blocks - n_full * cutlass.Uint32(blks_per_step)

            step = cutlass.Uint32(0)
            while step < n_full:
                p_bf16 = row_bf16 + cutlass.Int64(step) * cutlass.Int64(bf16_step_bytes)
                if cutlass.const_expr(use_v8):
                    xs = op.ld_g_v8_b32(x_ptr + p_bf16, l2_256b=True)
                    ys = []
                    for pi in cutlass.range_constexpr(8):
                        x0, x1 = op.unpack_bf16x2(xs[pi])
                        y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                        ys.append(op.pack_bf16x2(y0, y1))
                    op.st_g_v8_b32(y_ptr + p_bf16, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7])
                    mp = _mx8_lane_absmax_v8(op, cutlass, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7])
                    sf_pk, q0, q1, q2, q3, q4, q5, q6, q7 = _mx8_reduce_and_quant_v8(
                        op, cutlass, cute, mp, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7]
                    )
                    if (lane & cutlass.Uint32(7)) == cutlass.Uint32(0):
                        sf_idx = (step << cutlass.Uint32(2)) + (lane >> cutlass.Uint32(3))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if (lane & cutlass.Uint32(1)) == cutlass.Uint32(0):
                        op.st_g_v8_b32(
                            row_qr + cutlass.Int64(step) * cutlass.Int64(qr_step_bytes),
                            q0, q1, q2, q3, q4, q5, q6, q7,
                        )
                else:
                    xs = op.ld_g_v4_b32(x_ptr + p_bf16, l2_256b=False)
                    ys = []
                    for pi in cutlass.range_constexpr(4):
                        x0, x1 = op.unpack_bf16x2(xs[pi])
                        y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                        ys.append(op.pack_bf16x2(y0, y1))
                    op.st_g_v4_b32(y_ptr + p_bf16, ys[0], ys[1], ys[2], ys[3])
                    mp = _mx8_lane_absmax_v4(op, cutlass, ys[0], ys[1], ys[2], ys[3])
                    sf_pk, q0, q1, q2, q3 = _mx8_reduce_and_quant_v4(op, cutlass, cute, mp, ys[0], ys[1], ys[2], ys[3])
                    if (lane & cutlass.Uint32(15)) == cutlass.Uint32(0):
                        sf_idx = (step << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if (lane & cutlass.Uint32(1)) == cutlass.Uint32(0):
                        op.st_g_v4_b32(row_qr + cutlass.Int64(step) * cutlass.Int64(qr_step_bytes), q0, q1, q2, q3)
                step = step + cutlass.Uint32(1)

            if n_rem > cutlass.Uint32(0):
                active_lanes = n_rem * cutlass.Uint32(lanes_per_blk)
                n_sf_words = (n_rem + cutlass.Uint32(3)) >> cutlass.Uint32(2)
                active = lane < active_lanes
                p_bf16 = row_bf16 + cutlass.Int64(n_full) * cutlass.Int64(bf16_step_bytes)
                z = cutlass.Uint32(0)
                if cutlass.const_expr(use_v8):
                    u0, u1, u2, u3, u4, u5, u6, u7 = z, z, z, z, z, z, z, z
                    mp = z
                    if active:
                        xs = op.ld_g_v8_b32(x_ptr + p_bf16, l2_256b=True)
                        ys = []
                        for pi in cutlass.range_constexpr(8):
                            x0, x1 = op.unpack_bf16x2(xs[pi])
                            y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                            ys.append(op.pack_bf16x2(y0, y1))
                        u0, u1, u2, u3, u4, u5, u6, u7 = ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7]
                        op.st_g_v8_b32(y_ptr + p_bf16, u0, u1, u2, u3, u4, u5, u6, u7)
                        mp = _mx8_lane_absmax_v8(op, cutlass, u0, u1, u2, u3, u4, u5, u6, u7)
                    sf_pk, q0, q1, q2, q3, q4, q5, q6, q7 = _mx8_reduce_and_quant_v8(
                        op, cutlass, cute, mp, u0, u1, u2, u3, u4, u5, u6, u7
                    )
                    if ((lane & cutlass.Uint32(7)) == cutlass.Uint32(0)) and ((lane >> cutlass.Uint32(3)) < n_sf_words):
                        sf_idx = (n_full << cutlass.Uint32(2)) + (lane >> cutlass.Uint32(3))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and active:
                        op.st_g_v8_b32(
                            row_qr + cutlass.Int64(n_full) * cutlass.Int64(qr_step_bytes),
                            q0, q1, q2, q3, q4, q5, q6, q7,
                        )
                else:
                    u0, u1, u2, u3 = z, z, z, z
                    mp = z
                    if active:
                        xs = op.ld_g_v4_b32(x_ptr + p_bf16, l2_256b=False)
                        ys = []
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = op.unpack_bf16x2(xs[pi])
                            y0, y1 = _gelu_fwd_pair(op, cutlass, cute, x0, x1)
                            ys.append(op.pack_bf16x2(y0, y1))
                        u0, u1, u2, u3 = ys[0], ys[1], ys[2], ys[3]
                        op.st_g_v4_b32(y_ptr + p_bf16, u0, u1, u2, u3)
                        mp = _mx8_lane_absmax_v4(op, cutlass, u0, u1, u2, u3)
                    sf_pk, q0, q1, q2, q3 = _mx8_reduce_and_quant_v4(op, cutlass, cute, mp, u0, u1, u2, u3)
                    if ((lane & cutlass.Uint32(15)) == cutlass.Uint32(0)) and ((lane >> cutlass.Uint32(4)) < n_sf_words):
                        sf_idx = (n_full << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and active:
                        op.st_g_v4_b32(row_qr + cutlass.Int64(n_full) * cutlass.Int64(qr_step_bytes), q0, q1, q2, q3)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        qr_ptr: cutlass.Int64,
        sr_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gelu_mx8_kern(x_ptr, y_ptr, qr_ptr, sr_ptr, m_dim, d_dim).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(32),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# 4. Gated Activations: SwiGLU / GeGLU unpacked, packed, and Row-MX8 (_gated_act.py)
# =============================================================================


def make_gated_act_fwd(
    act: str = "silu",
    packed: bool = False,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_out: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for vectorized ``swiglu`` / ``geglu`` forward (unpacked & packed)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    if packed:
        dt_u = dt_g
    is_silu = act == "silu"
    all_16 = dt_g in ("bfloat16", "float16") and dt_u in ("bfloat16", "float16") and dt_out in ("bfloat16", "float16")
    vec = (16 if all_16 else 8) if use_v8 else (8 if all_16 else 4)
    vec_shift = vec.bit_length() - 1
    gb = 4 if dt_g == "float32" else 2
    ub = 4 if dt_u == "float32" else 2
    ob = 4 if dt_out == "float32" else 2
    g_aln = (vec * gb) - 1
    u_aln = (vec * ub) - 1
    o_aln = (vec * ob) - 1
    n_pairs = vec // 2

    if packed:
        @cute.kernel
        def _gated_pk_fwd_kern(
            gu_ptr: cutlass.Int64,
            y_ptr: cutlass.Int64,
            m_dim: cutlass.Uint32,
            d_dim: cutlass.Uint32,
            row_vecs: cutlass.Uint32,
            mag: cutlass.Uint32,
            sh1: cutlass.Uint32,
            sh2: cutlass.Uint32,
        ):
            if cutlass.const_expr(pdl):
                op.ao.griddepcontrol_wait()
            g_id = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(256) + cutlass.Uint32(cute.arch.thread_idx()[0])
            t0 = op.mul_hi_u32(g_id, mag)
            t1 = (g_id - t0) >> sh1
            row = (t0 + t1) >> sh2
            if row < m_dim:
                vc = g_id - row * row_vecs
                col = vc << cutlass.Uint32(vec_shift)
                d_b = cutlass.Int64(d_dim) * cutlass.Int64(gb)
                row_gu = gu_ptr + cutlass.Int64(row) * d_b * cutlass.Int64(2)
                row_y = y_ptr + cutlass.Int64(row) * cutlass.Int64(d_dim) * cutlass.Int64(ob)
                aligned = (
                    ((d_dim & cutlass.Uint32(vec - 1)) == cutlass.Uint32(0))
                    and ((gu_ptr & cutlass.Int64(g_aln)) == cutlass.Int64(0))
                    and ((y_ptr & cutlass.Int64(o_aln)) == cutlass.Int64(0))
                )
                if aligned:
                    p_g = row_gu + cutlass.Int64(col) * cutlass.Int64(gb)
                    p_u = p_g + d_b
                    gv = _ld_act_vec(op, dt_g, vec, p_g, use_v8, l1_na=(not use_v8))
                    uv = _ld_act_vec(op, dt_g, vec, p_u, use_v8, l1_na=(not use_v8))
                    yv = []
                    for pi in cutlass.range_constexpr(n_pairs):
                        g0, g1 = _get_pair_f32(op, dt_g, gv, pi)
                        u0, u1 = _get_pair_f32(op, dt_g, uv, pi)
                        if cutlass.const_expr(is_silu):
                            y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        else:
                            y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        _put_pair_out(op, dt_out, yv, y0, y1)
                    _st_act_vec(op, dt_out, vec, row_y + cutlass.Int64(col) * cutlass.Int64(ob), yv)
                else:
                    k = col
                    end_k = col + cutlass.Uint32(vec)
                    if end_k > d_dim:
                        end_k = d_dim
                    while k < end_k:
                        p_g = row_gu + cutlass.Int64(k) * cutlass.Int64(gb)
                        gval = _ld_act_scalar(op, dt_g, p_g)
                        uval = _ld_act_scalar(op, dt_g, p_g + d_b)
                        if cutlass.const_expr(is_silu):
                            yval = _swiglu_fwd_scalar(op, cutlass, gval, uval)
                        else:
                            yval = _geglu_fwd_scalar(op, cutlass, gval, uval)
                        _st_act_scalar(op, dt_out, row_y + cutlass.Int64(k) * cutlass.Int64(ob), yval)
                        k = k + cutlass.Uint32(1)
            if cutlass.const_expr(pdl):
                op.ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_pk(
            gu_ptr: cutlass.Int64,
            y_ptr: cutlass.Int64,
            m_dim: cutlass.Uint32,
            d_dim: cutlass.Uint32,
            row_vecs: cutlass.Uint32,
            mag: cutlass.Uint32,
            sh1: cutlass.Uint32,
            sh2: cutlass.Uint32,
            gx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _gated_pk_fwd_kern(gu_ptr, y_ptr, m_dim, d_dim, row_vecs, mag, sh1, sh2).launch(
                grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
            )

        fake_args = (
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Uint32(0),
            cutlass.Uint32(16),
            cutlass.Uint32(1),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_pk, fake_args

    @cute.kernel
    def _gated_fwd_kern(gate_ptr: cutlass.Int64, up_ptr: cutlass.Int64, y_ptr: cutlass.Int64, numel: cutlass.Uint32):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        g_id = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(256) + cutlass.Uint32(cute.arch.thread_idx()[0])
        idx = g_id << cutlass.Uint32(vec_shift)
        if idx < numel:
            rem = numel - idx
            aligned = (
                ((gate_ptr & cutlass.Int64(g_aln)) == cutlass.Int64(0))
                and ((up_ptr & cutlass.Int64(u_aln)) == cutlass.Int64(0))
                and ((y_ptr & cutlass.Int64(o_aln)) == cutlass.Int64(0))
            )
            if (rem >= cutlass.Uint32(vec)) and aligned:
                gv = _ld_act_vec(op, dt_g, vec, gate_ptr + cutlass.Int64(idx) * cutlass.Int64(gb), use_v8)
                uv = _ld_act_vec(op, dt_u, vec, up_ptr + cutlass.Int64(idx) * cutlass.Int64(ub), use_v8)
                yv = []
                for pi in cutlass.range_constexpr(n_pairs):
                    g0, g1 = _get_pair_f32(op, dt_g, gv, pi)
                    u0, u1 = _get_pair_f32(op, dt_u, uv, pi)
                    if cutlass.const_expr(is_silu):
                        y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                    else:
                        y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                    _put_pair_out(op, dt_out, yv, y0, y1)
                _st_act_vec(op, dt_out, vec, y_ptr + cutlass.Int64(idx) * cutlass.Int64(ob), yv)
            else:
                k = idx
                steps = cutlass.Uint32(vec) if rem >= cutlass.Uint32(vec) else rem
                while steps > cutlass.Uint32(0):
                    gval = _ld_act_scalar(op, dt_g, gate_ptr + cutlass.Int64(k) * cutlass.Int64(gb))
                    uval = _ld_act_scalar(op, dt_u, up_ptr + cutlass.Int64(k) * cutlass.Int64(ub))
                    if cutlass.const_expr(is_silu):
                        yval = _swiglu_fwd_scalar(op, cutlass, gval, uval)
                    else:
                        yval = _geglu_fwd_scalar(op, cutlass, gval, uval)
                    _st_act_scalar(op, dt_out, y_ptr + cutlass.Int64(k) * cutlass.Int64(ob), yval)
                    k = k + cutlass.Uint32(1)
                    steps = steps - cutlass.Uint32(1)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_unp(
        gate_ptr: cutlass.Int64,
        up_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        numel: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_fwd_kern(gate_ptr, up_ptr, y_ptr, numel).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_unp, fake_args


def make_gated_act_bwd(
    act: str = "silu",
    packed: bool = False,
    dt_g: str = "bfloat16",
    dt_u: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dg: str = "bfloat16",
    dt_du: str = "bfloat16",
    need_dg: bool = True,
    need_du: bool = True,
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for vectorized ``swiglu`` / ``geglu`` backward (unpacked & packed)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    if packed:
        dt_u = dt_g
        dt_du = dt_dg
        need_dg = True
        need_du = True
    is_silu = act == "silu"
    active_dts = [dt_g, dt_dy]
    if need_dg:
        active_dts.extend([dt_u, dt_dg])
    if need_du:
        active_dts.append(dt_du)
    all_16 = all(dt in ("bfloat16", "float16") for dt in active_dts)
    vec = (16 if all_16 else 8) if use_v8 else (8 if all_16 else 4)
    vec_shift = vec.bit_length() - 1
    gb = 4 if dt_g == "float32" else 2
    ub = 4 if dt_u == "float32" else 2
    dyb = 4 if dt_dy == "float32" else 2
    dgb = 4 if dt_dg == "float32" else 2
    dub = 4 if dt_du == "float32" else 2
    g_aln = (vec * gb) - 1
    u_aln = (vec * ub) - 1
    dy_aln = (vec * dyb) - 1
    dg_aln = (vec * dgb) - 1
    du_aln = (vec * dub) - 1
    n_pairs = vec // 2

    if packed:
        @cute.kernel
        def _gated_pk_bwd_kern(
            gu_ptr: cutlass.Int64,
            dy_ptr: cutlass.Int64,
            dgu_ptr: cutlass.Int64,
            m_dim: cutlass.Uint32,
            d_dim: cutlass.Uint32,
            row_vecs: cutlass.Uint32,
            mag: cutlass.Uint32,
            sh1: cutlass.Uint32,
            sh2: cutlass.Uint32,
        ):
            if cutlass.const_expr(pdl):
                op.ao.griddepcontrol_wait()
            g_id = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(256) + cutlass.Uint32(cute.arch.thread_idx()[0])
            t0 = op.mul_hi_u32(g_id, mag)
            t1 = (g_id - t0) >> sh1
            row = (t0 + t1) >> sh2
            if row < m_dim:
                vc = g_id - row * row_vecs
                col = vc << cutlass.Uint32(vec_shift)
                d_in_b = cutlass.Int64(d_dim) * cutlass.Int64(gb)
                d_dx_b = cutlass.Int64(d_dim) * cutlass.Int64(dgb)
                row_gu = gu_ptr + cutlass.Int64(row) * d_in_b * cutlass.Int64(2)
                row_dy = dy_ptr + cutlass.Int64(row) * cutlass.Int64(d_dim) * cutlass.Int64(dyb)
                row_dgu = dgu_ptr + cutlass.Int64(row) * d_dx_b * cutlass.Int64(2)
                aligned = (
                    ((d_dim & cutlass.Uint32(vec - 1)) == cutlass.Uint32(0))
                    and ((gu_ptr & cutlass.Int64(g_aln)) == cutlass.Int64(0))
                    and ((dy_ptr & cutlass.Int64(dy_aln)) == cutlass.Int64(0))
                    and ((dgu_ptr & cutlass.Int64(dg_aln)) == cutlass.Int64(0))
                )
                if aligned:
                    p_g = row_gu + cutlass.Int64(col) * cutlass.Int64(gb)
                    p_u = p_g + d_in_b
                    p_dy = row_dy + cutlass.Int64(col) * cutlass.Int64(dyb)
                    gv = _ld_act_vec(op, dt_g, vec, p_g, use_v8)
                    uv = _ld_act_vec(op, dt_g, vec, p_u, use_v8)
                    dyv = _ld_act_vec(op, dt_dy, vec, p_dy, use_v8)
                    dgv = []
                    duv = []
                    for pi in cutlass.range_constexpr(n_pairs):
                        g0, g1 = _get_pair_f32(op, dt_g, gv, pi)
                        u0, u1 = _get_pair_f32(op, dt_g, uv, pi)
                        dy0, dy1 = _get_pair_f32(op, dt_dy, dyv, pi)
                        if cutlass.const_expr(is_silu):
                            dg_p, du_p = _swiglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, True, True)
                        else:
                            dg_p, du_p = _geglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, True, True)
                        _put_pair_out(op, dt_dg, dgv, dg_p[0], dg_p[1])
                        _put_pair_out(op, dt_dg, duv, du_p[0], du_p[1])
                    p_dg = row_dgu + cutlass.Int64(col) * cutlass.Int64(dgb)
                    _st_act_vec(op, dt_dg, vec, p_dg, dgv)
                    _st_act_vec(op, dt_dg, vec, p_dg + d_dx_b, duv)
                else:
                    k = col
                    end_k = col + cutlass.Uint32(vec)
                    if end_k > d_dim:
                        end_k = d_dim
                    while k < end_k:
                        p_g = row_gu + cutlass.Int64(k) * cutlass.Int64(gb)
                        gval = _ld_act_scalar(op, dt_g, p_g)
                        uval = _ld_act_scalar(op, dt_g, p_g + d_in_b)
                        dyval = _ld_act_scalar(op, dt_dy, row_dy + cutlass.Int64(k) * cutlass.Int64(dyb))
                        if cutlass.const_expr(is_silu):
                            dgval, duval = _swiglu_bwd_scalar(op, cutlass, gval, uval, dyval, True, True)
                        else:
                            dgval, duval = _geglu_bwd_scalar(op, cutlass, gval, uval, dyval, True, True)
                        p_dg = row_dgu + cutlass.Int64(k) * cutlass.Int64(dgb)
                        _st_act_scalar(op, dt_dg, p_dg, dgval)
                        _st_act_scalar(op, dt_dg, p_dg + d_dx_b, duval)
                        k = k + cutlass.Uint32(1)
            if cutlass.const_expr(pdl):
                op.ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_pk_bwd(
            gu_ptr: cutlass.Int64,
            dy_ptr: cutlass.Int64,
            dgu_ptr: cutlass.Int64,
            m_dim: cutlass.Uint32,
            d_dim: cutlass.Uint32,
            row_vecs: cutlass.Uint32,
            mag: cutlass.Uint32,
            sh1: cutlass.Uint32,
            sh2: cutlass.Uint32,
            gx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _gated_pk_bwd_kern(gu_ptr, dy_ptr, dgu_ptr, m_dim, d_dim, row_vecs, mag, sh1, sh2).launch(
                grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
            )

        fake_args = (
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Uint32(0),
            cutlass.Uint32(16),
            cutlass.Uint32(1),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_pk_bwd, fake_args

    @cute.kernel
    def _gated_bwd_kern(
        gate_ptr: cutlass.Int64,
        up_ptr: cutlass.Int64,
        dy_ptr: cutlass.Int64,
        dg_ptr: cutlass.Int64,
        du_ptr: cutlass.Int64,
        numel: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        g_id = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(256) + cutlass.Uint32(cute.arch.thread_idx()[0])
        idx = g_id << cutlass.Uint32(vec_shift)
        if idx < numel:
            rem = numel - idx
            aligned = ((gate_ptr & cutlass.Int64(g_aln)) == cutlass.Int64(0)) and (
                (dy_ptr & cutlass.Int64(dy_aln)) == cutlass.Int64(0)
            )
            if cutlass.const_expr(need_dg):
                aligned = (
                    aligned
                    and ((up_ptr & cutlass.Int64(u_aln)) == cutlass.Int64(0))
                    and ((dg_ptr & cutlass.Int64(dg_aln)) == cutlass.Int64(0))
                )
            if cutlass.const_expr(need_du):
                aligned = aligned and ((du_ptr & cutlass.Int64(du_aln)) == cutlass.Int64(0))

            if (rem >= cutlass.Uint32(vec)) and aligned:
                gv = _ld_act_vec(op, dt_g, vec, gate_ptr + cutlass.Int64(idx) * cutlass.Int64(gb), use_v8)
                if cutlass.const_expr(need_dg):
                    uv = _ld_act_vec(op, dt_u, vec, up_ptr + cutlass.Int64(idx) * cutlass.Int64(ub), use_v8)
                dyv = _ld_act_vec(op, dt_dy, vec, dy_ptr + cutlass.Int64(idx) * cutlass.Int64(dyb), use_v8)
                dgv = []
                duv = []
                for pi in cutlass.range_constexpr(n_pairs):
                    g0, g1 = _get_pair_f32(op, dt_g, gv, pi)
                    dy0, dy1 = _get_pair_f32(op, dt_dy, dyv, pi)
                    if cutlass.const_expr(need_dg):
                        u0, u1 = _get_pair_f32(op, dt_u, uv, pi)
                    else:
                        u0, u1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                    if cutlass.const_expr(is_silu):
                        dg_p, du_p = _swiglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, need_dg, need_du)
                    else:
                        dg_p, du_p = _geglu_bwd_pair(op, cutlass, cute, g0, g1, u0, u1, dy0, dy1, need_dg, need_du)
                    if cutlass.const_expr(need_dg):
                        _put_pair_out(op, dt_dg, dgv, dg_p[0], dg_p[1])
                    if cutlass.const_expr(need_du):
                        _put_pair_out(op, dt_du, duv, du_p[0], du_p[1])
                if cutlass.const_expr(need_dg):
                    _st_act_vec(op, dt_dg, vec, dg_ptr + cutlass.Int64(idx) * cutlass.Int64(dgb), dgv)
                if cutlass.const_expr(need_du):
                    _st_act_vec(op, dt_du, vec, du_ptr + cutlass.Int64(idx) * cutlass.Int64(dub), duv)
            else:
                k = idx
                steps = cutlass.Uint32(vec) if rem >= cutlass.Uint32(vec) else rem
                while steps > cutlass.Uint32(0):
                    gval = _ld_act_scalar(op, dt_g, gate_ptr + cutlass.Int64(k) * cutlass.Int64(gb))
                    dyval = _ld_act_scalar(op, dt_dy, dy_ptr + cutlass.Int64(k) * cutlass.Int64(dyb))
                    uval = _ld_act_scalar(op, dt_u, up_ptr + cutlass.Int64(k) * cutlass.Int64(ub)) if cutlass.const_expr(need_dg) else cutlass.Float32(0.0)
                    if cutlass.const_expr(is_silu):
                        dgval, duval = _swiglu_bwd_scalar(op, cutlass, gval, uval, dyval, need_dg, need_du)
                    else:
                        dgval, duval = _geglu_bwd_scalar(op, cutlass, gval, uval, dyval, need_dg, need_du)
                    if cutlass.const_expr(need_dg):
                        _st_act_scalar(op, dt_dg, dg_ptr + cutlass.Int64(k) * cutlass.Int64(dgb), dgval)
                    if cutlass.const_expr(need_du):
                        _st_act_scalar(op, dt_du, du_ptr + cutlass.Int64(k) * cutlass.Int64(dub), duval)
                    k = k + cutlass.Uint32(1)
                    steps = steps - cutlass.Uint32(1)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_unp_bwd(
        gate_ptr: cutlass.Int64,
        up_ptr: cutlass.Int64,
        dy_ptr: cutlass.Int64,
        dg_ptr: cutlass.Int64,
        du_ptr: cutlass.Int64,
        numel: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_bwd_kern(gate_ptr, up_ptr, dy_ptr, dg_ptr, du_ptr, numel).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_unp_bwd, fake_args


def make_gated_act_fwd_mx8(act: str = "silu", packed: bool = False, use_v8: bool = False, pdl: bool = True):
    """Dynamic-``D`` CuTe DSL factory for fused ``swiglu``/``geglu`` (unpacked/packed) ``-> BF16 + Row-MX8``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_silu = act == "silu"
    blks_per_step = 16 if use_v8 else 8
    lanes_per_blk = 2 if use_v8 else 4
    bf16_lane_bytes = 32 if use_v8 else 16
    bf16_step_bytes = 1024 if use_v8 else 512
    qr_lane_bytes = 16 if use_v8 else 8
    qr_step_bytes = 512 if use_v8 else 256

    @cute.kernel
    def _gated_mx8_kern(
        gate_ptr: cutlass.Int64,
        up_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        qr_ptr: cutlass.Int64,
        sr_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        row = cutlass.Uint32(cute.arch.block_idx()[0]) * cutlass.Uint32(8) + warp

        n_blocks = d_dim >> cutlass.Uint32(5)
        rk = (n_blocks + cutlass.Uint32(3)) >> cutlass.Uint32(2)
        sr_row_base = (
            sr_ptr
            + cutlass.Int64(row >> cutlass.Uint32(7)) * cutlass.Int64(rk) * cutlass.Int64(512)
            + cutlass.Int64(((row & cutlass.Uint32(31)) << cutlass.Uint32(4)) | ((row & cutlass.Uint32(96)) >> cutlass.Uint32(3)))
        )

        if row >= m_dim:
            s = lane
            while s < rk:
                op.st_g_b32(sr_row_base + cutlass.Int64(s) * cutlass.Int64(512), cutlass.Uint32(0))
                s = s + cutlass.Uint32(32)
        else:
            d_bytes = cutlass.Int64(d_dim) * cutlass.Int64(2)
            lane_off = cutlass.Int64(lane) * cutlass.Int64(bf16_lane_bytes)
            row_y_base = y_ptr + cutlass.Int64(row) * d_bytes + lane_off
            if cutlass.const_expr(packed):
                row_g_base = gate_ptr + cutlass.Int64(row) * d_bytes * cutlass.Int64(2) + lane_off
                row_u_base = row_g_base + d_bytes
            else:
                row_g_base = gate_ptr + cutlass.Int64(row) * d_bytes + lane_off
                row_u_base = up_ptr + cutlass.Int64(row) * d_bytes + lane_off
            row_qr = qr_ptr + cutlass.Int64(row) * cutlass.Int64(d_dim) + cutlass.Int64(lane) * cutlass.Int64(qr_lane_bytes)

            n_full = n_blocks // cutlass.Uint32(blks_per_step)
            n_rem = n_blocks - n_full * cutlass.Uint32(blks_per_step)

            step = cutlass.Uint32(0)
            while step < n_full:
                s_off = cutlass.Int64(step) * cutlass.Int64(bf16_step_bytes)
                if cutlass.const_expr(use_v8):
                    gs = op.ld_g_v8_b32(row_g_base + s_off, l2_256b=True)
                    us = op.ld_g_v8_b32(row_u_base + s_off, l2_256b=True)
                    ys = []
                    for pi in cutlass.range_constexpr(8):
                        g0, g1 = op.unpack_bf16x2(gs[pi])
                        u0, u1 = op.unpack_bf16x2(us[pi])
                        if cutlass.const_expr(is_silu):
                            y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        else:
                            y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        ys.append(op.pack_bf16x2(y0, y1))
                    op.st_g_v8_b32(row_y_base + s_off, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7])
                    mp = _mx8_lane_absmax_v8(op, cutlass, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7])
                    sf_pk, q0, q1, q2, q3, q4, q5, q6, q7 = _mx8_reduce_and_quant_v8(
                        op, cutlass, cute, mp, ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7]
                    )
                    if (lane & cutlass.Uint32(7)) == cutlass.Uint32(0):
                        sf_idx = (step << cutlass.Uint32(2)) + (lane >> cutlass.Uint32(3))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if (lane & cutlass.Uint32(1)) == cutlass.Uint32(0):
                        op.st_g_v8_b32(
                            row_qr + cutlass.Int64(step) * cutlass.Int64(qr_step_bytes),
                            q0, q1, q2, q3, q4, q5, q6, q7,
                        )
                else:
                    gs = op.ld_g_v4_b32(row_g_base + s_off, l2_256b=False)
                    us = op.ld_g_v4_b32(row_u_base + s_off, l2_256b=False)
                    ys = []
                    for pi in cutlass.range_constexpr(4):
                        g0, g1 = op.unpack_bf16x2(gs[pi])
                        u0, u1 = op.unpack_bf16x2(us[pi])
                        if cutlass.const_expr(is_silu):
                            y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        else:
                            y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                        ys.append(op.pack_bf16x2(y0, y1))
                    op.st_g_v4_b32(row_y_base + s_off, ys[0], ys[1], ys[2], ys[3])
                    mp = _mx8_lane_absmax_v4(op, cutlass, ys[0], ys[1], ys[2], ys[3])
                    sf_pk, q0, q1, q2, q3 = _mx8_reduce_and_quant_v4(op, cutlass, cute, mp, ys[0], ys[1], ys[2], ys[3])
                    if (lane & cutlass.Uint32(15)) == cutlass.Uint32(0):
                        sf_idx = (step << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if (lane & cutlass.Uint32(1)) == cutlass.Uint32(0):
                        op.st_g_v4_b32(row_qr + cutlass.Int64(step) * cutlass.Int64(qr_step_bytes), q0, q1, q2, q3)
                step = step + cutlass.Uint32(1)

            if n_rem > cutlass.Uint32(0):
                active_lanes = n_rem * cutlass.Uint32(lanes_per_blk)
                n_sf_words = (n_rem + cutlass.Uint32(3)) >> cutlass.Uint32(2)
                active = lane < active_lanes
                s_off = cutlass.Int64(n_full) * cutlass.Int64(bf16_step_bytes)
                z = cutlass.Uint32(0)
                if cutlass.const_expr(use_v8):
                    y0p, y1p, y2p, y3p, y4p, y5p, y6p, y7p = z, z, z, z, z, z, z, z
                    mp = z
                    if active:
                        gs = op.ld_g_v8_b32(row_g_base + s_off, l2_256b=True)
                        us = op.ld_g_v8_b32(row_u_base + s_off, l2_256b=True)
                        ys = []
                        for pi in cutlass.range_constexpr(8):
                            g0, g1 = op.unpack_bf16x2(gs[pi])
                            u0, u1 = op.unpack_bf16x2(us[pi])
                            if cutlass.const_expr(is_silu):
                                y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                            else:
                                y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                            ys.append(op.pack_bf16x2(y0, y1))
                        y0p, y1p, y2p, y3p, y4p, y5p, y6p, y7p = ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7]
                        op.st_g_v8_b32(row_y_base + s_off, y0p, y1p, y2p, y3p, y4p, y5p, y6p, y7p)
                        mp = _mx8_lane_absmax_v8(op, cutlass, y0p, y1p, y2p, y3p, y4p, y5p, y6p, y7p)
                    sf_pk, q0, q1, q2, q3, q4, q5, q6, q7 = _mx8_reduce_and_quant_v8(
                        op, cutlass, cute, mp, y0p, y1p, y2p, y3p, y4p, y5p, y6p, y7p
                    )
                    if ((lane & cutlass.Uint32(7)) == cutlass.Uint32(0)) and ((lane >> cutlass.Uint32(3)) < n_sf_words):
                        sf_idx = (n_full << cutlass.Uint32(2)) + (lane >> cutlass.Uint32(3))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and active:
                        op.st_g_v8_b32(
                            row_qr + cutlass.Int64(n_full) * cutlass.Int64(qr_step_bytes),
                            q0, q1, q2, q3, q4, q5, q6, q7,
                        )
                else:
                    y0p, y1p, y2p, y3p = z, z, z, z
                    mp = z
                    if active:
                        gs = op.ld_g_v4_b32(row_g_base + s_off, l2_256b=False)
                        us = op.ld_g_v4_b32(row_u_base + s_off, l2_256b=False)
                        ys = []
                        for pi in cutlass.range_constexpr(4):
                            g0, g1 = op.unpack_bf16x2(gs[pi])
                            u0, u1 = op.unpack_bf16x2(us[pi])
                            if cutlass.const_expr(is_silu):
                                y0, y1 = _swiglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                            else:
                                y0, y1 = _geglu_fwd_pair(op, cutlass, cute, g0, g1, u0, u1)
                            ys.append(op.pack_bf16x2(y0, y1))
                        y0p, y1p, y2p, y3p = ys[0], ys[1], ys[2], ys[3]
                        op.st_g_v4_b32(row_y_base + s_off, y0p, y1p, y2p, y3p)
                        mp = _mx8_lane_absmax_v4(op, cutlass, y0p, y1p, y2p, y3p)
                    sf_pk, q0, q1, q2, q3 = _mx8_reduce_and_quant_v4(op, cutlass, cute, mp, y0p, y1p, y2p, y3p)
                    if ((lane & cutlass.Uint32(15)) == cutlass.Uint32(0)) and ((lane >> cutlass.Uint32(4)) < n_sf_words):
                        sf_idx = (n_full << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))
                        op.st_g_b32(sr_row_base + cutlass.Int64(sf_idx) * cutlass.Int64(512), sf_pk)
                    if ((lane & cutlass.Uint32(1)) == cutlass.Uint32(0)) and active:
                        op.st_g_v4_b32(row_qr + cutlass.Int64(n_full) * cutlass.Int64(qr_step_bytes), q0, q1, q2, q3)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        gate_ptr: cutlass.Int64,
        up_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        qr_ptr: cutlass.Int64,
        sr_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gated_mx8_kern(gate_ptr, up_ptr, y_ptr, qr_ptr, sr_ptr, m_dim, d_dim).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(32),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# =============================================================================
# 5. RoPE & Fused QK-Norm+RoPE (_rope.py)
# =============================================================================


def _ld_rope_8(op, dt: str, addr, use_l2: bool, *, l1_na: bool = False, nc: bool = False):
    if dt == "float32":
        x0, x1, x2, x3 = op.ld_g_v4_f32(addr, l2_256b=use_l2, l1_na=l1_na, nc=nc)
        x4, x5, x6, x7 = op.ld_g_v4_f32(addr + 16, l2_256b=use_l2, l1_na=l1_na, nc=nc)
        return x0, x1, x2, x3, x4, x5, x6, x7
    u0, u1, u2, u3 = op.ld_g_v4_b32(addr, l2_256b=use_l2, l1_na=l1_na, nc=nc)
    if dt == "bfloat16":
        x0, x1 = op.unpack_bf16x2(u0)
        x2, x3 = op.unpack_bf16x2(u1)
        x4, x5 = op.unpack_bf16x2(u2)
        x6, x7 = op.unpack_bf16x2(u3)
    else:
        x0, x1 = op.unpack_f16x2(u0)
        x2, x3 = op.unpack_f16x2(u1)
        x4, x5 = op.unpack_f16x2(u2)
        x6, x7 = op.unpack_f16x2(u3)
    return x0, x1, x2, x3, x4, x5, x6, x7


def _st_rope_8(op, dt: str, addr, x0, x1, x2, x3, x4, x5, x6, x7):
    if dt == "float32":
        op.st_g_v4_f32(addr, x0, x1, x2, x3)
        op.st_g_v4_f32(addr + 16, x4, x5, x6, x7)
    elif dt == "bfloat16":
        op.st_g_v4_b32(
            addr,
            op.pack_bf16x2(x0, x1),
            op.pack_bf16x2(x2, x3),
            op.pack_bf16x2(x4, x5),
            op.pack_bf16x2(x6, x7),
        )
    else:
        op.st_g_v4_b32(
            addr,
            op.pack_f16x2(x0, x1),
            op.pack_f16x2(x2, x3),
            op.pack_f16x2(x4, x5),
            op.pack_f16x2(x6, x7),
        )


def _ld_rope_4(op, dt: str, addr, use_l2: bool):
    if dt == "float32":
        return op.ld_g_v4_f32(addr, l2_256b=use_l2)
    u0, u1 = op.ld_g_v2_b32(addr, l2_256b=use_l2)
    if dt == "bfloat16":
        x0, x1 = op.unpack_bf16x2(u0)
        x2, x3 = op.unpack_bf16x2(u1)
    else:
        x0, x1 = op.unpack_f16x2(u0)
        x2, x3 = op.unpack_f16x2(u1)
    return x0, x1, x2, x3


def _st_rope_4(op, dt: str, addr, x0, x1, x2, x3):
    if dt == "float32":
        op.st_g_v4_f32(addr, x0, x1, x2, x3)
    elif dt == "bfloat16":
        op.st_g_v2_b32(addr, op.pack_bf16x2(x0, x1), op.pack_bf16x2(x2, x3))
    else:
        op.st_g_v2_b32(addr, op.pack_f16x2(x0, x1), op.pack_f16x2(x2, x3))


def _rot_pair(op, x0, x1, c, s, sign):
    se = op.mul_rn_f32(s, sign)
    y0 = op.fma_rn_f32(x1, -se, op.mul_rn_f32(x0, c))
    y1 = op.fma_rn_f32(x0, se, op.mul_rn_f32(x1, c))
    return y0, y1


def _warp_reduce_sum_f32(op, val):
    v = val + op.ao.shfl_bfly_mask(val, 16)
    v = v + op.ao.shfl_bfly_mask(v, 8)
    v = v + op.ao.shfl_bfly_mask(v, 4)
    v = v + op.ao.shfl_bfly_mask(v, 2)
    v = v + op.ao.shfl_bfly_mask(v, 1)
    return v


def _ld_pair_raw(op, dt: str, addr, *, nc: bool = False):
    """Load 2 contiguous elements at ``addr`` -> ``(f0, f1)``."""
    if dt == "float32":
        return op.ld_g_v2_f32(addr, nc=nc)
    u = op.ld_g_b32(addr, nc=nc)
    if dt == "bfloat16":
        return op.unpack_bf16x2(u)
    return op.unpack_f16x2(u)


def _st_pair_raw(op, dt: str, addr, f0, f1):
    """Store 2 contiguous elements ``(f0, f1)`` to ``addr``."""
    if dt == "float32":
        op.st_g_v2_f32(addr, f0, f1)
    elif dt == "bfloat16":
        op.st_g_b32(addr, op.pack_bf16x2(f0, f1))
    else:
        op.st_g_b32(addr, op.pack_f16x2(f0, f1))


def make_rope(
    dt_in: str = "bfloat16",
    dt_out: str = "bfloat16",
    interleaved: bool = True,
    pdl: bool = True,
    use_l2: bool = False,
):
    """CuTe DSL factory for vectorized PDL RoPE (fwd/bwd via ``sign``, interleaved & rotate-half, partial rotary)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_b = 4 if dt_in == "float32" else 2
    out_b = 4 if dt_out == "float32" else 2
    same_16 = (dt_in == dt_out) and (dt_in != "float32")

    @cute.kernel
    def _rope_kern(
        x_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        c_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        rot_total: cutlass.Uint32,
        sign: cutlass.Float32,
        use_v4: cutlass.Uint32,
        t_mag: cutlass.Uint32,
        t_sh1: cutlass.Uint32,
        t_sh2: cutlass.Uint32,
        h_mag: cutlass.Uint32,
        h_sh1: cutlass.Uint32,
        h_sh2: cutlass.Uint32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()
        tid_x = cutlass.Uint32(cute.arch.thread_idx()[0])
        tid_y = cutlass.Uint32(cute.arch.thread_idx()[1])
        ntid_x = cutlass.Uint32(cute.arch.block_dim()[0])
        ntid_y = cutlass.Uint32(cute.arch.block_dim()[1])
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])

        row = cta_x * ntid_y + tid_y
        if use_v4 == cutlass.Uint32(2):
            # 2-head-paired fast_full path: row0 & row1 = row0 + t_dim share identical (t_idx, cos, sin)
            half_m = m_dim >> cutlass.Uint32(1)
            if row < half_m:
                tq0 = op.mul_hi_u32(row, t_mag)
                tq = (tq0 + ((row - tq0) >> t_sh1)) >> t_sh2
                t_idx = row - tq * t_dim
                row0 = row + tq * t_dim
                cs_off = cutlass.Int64(t_idx) * cutlass.Int64(h_cos) * cutlass.Int64(4)
                cos_row = cos_ptr + cs_off
                sin_row = sin_ptr + cs_off
                row0_elem = cutlass.Int64(row0) * cutlass.Int64(c_dim)
                stride_t_elem = cutlass.Int64(t_dim) * cutlass.Int64(c_dim)
                x_r0 = x_ptr + row0_elem * cutlass.Int64(in_b)
                x_r1 = x_r0 + stride_t_elem * cutlass.Int64(in_b)
                y_r0 = out_ptr + row0_elem * cutlass.Int64(out_b)
                y_r1 = y_r0 + stride_t_elem * cutlass.Int64(out_b)
                rot_v4 = rot_total >> cutlass.Uint32(3)
                if tid_x < rot_v4:
                    h_off = cutlass.Int64(tid_x) << cutlass.Int64(4)
                    c0, c1, c2, c3 = op.ld_g_v4_f32(cos_row + h_off, l2_256b=use_l2, nc=True)
                    s0, s1, s2, s3 = op.ld_g_v4_f32(sin_row + h_off, l2_256b=use_l2, nc=True)
                    if cutlass.const_expr(interleaved):
                        x_off = cutlass.Int64(tid_x) * cutlass.Int64(8 * in_b)
                        y_off = cutlass.Int64(tid_x) * cutlass.Int64(8 * out_b)
                        a0, a1, a2, a3, a4, a5, a6, a7 = _ld_rope_8(op, dt_in, x_r0 + x_off, use_l2, l1_na=True, nc=True)
                        b0, b1, b2, b3, b4, b5, b6, b7 = _ld_rope_8(op, dt_in, x_r1 + x_off, use_l2, l1_na=True, nc=True)
                        y0, y1 = _rot_pair(op, a0, a1, c0, s0, sign)
                        y2, y3 = _rot_pair(op, a2, a3, c1, s1, sign)
                        y4, y5 = _rot_pair(op, a4, a5, c2, s2, sign)
                        y6, y7 = _rot_pair(op, a6, a7, c3, s3, sign)
                        _st_rope_8(op, dt_out, y_r0 + y_off, y0, y1, y2, y3, y4, y5, y6, y7)
                        z0, z1 = _rot_pair(op, b0, b1, c0, s0, sign)
                        z2, z3 = _rot_pair(op, b2, b3, c1, s1, sign)
                        z4, z5 = _rot_pair(op, b4, b5, c2, s2, sign)
                        z6, z7 = _rot_pair(op, b6, b7, c3, s3, sign)
                        _st_rope_8(op, dt_out, y_r1 + y_off, z0, z1, z2, z3, z4, z5, z6, z7)
                    else:
                        h_idx = tid_x << cutlass.Uint32(2)
                        col1 = h_idx + h_cos
                        o0_in = cutlass.Int64(h_idx) * cutlass.Int64(in_b)
                        o1_in = cutlass.Int64(col1) * cutlass.Int64(in_b)
                        o0_out = cutlass.Int64(h_idx) * cutlass.Int64(out_b)
                        o1_out = cutlass.Int64(col1) * cutlass.Int64(out_b)
                        a0, a1, a2, a3 = _ld_rope_4(op, dt_in, x_r0 + o0_in, use_l2)
                        b0, b1, b2, b3 = _ld_rope_4(op, dt_in, x_r0 + o1_in, use_l2)
                        d0, d1, d2, d3 = _ld_rope_4(op, dt_in, x_r1 + o0_in, use_l2)
                        e0, e1, e2, e3 = _ld_rope_4(op, dt_in, x_r1 + o1_in, use_l2)
                        r0, q0 = _rot_pair(op, a0, b0, c0, s0, sign)
                        r1, q1 = _rot_pair(op, a1, b1, c1, s1, sign)
                        r2, q2 = _rot_pair(op, a2, b2, c2, s2, sign)
                        r3, q3 = _rot_pair(op, a3, b3, c3, s3, sign)
                        _st_rope_4(op, dt_out, y_r0 + o0_out, r0, r1, r2, r3)
                        _st_rope_4(op, dt_out, y_r0 + o1_out, q0, q1, q2, q3)
                        r0, q0 = _rot_pair(op, d0, e0, c0, s0, sign)
                        r1, q1 = _rot_pair(op, d1, e1, c1, s1, sign)
                        r2, q2 = _rot_pair(op, d2, e2, c2, s2, sign)
                        r3, q3 = _rot_pair(op, d3, e3, c3, s3, sign)
                        _st_rope_4(op, dt_out, y_r1 + o0_out, r0, r1, r2, r3)
                        _st_rope_4(op, dt_out, y_r1 + o1_out, q0, q1, q2, q3)
        elif row < m_dim:
            # Branchless magic u32 modulo: t_idx = row % t_dim
            tq0 = op.mul_hi_u32(row, t_mag)
            tq = (tq0 + ((row - tq0) >> t_sh1)) >> t_sh2
            t_idx = row - tq * t_dim
            cs_off = cutlass.Int64(t_idx) * cutlass.Int64(h_cos) * cutlass.Int64(4)
            cos_row = cos_ptr + cs_off
            sin_row = sin_ptr + cs_off
            row_elem = cutlass.Int64(row) * cutlass.Int64(c_dim)
            x_row = x_ptr + row_elem * cutlass.Int64(in_b)
            y_row = out_ptr + row_elem * cutlass.Int64(out_b)

            if use_v4 != cutlass.Uint32(0):
                rot_v4 = rot_total >> cutlass.Uint32(3)
                fast_full = (
                    (rot_total == c_dim)
                    & (rot_total == (h_cos << cutlass.Uint32(1)))
                    & (rot_v4 <= ntid_x)
                )
                if cutlass.const_expr(interleaved):
                    if fast_full:
                        if tid_x < rot_v4:
                            h_off = cutlass.Int64(tid_x) << cutlass.Int64(4)
                            c0, c1, c2, c3 = op.ld_g_v4_f32(cos_row + h_off, l2_256b=use_l2, nc=True)
                            s0, s1, s2, s3 = op.ld_g_v4_f32(sin_row + h_off, l2_256b=use_l2, nc=True)
                            x0, x1, x2, x3, x4, x5, x6, x7 = _ld_rope_8(
                                op, dt_in, x_row + cutlass.Int64(tid_x) * cutlass.Int64(8 * in_b), use_l2, l1_na=True, nc=True
                            )
                            y0, y1 = _rot_pair(op, x0, x1, c0, s0, sign)
                            y2, y3 = _rot_pair(op, x2, x3, c1, s1, sign)
                            y4, y5 = _rot_pair(op, x4, x5, c2, s2, sign)
                            y6, y7 = _rot_pair(op, x6, x7, c3, s3, sign)
                            _st_rope_8(
                                op,
                                dt_out,
                                y_row + cutlass.Int64(tid_x) * cutlass.Int64(8 * out_b),
                                y0, y1, y2, y3, y4, y5, y6, y7,
                            )
                    else:
                        for ki in cutlass.range(cutlass.Int32(tid_x), cutlass.Int32(rot_v4), cutlass.Int32(ntid_x), unroll=1):
                            k = cutlass.Uint32(ki)
                            p0_i = k << cutlass.Uint32(2)
                            hq0 = op.mul_hi_u32(p0_i, h_mag)
                            hq = (hq0 + ((p0_i - hq0) >> h_sh1)) >> h_sh2
                            h_idx = p0_i - hq * h_cos
                            h_off = cutlass.Int64(h_idx) * cutlass.Int64(4)
                            c0, c1, c2, c3 = op.ld_g_v4_f32(cos_row + h_off, l2_256b=use_l2, nc=True)
                            s0, s1, s2, s3 = op.ld_g_v4_f32(sin_row + h_off, l2_256b=use_l2, nc=True)
                            x0, x1, x2, x3, x4, x5, x6, x7 = _ld_rope_8(
                                op, dt_in, x_row + cutlass.Int64(k) * cutlass.Int64(8 * in_b), use_l2, l1_na=True, nc=True
                            )
                            y0, y1 = _rot_pair(op, x0, x1, c0, s0, sign)
                            y2, y3 = _rot_pair(op, x2, x3, c1, s1, sign)
                            y4, y5 = _rot_pair(op, x4, x5, c2, s2, sign)
                            y6, y7 = _rot_pair(op, x6, x7, c3, s3, sign)
                            _st_rope_8(
                                op, dt_out, y_row + cutlass.Int64(k) * cutlass.Int64(8 * out_b), y0, y1, y2, y3, y4, y5, y6, y7
                            )
                        c_v4 = c_dim >> cutlass.Uint32(3)
                        for ki in cutlass.range(cutlass.Int32(rot_v4 + tid_x), cutlass.Int32(c_v4), cutlass.Int32(ntid_x), unroll=1):
                            k = cutlass.Uint32(ki)
                            p0 = x_row + cutlass.Int64(k) * cutlass.Int64(8 * in_b)
                            p1 = y_row + cutlass.Int64(k) * cutlass.Int64(8 * out_b)
                            if cutlass.const_expr(same_16):
                                u0, u1, u2, u3 = op.ld_g_v4_b32(p0, l2_256b=use_l2, l1_na=True, nc=True)
                                op.st_g_v4_b32(p1, u0, u1, u2, u3)
                            else:
                                x0, x1, x2, x3, x4, x5, x6, x7 = _ld_rope_8(op, dt_in, p0, use_l2, l1_na=True, nc=True)
                                _st_rope_8(op, dt_out, p1, x0, x1, x2, x3, x4, x5, x6, x7)
                else:
                    if fast_full:
                        if tid_x < rot_v4:
                            h_idx = tid_x << cutlass.Uint32(2)
                            h_off = cutlass.Int64(tid_x) << cutlass.Int64(4)
                            c0, c1, c2, c3 = op.ld_g_v4_f32(cos_row + h_off, l2_256b=use_l2, nc=True)
                            s0, s1, s2, s3 = op.ld_g_v4_f32(sin_row + h_off, l2_256b=use_l2, nc=True)
                            col1 = h_idx + h_cos
                            a0, a1, a2, a3 = _ld_rope_4(op, dt_in, x_row + cutlass.Int64(h_idx) * cutlass.Int64(in_b), use_l2)
                            b0, b1, b2, b3 = _ld_rope_4(op, dt_in, x_row + cutlass.Int64(col1) * cutlass.Int64(in_b), use_l2)
                            r0, q0 = _rot_pair(op, a0, b0, c0, s0, sign)
                            r1, q1 = _rot_pair(op, a1, b1, c1, s1, sign)
                            r2, q2 = _rot_pair(op, a2, b2, c2, s2, sign)
                            r3, q3 = _rot_pair(op, a3, b3, c3, s3, sign)
                            _st_rope_4(op, dt_out, y_row + cutlass.Int64(h_idx) * cutlass.Int64(out_b), r0, r1, r2, r3)
                            _st_rope_4(op, dt_out, y_row + cutlass.Int64(col1) * cutlass.Int64(out_b), q0, q1, q2, q3)
                    else:
                        two_h = h_cos << cutlass.Uint32(1)
                        for ki in cutlass.range(cutlass.Int32(tid_x), cutlass.Int32(rot_v4), cutlass.Int32(ntid_x), unroll=1):
                            k = cutlass.Uint32(ki)
                            p0_i = k << cutlass.Uint32(2)
                            hq0 = op.mul_hi_u32(p0_i, h_mag)
                            chunk = (hq0 + ((p0_i - hq0) >> h_sh1)) >> h_sh2
                            h_idx = p0_i - chunk * h_cos
                            col0 = chunk * two_h + h_idx
                            col1 = col0 + h_cos
                            h_off = cutlass.Int64(h_idx) * cutlass.Int64(4)
                            c0, c1, c2, c3 = op.ld_g_v4_f32(cos_row + h_off, l2_256b=use_l2, nc=True)
                            s0, s1, s2, s3 = op.ld_g_v4_f32(sin_row + h_off, l2_256b=use_l2, nc=True)
                            a0, a1, a2, a3 = _ld_rope_4(op, dt_in, x_row + cutlass.Int64(col0) * cutlass.Int64(in_b), use_l2)
                            b0, b1, b2, b3 = _ld_rope_4(op, dt_in, x_row + cutlass.Int64(col1) * cutlass.Int64(in_b), use_l2)
                            r0, q0 = _rot_pair(op, a0, b0, c0, s0, sign)
                            r1, q1 = _rot_pair(op, a1, b1, c1, s1, sign)
                            r2, q2 = _rot_pair(op, a2, b2, c2, s2, sign)
                            r3, q3 = _rot_pair(op, a3, b3, c3, s3, sign)
                            _st_rope_4(op, dt_out, y_row + cutlass.Int64(col0) * cutlass.Int64(out_b), r0, r1, r2, r3)
                            _st_rope_4(op, dt_out, y_row + cutlass.Int64(col1) * cutlass.Int64(out_b), q0, q1, q2, q3)
                        rot_t4 = rot_total >> cutlass.Uint32(2)
                        c_t4 = c_dim >> cutlass.Uint32(2)
                        for ki in cutlass.range(cutlass.Int32(rot_t4 + tid_x), cutlass.Int32(c_t4), cutlass.Int32(ntid_x), unroll=1):
                            k = cutlass.Uint32(ki)
                            p0 = x_row + cutlass.Int64(k) * cutlass.Int64(4 * in_b)
                            p1 = y_row + cutlass.Int64(k) * cutlass.Int64(4 * out_b)
                            if cutlass.const_expr(same_16):
                                u0, u1 = op.ld_g_v2_b32(p0, l2_256b=use_l2)
                                op.st_g_v2_b32(p1, u0, u1)
                            else:
                                a0, a1, a2, a3 = _ld_rope_4(op, dt_in, p0, use_l2)
                                _st_rope_4(op, dt_out, p1, a0, a1, a2, a3)
            else:
                rot_pairs = rot_total >> cutlass.Uint32(1)
                two_h = h_cos << cutlass.Uint32(1)
                for ki in cutlass.range(cutlass.Int32(tid_x), cutlass.Int32(rot_pairs), cutlass.Int32(ntid_x), unroll=1):
                    k = cutlass.Uint32(ki)
                    hq0 = op.mul_hi_u32(k, h_mag)
                    chunk = (hq0 + ((k - hq0) >> h_sh1)) >> h_sh2
                    h_idx = k - chunk * h_cos
                    if cutlass.const_expr(interleaved):
                        col0 = k << cutlass.Uint32(1)
                        col1 = col0 + cutlass.Uint32(1)
                    else:
                        col0 = chunk * two_h + h_idx
                        col1 = col0 + h_cos
                    h_off = cutlass.Int64(h_idx) * cutlass.Int64(4)
                    c0 = op.ld_g_f32(cos_row + h_off)
                    s0 = op.ld_g_f32(sin_row + h_off)
                    x0 = _ld_act_scalar(op, dt_in, x_row + cutlass.Int64(col0) * cutlass.Int64(in_b))
                    x1 = _ld_act_scalar(op, dt_in, x_row + cutlass.Int64(col1) * cutlass.Int64(in_b))
                    y0, y1 = _rot_pair(op, x0, x1, c0, s0, sign)
                    _st_act_scalar(op, dt_out, y_row + cutlass.Int64(col0) * cutlass.Int64(out_b), y0)
                    _st_act_scalar(op, dt_out, y_row + cutlass.Int64(col1) * cutlass.Int64(out_b), y1)
                for ki in cutlass.range(cutlass.Int32(rot_total + tid_x), cutlass.Int32(c_dim), cutlass.Int32(ntid_x), unroll=1):
                    k = cutlass.Uint32(ki)
                    v = _ld_act_scalar(op, dt_in, x_row + cutlass.Int64(k) * cutlass.Int64(in_b))
                    _st_act_scalar(op, dt_out, y_row + cutlass.Int64(k) * cutlass.Int64(out_b), v)
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        m_dim: cutlass.Uint32,
        c_dim: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        rot_total: cutlass.Uint32,
        sign: cutlass.Float32,
        use_v4: cutlass.Uint32,
        t_mag: cutlass.Uint32,
        t_sh1: cutlass.Uint32,
        t_sh2: cutlass.Uint32,
        h_mag: cutlass.Uint32,
        h_sh1: cutlass.Uint32,
        h_sh2: cutlass.Uint32,
        gx: cutlass.Int32,
        bx: cutlass.Int32,
        by: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _rope_kern(
            x_ptr, cos_ptr, sin_ptr, out_ptr, m_dim, c_dim, t_dim, h_cos, rot_total, sign, use_v4,
            t_mag, t_sh1, t_sh2, h_mag, h_sh1, h_sh2,
        ).launch(grid=(gx, 1, 1), block=(bx, by, 1), stream=stream, use_pdl=pdl)

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(16),
        cutlass.Uint32(1),
        cutlass.Uint32(8),
        cutlass.Uint32(16),
        cutlass.Float32(1.0),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_qk_norm_rope_fwd(
    dt_io: str = "bfloat16",
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    vec2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for single-launch fused Q+K ``qk_norm_rope`` forward (4 warps/CTA, ``D <= 256``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_rms = norm == "rms"
    u_off = bool(unit_offset) and is_rms
    use_v2 = bool(vec2) and bool(interleaved)
    io_b = 4 if dt_io == "float32" else 2
    w_b = 4 if dt_w == "float32" else 2

    @cute.kernel
    def _qknr_fwd_kern(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        qw_ptr: cutlass.Int64,
        kw_ptr: cutlass.Int64,
        qo_ptr: cutlass.Int64,
        ko_ptr: cutlass.Int64,
        mq: cutlass.Uint32,
        mk: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        eps: cutlass.Float32,
        norm_scale: cutlass.Float32,
    ):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row_g = (cutlass.Uint32(cute.arch.block_idx()[0]) << cutlass.Uint32(2)) + warp
        m_tot = mq + mk
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()

        if row_g < m_tot:
            is_k = row_g >= mq
            row_loc = (row_g - mq) if is_k else row_g
            rd_x = k_ptr if is_k else q_ptr
            rd_y = ko_ptr if is_k else qo_ptr
            rd_w = kw_ptr if is_k else qw_ptr
            has_w = rd_w != cutlass.Int64(0)
            t_mask = t_dim - cutlass.Uint32(1)
            t_idx = (row_loc & t_mask) if ((t_dim & t_mask) == cutlass.Uint32(0)) else (row_loc % t_dim)
            row_off = cutlass.Int64(row_loc) * cutlass.Int64(d_dim) * cutlass.Int64(io_b)
            x_row = rd_x + row_off
            y_row = rd_y + row_off
            cs_off = cutlass.Int64(t_idx) * cutlass.Int64(h_cos) * cutlass.Int64(4)
            cos_row = cos_ptr + cs_off
            sin_row = sin_ptr + cs_off

            zf = cutlass.Float32(0.0)
            a0, b0, a1, b1, a2, b2, a3, b3 = zf, zf, zf, zf, zf, zf, zf, zf

            # Pass 1a: issue all x_row loads back-to-back to maximize DRAM MLP
            for ki in cutlass.range_constexpr(max_k):
                p = lane + cutlass.Uint32(32 * ki)
                is_rot = p < h_cos
                if cutlass.const_expr(interleaved):
                    col0 = p << cutlass.Uint32(1)
                    col1 = col0 + cutlass.Uint32(1)
                else:
                    col0 = p if is_rot else (p << cutlass.Uint32(1))
                    col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                ok0 = col0 < d_dim
                ok1 = col1 < d_dim
                va = zf
                vb = zf
                if cutlass.const_expr(use_v2):
                    if ok0:
                        va, vb = _ld_pair_raw(op, dt_io, x_row + cutlass.Int64(p) * cutlass.Int64(2 * io_b), nc=True)
                else:
                    if ok0:
                        va = _ld_act_scalar(op, dt_io, x_row + cutlass.Int64(col0) * cutlass.Int64(io_b))
                    if ok1:
                        vb = _ld_act_scalar(op, dt_io, x_row + cutlass.Int64(col1) * cutlass.Int64(io_b))
                if cutlass.const_expr(ki == 0):
                    a0, b0 = va, vb
                elif cutlass.const_expr(ki == 1):
                    a1, b1 = va, vb
                elif cutlass.const_expr(ki == 2):
                    a2, b2 = va, vb
                else:
                    a3, b3 = va, vb

            # Pass 1b: exact sum_sq reduction + rstd
            sum_sq = zf
            for ki in cutlass.range_constexpr(max_k):
                if cutlass.const_expr(ki == 0):
                    va, vb = a0, b0
                elif cutlass.const_expr(ki == 1):
                    va, vb = a1, b1
                elif cutlass.const_expr(ki == 2):
                    va, vb = a2, b2
                else:
                    va, vb = a3, b3
                sum_sq = op.fma_rn_f32(va, va, sum_sq)
                sum_sq = op.fma_rn_f32(vb, vb, sum_sq)

            sum_sq = _warp_reduce_sum_f32(op, sum_sq)
            denom = op.ao.sqrt_rn_f32(op.fma_rn_f32(sum_sq, norm_scale, eps))
            rstd = op.div_rn_f32(cutlass.Float32(1.0), denom)

            # Pass 2a: scale by rstd in-place
            a0, b0 = op.mul_rn_f32(a0, rstd), op.mul_rn_f32(b0, rstd)
            if cutlass.const_expr(max_k >= 2):
                a1, b1 = op.mul_rn_f32(a1, rstd), op.mul_rn_f32(b1, rstd)
            if cutlass.const_expr(max_k >= 3):
                a2, b2 = op.mul_rn_f32(a2, rstd), op.mul_rn_f32(b2, rstd)
            if cutlass.const_expr(max_k >= 4):
                a3, b3 = op.mul_rn_f32(a3, rstd), op.mul_rn_f32(b3, rstd)

            # Pass 2b: optional RMSNorm weight (single branch, all weight loads before any store)
            if cutlass.const_expr(is_rms):
                if has_w:
                    for ki in cutlass.range_constexpr(max_k):
                        p = lane + cutlass.Uint32(32 * ki)
                        is_rot = p < h_cos
                        if cutlass.const_expr(interleaved):
                            col0 = p << cutlass.Uint32(1)
                            col1 = col0 + cutlass.Uint32(1)
                        else:
                            col0 = p if is_rot else (p << cutlass.Uint32(1))
                            col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                        ok0 = col0 < d_dim
                        ok1 = col1 < d_dim
                        w0 = zf
                        w1 = zf
                        if cutlass.const_expr(use_v2):
                            if ok0:
                                w0, w1 = _ld_pair_raw(op, dt_w, rd_w + cutlass.Int64(p) * cutlass.Int64(2 * w_b), nc=True)
                        else:
                            if ok0:
                                w0 = _ld_act_scalar(op, dt_w, rd_w + cutlass.Int64(col0) * cutlass.Int64(w_b))
                            if ok1:
                                w1 = _ld_act_scalar(op, dt_w, rd_w + cutlass.Int64(col1) * cutlass.Int64(w_b))
                        if cutlass.const_expr(u_off):
                            w0 = w0 + cutlass.Float32(1.0)
                            w1 = w1 + cutlass.Float32(1.0)
                        if cutlass.const_expr(ki == 0):
                            a0, b0 = op.mul_rn_f32(a0, w0), op.mul_rn_f32(b0, w1)
                        elif cutlass.const_expr(ki == 1):
                            a1, b1 = op.mul_rn_f32(a1, w0), op.mul_rn_f32(b1, w1)
                        elif cutlass.const_expr(ki == 2):
                            a2, b2 = op.mul_rn_f32(a2, w0), op.mul_rn_f32(b2, w1)
                        else:
                            a3, b3 = op.mul_rn_f32(a3, w0), op.mul_rn_f32(b3, w1)

            # Pass 2c: RoPE rotation (all cos/sin loads before any store)
            for ki in cutlass.range_constexpr(max_k):
                p = lane + cutlass.Uint32(32 * ki)
                if p < h_cos:
                    p_off = cutlass.Int64(p) * cutlass.Int64(4)
                    c = op.ld_g_f32(cos_row + p_off, nc=True)
                    s = op.ld_g_f32(sin_row + p_off, nc=True)
                    if cutlass.const_expr(ki == 0):
                        u0, u1 = a0, b0
                        a0 = op.fma_rn_f32(u1, -s, op.mul_rn_f32(u0, c))
                        b0 = op.fma_rn_f32(u0, s, op.mul_rn_f32(u1, c))
                    elif cutlass.const_expr(ki == 1):
                        u0, u1 = a1, b1
                        a1 = op.fma_rn_f32(u1, -s, op.mul_rn_f32(u0, c))
                        b1 = op.fma_rn_f32(u0, s, op.mul_rn_f32(u1, c))
                    elif cutlass.const_expr(ki == 2):
                        u0, u1 = a2, b2
                        a2 = op.fma_rn_f32(u1, -s, op.mul_rn_f32(u0, c))
                        b2 = op.fma_rn_f32(u0, s, op.mul_rn_f32(u1, c))
                    else:
                        u0, u1 = a3, b3
                        a3 = op.fma_rn_f32(u1, -s, op.mul_rn_f32(u0, c))
                        b3 = op.fma_rn_f32(u0, s, op.mul_rn_f32(u1, c))

            # Pass 2d: issue all y_row stores back-to-back
            for ki in cutlass.range_constexpr(max_k):
                p = lane + cutlass.Uint32(32 * ki)
                is_rot = p < h_cos
                if cutlass.const_expr(interleaved):
                    col0 = p << cutlass.Uint32(1)
                    col1 = col0 + cutlass.Uint32(1)
                else:
                    col0 = p if is_rot else (p << cutlass.Uint32(1))
                    col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                ok0 = col0 < d_dim
                ok1 = col1 < d_dim
                if cutlass.const_expr(ki == 0):
                    y0, y1 = a0, b0
                elif cutlass.const_expr(ki == 1):
                    y0, y1 = a1, b1
                elif cutlass.const_expr(ki == 2):
                    y0, y1 = a2, b2
                else:
                    y0, y1 = a3, b3
                if cutlass.const_expr(use_v2):
                    if ok0:
                        _st_pair_raw(op, dt_io, y_row + cutlass.Int64(p) * cutlass.Int64(2 * io_b), y0, y1)
                else:
                    if ok0:
                        _st_act_scalar(op, dt_io, y_row + cutlass.Int64(col0) * cutlass.Int64(io_b), y0)
                    if ok1:
                        _st_act_scalar(op, dt_io, y_row + cutlass.Int64(col1) * cutlass.Int64(io_b), y1)

        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        qw_ptr: cutlass.Int64,
        kw_ptr: cutlass.Int64,
        qo_ptr: cutlass.Int64,
        ko_ptr: cutlass.Int64,
        mq: cutlass.Uint32,
        mk: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        eps: cutlass.Float32,
        norm_scale: cutlass.Float32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _qknr_fwd_kern(
            q_ptr, k_ptr, cos_ptr, sin_ptr, qw_ptr, kw_ptr, qo_ptr, ko_ptr,
            mq, mk, t_dim, d_dim, h_cos, eps, norm_scale,
        ).launch(grid=(gx, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=pdl)

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(32),
        cutlass.Float32(1e-6),
        cutlass.Float32(1.0 / 64.0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_qk_norm_rope_bwd(
    dt_x: str = "bfloat16",
    dt_dy: str = "bfloat16",
    dt_dx: str = "bfloat16",
    dt_w: str = "float32",
    norm: str = "rms",
    unit_offset: bool = False,
    interleaved: bool = True,
    max_k: int = 2,
    need_dw: bool = True,
    vec2: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for fused persistent Q+K ``qk_norm_rope`` backward (0 ``rstd`` scratch, deterministic SMEM fold)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    op = _ops()
    is_rms = norm == "rms"
    eff_need_dw = bool(need_dw) and is_rms
    u_off = bool(unit_offset) and is_rms
    use_v2 = bool(vec2) and bool(interleaved)
    xb = 4 if dt_x == "float32" else 2
    dyb = 4 if dt_dy == "float32" else 2
    dxb = 4 if dt_dx == "float32" else 2
    wb = 4 if dt_w == "float32" else 2
    sm_warp_elems = 2 * max_k * 32

    @cute.kernel
    def _qknr_bwd_kern(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        qw_ptr: cutlass.Int64,
        kw_ptr: cutlass.Int64,
        dqo_ptr: cutlass.Int64,
        dko_ptr: cutlass.Int64,
        dq_ptr: cutlass.Int64,
        dk_ptr: cutlass.Int64,
        dwqp_ptr: cutlass.Int64,
        dwkp_ptr: cutlass.Int64,
        mq: cutlass.Uint32,
        mk: cutlass.Uint32,
        gx_q: cutlass.Uint32,
        gx_k: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        eps: cutlass.Float32,
        norm_scale: cutlass.Float32,
    ):
        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_wait()

        if cutlass.const_expr(eff_need_dw):
            smem = SmemAllocator()
            sm_dw = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4 * sm_warp_elems,)), byte_alignment=16)

        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])

        is_k = cta_x >= gx_q
        cta_loc = (cta_x - gx_q) if is_k else cta_x
        gx_br = gx_k if is_k else gx_q
        m_br = mk if is_k else mq
        rd_x = k_ptr if is_k else q_ptr
        rd_dy = dko_ptr if is_k else dqo_ptr
        rd_dx = dk_ptr if is_k else dq_ptr
        rd_w = kw_ptr if is_k else qw_ptr
        rd_dwp = dwkp_ptr if is_k else dwqp_ptr
        has_dx = rd_dx != cutlass.Int64(0)
        has_w = rd_w != cutlass.Int64(0)
        has_dwp = rd_dwp != cutlass.Int64(0)

        zf = cutlass.Float32(0.0)
        one = cutlass.Float32(1.0)
        dw0_0, dw1_0, dw0_1, dw1_1, dw0_2, dw1_2, dw0_3, dw1_3 = zf, zf, zf, zf, zf, zf, zf, zf
        w0_0, w1_0, w0_1, w1_1, w0_2, w1_2, w0_3, w1_3 = one, one, one, one, one, one, one, one

        # Hoist weight vector once per CTA into registers
        if cutlass.const_expr(is_rms):
            if has_w:
                for ki in cutlass.range_constexpr(max_k):
                    p = lane + cutlass.Uint32(32 * ki)
                    is_rot = p < h_cos
                    if cutlass.const_expr(interleaved):
                        col0 = p << cutlass.Uint32(1)
                        col1 = col0 + cutlass.Uint32(1)
                    else:
                        col0 = p if is_rot else (p << cutlass.Uint32(1))
                        col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                    ok0 = col0 < d_dim
                    ok1 = col1 < d_dim
                    wa = zf
                    wb_v = zf
                    if cutlass.const_expr(use_v2):
                        if ok0:
                            wa, wb_v = _ld_pair_raw(op, dt_w, rd_w + cutlass.Int64(p) * cutlass.Int64(2 * wb))
                    else:
                        if ok0:
                            wa = _ld_act_scalar(op, dt_w, rd_w + cutlass.Int64(col0) * cutlass.Int64(wb))
                        if ok1:
                            wb_v = _ld_act_scalar(op, dt_w, rd_w + cutlass.Int64(col1) * cutlass.Int64(wb))
                    if cutlass.const_expr(u_off):
                        wa = wa + one
                        wb_v = wb_v + one
                    if cutlass.const_expr(ki == 0):
                        w0_0, w1_0 = wa, wb_v
                    elif cutlass.const_expr(ki == 1):
                        w0_1, w1_1 = wa, wb_v
                    elif cutlass.const_expr(ki == 2):
                        w0_2, w1_2 = wa, wb_v
                    else:
                        w0_3, w1_3 = wa, wb_v

        row_loc = (cta_loc << cutlass.Uint32(2)) + warp
        row_step = gx_br << cutlass.Uint32(2)
        while row_loc < m_br:
            t_idx = row_loc % t_dim
            row_elem = cutlass.Int64(row_loc) * cutlass.Int64(d_dim)
            x_row = rd_x + row_elem * cutlass.Int64(xb)
            dy_row = rd_dy + row_elem * cutlass.Int64(dyb)
            dx_row = rd_dx + row_elem * cutlass.Int64(dxb)
            cs_off = cutlass.Int64(t_idx) * cutlass.Int64(h_cos) * cutlass.Int64(4)
            cos_row = cos_ptr + cs_off
            sin_row = sin_ptr + cs_off

            sum_sq = zf
            a0, b0, a1, b1, a2, b2, a3, b3 = zf, zf, zf, zf, zf, zf, zf, zf
            g0_0, g1_0, g0_1, g1_1, g0_2, g1_2, g0_3, g1_3 = zf, zf, zf, zf, zf, zf, zf, zf

            for ki in cutlass.range_constexpr(max_k):
                p = lane + cutlass.Uint32(32 * ki)
                is_rot = p < h_cos
                if cutlass.const_expr(interleaved):
                    col0 = p << cutlass.Uint32(1)
                    col1 = col0 + cutlass.Uint32(1)
                else:
                    col0 = p if is_rot else (p << cutlass.Uint32(1))
                    col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                ok0 = col0 < d_dim
                ok1 = col1 < d_dim
                va = zf
                vb = zf
                ga = zf
                gb = zf
                if cutlass.const_expr(use_v2):
                    if ok0:
                        va, vb = _ld_pair_raw(op, dt_x, x_row + cutlass.Int64(p) * cutlass.Int64(2 * xb))
                        ga, gb = _ld_pair_raw(op, dt_dy, dy_row + cutlass.Int64(p) * cutlass.Int64(2 * dyb))
                else:
                    if ok0:
                        va = _ld_act_scalar(op, dt_x, x_row + cutlass.Int64(col0) * cutlass.Int64(xb))
                        ga = _ld_act_scalar(op, dt_dy, dy_row + cutlass.Int64(col0) * cutlass.Int64(dyb))
                    if ok1:
                        vb = _ld_act_scalar(op, dt_x, x_row + cutlass.Int64(col1) * cutlass.Int64(xb))
                        gb = _ld_act_scalar(op, dt_dy, dy_row + cutlass.Int64(col1) * cutlass.Int64(dyb))
                sum_sq = op.fma_rn_f32(va, va, sum_sq)
                sum_sq = op.fma_rn_f32(vb, vb, sum_sq)
                if is_rot:
                    p_off = cutlass.Int64(p) * cutlass.Int64(4)
                    c = op.ld_g_f32(cos_row + p_off)
                    s = op.ld_g_f32(sin_row + p_off)
                    t0 = op.fma_rn_f32(gb, s, op.mul_rn_f32(ga, c))
                    t1 = op.fma_rn_f32(ga, -s, op.mul_rn_f32(gb, c))
                    ga = t0
                    gb = t1
                if cutlass.const_expr(ki == 0):
                    a0, b0, g0_0, g1_0 = va, vb, ga, gb
                elif cutlass.const_expr(ki == 1):
                    a1, b1, g0_1, g1_1 = va, vb, ga, gb
                elif cutlass.const_expr(ki == 2):
                    a2, b2, g0_2, g1_2 = va, vb, ga, gb
                else:
                    a3, b3, g0_3, g1_3 = va, vb, ga, gb

            sum_sq = _warp_reduce_sum_f32(op, sum_sq)
            denom = op.ao.sqrt_rn_f32(op.fma_rn_f32(sum_sq, norm_scale, eps))
            rstd = op.div_rn_f32(one, denom)

            # x_hat = x * rstd and accumulate dw
            a0 = op.mul_rn_f32(a0, rstd)
            b0 = op.mul_rn_f32(b0, rstd)
            if cutlass.const_expr(eff_need_dw):
                dw0_0 = op.fma_rn_f32(g0_0, a0, dw0_0)
                dw1_0 = op.fma_rn_f32(g1_0, b0, dw1_0)
            if cutlass.const_expr(max_k >= 2):
                a1 = op.mul_rn_f32(a1, rstd)
                b1 = op.mul_rn_f32(b1, rstd)
                if cutlass.const_expr(eff_need_dw):
                    dw0_1 = op.fma_rn_f32(g0_1, a1, dw0_1)
                    dw1_1 = op.fma_rn_f32(g1_1, b1, dw1_1)
            if cutlass.const_expr(max_k >= 3):
                a2 = op.mul_rn_f32(a2, rstd)
                b2 = op.mul_rn_f32(b2, rstd)
                if cutlass.const_expr(eff_need_dw):
                    dw0_2 = op.fma_rn_f32(g0_2, a2, dw0_2)
                    dw1_2 = op.fma_rn_f32(g1_2, b2, dw1_2)
            if cutlass.const_expr(max_k >= 4):
                a3 = op.mul_rn_f32(a3, rstd)
                b3 = op.mul_rn_f32(b3, rstd)
                if cutlass.const_expr(eff_need_dw):
                    dw0_3 = op.fma_rn_f32(g0_3, a3, dw0_3)
                    dw1_3 = op.fma_rn_f32(g1_3, b3, dw1_3)

            if has_dx:
                if cutlass.const_expr(is_rms):
                    g0_0 = op.mul_rn_f32(g0_0, w0_0)
                    g1_0 = op.mul_rn_f32(g1_0, w1_0)
                    if cutlass.const_expr(max_k >= 2):
                        g0_1 = op.mul_rn_f32(g0_1, w0_1)
                        g1_1 = op.mul_rn_f32(g1_1, w1_1)
                    if cutlass.const_expr(max_k >= 3):
                        g0_2 = op.mul_rn_f32(g0_2, w0_2)
                        g1_2 = op.mul_rn_f32(g1_2, w1_2)
                    if cutlass.const_expr(max_k >= 4):
                        g0_3 = op.mul_rn_f32(g0_3, w0_3)
                        g1_3 = op.mul_rn_f32(g1_3, w1_3)
                dot = op.fma_rn_f32(g0_0, a0, op.fma_rn_f32(g1_0, b0, zf))
                if cutlass.const_expr(max_k >= 2):
                    dot = op.fma_rn_f32(g0_1, a1, op.fma_rn_f32(g1_1, b1, dot))
                if cutlass.const_expr(max_k >= 3):
                    dot = op.fma_rn_f32(g0_2, a2, op.fma_rn_f32(g1_2, b2, dot))
                if cutlass.const_expr(max_k >= 4):
                    dot = op.fma_rn_f32(g0_3, a3, op.fma_rn_f32(g1_3, b3, dot))
                dot = op.mul_rn_f32(_warp_reduce_sum_f32(op, dot), norm_scale)

                for ki in cutlass.range_constexpr(max_k):
                    p = lane + cutlass.Uint32(32 * ki)
                    is_rot = p < h_cos
                    if cutlass.const_expr(interleaved):
                        col0 = p << cutlass.Uint32(1)
                        col1 = col0 + cutlass.Uint32(1)
                    else:
                        col0 = p if is_rot else (p << cutlass.Uint32(1))
                        col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                    ok0 = col0 < d_dim
                    ok1 = col1 < d_dim
                    if cutlass.const_expr(ki == 0):
                        xa, xb_v, ga, gb = a0, b0, g0_0, g1_0
                    elif cutlass.const_expr(ki == 1):
                        xa, xb_v, ga, gb = a1, b1, g0_1, g1_1
                    elif cutlass.const_expr(ki == 2):
                        xa, xb_v, ga, gb = a2, b2, g0_2, g1_2
                    else:
                        xa, xb_v, ga, gb = a3, b3, g0_3, g1_3
                    dx0 = op.mul_rn_f32(op.fma_rn_f32(-xa, dot, ga), rstd)
                    dx1 = op.mul_rn_f32(op.fma_rn_f32(-xb_v, dot, gb), rstd)
                    if cutlass.const_expr(use_v2):
                        if ok0:
                            _st_pair_raw(op, dt_dx, dx_row + cutlass.Int64(p) * cutlass.Int64(2 * dxb), dx0, dx1)
                    else:
                        if ok0:
                            _st_act_scalar(op, dt_dx, dx_row + cutlass.Int64(col0) * cutlass.Int64(dxb), dx0)
                        if ok1:
                            _st_act_scalar(op, dt_dx, dx_row + cutlass.Int64(col1) * cutlass.Int64(dxb), dx1)

            row_loc = row_loc + row_step

        # CTA-uniform 4-warp deterministic fold -> dw_part[cta_loc, 0..D-1]
        if cutlass.const_expr(eff_need_dw):
            if has_dwp:
                w_base = cutlass.Int32(warp) * cutlass.Int32(sm_warp_elems) + cutlass.Int32(lane)
                sm_dw[w_base] = dw0_0
                sm_dw[w_base + cutlass.Int32(32)] = dw1_0
                if cutlass.const_expr(max_k >= 2):
                    sm_dw[w_base + cutlass.Int32(64)] = dw0_1
                    sm_dw[w_base + cutlass.Int32(96)] = dw1_1
                if cutlass.const_expr(max_k >= 3):
                    sm_dw[w_base + cutlass.Int32(128)] = dw0_2
                    sm_dw[w_base + cutlass.Int32(160)] = dw1_2
                if cutlass.const_expr(max_k >= 4):
                    sm_dw[w_base + cutlass.Int32(192)] = dw0_3
                    sm_dw[w_base + cutlass.Int32(224)] = dw1_3
                cute.arch.sync_threads()
                if warp == cutlass.Uint32(0):
                    dwp_row = rd_dwp + cutlass.Int64(cta_loc) * cutlass.Int64(d_dim) * cutlass.Int64(4)
                    for ki in cutlass.range_constexpr(max_k):
                        p = lane + cutlass.Uint32(32 * ki)
                        is_rot = p < h_cos
                        if cutlass.const_expr(interleaved):
                            col0 = p << cutlass.Uint32(1)
                            col1 = col0 + cutlass.Uint32(1)
                        else:
                            col0 = p if is_rot else (p << cutlass.Uint32(1))
                            col1 = (p + h_cos) if is_rot else ((p << cutlass.Uint32(1)) + cutlass.Uint32(1))
                        ok0 = col0 < d_dim
                        ok1 = col1 < d_dim
                        if cutlass.const_expr(ki == 0):
                            s0, s1 = dw0_0, dw1_0
                        elif cutlass.const_expr(ki == 1):
                            s0, s1 = dw0_1, dw1_1
                        elif cutlass.const_expr(ki == 2):
                            s0, s1 = dw0_2, dw1_2
                        else:
                            s0, s1 = dw0_3, dw1_3
                        for wi in cutlass.range_constexpr(3):
                            base_w = cutlass.Int32((wi + 1) * sm_warp_elems + (2 * ki) * 32) + cutlass.Int32(lane)
                            s0 = s0 + sm_dw[base_w]
                            s1 = s1 + sm_dw[base_w + cutlass.Int32(32)]
                        if cutlass.const_expr(use_v2):
                            if ok0:
                                _st_pair_raw(op, "float32", dwp_row + cutlass.Int64(p) * cutlass.Int64(8), s0, s1)
                        else:
                            if ok0:
                                op.st_g_f32(dwp_row + cutlass.Int64(col0) * cutlass.Int64(4), s0)
                            if ok1:
                                op.st_g_f32(dwp_row + cutlass.Int64(col1) * cutlass.Int64(4), s1)

        if cutlass.const_expr(pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        cos_ptr: cutlass.Int64,
        sin_ptr: cutlass.Int64,
        qw_ptr: cutlass.Int64,
        kw_ptr: cutlass.Int64,
        dqo_ptr: cutlass.Int64,
        dko_ptr: cutlass.Int64,
        dq_ptr: cutlass.Int64,
        dk_ptr: cutlass.Int64,
        dwqp_ptr: cutlass.Int64,
        dwkp_ptr: cutlass.Int64,
        mq: cutlass.Uint32,
        mk: cutlass.Uint32,
        gx_q: cutlass.Uint32,
        gx_k: cutlass.Uint32,
        t_dim: cutlass.Uint32,
        d_dim: cutlass.Uint32,
        h_cos: cutlass.Uint32,
        eps: cutlass.Float32,
        norm_scale: cutlass.Float32,
        gx_tot: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _qknr_bwd_kern(
            q_ptr, k_ptr, cos_ptr, sin_ptr, qw_ptr, kw_ptr,
            dqo_ptr, dko_ptr, dq_ptr, dk_ptr, dwqp_ptr, dwkp_ptr,
            mq, mk, gx_q, gx_k, t_dim, d_dim, h_cos, eps, norm_scale,
        ).launch(grid=(gx_tot, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=pdl)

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
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(32),
        cutlass.Float32(1e-6),
        cutlass.Float32(1.0 / 64.0),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args
