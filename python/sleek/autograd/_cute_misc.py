# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (FrontendNext) factories for Wave 2A autograd kernels (Group 1).

Covers:
  - Partial reductions & CE backward (``_reduce.py``):
    ``partial_dw_reduce``, ``partial_dw_reduce_v4``, ``xent_bwd_vec4``
  - 2-stage SM-scaled PDL column sum (``_colsum.py``): ``colsum_part``
  - Sequence / channel & L2-norm kernels (``_misc.py``):
    ``resize_last_dim``, ``causal_shift``, ``reduce_last``, ``broadcast_last``,
    ``shift``, ``l2_norm_{fwd,bwd}``, ``l2_norm_{fwd,bwd}_warp``
  - Gated RMSNorm fwd / bwd (``_rmsnorm_gated.py``):
    ``rms_norm_gated_fwd``, ``rms_norm_gated_bwd``

Also exports the shared lazy ``_ops()`` primitive table reused by ``_cute_norms.py``.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0
``FrontendNext`` resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
All ``cutlass`` / ``cuda.bindings`` imports are strictly lazy inside functions.
"""

import math

_LOG2_E_F = float(1.0 / math.log(2.0))
_NEG_LOG2_E_F = float(-1.0 / math.log(2.0))
_RCP_448_F = float(1.0 / 448.0)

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
    def ld_g_u16(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.u16 {{$w0}}, [{{$r0}}];",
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
    def ld_g_b32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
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
    def ld_g_u32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.u32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Int64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_s32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_s64(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s64 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int64],
            read_only_args=[cutlass.Int64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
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
    def ld_g_v2_f32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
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
    def ld_g_v4_b32(addr, *, l2_256b: bool = False, l1_na: bool = False, loc=None, ip=None):
        mod = (".L1::no_allocate" if l1_na else "") + (".L2::256B" if l2_256b else "")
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
    def ld_g_v4_f32(addr, *, l2_256b: bool = False, l1_na: bool = False, loc=None, ip=None):
        mod = (".L1::no_allocate" if l1_na else "") + (".L2::256B" if l2_256b else "")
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

    # ---- Named CTA barrier with compile-time thread count (guarantees BAR.SYNC R<n>, 0xNN) ----

    @dsl_user_op
    def bar_sync_id_const(bar_id, num_threads: int, *, loc=None, ip=None):
        _arch.inline_ptx(
            f"bar.sync {{$r0}}, {int(num_threads)};",
            read_only_args=[cutlass.Int32(bar_id)],
            loc=loc,
            ip=ip,
        )

    # ---- Pure conversions & arithmetic (ALL has_side_effects=False!) ----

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
    def rcp_rn_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "rcp.rn.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def rcp_approx_noftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "rcp.approx.f32 {$w0}, {$r0};",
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
    def add_rn_f32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "add.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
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
    def selp_eq_zero(cond_x, val_eq, val_ne, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.eq.f32 p, {$r0}, 0f00000000; selp.f32 {$w0}, {$r1}, {$r2}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(cond_x), cutlass.Float32(val_eq), cutlass.Float32(val_ne)],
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
    def min_u32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "min.u32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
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
    def keep_i64(val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "/* keep {$r0} */",
            read_only_args=[cutlass.Int64(val)],
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def keep_f32(val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "/* keep {$r0} */",
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    class _OpsNS:
        pass

    ns = _OpsNS()
    ns.ao = ao
    ns.cute = cute
    ns.keep_i64 = keep_i64
    ns.keep_f32 = keep_f32
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_b32 = ld_g_b32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_u32 = ld_g_u32
    ns.st_g_u32 = st_g_u32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_s64 = ld_g_s64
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
    ns.bar_sync_id_const = bar_sync_id_const
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.unpack_f16x2 = unpack_f16x2
    ns.pack_f16x2 = pack_f16x2
    ns.unpack_f16_u16 = unpack_f16_u16
    ns.pack_f16_u16 = pack_f16_u16
    ns.rcp_rn_f32 = rcp_rn_f32
    ns.rcp_approx_noftz_f32 = rcp_approx_noftz_f32
    ns.div_rn_f32 = div_rn_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.mul_rn_f32 = mul_rn_f32
    ns.add_rn_f32 = add_rn_f32
    ns.abs_f32 = abs_f32
    ns.selp_ge_zero = selp_ge_zero
    ns.selp_eq_zero = selp_eq_zero
    ns.max_nan_bf16x2 = max_nan_bf16x2
    ns.cvt_rp_ue8m0_u32 = cvt_rp_ue8m0_u32
    ns.ue8m0_inv_scale_f32 = ue8m0_inv_scale_f32
    ns.pack_e4m3x4 = pack_e4m3x4
    ns.min_u32 = min_u32
    ns.mul_hi_u32 = mul_hi_u32
    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# Shared trace-time helper functions (inlined by FrontendNext)
# ---------------------------------------------------------------------------


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def _unpack_16x2(op, dt: str, u):
    if dt == "bfloat16":
        return op.unpack_bf16x2(u)
    return op.unpack_f16x2(u)


def _pack_16x2(op, dt: str, lo, hi):
    if dt == "bfloat16":
        return op.pack_bf16x2(lo, hi)
    return op.pack_f16x2(lo, hi)


def _ld_elem(op, dt: str, addr, l2_256b: bool = False):
    if dt == "bfloat16":
        return op.unpack_bf16_u16(op.ld_g_u16(addr, l2_256b=l2_256b))
    if dt == "float16":
        return op.unpack_f16_u16(op.ld_g_u16(addr, l2_256b=l2_256b))
    return op.ld_g_f32(addr, l2_256b=l2_256b)


def _st_elem(op, dt: str, addr, val):
    if dt == "bfloat16":
        op.st_g_u16(addr, op.pack_bf16_u16(val))
    elif dt == "float16":
        op.st_g_u16(addr, op.pack_f16_u16(val))
    else:
        op.st_g_f32(addr, val)


def _ld_4(op, dt: str, addr, l2_256b: bool = False):
    if dt in ("bfloat16", "float16"):
        u0, u1 = op.ld_g_v2_b32(addr, l2_256b=l2_256b)
        f0, f1 = _unpack_16x2(op, dt, u0)
        f2, f3 = _unpack_16x2(op, dt, u1)
        return f0, f1, f2, f3
    return op.ld_g_v4_f32(addr, l2_256b=l2_256b)


def _st_4(op, dt: str, addr, f0, f1, f2, f3):
    if dt in ("bfloat16", "float16"):
        u0 = _pack_16x2(op, dt, f0, f1)
        u1 = _pack_16x2(op, dt, f2, f3)
        op.st_g_v2_b32(addr, u0, u1)
    else:
        op.st_g_v4_f32(addr, f0, f1, f2, f3)


def _warp_reduce_sum(op, val):
    val = val + op.ao.shfl_bfly_mask(val, 16)
    val = val + op.ao.shfl_bfly_mask(val, 8)
    val = val + op.ao.shfl_bfly_mask(val, 4)
    val = val + op.ao.shfl_bfly_mask(val, 2)
    val = val + op.ao.shfl_bfly_mask(val, 1)
    return val


def _cta_reduce_sum_256(op, cutlass, cute, val, sm_buf, lane, warp):
    @cute.jit
    def _fn(v, sb, ln, wp):
        v = _warp_reduce_sum(op, v)
        if ln == cutlass.Uint32(0):
            sb[cutlass.Int32(wp)] = v
        cute.arch.sync_threads()
        tot = sb[0]
        for wi in cutlass.range_constexpr(1, 8):
            tot = tot + sb[wi]
        return tot

    return _fn(val, sm_buf, lane, warp)


def _cta_pingpong_sum_256(op, cutlass, cute, val, sm_red, lane, warp, ping):
    @cute.jit
    def _fn(v, sr, ln, wp, pg):
        v = _warp_reduce_sum(op, v)
        if ln == cutlass.Uint32(0):
            sr[cutlass.Int32(pg + wp)] = v
        cute.arch.sync_threads()
        base = cutlass.Int32(pg)
        tot = sr[base]
        for wi in cutlass.range_constexpr(1, 8):
            tot = tot + sr[base + cutlass.Int32(wi)]
        return tot, pg ^ cutlass.Uint32(8)

    return _fn(val, sm_red, lane, warp, ping)


def _silu_bwd_scalar(op, cutlass, zv, need_dsilu: bool):
    az = op.mul_rn_f32(op.abs_f32(zv), cutlass.Float32(_NEG_LOG2_E_F))
    ev = op.ao.ex2_noftz_f32(az)
    invv = op.rcp_approx_noftz_f32(op.add_rn_f32(ev, cutlass.Float32(1.0)))
    sev = op.mul_rn_f32(ev, invv)
    sig = op.selp_ge_zero(zv, invv, sev)
    siluv = op.selp_eq_zero(sig, cutlass.Float32(0.0), op.mul_rn_f32(zv, sig))
    if need_dsilu:
        prod = op.mul_rn_f32(invv, sev)
        dsilu = op.selp_eq_zero(prod, sig, op.fma_rn_f32(zv, prod, sig))
        return siluv, dsilu
    return siluv, cutlass.Float32(0.0)


# =============================================================================
# 1. Partial reductions & CE backward (_reduce.py)
# =============================================================================


def make_partial_dw_reduce(dt_out: str = "float32"):
    """CuTe DSL factory for 4x-pipelined deterministic ascending ``partial_dw_reduce``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()

    @cute.kernel
    def _partial_dw_reduce_kern(
        p_part: cutlass.Int64,
        p_out: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_d: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        col = cta * cutlass.Uint32(256) + tid
        stride = cutlass.Int64(p_d) << cutlass.Int64(2)
        off = p_part + (cutlass.Int64(col) << cutlass.Int64(2))
        rows4 = p_rows & cutlass.Uint32(0xFFFFFFFC)

        op.ao.griddepcontrol_wait()

        if col < p_d:
            acc = cutlass.Float32(0.0)
            r = cutlass.Uint32(0)
            while r < rows4:
                v0 = op.ld_g_f32(off)
                off = off + stride
                v1 = op.ld_g_f32(off)
                off = off + stride
                v2 = op.ld_g_f32(off)
                off = off + stride
                v3 = op.ld_g_f32(off)
                off = off + stride
                acc = acc + v0
                acc = acc + v1
                acc = acc + v2
                acc = acc + v3
                r = r + cutlass.Uint32(4)
            while r < p_rows:
                v0 = op.ld_g_f32(off)
                acc = acc + v0
                off = off + stride
                r = r + cutlass.Uint32(1)
            if cutlass.const_expr(dt_out in ("bfloat16", "float16")):
                out_ptr = p_out + (cutlass.Int64(col) << cutlass.Int64(1))
                _st_elem(op, dt_out, out_ptr, acc)
            else:
                out_ptr = p_out + (cutlass.Int64(col) << cutlass.Int64(2))
                op.st_g_f32(out_ptr, acc)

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
        _partial_dw_reduce_kern(p_part, p_out, p_rows, p_d).launch(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dt_out": dt_out}


def make_partial_dw_reduce_v4(accum: bool = False, pdl: bool = True):
    """CuTe DSL factory for vectorized 128-bit ``v4.f32`` deterministic split-K reducer."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    do_accum = bool(accum)
    use_pdl = bool(pdl)

    @cute.kernel
    def _partial_dw_reduce_v4_kern(
        p_part: cutlass.Int64,
        p_out: cutlass.Int64,
        p_split_k: cutlass.Uint32,
        p_numel: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        g = cta * cutlass.Uint32(256) + tid
        idx = g << cutlass.Uint32(2)
        stride = cutlass.Int64(p_numel) << cutlass.Int64(2)
        sk4 = p_split_k & cutlass.Uint32(0xFFFFFFFC)
        aln = (cutlass.Uint32(p_part) | cutlass.Uint32(p_out)) & cutlass.Uint32(15)
        is_v4 = (aln | (p_numel & cutlass.Uint32(3))) == cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if idx < p_numel:
            if is_v4:
                off = cutlass.Int64(g) << cutlass.Int64(4)
                ptr = p_part + off
                out_ptr = p_out + off
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                s = cutlass.Uint32(0)
                while s < sk4:
                    v00, v01, v02, v03 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v10, v11, v12, v13 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v20, v21, v22, v23 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v30, v31, v32, v33 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v00, v01))
                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v02, v03))
                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v10, v11))
                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v12, v13))
                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v20, v21))
                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v22, v23))
                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v30, v31))
                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v32, v33))
                    s = s + cutlass.Uint32(4)
                while s < p_split_k:
                    v00, v01, v02, v03 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v00, v01))
                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v02, v03))
                    s = s + cutlass.Uint32(1)
                if cutlass.const_expr(do_accum):
                    o0, o1, o2, o3 = op.ld_g_v4_f32(out_ptr)
                    a0, a1 = cute.arch.add_packed_f32x2((o0, o1), (a0, a1))
                    a2, a3 = cute.arch.add_packed_f32x2((o2, o3), (a2, a3))
                op.st_g_v4_f32(out_ptr, a0, a1, a2, a3)
            else:
                if idx + cutlass.Uint32(3) < p_numel:
                    off = cutlass.Int64(idx) << cutlass.Int64(2)
                    ptr = p_part + off
                    out_ptr = p_out + off
                    sc0 = cutlass.Float32(0.0)
                    sc1 = cutlass.Float32(0.0)
                    sc2 = cutlass.Float32(0.0)
                    sc3 = cutlass.Float32(0.0)
                    s = cutlass.Uint32(0)
                    while s < p_split_k:
                        sc0 = sc0 + op.ld_g_f32(ptr)
                        sc1 = sc1 + op.ld_g_f32(ptr + cutlass.Int64(4))
                        sc2 = sc2 + op.ld_g_f32(ptr + cutlass.Int64(8))
                        sc3 = sc3 + op.ld_g_f32(ptr + cutlass.Int64(12))
                        ptr = ptr + stride
                        s = s + cutlass.Uint32(1)
                    if cutlass.const_expr(do_accum):
                        sc0 = op.ld_g_f32(out_ptr) + sc0
                        sc1 = op.ld_g_f32(out_ptr + cutlass.Int64(4)) + sc1
                        sc2 = op.ld_g_f32(out_ptr + cutlass.Int64(8)) + sc2
                        sc3 = op.ld_g_f32(out_ptr + cutlass.Int64(12)) + sc3
                    op.st_g_f32(out_ptr, sc0)
                    op.st_g_f32(out_ptr + cutlass.Int64(4), sc1)
                    op.st_g_f32(out_ptr + cutlass.Int64(8), sc2)
                    op.st_g_f32(out_ptr + cutlass.Int64(12), sc3)
                else:
                    k = idx
                    while k < p_numel:
                        off = cutlass.Int64(k) << cutlass.Int64(2)
                        ptr = p_part + off
                        out_ptr = p_out + off
                        sc0 = cutlass.Float32(0.0)
                        s = cutlass.Uint32(0)
                        while s < p_split_k:
                            sc0 = sc0 + op.ld_g_f32(ptr)
                            ptr = ptr + stride
                            s = s + cutlass.Uint32(1)
                        if cutlass.const_expr(do_accum):
                            sc0 = op.ld_g_f32(out_ptr) + sc0
                        op.st_g_f32(out_ptr, sc0)
                        k = k + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part: cutlass.Int64,
        p_out: cutlass.Int64,
        p_split_k: cutlass.Uint32,
        p_numel: cutlass.Uint32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _partial_dw_reduce_v4_kern(p_part, p_out, p_split_k, p_numel).launch(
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
    return _launch, fake_args, {"accum": do_accum, "pdl": use_pdl}


def make_xent_bwd_vec4(dt_targets: str = "int64", dt_dx: str = "bfloat16", dt_logits: str = "bfloat16"):
    """CuTe DSL factory for vectorized 4-elem single-pass saved-LSE CE backward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_i32 = dt_targets == "int32"

    @cute.kernel
    def _xent_bwd_vec4_kern(
        p_logits: cutlass.Int64,
        p_targets: cutlass.Int64,
        p_lse: cutlass.Int64,
        p_d_loss: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_vocab: cutlass.Uint32,
        p_inv_m: cutlass.Float32,
    ):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        row = cutlass.Uint32(cute.arch.block_idx()[0])
        if row < p_rows:
            lse = op.ld_g_f32(p_lse + (cutlass.Int64(row) << cutlass.Int64(2)))
            dl = op.ld_g_f32(p_d_loss)
            scale = dl * p_inv_m
            if cutlass.const_expr(is_i32):
                tgt = op.ld_g_s32(p_targets + (cutlass.Int64(row) << cutlass.Int64(2)))
            else:
                tgt = cutlass.Int32(op.ld_g_s64(p_targets + (cutlass.Int64(row) << cutlass.Int64(3))))
            row_el = cutlass.Int64(row) * cutlass.Int64(p_vocab)
            row_lg = p_logits + (row_el << cutlass.Int64(1))
            row_dx = p_dx + (row_el << cutlass.Int64(2 if dt_dx == "float32" else 1))
            v4 = p_vocab >> cutlass.Uint32(2)
            l2e = cutlass.Float32(_LOG2_E_F)
            one = cutlass.Float32(1.0)
            c4 = tid
            while c4 < v4:
                u0, u1 = op.ld_g_v2_b32(row_lg + (cutlass.Int64(c4) << cutlass.Int64(3)))
                z0, z1 = _unpack_16x2(op, dt_logits, u0)
                z2, z3 = _unpack_16x2(op, dt_logits, u1)
                col = cutlass.Int32(c4 << cutlass.Uint32(2))

                p0 = op.ao.ex2_noftz_f32((z0 - lse) * l2e)
                if col == tgt:
                    p0 = p0 - one
                g0 = p0 * scale

                p1 = op.ao.ex2_noftz_f32((z1 - lse) * l2e)
                if (col + cutlass.Int32(1)) == tgt:
                    p1 = p1 - one
                g1 = p1 * scale

                p2 = op.ao.ex2_noftz_f32((z2 - lse) * l2e)
                if (col + cutlass.Int32(2)) == tgt:
                    p2 = p2 - one
                g2 = p2 * scale

                p3 = op.ao.ex2_noftz_f32((z3 - lse) * l2e)
                if (col + cutlass.Int32(3)) == tgt:
                    p3 = p3 - one
                g3 = p3 * scale

                if cutlass.const_expr(dt_dx == "float32"):
                    op.st_g_v4_f32(row_dx + (cutlass.Int64(c4) << cutlass.Int64(4)), g0, g1, g2, g3)
                else:
                    o0 = _pack_16x2(op, dt_dx, g0, g1)
                    o1 = _pack_16x2(op, dt_dx, g2, g3)
                    op.st_g_v2_b32(row_dx + (cutlass.Int64(c4) << cutlass.Int64(3)), o0, o1)
                c4 = c4 + cutlass.Uint32(256)

    @cute.jit
    def _launch(
        p_logits: cutlass.Int64,
        p_targets: cutlass.Int64,
        p_lse: cutlass.Int64,
        p_d_loss: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_vocab: cutlass.Uint32,
        p_inv_m: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _xent_bwd_vec4_kern(p_logits, p_targets, p_lse, p_d_loss, p_dx, p_rows, p_vocab, p_inv_m).launch(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=False,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Float32(0.0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dt_targets": dt_targets, "dt_dx": dt_dx, "dt_logits": dt_logits}


# =============================================================================
# 2. 2-stage SM-scaled PDL column sum (_colsum.py)
# =============================================================================


def make_colsum_part(dt_in: str = "bfloat16", use_v8: bool = False, pdl: bool = True):
    """CuTe DSL factory for Stage-1 SM-scaled PDL ``colsum_part`` (v8/v4/scalar + sm_acc[1024])."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_16 = dt_in in ("bfloat16", "float16")
    in_b = 2 if is_16 else 4
    in_sh = 1 if is_16 else 2
    v8_en = bool(use_v8)
    use_pdl = bool(pdl)
    v8_n_mask = 15 if is_16 else 7
    v4_n_mask = 7 if is_16 else 3

    @cute.kernel
    def _colsum_part_kern(
        p_x: cutlass.Int64,
        p_part: cutlass.Int64,
        p_m: cutlass.Uint32,
        p_n: cutlass.Uint32,
        p_gx: cutlass.Uint32,
    ):
        sm_acc = cute.make_tensor(
            cute.arch.alloc_smem(cutlass.Float32, 1024, alignment=16), cute.make_layout((1024,))
        )

        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        cta_x = cutlass.Uint32(cute.arch.block_idx()[0])
        cta_y = cutlass.Uint32(cute.arch.block_idx()[1])

        q = p_m // p_gx
        rem = p_m % p_gx
        cnt = (q + cutlass.Uint32(1)) if (cta_x < rem) else q
        r0 = cta_x * q + op.min_u32(cta_x, rem)
        r1 = r0 + cnt
        col_base = cta_y << cutlass.Uint32(7)
        cta_active = (col_base < p_n) and (r0 < r1) and (cta_x < p_gx)

        x_lo = cutlass.Uint32(p_x)
        is_v4 = ((x_lo & cutlass.Uint32(15)) | (p_n & cutlass.Uint32(v4_n_mask))) == cutlass.Uint32(0)
        is_v8 = ((x_lo & cutlass.Uint32(31)) | (p_n & cutlass.Uint32(v8_n_mask))) == cutlass.Uint32(0)
        x_stride = cutlass.Int64(p_n) * cutlass.Int64(in_b)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if cta_active:
            if cutlass.const_expr(v8_en):
                if is_v8:
                    if cutlass.const_expr(is_16):
                        lane_c = tid & cutlass.Uint32(7)
                        row_sub = tid >> cutlass.Uint32(3)
                        col = col_base + (lane_c << cutlass.Uint32(4))
                        zf = cutlass.Float32(0.0)
                        a0, a1, a2, a3 = zf, zf, zf, zf
                        a4, a5, a6, a7 = zf, zf, zf, zf
                        a8, a9, a10, a11 = zf, zf, zf, zf
                        a12, a13, a14, a15 = zf, zf, zf, zf
                        if col < p_n:
                            r = r0 + row_sub
                            if r < r1:
                                elem = cutlass.Int64(r) * cutlass.Int64(p_n) + cutlass.Int64(col)
                                ptr = p_x + (elem << cutlass.Int64(1))
                                step = x_stride << cutlass.Int64(5)
                                while r < r1:
                                    b0, b1, b2, b3, b4, b5, b6, b7 = op.ld_g_v8_b32(ptr, l2_256b=True)
                                    ptr = ptr + step
                                    f0, f1 = _unpack_16x2(op, dt_in, b0)
                                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b1)
                                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b2)
                                    a4, a5 = cute.arch.add_packed_f32x2((a4, a5), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b3)
                                    a6, a7 = cute.arch.add_packed_f32x2((a6, a7), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b4)
                                    a8, a9 = cute.arch.add_packed_f32x2((a8, a9), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b5)
                                    a10, a11 = cute.arch.add_packed_f32x2((a10, a11), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b6)
                                    a12, a13 = cute.arch.add_packed_f32x2((a12, a13), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b7)
                                    a14, a15 = cute.arch.add_packed_f32x2((a14, a15), (f0, f1))
                                    r = r + cutlass.Uint32(32)
                        sm_base = cutlass.Int32((warp << cutlass.Uint32(7)) + (lane << cutlass.Uint32(4)))
                        pairs_v8 = (
                            (a0, a1), (a2, a3), (a4, a5), (a6, a7),
                            (a8, a9), (a10, a11), (a12, a13), (a14, a15),
                        )
                        for pi in cutlass.range_constexpr(8):
                            u0, u1 = pairs_v8[pi]
                            u0 = u0 + op.ao.shfl_bfly_mask(u0, 16)
                            u1 = u1 + op.ao.shfl_bfly_mask(u1, 16)
                            u0 = u0 + op.ao.shfl_bfly_mask(u0, 8)
                            u1 = u1 + op.ao.shfl_bfly_mask(u1, 8)
                            if lane < cutlass.Uint32(8):
                                sm_acc[sm_base + cutlass.Int32(2 * pi)] = u0
                                sm_acc[sm_base + cutlass.Int32(2 * pi + 1)] = u1
                    else:
                        lane_c = tid & cutlass.Uint32(15)
                        row_sub = tid >> cutlass.Uint32(4)
                        col = col_base + (lane_c << cutlass.Uint32(3))
                        zf = cutlass.Float32(0.0)
                        a0, a1, a2, a3 = zf, zf, zf, zf
                        a4, a5, a6, a7 = zf, zf, zf, zf
                        if col < p_n:
                            r = r0 + row_sub
                            if r < r1:
                                elem = cutlass.Int64(r) * cutlass.Int64(p_n) + cutlass.Int64(col)
                                ptr = p_x + (elem << cutlass.Int64(2))
                                step = x_stride << cutlass.Int64(4)
                                while r < r1:
                                    v0, v1, v2, v3, v4, v5, v6, v7 = op.ld_g_v8_f32(ptr, l2_256b=True)
                                    ptr = ptr + step
                                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v0, v1))
                                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v2, v3))
                                    a4, a5 = cute.arch.add_packed_f32x2((a4, a5), (v4, v5))
                                    a6, a7 = cute.arch.add_packed_f32x2((a6, a7), (v6, v7))
                                    r = r + cutlass.Uint32(16)
                        sm_base = cutlass.Int32((warp << cutlass.Uint32(7)) + (lane << cutlass.Uint32(3)))
                        pairs_v8f = ((a0, a1), (a2, a3), (a4, a5), (a6, a7))
                        for pi in cutlass.range_constexpr(4):
                            u0, u1 = pairs_v8f[pi]
                            u0 = u0 + op.ao.shfl_bfly_mask(u0, 16)
                            u1 = u1 + op.ao.shfl_bfly_mask(u1, 16)
                            if lane < cutlass.Uint32(16):
                                sm_acc[sm_base + cutlass.Int32(2 * pi)] = u0
                                sm_acc[sm_base + cutlass.Int32(2 * pi + 1)] = u1
                    cute.arch.sync_threads()
                    if tid < cutlass.Uint32(128):
                        col_out = col_base + tid
                        if col_out < p_n:
                            sacc = sm_acc[cutlass.Int32(tid)]
                            for wi in cutlass.range_constexpr(1, 8):
                                sacc = sacc + sm_acc[cutlass.Int32(tid) + cutlass.Int32(wi * 128)]
                            p_off = cutlass.Int64(cta_x) * cutlass.Int64(p_n) + cutlass.Int64(col_out)
                            op.st_g_f32(p_part + (p_off << cutlass.Int64(2)), sacc)

            if (not cutlass.const_expr(v8_en)) or (not is_v8):
                if is_v4:
                    if cutlass.const_expr(is_16):
                        lane_c = tid & cutlass.Uint32(15)
                        row_sub = tid >> cutlass.Uint32(4)
                        col = col_base + (lane_c << cutlass.Uint32(3))
                        zf = cutlass.Float32(0.0)
                        a0, a1, a2, a3 = zf, zf, zf, zf
                        a4, a5, a6, a7 = zf, zf, zf, zf
                        if col < p_n:
                            r = r0 + row_sub
                            if r < r1:
                                elem = cutlass.Int64(r) * cutlass.Int64(p_n) + cutlass.Int64(col)
                                ptr = p_x + (elem << cutlass.Int64(1))
                                step = x_stride << cutlass.Int64(4)
                                if cutlass.const_expr(not v8_en):
                                    r_end2 = r + cutlass.Uint32(16)
                                    while r_end2 < r1:
                                        b0, b1, b2, b3 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                        ptr = ptr + step
                                        b4, b5, b6, b7 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                        ptr = ptr + step
                                        f0, f1 = _unpack_16x2(op, dt_in, b0)
                                        a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b1)
                                        a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b2)
                                        a4, a5 = cute.arch.add_packed_f32x2((a4, a5), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b3)
                                        a6, a7 = cute.arch.add_packed_f32x2((a6, a7), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b4)
                                        a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b5)
                                        a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b6)
                                        a4, a5 = cute.arch.add_packed_f32x2((a4, a5), (f0, f1))
                                        f0, f1 = _unpack_16x2(op, dt_in, b7)
                                        a6, a7 = cute.arch.add_packed_f32x2((a6, a7), (f0, f1))
                                        r = r + cutlass.Uint32(32)
                                        r_end2 = r_end2 + cutlass.Uint32(32)
                                while r < r1:
                                    b0, b1, b2, b3 = op.ld_g_v4_b32(ptr, l2_256b=v8_en)
                                    ptr = ptr + step
                                    f0, f1 = _unpack_16x2(op, dt_in, b0)
                                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b1)
                                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b2)
                                    a4, a5 = cute.arch.add_packed_f32x2((a4, a5), (f0, f1))
                                    f0, f1 = _unpack_16x2(op, dt_in, b3)
                                    a6, a7 = cute.arch.add_packed_f32x2((a6, a7), (f0, f1))
                                    r = r + cutlass.Uint32(16)
                        sm_base = cutlass.Int32((warp << cutlass.Uint32(7)) + (lane << cutlass.Uint32(3)))
                        pairs_v4 = ((a0, a1), (a2, a3), (a4, a5), (a6, a7))
                        for pi in cutlass.range_constexpr(4):
                            u0, u1 = pairs_v4[pi]
                            u0 = u0 + op.ao.shfl_bfly_mask(u0, 16)
                            u1 = u1 + op.ao.shfl_bfly_mask(u1, 16)
                            if lane < cutlass.Uint32(16):
                                sm_acc[sm_base + cutlass.Int32(2 * pi)] = u0
                                sm_acc[sm_base + cutlass.Int32(2 * pi + 1)] = u1
                    else:
                        col = col_base + (lane << cutlass.Uint32(2))
                        zf = cutlass.Float32(0.0)
                        a0, a1, a2, a3 = zf, zf, zf, zf
                        if col < p_n:
                            r = r0 + warp
                            if r < r1:
                                elem = cutlass.Int64(r) * cutlass.Int64(p_n) + cutlass.Int64(col)
                                ptr = p_x + (elem << cutlass.Int64(2))
                                step = x_stride << cutlass.Int64(3)
                                if cutlass.const_expr(not v8_en):
                                    r_end2 = r + cutlass.Uint32(8)
                                    while r_end2 < r1:
                                        v0, v1, v2, v3 = op.ld_g_v4_f32(ptr, l2_256b=False)
                                        ptr = ptr + step
                                        v4, v5, v6, v7 = op.ld_g_v4_f32(ptr, l2_256b=False)
                                        ptr = ptr + step
                                        a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v0, v1))
                                        a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v2, v3))
                                        a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v4, v5))
                                        a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v6, v7))
                                        r = r + cutlass.Uint32(16)
                                        r_end2 = r_end2 + cutlass.Uint32(16)
                                while r < r1:
                                    v0, v1, v2, v3 = op.ld_g_v4_f32(ptr, l2_256b=v8_en)
                                    ptr = ptr + step
                                    a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (v0, v1))
                                    a2, a3 = cute.arch.add_packed_f32x2((a2, a3), (v2, v3))
                                    r = r + cutlass.Uint32(8)
                        sm_base = cutlass.Int32((warp << cutlass.Uint32(7)) + (lane << cutlass.Uint32(2)))
                        sm_acc[sm_base] = a0
                        sm_acc[sm_base + cutlass.Int32(1)] = a1
                        sm_acc[sm_base + cutlass.Int32(2)] = a2
                        sm_acc[sm_base + cutlass.Int32(3)] = a3
                    cute.arch.sync_threads()
                    if tid < cutlass.Uint32(128):
                        col_out = col_base + tid
                        if col_out < p_n:
                            sacc = sm_acc[cutlass.Int32(tid)]
                            for wi in cutlass.range_constexpr(1, 8):
                                sacc = sacc + sm_acc[cutlass.Int32(tid) + cutlass.Int32(wi * 128)]
                            p_off = cutlass.Int64(cta_x) * cutlass.Int64(p_n) + cutlass.Int64(col_out)
                            op.st_g_f32(p_part + (p_off << cutlass.Int64(2)), sacc)
                else:
                    lane_c = tid & cutlass.Uint32(127)
                    row_sub = tid >> cutlass.Uint32(7)
                    col = col_base + lane_c
                    sacc = cutlass.Float32(0.0)
                    if col < p_n:
                        r = r0 + row_sub
                        if r < r1:
                            elem = cutlass.Int64(r) * cutlass.Int64(p_n) + cutlass.Int64(col)
                            ptr = p_x + (elem << cutlass.Int64(in_sh))
                            step = x_stride << cutlass.Int64(1)
                            while r < r1:
                                sacc = sacc + _ld_elem(op, dt_in, ptr)
                                ptr = ptr + step
                                r = r + cutlass.Uint32(2)
                    if row_sub == cutlass.Uint32(1):
                        sm_acc[cutlass.Int32(lane_c)] = sacc
                    cute.arch.sync_threads()
                    if (row_sub == cutlass.Uint32(0)) and (col < p_n):
                        sacc = sacc + sm_acc[cutlass.Int32(lane_c)]
                        p_off = cutlass.Int64(cta_x) * cutlass.Int64(p_n) + cutlass.Int64(col)
                        op.st_g_f32(p_part + (p_off << cutlass.Int64(2)), sacc)
        else:
            if (cta_x < p_gx) and (tid < cutlass.Uint32(128)):
                col_out = col_base + tid
                if col_out < p_n:
                    p_off = cutlass.Int64(cta_x) * cutlass.Int64(p_n) + cutlass.Int64(col_out)
                    op.st_g_f32(p_part + (p_off << cutlass.Int64(2)), cutlass.Float32(0.0))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_part: cutlass.Int64,
        p_m: cutlass.Uint32,
        p_n: cutlass.Uint32,
        p_gx: cutlass.Uint32,
        gx: cutlass.Uint32,
        gy: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _colsum_part_kern(p_x, p_part, p_m, p_n, p_gx).launch(
            grid=(gx, gy, 1),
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
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dt_in": dt_in, "use_v8": v8_en, "pdl": use_pdl}


# =============================================================================
# 3. Sequence / channel & L2-norm kernels (_misc.py)
# =============================================================================


def _copy_elem(op, in_dt: str, out_dt: str, sptr, dptr):
    if in_dt == out_dt:
        if in_dt == "float32":
            op.st_g_b32(dptr, op.ld_g_b32(sptr))
        else:
            op.st_g_u16(dptr, op.ld_g_u16(sptr))
    else:
        _st_elem(op, out_dt, dptr, _ld_elem(op, in_dt, sptr))


def _zero_elem(op, cutlass, out_dt: str, dptr):
    if out_dt == "float32":
        op.st_g_b32(dptr, cutlass.Uint32(0))
    else:
        op.st_g_u16(dptr, cutlass.Uint16(0))


def make_resize_last_dim(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    col_offset: int | None = 0,
    pdl: bool = False,
):
    """CuTe DSL factory for last-axis zero-pad / column-slice kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    use_pdl = bool(pdl)
    runtime_off = col_offset is None
    const_off = 0 if runtime_off else int(col_offset)

    if runtime_off:

        @cute.kernel
        def _resize_rt_kern(
            p_in: cutlass.Int64,
            p_out: cutlass.Int64,
            p_d_in: cutlass.Uint32,
            p_d_out: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
        ):
            row = cutlass.Uint32(cute.arch.block_idx()[0])
            bx = cutlass.Uint32(cute.arch.block_idx()[1])
            tid = cutlass.Uint32(cute.arch.thread_idx()[0])
            col = bx * cutlass.Uint32(256) + tid
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_wait()
            if col < p_d_out:
                d_el = cutlass.Int64(row) * cutlass.Int64(p_d_out) + cutlass.Int64(col)
                dptr = p_out + (d_el << cutlass.Int64(out_sh))
                scol = col + p_col_off
                if scol < p_d_in:
                    s_el = cutlass.Int64(row) * cutlass.Int64(p_d_in) + cutlass.Int64(scol)
                    sptr = p_in + (s_el << cutlass.Int64(in_sh))
                    _copy_elem(op, in_dtype, out_dtype, sptr, dptr)
                else:
                    _zero_elem(op, cutlass, out_dtype, dptr)
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_rt(
            p_in: cutlass.Int64,
            p_out: cutlass.Int64,
            p_d_in: cutlass.Uint32,
            p_d_out: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
            gx: cutlass.Uint32,
            gy: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _resize_rt_kern(p_in, p_out, p_d_in, p_d_out, p_col_off).launch(
                grid=(gx, gy, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args = (
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Uint32(0),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_rt, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "col_offset": None, "pdl": use_pdl}

    @cute.kernel
    def _resize_kern(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_d_in: cutlass.Uint32,
        p_d_out: cutlass.Uint32,
    ):
        row = cutlass.Uint32(cute.arch.block_idx()[0])
        bx = cutlass.Uint32(cute.arch.block_idx()[1])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        col = bx * cutlass.Uint32(256) + tid
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        if col < p_d_out:
            d_el = cutlass.Int64(row) * cutlass.Int64(p_d_out) + cutlass.Int64(col)
            dptr = p_out + (d_el << cutlass.Int64(out_sh))
            scol = col + cutlass.Uint32(const_off) if cutlass.const_expr(const_off > 0) else col
            if scol < p_d_in:
                s_el = cutlass.Int64(row) * cutlass.Int64(p_d_in) + cutlass.Int64(scol)
                sptr = p_in + (s_el << cutlass.Int64(in_sh))
                _copy_elem(op, in_dtype, out_dtype, sptr, dptr)
            else:
                _zero_elem(op, cutlass, out_dtype, dptr)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_d_in: cutlass.Uint32,
        p_d_out: cutlass.Uint32,
        gx: cutlass.Uint32,
        gy: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _resize_kern(p_in, p_out, p_d_in, p_d_out).launch(
            grid=(gx, gy, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "col_offset": const_off, "pdl": use_pdl}


def make_causal_shift(
    direction: str = "fwd",
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = False,
):
    """CuTe DSL factory for lag-1 right-shift (``fwd``) or left-shift (``bwd``) with optional ``doc_id``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    is_fwd = direction == "fwd"
    use_doc = bool(has_doc_id)
    use_pdl = bool(pdl)

    @cute.jit
    def _cs_body(p_in, p_doc_id, p_out, p_T, p_D):
        if cutlass.const_expr(not use_doc):
            op.keep_i64(p_doc_id)
        bt = cutlass.Uint32(cute.arch.block_idx()[0])
        db = cutlass.Uint32(cute.arch.block_idx()[1])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        d_col = db * cutlass.Uint32(256) + tid
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        if d_col < p_D:
            d_el = cutlass.Int64(bt) * cutlass.Int64(p_D) + cutlass.Int64(d_col)
            dptr = p_out + (d_el << cutlass.Int64(out_sh))
            b_idx = bt // p_T
            t_idx = bt - b_idx * p_T
            if cutlass.const_expr(is_fwd):
                valid = t_idx != cutlass.Uint32(0)
                if cutlass.const_expr(use_doc):
                    if valid:
                        doc_ptr = p_doc_id + (cutlass.Int64(bt) << cutlass.Int64(2))
                        d0 = op.ld_g_s32(doc_ptr)
                        d1 = op.ld_g_s32(doc_ptr - cutlass.Int64(4))
                        valid = (d0 >= cutlass.Int32(0)) and (d1 == d0)
                src_bt = bt - cutlass.Uint32(1)
            else:
                valid = (t_idx + cutlass.Uint32(1)) < p_T
                if cutlass.const_expr(use_doc):
                    if valid:
                        doc_ptr = p_doc_id + (cutlass.Int64(bt) << cutlass.Int64(2))
                        d1 = op.ld_g_s32(doc_ptr + cutlass.Int64(4))
                        d0 = op.ld_g_s32(doc_ptr)
                        valid = (d1 >= cutlass.Int32(0)) and (d0 == d1)
                src_bt = bt + cutlass.Uint32(1)
            if valid:
                s_el = cutlass.Int64(src_bt) * cutlass.Int64(p_D) + cutlass.Int64(d_col)
                sptr = p_in + (s_el << cutlass.Int64(in_sh))
                _copy_elem(op, in_dtype, out_dtype, sptr, dptr)
            else:
                _zero_elem(op, cutlass, out_dtype, dptr)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    meta = {
        "direction": direction,
        "in_dtype": in_dtype,
        "out_dtype": out_dtype,
        "has_doc_id": use_doc,
        "pdl": use_pdl,
    }
    @cute.kernel
    def _causal_shift_kern(
        p_in: cutlass.Int64,
        p_doc_id: cutlass.Int64,
        p_out: cutlass.Int64,
        p_T: cutlass.Uint32,
        p_D: cutlass.Uint32,
    ):
        _cs_body(p_in, p_doc_id, p_out, p_T, p_D)

    @cute.jit
    def _launch(
        p_in: cutlass.Int64,
        p_doc_id: cutlass.Int64,
        p_out: cutlass.Int64,
        p_T: cutlass.Uint32,
        p_D: cutlass.Uint32,
        gx: cutlass.Uint32,
        gy: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _causal_shift_kern(p_in, p_doc_id, p_out, p_T, p_D).launch(
            grid=(gx, gy, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, meta


def make_reduce_last(in_dtype: str = "bfloat16", out_dtype: str = "bfloat16", pdl: bool = False):
    """CuTe DSL factory for 256-thread CTA-per-row scaled last-axis reduction."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    use_pdl = bool(pdl)

    @cute.kernel
    def _reduce_last_kern(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_scale: cutlass.Float32,
    ):
        sm_red = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        row = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row_base = p_in + ((cutlass.Int64(row) * cutlass.Int64(p_D)) << cutlass.Int64(in_sh))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        acc = cutlass.Float32(0.0)
        d_i = tid
        while d_i < p_D:
            acc = acc + _ld_elem(op, in_dtype, row_base + (cutlass.Int64(d_i) << cutlass.Int64(in_sh)))
            d_i = d_i + cutlass.Uint32(256)
        tot = _cta_reduce_sum_256(op, cutlass, cute, acc, sm_red, lane, warp)
        if tid == cutlass.Uint32(0):
            _st_elem(op, out_dtype, p_out + (cutlass.Int64(row) << cutlass.Int64(out_sh)), tot * p_scale)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_scale: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _reduce_last_kern(p_in, p_out, p_D, p_scale).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1.0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "pdl": use_pdl}


def make_broadcast_last(in_dtype: str = "bfloat16", out_dtype: str = "bfloat16", pdl: bool = False):
    """CuTe DSL factory for row-broadcast scaled backward kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    use_pdl = bool(pdl)

    @cute.kernel
    def _broadcast_last_kern(
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_scale: cutlass.Float32,
    ):
        row = cutlass.Uint32(cute.arch.block_idx()[0])
        bx = cutlass.Uint32(cute.arch.block_idx()[1])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        col = bx * cutlass.Uint32(256) + tid
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        if col < p_D:
            v = _ld_elem(op, in_dtype, p_dy + (cutlass.Int64(row) << cutlass.Int64(in_sh))) * p_scale
            d_el = cutlass.Int64(row) * cutlass.Int64(p_D) + cutlass.Int64(col)
            _st_elem(op, out_dtype, p_dx + (d_el << cutlass.Int64(out_sh)), v)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_scale: cutlass.Float32,
        gx: cutlass.Uint32,
        gy: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _broadcast_last_kern(p_dy, p_dx, p_D, p_scale).launch(
            grid=(gx, gy, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1.0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "pdl": use_pdl}


def make_shift(in_dtype: str = "bfloat16", out_dtype: str = "bfloat16", pdl: bool = False):
    """CuTe DSL factory for elementwise scalar shift ``out[i] = in[i] + c``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    use_pdl = bool(pdl)

    @cute.kernel
    def _shift_kern(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_n: cutlass.Uint64,
        p_c: cutlass.Float32,
    ):
        bx = cutlass.Uint64(cute.arch.block_idx()[0])
        tid = cutlass.Uint64(cute.arch.thread_idx()[0])
        idx = bx * cutlass.Uint64(256) + tid
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        if idx < p_n:
            i64 = cutlass.Int64(idx)
            v = _ld_elem(op, in_dtype, p_in + (i64 << cutlass.Int64(in_sh))) + p_c
            _st_elem(op, out_dtype, p_out + (i64 << cutlass.Int64(out_sh)), v)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_in: cutlass.Int64,
        p_out: cutlass.Int64,
        p_n: cutlass.Uint64,
        p_c: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _shift_kern(p_in, p_out, p_n, p_c).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint64(0),
        cutlass.Float32(0.0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "pdl": use_pdl}


def _l2_cta_fwd_body(op, cutlass, cute, in_dtype: str, out_dtype: str, x_row, y_row, p_D, p_eps, tid, lane, warp, sm_x2):
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)

    @cute.jit
    def _fn(xr, yr, d_dim, eps_v, t_id, ln, wp, sb):
        acc = cutlass.Float32(0.0)
        d_i = t_id
        while d_i < d_dim:
            xv = _ld_elem(op, in_dtype, xr + (cutlass.Int64(d_i) << cutlass.Int64(in_sh)))
            acc = op.fma_rn_f32(xv, xv, acc)
            d_i = d_i + cutlass.Uint32(256)
        tot = _cta_reduce_sum_256(op, cutlass, cute, acc, sb, ln, wp)
        invn = op.div_rn_f32(cutlass.Float32(1.0), op.ao.sqrt_rn_f32(tot + eps_v))
        d_i = t_id
        while d_i < d_dim:
            xv = _ld_elem(op, in_dtype, xr + (cutlass.Int64(d_i) << cutlass.Int64(in_sh)))
            _st_elem(op, out_dtype, yr + (cutlass.Int64(d_i) << cutlass.Int64(out_sh)), xv * invn)
            d_i = d_i + cutlass.Uint32(256)

    _fn(x_row, y_row, p_D, p_eps, tid, lane, warp, sm_x2)


def make_l2_norm_fwd(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    src_stride: int | None = None,
    col_offset: int = 0,
    strided: bool = False,
    pdl: bool = False,
):
    """CuTe DSL factory for 256-thread CTA-per-row L2 normalization forward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    use_pdl = bool(pdl)
    is_strided = bool(strided)
    c_off = int(col_offset)
    c_ss = src_stride

    if is_strided:

        @cute.kernel
        def _l2_fwd_strided_kern(
            p_x: cutlass.Int64,
            p_y: cutlass.Int64,
            p_M: cutlass.Uint32,
            p_H: cutlass.Uint32,
            p_D: cutlass.Uint32,
            p_src_stride: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
            p_eps: cutlass.Float32,
        ):
            sm_x2 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

            m_i = cutlass.Uint32(cute.arch.block_idx()[0])
            h_i = cutlass.Uint32(cute.arch.block_idx()[1])
            tid = cutlass.Uint32(cute.arch.thread_idx()[0])
            lane = tid & cutlass.Uint32(31)
            warp = tid >> cutlass.Uint32(5)
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_wait()
            if (m_i < p_M) and (h_i < p_H):
                x_el = (
                    cutlass.Int64(m_i) * cutlass.Int64(p_src_stride)
                    + cutlass.Int64(p_col_off)
                    + cutlass.Int64(h_i * p_D)
                )
                y_el = (cutlass.Int64(m_i) * cutlass.Int64(p_H) + cutlass.Int64(h_i)) * cutlass.Int64(p_D)
                x_row = p_x + (x_el << cutlass.Int64(in_sh))
                y_row = p_y + (y_el << cutlass.Int64(out_sh))
                _l2_cta_fwd_body(op, cutlass, cute, in_dtype, out_dtype, x_row, y_row, p_D, p_eps, tid, lane, warp, sm_x2)
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_strided(
            p_x: cutlass.Int64,
            p_y: cutlass.Int64,
            p_M: cutlass.Uint32,
            p_H: cutlass.Uint32,
            p_D: cutlass.Uint32,
            p_src_stride: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
            p_eps: cutlass.Float32,
            gx: cutlass.Uint32,
            gy: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _l2_fwd_strided_kern(p_x, p_y, p_M, p_H, p_D, p_src_stride, p_col_off, p_eps).launch(
                grid=(gx, gy, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args = (
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(0),
            cutlass.Float32(1e-6),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_strided, fake_args, {"in_dtype": in_dtype, "out_dtype": out_dtype, "strided": True, "pdl": use_pdl}

    @cute.kernel
    def _l2_fwd_kern(
        p_x: cutlass.Int64,
        p_y: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_eps: cutlass.Float32,
    ):
        sm_x2 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        row = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        if cutlass.const_expr(c_ss is None):
            x_el = cutlass.Int64(row) * cutlass.Int64(p_D)
        else:
            x_el = cutlass.Int64(row) * cutlass.Int64(int(c_ss))
        if cutlass.const_expr(c_off > 0):
            x_el = x_el + cutlass.Int64(c_off)
        y_el = cutlass.Int64(row) * cutlass.Int64(p_D)
        x_row = p_x + (x_el << cutlass.Int64(in_sh))
        y_row = p_y + (y_el << cutlass.Int64(out_sh))
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        _l2_cta_fwd_body(op, cutlass, cute, in_dtype, out_dtype, x_row, y_row, p_D, p_eps, tid, lane, warp, sm_x2)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_y: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_eps: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _l2_fwd_kern(p_x, p_y, p_D, p_eps).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "in_dtype": in_dtype,
        "out_dtype": out_dtype,
        "src_stride": c_ss,
        "col_offset": c_off,
        "strided": False,
        "pdl": use_pdl,
    }


def make_l2_norm_bwd(
    x_dtype: str = "bfloat16",
    dy_dtype: str = "bfloat16",
    dx_dtype: str = "bfloat16",
    pdl: bool = False,
):
    """CuTe DSL factory for 256-thread CTA-per-row L2 normalization backward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    x_sh = _elem_shift(x_dtype)
    dy_sh = _elem_shift(dy_dtype)
    dx_sh = _elem_shift(dx_dtype)
    use_pdl = bool(pdl)

    @cute.kernel
    def _l2_bwd_kern(
        p_x: cutlass.Int64,
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_eps: cutlass.Float32,
    ):
        sm_x2 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_dyx = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        row = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        base_el = cutlass.Int64(row) * cutlass.Int64(p_D)
        x_row = p_x + (base_el << cutlass.Int64(x_sh))
        dy_row = p_dy + (base_el << cutlass.Int64(dy_sh))
        dx_row = p_dx + (base_el << cutlass.Int64(dx_sh))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        f_x2 = cutlass.Float32(0.0)
        f_dyx = cutlass.Float32(0.0)
        d_i = tid
        while d_i < p_D:
            xv = _ld_elem(op, x_dtype, x_row + (cutlass.Int64(d_i) << cutlass.Int64(x_sh)))
            dyv = _ld_elem(op, dy_dtype, dy_row + (cutlass.Int64(d_i) << cutlass.Int64(dy_sh)))
            f_x2 = op.fma_rn_f32(xv, xv, f_x2)
            f_dyx = op.fma_rn_f32(dyv, xv, f_dyx)
            d_i = d_i + cutlass.Uint32(256)
        f_x2 = _cta_reduce_sum_256(op, cutlass, cute, f_x2, sm_x2, lane, warp)
        f_dyx = _cta_reduce_sum_256(op, cutlass, cute, f_dyx, sm_dyx, lane, warp)
        invn = op.div_rn_f32(cutlass.Float32(1.0), op.ao.sqrt_rn_f32(f_x2 + p_eps))
        dot = f_dyx * invn

        d_i = tid
        while d_i < p_D:
            xv = _ld_elem(op, x_dtype, x_row + (cutlass.Int64(d_i) << cutlass.Int64(x_sh)))
            dyv = _ld_elem(op, dy_dtype, dy_row + (cutlass.Int64(d_i) << cutlass.Int64(dy_sh)))
            yv = xv * invn
            dxv = op.fma_rn_f32(-yv, dot, dyv) * invn
            _st_elem(op, dx_dtype, dx_row + (cutlass.Int64(d_i) << cutlass.Int64(dx_sh)), dxv)
            d_i = d_i + cutlass.Uint32(256)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_D: cutlass.Uint32,
        p_eps: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _l2_bwd_kern(p_x, p_dy, p_dx, p_D, p_eps).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"x_dtype": x_dtype, "dy_dtype": dy_dtype, "dx_dtype": dx_dtype, "pdl": use_pdl}


def _l2_warp_load(op, cutlass, dt: str, epl: int, ptr, use_l2: bool):
    if epl == 1:
        return (_ld_elem(op, dt, ptr, l2_256b=use_l2),)
    if dt == "float32":
        if epl == 2:
            return op.ld_g_v2_f32(ptr, l2_256b=use_l2)
        if epl == 4:
            return op.ld_g_v4_f32(ptr, l2_256b=use_l2)
        v0, v1, v2, v3 = op.ld_g_v4_f32(ptr, l2_256b=use_l2)
        v4, v5, v6, v7 = op.ld_g_v4_f32(ptr + cutlass.Int64(16), l2_256b=use_l2)
        return (v0, v1, v2, v3, v4, v5, v6, v7)
    if epl == 2:
        u0 = op.ld_g_u32(ptr, l2_256b=use_l2)
        return _unpack_16x2(op, dt, u0)
    if epl == 4:
        u0, u1 = op.ld_g_v2_b32(ptr, l2_256b=use_l2)
        f0, f1 = _unpack_16x2(op, dt, u0)
        f2, f3 = _unpack_16x2(op, dt, u1)
        return (f0, f1, f2, f3)
    u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=use_l2)
    f0, f1 = _unpack_16x2(op, dt, u0)
    f2, f3 = _unpack_16x2(op, dt, u1)
    f4, f5 = _unpack_16x2(op, dt, u2)
    f6, f7 = _unpack_16x2(op, dt, u3)
    return (f0, f1, f2, f3, f4, f5, f6, f7)


def _l2_warp_store(op, cutlass, dt: str, epl: int, ptr, vals):
    if epl == 1:
        _st_elem(op, dt, ptr, vals[0])
        return
    if dt == "float32":
        if epl == 2:
            op.st_g_v2_f32(ptr, vals[0], vals[1])
        elif epl == 4:
            op.st_g_v4_f32(ptr, vals[0], vals[1], vals[2], vals[3])
        else:
            op.st_g_v4_f32(ptr, vals[0], vals[1], vals[2], vals[3])
            op.st_g_v4_f32(ptr + cutlass.Int64(16), vals[4], vals[5], vals[6], vals[7])
        return
    if epl == 2:
        op.st_g_u32(ptr, _pack_16x2(op, dt, vals[0], vals[1]))
    elif epl == 4:
        op.st_g_v2_b32(ptr, _pack_16x2(op, dt, vals[0], vals[1]), _pack_16x2(op, dt, vals[2], vals[3]))
    else:
        op.st_g_v4_b32(
            ptr,
            _pack_16x2(op, dt, vals[0], vals[1]),
            _pack_16x2(op, dt, vals[2], vals[3]),
            _pack_16x2(op, dt, vals[4], vals[5]),
            _pack_16x2(op, dt, vals[6], vals[7]),
        )


def make_l2_norm_fwd_warp(
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    d_size: int = 128,
    src_stride: int | None = None,
    col_offset: int = 0,
    strided: bool = False,
    use_l2: bool = False,
    pdl: bool = False,
):
    """CuTe DSL factory for zero-SMEM, zero-barrier warp-per-row L2 norm forward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    d_i = int(d_size)
    epl = d_i // 32
    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    eff_stride = d_i if src_stride is None else int(src_stride)
    c_off = int(col_offset)
    is_strided = bool(strided)
    l2_hint = bool(use_l2)
    use_pdl = bool(pdl)

    def _compute_and_store(x_ptr, y_ptr, p_eps):
        xs = _l2_warp_load(op, cutlass, in_dtype, epl, x_ptr, l2_hint)
        ss = xs[0] * xs[0]
        for i in range(1, epl):
            ss = op.fma_rn_f32(xs[i], xs[i], ss)
        ss = _warp_reduce_sum(op, ss)
        invn = op.div_rn_f32(cutlass.Float32(1.0), op.ao.sqrt_rn_f32(ss + p_eps))
        ys = tuple(xs[i] * invn for i in range(epl))
        _l2_warp_store(op, cutlass, out_dtype, epl, y_ptr, ys)

    if is_strided:

        @cute.kernel
        def _l2_fwd_w32_strided_kern(
            p_x: cutlass.Int64,
            p_y: cutlass.Int64,
            p_M: cutlass.Uint32,
            p_H: cutlass.Uint32,
            p_src_stride: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
            p_eps: cutlass.Float32,
        ):
            bx = cutlass.Uint32(cute.arch.block_idx()[0])
            tid = cutlass.Uint32(cute.arch.thread_idx()[0])
            lane = tid & cutlass.Uint32(31)
            warp = tid >> cutlass.Uint32(5)
            row = bx * cutlass.Uint32(8) + warp
            rows = p_M * p_H
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_wait()
            if row < rows:
                h_i = row % p_H
                m_i = row // p_H
                col_el = cutlass.Int64(lane) * cutlass.Int64(epl)
                sc = h_i * cutlass.Uint32(d_i) + p_col_off
                x_el = cutlass.Int64(m_i) * cutlass.Int64(p_src_stride) + cutlass.Int64(sc) + col_el
                y_el = cutlass.Int64(row) * cutlass.Int64(d_i) + col_el
                _compute_and_store(
                    p_x + (x_el << cutlass.Int64(in_sh)),
                    p_y + (y_el << cutlass.Int64(out_sh)),
                    p_eps,
                )
            if cutlass.const_expr(use_pdl):
                op.ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_strided(
            p_x: cutlass.Int64,
            p_y: cutlass.Int64,
            p_M: cutlass.Uint32,
            p_H: cutlass.Uint32,
            p_src_stride: cutlass.Uint32,
            p_col_off: cutlass.Uint32,
            p_eps: cutlass.Float32,
            gx: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _l2_fwd_w32_strided_kern(p_x, p_y, p_M, p_H, p_src_stride, p_col_off, p_eps).launch(
                grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args = (
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(d_i),
            cutlass.Uint32(0),
            cutlass.Float32(1e-6),
            cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_strided, fake_args, {
            "in_dtype": in_dtype,
            "out_dtype": out_dtype,
            "d_size": d_i,
            "strided": True,
            "use_l2": l2_hint,
            "pdl": use_pdl,
        }

    @cute.kernel
    def _l2_fwd_w32_kern(
        p_x: cutlass.Int64,
        p_y: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_eps: cutlass.Float32,
    ):
        bx = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row = bx * cutlass.Uint32(8) + warp
        col_el = cutlass.Int64(lane) * cutlass.Int64(epl)
        x_el = cutlass.Int64(row) * cutlass.Int64(eff_stride) + col_el
        if cutlass.const_expr(c_off > 0):
            x_el = x_el + cutlass.Int64(c_off)
        y_el = cutlass.Int64(row) * cutlass.Int64(d_i) + col_el
        x_ptr = p_x + (x_el << cutlass.Int64(in_sh))
        y_ptr = p_y + (y_el << cutlass.Int64(out_sh))
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()
        if row < p_rows:
            _compute_and_store(x_ptr, y_ptr, p_eps)
        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_y: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_eps: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _l2_fwd_w32_kern(p_x, p_y, p_rows, p_eps).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "in_dtype": in_dtype,
        "out_dtype": out_dtype,
        "d_size": d_i,
        "src_stride": src_stride,
        "col_offset": c_off,
        "strided": False,
        "use_l2": l2_hint,
        "pdl": use_pdl,
    }


def make_l2_norm_bwd_warp(
    x_dtype: str = "bfloat16",
    dy_dtype: str = "bfloat16",
    dx_dtype: str = "bfloat16",
    d_size: int = 128,
    use_l2: bool = False,
    pdl: bool = False,
):
    """CuTe DSL factory for zero-SMEM, zero-barrier warp-per-row L2 norm backward."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    d_i = int(d_size)
    epl = d_i // 32
    x_sh = _elem_shift(x_dtype)
    dy_sh = _elem_shift(dy_dtype)
    dx_sh = _elem_shift(dx_dtype)
    l2_hint = bool(use_l2)
    use_pdl = bool(pdl)

    @cute.kernel
    def _l2_bwd_w32_kern(
        p_x: cutlass.Int64,
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_eps: cutlass.Float32,
    ):
        bx = cutlass.Uint32(cute.arch.block_idx()[0])
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row = bx * cutlass.Uint32(8) + warp
        col_el = cutlass.Int64(lane) * cutlass.Int64(epl)
        elem = cutlass.Int64(row) * cutlass.Int64(d_i) + col_el
        x_ptr = p_x + (elem << cutlass.Int64(x_sh))
        dy_ptr = p_dy + (elem << cutlass.Int64(dy_sh))
        dx_ptr = p_dx + (elem << cutlass.Int64(dx_sh))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < p_rows:
            xs = _l2_warp_load(op, cutlass, x_dtype, epl, x_ptr, l2_hint)
            dys = _l2_warp_load(op, cutlass, dy_dtype, epl, dy_ptr, l2_hint)
            x2 = xs[0] * xs[0]
            dyx = dys[0] * xs[0]
            for i in cutlass.range_constexpr(1, epl):
                x2 = op.fma_rn_f32(xs[i], xs[i], x2)
                dyx = op.fma_rn_f32(dys[i], xs[i], dyx)
            for off in cutlass.range_constexpr(5):
                step = 16 >> off
                x2 = x2 + op.ao.shfl_bfly_mask(x2, step)
                dyx = dyx + op.ao.shfl_bfly_mask(dyx, step)
            invn = op.div_rn_f32(cutlass.Float32(1.0), op.ao.sqrt_rn_f32(x2 + p_eps))
            dot = dyx * invn
            dxs = tuple(op.fma_rn_f32(-(xs[i] * invn), dot, dys[i]) * invn for i in range(epl))
            _l2_warp_store(op, cutlass, dx_dtype, epl, dx_ptr, dxs)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_dy: cutlass.Int64,
        p_dx: cutlass.Int64,
        p_rows: cutlass.Uint32,
        p_eps: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _l2_bwd_w32_kern(p_x, p_dy, p_dx, p_rows, p_eps).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "x_dtype": x_dtype,
        "dy_dtype": dy_dtype,
        "dx_dtype": dx_dtype,
        "d_size": d_i,
        "use_l2": l2_hint,
        "pdl": use_pdl,
    }


# =============================================================================
# 4. Gated RMSNorm fwd & bwd (_rmsnorm_gated.py)
# =============================================================================


def make_rms_norm_gated_fwd(
    dt_x: str = "bfloat16",
    dt_w: str = "bfloat16",
    dt_out: str = "bfloat16",
    unit_offset: bool = False,
    mode: str = "warp",
    pdl: bool = True,
):
    """CuTe DSL factory for ``rms_norm_gated`` forward (``warp`` 0-SMEM or ``cta`` 256T)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_warp = mode == "warp"
    lanes = 32 if is_warp else 256
    lanes_sh = 5 if is_warp else 8
    bx_x, sh_x = _elem_bytes(dt_x), _elem_shift(dt_x)
    bx_w = _elem_bytes(dt_w)
    bx_o, sh_o = _elem_bytes(dt_out), _elem_shift(dt_out)
    aln_x = (4 * bx_x) - 1
    aln_w = (4 * bx_w) - 1
    aln_o = (4 * bx_o) - 1
    lowp = ("bfloat16", "float16")
    can_fast8 = (dt_x in lowp) and (dt_out in lowp)
    w_lowp = dt_w in lowp
    u_off = bool(unit_offset)
    use_pdl = bool(pdl)

    def _silu_fwd(zv):
        az = op.mul_rn_f32(op.abs_f32(zv), cutlass.Float32(_NEG_LOG2_E_F))
        ev = op.ao.ex2_noftz_f32(az)
        invv = op.rcp_approx_noftz_f32(op.add_rn_f32(ev, cutlass.Float32(1.0)))
        sev = op.mul_rn_f32(ev, invv)
        sig = op.selp_ge_zero(zv, invv, sev)
        return op.selp_eq_zero(sig, cutlass.Float32(0.0), op.mul_rn_f32(zv, sig))

    @cute.jit
    def _body(p_x, p_z, p_w, p_y, p_m, p_d, p_inv_d, p_eps, sm_ss):
        tid = cutlass.Uint32(cute.arch.thread_idx()[0])
        cta = cutlass.Uint32(cute.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        d4 = p_d >> cutlass.Uint32(2)
        if cutlass.const_expr(is_warp):
            rlane = lane
            row = (cta << cutlass.Uint32(3)) + warp
        else:
            rlane = tid
            row = cta

        aln = (
            (p_d & cutlass.Uint32(3))
            | (cutlass.Uint32(p_x) & cutlass.Uint32(aln_x))
            | (cutlass.Uint32(p_z) & cutlass.Uint32(aln_x))
            | (cutlass.Uint32(p_w) & cutlass.Uint32(aln_w))
            | (cutlass.Uint32(p_y) & cutlass.Uint32(aln_o))
        )
        is_vec = aln == cutlass.Uint32(0)
        is_fast8 = cutlass.Boolean(False)
        if cutlass.const_expr(can_fast8):
            aln8 = (
                (p_d & cutlass.Uint32(7))
                | (cutlass.Uint32(p_x) & cutlass.Uint32(15))
                | (cutlass.Uint32(p_z) & cutlass.Uint32(15))
                | (cutlass.Uint32(p_w) & cutlass.Uint32(15))
                | (cutlass.Uint32(p_y) & cutlass.Uint32(15))
            )
            is_fast8 = (aln8 == cutlass.Uint32(0)) and (p_d <= cutlass.Uint32(lanes * 8))

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < p_m:
            row_el = cutlass.Int64(row) * cutlass.Int64(p_d)
            row_x = row_el << cutlass.Int64(sh_x)
            row_o = row_el << cutlass.Int64(sh_o)
            one = cutlass.Float32(1.0)
            if cutlass.const_expr(can_fast8) and is_fast8:
                # Single-pass 128-bit v4.b32 fast path (D <= lanes*8, e.g., D=2048 in CTA mode):
                # keeps packed x in 4 Uint32 regs across the reduction -> 0 reload of x!
                d8 = p_d >> cutlass.Uint32(3)
                xpk = cute.make_rmem_tensor((4,), cutlass.Uint32)
                for pi in cutlass.range_constexpr(4):
                    xpk[pi] = cutlass.Uint32(0)
                ss = cutlass.Float32(0.0)
                in_rng = rlane < d8
                off16 = cutlass.Int64(rlane) << cutlass.Int64(4)
                if in_rng:
                    x4 = op.ld_g_v4_b32(p_x + row_x + off16)
                    for pi in cutlass.range_constexpr(4):
                        xpk[pi] = x4[pi]
                        f0, f1 = _unpack_16x2(op, dt_x, x4[pi])
                        ss = op.fma_rn_f32(f0, f0, ss)
                        ss = op.fma_rn_f32(f1, f1, ss)
                if cutlass.const_expr(is_warp):
                    ss = _warp_reduce_sum(op, ss)
                else:
                    ss = _cta_reduce_sum_256(op, cutlass, cute, ss, sm_ss, lane, warp)
                rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(ss, p_inv_d, p_eps)))
                if in_rng:
                    z4 = op.ld_g_v4_b32(p_z + row_x + off16)
                    if cutlass.const_expr(w_lowp):
                        w4 = op.ld_g_v4_b32(p_w + off16)
                        for pi in cutlass.range_constexpr(4):
                            x0, x1 = _unpack_16x2(op, dt_x, xpk[pi])
                            z0, z1 = _unpack_16x2(op, dt_x, z4[pi])
                            w0, w1 = _unpack_16x2(op, dt_w, w4[pi])
                            if cutlass.const_expr(u_off):
                                w0 = w0 + one
                                w1 = w1 + one
                            y0 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x0, rs), w0), _silu_fwd(z0))
                            y1 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x1, rs), w1), _silu_fwd(z1))
                            xpk[pi] = _pack_16x2(op, dt_out, y0, y1)
                    else:
                        w_base = p_w + (cutlass.Int64(rlane) << cutlass.Int64(5))
                        for half in cutlass.range_constexpr(2):
                            wf4 = op.ld_g_v4_f32(w_base + cutlass.Int64(half * 16))
                            for pj in cutlass.range_constexpr(2):
                                pi = half * 2 + pj
                                x0, x1 = _unpack_16x2(op, dt_x, xpk[pi])
                                z0, z1 = _unpack_16x2(op, dt_x, z4[pi])
                                w0 = wf4[2 * pj]
                                w1 = wf4[2 * pj + 1]
                                if cutlass.const_expr(u_off):
                                    w0 = w0 + one
                                    w1 = w1 + one
                                y0 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x0, rs), w0), _silu_fwd(z0))
                                y1 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x1, rs), w1), _silu_fwd(z1))
                                xpk[pi] = _pack_16x2(op, dt_out, y0, y1)
                    op.st_g_v4_b32(p_y + row_o + off16, xpk[0], xpk[1], xpk[2], xpk[3])
            else:
                ss = cutlass.Float32(0.0)
                if is_vec:
                    if rlane < d4:
                        n_it = (d4 - rlane + cutlass.Uint32(lanes - 1)) >> cutlass.Uint32(lanes_sh)
                        for it in cutlass.range(n_it, unroll=1):
                            c = rlane + (cutlass.Uint32(it) << cutlass.Uint32(lanes_sh))
                            x0, x1, x2, x3 = _ld_4(op, dt_x, p_x + row_x + cutlass.Int64(c) * cutlass.Int64(4 * bx_x))
                            ss = op.fma_rn_f32(x0, x0, ss)
                            ss = op.fma_rn_f32(x1, x1, ss)
                            ss = op.fma_rn_f32(x2, x2, ss)
                            ss = op.fma_rn_f32(x3, x3, ss)
                else:
                    if rlane < p_d:
                        n_it = (p_d - rlane + cutlass.Uint32(lanes - 1)) >> cutlass.Uint32(lanes_sh)
                        for it in cutlass.range(n_it, unroll=1):
                            c = rlane + (cutlass.Uint32(it) << cutlass.Uint32(lanes_sh))
                            x0 = _ld_elem(op, dt_x, p_x + row_x + cutlass.Int64(c) * cutlass.Int64(bx_x))
                            ss = op.fma_rn_f32(x0, x0, ss)

                if cutlass.const_expr(is_warp):
                    ss = _warp_reduce_sum(op, ss)
                else:
                    ss = _cta_reduce_sum_256(op, cutlass, cute, ss, sm_ss, lane, warp)

                rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(ss, p_inv_d, p_eps)))

                if is_vec:
                    if rlane < d4:
                        n_it = (d4 - rlane + cutlass.Uint32(lanes - 1)) >> cutlass.Uint32(lanes_sh)
                        for it in cutlass.range(n_it, unroll=1):
                            c = rlane + (cutlass.Uint32(it) << cutlass.Uint32(lanes_sh))
                            x_off = row_x + cutlass.Int64(c) * cutlass.Int64(4 * bx_x)
                            x0, x1, x2, x3 = _ld_4(op, dt_x, p_x + x_off)
                            z0, z1, z2, z3 = _ld_4(op, dt_x, p_z + x_off)
                            w0, w1, w2, w3 = _ld_4(op, dt_w, p_w + cutlass.Int64(c) * cutlass.Int64(4 * bx_w))
                            if cutlass.const_expr(u_off):
                                w0 = w0 + one
                                w1 = w1 + one
                                w2 = w2 + one
                                w3 = w3 + one
                            y0 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x0, rs), w0), _silu_fwd(z0))
                            y1 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x1, rs), w1), _silu_fwd(z1))
                            y2 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x2, rs), w2), _silu_fwd(z2))
                            y3 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x3, rs), w3), _silu_fwd(z3))
                            _st_4(op, dt_out, p_y + row_o + cutlass.Int64(c) * cutlass.Int64(4 * bx_o), y0, y1, y2, y3)
                else:
                    if rlane < p_d:
                        n_it = (p_d - rlane + cutlass.Uint32(lanes - 1)) >> cutlass.Uint32(lanes_sh)
                        for it in cutlass.range(n_it, unroll=1):
                            c = rlane + (cutlass.Uint32(it) << cutlass.Uint32(lanes_sh))
                            x_off = row_x + cutlass.Int64(c) * cutlass.Int64(bx_x)
                            x0 = _ld_elem(op, dt_x, p_x + x_off)
                            z0 = _ld_elem(op, dt_x, p_z + x_off)
                            w0 = _ld_elem(op, dt_w, p_w + cutlass.Int64(c) * cutlass.Int64(bx_w))
                            if cutlass.const_expr(u_off):
                                w0 = w0 + one
                            y0 = op.mul_rn_f32(op.mul_rn_f32(op.mul_rn_f32(x0, rs), w0), _silu_fwd(z0))
                            _st_elem(op, dt_out, p_y + row_o + cutlass.Int64(c) * cutlass.Int64(bx_o), y0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    if is_warp:

        @cute.kernel
        def _rng_fwd_warp_kern(
            p_x: cutlass.Int64,
            p_z: cutlass.Int64,
            p_w: cutlass.Int64,
            p_y: cutlass.Int64,
            p_m: cutlass.Uint32,
            p_d: cutlass.Uint32,
            p_inv_d: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            _body(p_x, p_z, p_w, p_y, p_m, p_d, p_inv_d, p_eps, None)

        kern = _rng_fwd_warp_kern
    else:

        @cute.kernel
        def _rng_fwd_cta_kern(
            p_x: cutlass.Int64,
            p_z: cutlass.Int64,
            p_w: cutlass.Int64,
            p_y: cutlass.Int64,
            p_m: cutlass.Uint32,
            p_d: cutlass.Uint32,
            p_inv_d: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            sm_ss = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
            _body(p_x, p_z, p_w, p_y, p_m, p_d, p_inv_d, p_eps, sm_ss)

        kern = _rng_fwd_cta_kern

    @cute.jit
    def _launch(
        p_x: cutlass.Int64,
        p_z: cutlass.Int64,
        p_w: cutlass.Int64,
        p_y: cutlass.Int64,
        p_m: cutlass.Uint32,
        p_d: cutlass.Uint32,
        p_inv_d: cutlass.Float32,
        p_eps: cutlass.Float32,
        gx: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        kern(p_x, p_z, p_w, p_y, p_m, p_d, p_inv_d, p_eps).launch(
            grid=(gx, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1e-6),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "dt_x": dt_x,
        "dt_w": dt_w,
        "dt_out": dt_out,
        "unit_offset": u_off,
        "mode": mode,
        "pdl": use_pdl,
    }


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
):
    """CuTe DSL factory for ``rms_norm_gated`` backward (``mode in {1, 2, 4, 'generic'}``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ndx = bool(need_dx)
    ndz = bool(need_dz)
    ndw = bool(need_dw)
    need_w = ndx or ndz
    u_off = bool(unit_offset)
    use_pdl = bool(pdl)
    is_gen = mode == "generic"
    n_chunks = 0 if is_gen else int(mode)
    lowp = ("bfloat16", "float16")
    x_lowp = dt_x in lowp
    w_lowp = dt_w in lowp
    bx_x, sh_x = _elem_bytes(dt_x), _elem_shift(dt_x)
    bx_w = _elem_bytes(dt_w)
    bx_dy, sh_dy = _elem_bytes(dt_dy), _elem_shift(dt_dy)
    bx_dx, sh_dx = _elem_bytes(dt_dx), _elem_shift(dt_dx)
    bx_dz, sh_dz = _elem_bytes(dt_dz), _elem_shift(dt_dz)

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
                rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(ss, p_inv_d, p_eps)))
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
            # Fast vectorized 4-elem register-resident path (n_chunks in {1, 2, 4})
            d4 = p_d >> cutlass.Uint32(2)
            cache_x_lowp = x_lowp
            cache_x_f32 = (not x_lowp) and (n_chunks == 1)
            cache_w_lowp = need_w and w_lowp
            cache_w_f32 = need_w and (not w_lowp) and (n_chunks <= 2)
            cache_gw = ndx and (n_chunks == 1)

            # Weight & dW register tensors (register-allocated, SSA-safe across dynamic while loops)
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
                    c4 = tid + cutlass.Uint32(256 * c)
                    if c4 < d4:
                        u0, u1 = op.ld_g_v2_b32(p_w + cutlass.Int64(c4) * cutlass.Int64(4 * bx_w))
                        wpk[2 * c] = u0
                        wpk[2 * c + 1] = u1
            elif cutlass.const_expr(cache_w_f32):
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = tid + cutlass.Uint32(256 * c)
                    if c4 < d4:
                        v0, v1, v2, v3 = op.ld_g_v4_f32(p_w + cutlass.Int64(c4) * cutlass.Int64(16))
                        if cutlass.const_expr(u_off):
                            v0 = v0 + one
                            v1 = v1 + one
                            v2 = v2 + one
                            v3 = v3 + one
                        wfc[4 * c] = v0
                        wfc[4 * c + 1] = v1
                        wfc[4 * c + 2] = v2
                        wfc[4 * c + 3] = v3

            def _get_w4(c: int, c4):
                if cutlass.const_expr(cache_w_lowp):
                    f0, f1 = _unpack_16x2(op, dt_w, wpk[2 * c])
                    f2, f3 = _unpack_16x2(op, dt_w, wpk[2 * c + 1])
                    if cutlass.const_expr(u_off):
                        f0 = f0 + one
                        f1 = f1 + one
                        f2 = f2 + one
                        f3 = f3 + one
                    return f0, f1, f2, f3
                elif cutlass.const_expr(cache_w_f32):
                    return wfc[4 * c], wfc[4 * c + 1], wfc[4 * c + 2], wfc[4 * c + 3]
                else:
                    f0, f1, f2, f3 = _ld_4(op, dt_w, p_w + cutlass.Int64(c4) * cutlass.Int64(4 * bx_w))
                    if cutlass.const_expr(u_off):
                        f0 = f0 + one
                        f1 = f1 + one
                        f2 = f2 + one
                        f3 = f3 + one
                    return f0, f1, f2, f3

            xpk = cute.make_rmem_tensor((2 * n_chunks,), cutlass.Uint32)
            oz = cute.make_rmem_tensor((4,), cutlass.Float32)
            ox = cute.make_rmem_tensor((4,), cutlass.Float32)
            gws = cute.make_rmem_tensor((4,), cutlass.Float32)

            row = cta
            while row < p_m:
                row_el = cutlass.Int64(row) * cutlass.Int64(p_d)
                row_x = row_el << cutlass.Int64(sh_x)
                row_dy = row_el << cutlass.Int64(sh_dy)
                row_dx = row_el << cutlass.Int64(sh_dx)
                row_dz = row_el << cutlass.Int64(sh_dz)
                ss = zf
                xf_c0, xf_c1, xf_c2, xf_c3 = zf, zf, zf, zf

                # Pass 1: load x -> ss
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = tid + cutlass.Uint32(256 * c)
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
                        ss = op.fma_rn_f32(x0, x0, ss)
                        ss = op.fma_rn_f32(x1, x1, ss)
                        ss = op.fma_rn_f32(x2, x2, ss)
                        ss = op.fma_rn_f32(x3, x3, ss)

                ss, ping = _cta_pingpong_sum_256(op, cutlass, cute, ss, sm_red, lane, warp, ping)
                rs = op.rcp_rn_f32(op.ao.sqrt_rn_f32(op.fma_rn_f32(ss, p_inv_d, p_eps)))
                dot = zf

                # Pass 2: dz, dw_reg, dot
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = tid + cutlass.Uint32(256 * c)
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
                                dot = op.fma_rn_f32(gw_v, xh, dot)
                                if cutlass.const_expr(cache_gw):
                                    gws[j] = gw_v
                        if cutlass.const_expr(ndz):
                            _st_4(op, dt_dz, p_dz + row_dz + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dz), oz[0], oz[1], oz[2], oz[3])

                # Pass 3: dx
                if cutlass.const_expr(ndx):
                    dot, ping = _cta_pingpong_sum_256(op, cutlass, cute, dot, sm_red, lane, warp, ping)
                    dot = op.mul_rn_f32(dot, p_inv_d)
                    for c in cutlass.range_constexpr(n_chunks):
                        c4 = tid + cutlass.Uint32(256 * c)
                        if c4 < d4:
                            if cutlass.const_expr(cache_x_lowp):
                                x0, x1 = _unpack_16x2(op, dt_x, xpk[2 * c])
                                x2, x3 = _unpack_16x2(op, dt_x, xpk[2 * c + 1])
                            elif cutlass.const_expr(cache_x_f32):
                                x0, x1, x2, x3 = xf_c0, xf_c1, xf_c2, xf_c3
                            else:
                                x0, x1, x2, x3 = _ld_4(op, dt_x, p_x + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                            xs_4 = (x0, x1, x2, x3)
                            if cutlass.const_expr(cache_gw):
                                for j in cutlass.range_constexpr(4):
                                    xh = op.mul_rn_f32(xs_4[j], rs)
                                    ox[j] = op.mul_rn_f32(op.fma_rn_f32(-xh, dot, gws[j]), rs)
                            else:
                                z0, z1, z2, z3 = _ld_4(op, dt_x, p_z + row_x + cutlass.Int64(c4) * cutlass.Int64(4 * bx_x))
                                dy0, dy1, dy2, dy3 = _ld_4(op, dt_dy, p_dy + row_dy + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dy))
                                w0, w1, w2, w3 = _get_w4(c, c4)
                                zs_4 = (z0, z1, z2, z3)
                                dys_4 = (dy0, dy1, dy2, dy3)
                                ws_4 = (w0, w1, w2, w3)
                                for j in cutlass.range_constexpr(4):
                                    xh = op.mul_rn_f32(xs_4[j], rs)
                                    siluv, _ = _silu_bwd_scalar(op, cutlass, zs_4[j], False)
                                    gw_v = op.mul_rn_f32(op.mul_rn_f32(dys_4[j], siluv), ws_4[j])
                                    ox[j] = op.mul_rn_f32(op.fma_rn_f32(-xh, dot, gw_v), rs)
                            _st_4(op, dt_dx, p_dx + row_dx + cutlass.Int64(c4) * cutlass.Int64(4 * bx_dx), ox[0], ox[1], ox[2], ox[3])

                row = row + p_gx

            if cutlass.const_expr(ndw):
                dwp_row = p_dw_part + ((cutlass.Int64(cta) * cutlass.Int64(p_d)) << cutlass.Int64(2))
                for c in cutlass.range_constexpr(n_chunks):
                    c4 = tid + cutlass.Uint32(256 * c)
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

    # Exact conditional-param ABI wrappers matching original PTX entry signature
    meta = {
        "dt_x": dt_x, "dt_w": dt_w, "dt_dy": dt_dy, "dt_dx": dt_dx, "dt_dz": dt_dz,
        "need_dx": ndx, "need_dz": ndz, "need_dw": ndw, "unit_offset": u_off, "mode": mode, "pdl": use_pdl,
    }
    z64 = cutlass.Int64(0)
    tail_fake = (cutlass.Uint32(1), cutlass.Uint32(4), cutlass.Uint32(1), cutlass.Float32(0.25), cutlass.Float32(1e-6), cutlass.Uint32(1), cuda_driver.CUstream(0))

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
    "_ops",
    "make_broadcast_last",
    "make_causal_shift",
    "make_colsum_part",
    "make_l2_norm_bwd",
    "make_l2_norm_bwd_warp",
    "make_l2_norm_fwd",
    "make_l2_norm_fwd_warp",
    "make_partial_dw_reduce",
    "make_partial_dw_reduce_v4",
    "make_reduce_last",
    "make_resize_last_dim",
    "make_rms_norm_gated_bwd",
    "make_rms_norm_gated_fwd",
    "make_shift",
    "make_xent_bwd_vec4",
]
