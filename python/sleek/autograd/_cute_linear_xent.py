# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (FrontendNext) factories for chunked linear cross-entropy & log-probs.

Contains the 5 Blackwell-optimized kernel factories compiled via Layer-2
``sleek._aot.compile_cute_factory_aot`` and loaded via ``sleek._aot.load_aot_cobject``:
  1. ``make_chunk_xent_fwd``            (online LSE + NLL + label smoothing + z-loss + softcap + PDL)
  2. ``make_xent_reduce_mean``          (single-CTA vectorized device-resident mean + inv_valid + PDL)
  3. ``make_chunk_xent_bwd_inplace``    (in-place vectorized BF16/FP16 grad + valid_vocab zero-pad + PDL)
  4. ``make_chunk_logprobs_fwd``        (online LSE + Shannon entropy + temperature + softcap + PDL)
  5. ``make_chunk_logprobs_bwd_inplace``(in-place vectorized logp + entropy backward + zero-pad + PDL)

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0
``FrontendNext`` resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
All ``cutlass`` / ``cuda.bindings`` imports are strictly lazy inside functions.
"""

_LOG2_E_F32 = 1.4426950408889634
_LN2_F32 = 0.6931471824645996
_NEG_FLT_MAX_F32 = -3.4028234663852886e38
_NEG_1E10_F32 = -1.0e10

_OPS_CACHE = None


def _validate_dtypes(dt_targets: str, dt_logits: str, kernel_name: str) -> None:
    if dt_targets not in ("int32", "int64"):
        raise TypeError(f"{kernel_name} targets must be int32 or int64, got {dt_targets!r}")
    if dt_logits not in ("bfloat16", "float16"):
        raise ValueError(f"{kernel_name} expects dt_logits in ('bfloat16', 'float16'), got {dt_logits!r}")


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
    def ld_g_s32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_s64(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s64 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int64],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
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
    def ld_g_nc_v4_b32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        if l2_256b:
            return _arch.inline_ptx(
                "ld.global.nc.L2::256B.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )
        return ao.ld_global_nc_v4(cutlass.Uint64(addr), cutlass.Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_g_v4_b32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v8_b32(addr, *, l2_256b: bool = True, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.v8.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32] * 8,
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

    # ---- Pure arithmetic & conversions (ALL has_side_effects=False!) ----

    @dsl_user_op
    def ex2_approx_ftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ex2.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def lg2_approx_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "lg2.approx.f32 {$w0}, {$r0};",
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
    def selp_gt0_f32(cond_x, val_gt0, val_le0, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.gt.f32 p, {$r0}, 0f00000000; selp.f32 {$w0}, {$r1}, {$r2}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(cond_x), cutlass.Float32(val_gt0), cutlass.Float32(val_le0)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sub_if_eq_u32_f32(val, delta, lhs, rhs, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; .reg .f32 d; setp.eq.u32 p, {$r2}, {$r3}; sub.f32 d, {$r0}, {$r1}; selp.f32 {$w0}, d, {$r0}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val), cutlass.Float32(delta), cutlass.Uint32(lhs), cutlass.Uint32(rhs)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def add_if_eq_u32_f32(val, delta, lhs, rhs, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; .reg .f32 d; setp.eq.u32 p, {$r2}, {$r3}; add.f32 d, {$r0}, {$r1}; selp.f32 {$w0}, d, {$r0}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val), cutlass.Float32(delta), cutlass.Uint32(lhs), cutlass.Uint32(rhs)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def zero_row_range(row_base, vocab, tid, aln16, aln32, use_v8: cutlass.Constexpr[bool]):
        """Vectorized zeroing of an entire ignored row ``[0, vocab)`` using hoisted ``Uint64`` pointers."""
        z16 = cutlass.Uint16(0)
        z32 = cutlass.Uint32(0)
        v_vec = cutlass.Uint32(0)
        if cutlass.const_expr(use_v8):
            if aln32:
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF0)
                ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                ptr_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr < ptr_end:
                    ao.st_global_v8_b32(ptr, z32, z32, z32, z32, z32, z32, z32, z32)
                    ptr = ptr + cutlass.Uint64(8192)
            elif aln16:
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF8)
                ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                ptr_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr < ptr_end:
                    st_g_v4_b32(ptr, z32, z32, z32, z32)
                    ptr = ptr + cutlass.Uint64(4096)
        else:
            if aln16:
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF8)
                ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                ptr_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr < ptr_end:
                    st_g_v4_b32(ptr, z32, z32, z32, z32)
                    ptr = ptr + cutlass.Uint64(4096)
        ptr_t = row_base + (cutlass.Uint64(v_vec + tid) << cutlass.Uint64(1))
        ptr_t_end = row_base + (cutlass.Uint64(vocab) << cutlass.Uint64(1))
        while ptr_t < ptr_t_end:
            st_g_u16(ptr_t, z16)
            ptr_t = ptr_t + cutlass.Uint64(512)

    @cute.jit
    def zero_pad_tail(row_base, valid_vocab, vocab, tid, aln16, aln32, use_v8: cutlass.Constexpr[bool]):
        """Vectorized zeroing of padded vocab tail ``[valid_vocab, vocab)`` using hoisted ``Uint64`` pointers."""
        z16 = cutlass.Uint16(0)
        z32 = cutlass.Uint32(0)
        tail_start = valid_vocab
        if cutlass.const_expr(use_v8):
            if aln32:
                vv_up = (valid_vocab + cutlass.Uint32(15)) & cutlass.Uint32(0xFFFFFFF0)
                if vv_up > vocab:
                    vv_up = vocab
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF0)
                ptr_h = row_base + (cutlass.Uint64(valid_vocab + tid) << cutlass.Uint64(1))
                ptr_h_end = row_base + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                while ptr_h < ptr_h_end:
                    st_g_u16(ptr_h, z16)
                    ptr_h = ptr_h + cutlass.Uint64(512)
                ptr_v = (
                    row_base
                    + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                    + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                )
                ptr_v_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr_v < ptr_v_end:
                    ao.st_global_v8_b32(ptr_v, z32, z32, z32, z32, z32, z32, z32, z32)
                    ptr_v = ptr_v + cutlass.Uint64(8192)
                tail_start = vv_up if vv_up > v_vec else v_vec
            elif aln16:
                vv_up = (valid_vocab + cutlass.Uint32(7)) & cutlass.Uint32(0xFFFFFFF8)
                if vv_up > vocab:
                    vv_up = vocab
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF8)
                ptr_h = row_base + (cutlass.Uint64(valid_vocab + tid) << cutlass.Uint64(1))
                ptr_h_end = row_base + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                while ptr_h < ptr_h_end:
                    st_g_u16(ptr_h, z16)
                    ptr_h = ptr_h + cutlass.Uint64(512)
                ptr_v = (
                    row_base
                    + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                    + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                )
                ptr_v_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr_v < ptr_v_end:
                    st_g_v4_b32(ptr_v, z32, z32, z32, z32)
                    ptr_v = ptr_v + cutlass.Uint64(4096)
                tail_start = vv_up if vv_up > v_vec else v_vec
        else:
            if aln16:
                vv_up = (valid_vocab + cutlass.Uint32(7)) & cutlass.Uint32(0xFFFFFFF8)
                if vv_up > vocab:
                    vv_up = vocab
                v_vec = vocab & cutlass.Uint32(0xFFFFFFF8)
                ptr_h = row_base + (cutlass.Uint64(valid_vocab + tid) << cutlass.Uint64(1))
                ptr_h_end = row_base + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                while ptr_h < ptr_h_end:
                    st_g_u16(ptr_h, z16)
                    ptr_h = ptr_h + cutlass.Uint64(512)
                ptr_v = (
                    row_base
                    + (cutlass.Uint64(vv_up) << cutlass.Uint64(1))
                    + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                )
                ptr_v_end = row_base + (cutlass.Uint64(v_vec) << cutlass.Uint64(1))
                while ptr_v < ptr_v_end:
                    st_g_v4_b32(ptr_v, z32, z32, z32, z32)
                    ptr_v = ptr_v + cutlass.Uint64(4096)
                tail_start = vv_up if vv_up > v_vec else v_vec
        ptr_t = row_base + (cutlass.Uint64(tail_start + tid) << cutlass.Uint64(1))
        ptr_t_end = row_base + (cutlass.Uint64(vocab) << cutlass.Uint64(1))
        while ptr_t < ptr_t_end:
            st_g_u16(ptr_t, z16)
            ptr_t = ptr_t + cutlass.Uint64(512)

    class _OpsNS:
        pass

    ns = _OpsNS()
    ns.ao = ao
    ns.arch = _arch
    ns.cute = cute
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_s64 = ld_g_s64
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_nc_v4_b32 = ld_g_nc_v4_b32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.ld_g_v8_b32 = ld_g_v8_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.ex2_approx_ftz_f32 = ex2_approx_ftz_f32
    ns.lg2_approx_f32 = lg2_approx_f32
    ns.div_rn_f32 = div_rn_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.unpack_f16_u16 = unpack_f16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.pack_f16_u16 = pack_f16_u16
    ns.selp_gt0_f32 = selp_gt0_f32
    ns.sub_if_eq_u32_f32 = sub_if_eq_u32_f32
    ns.add_if_eq_u32_f32 = add_if_eq_u32_f32
    ns.zero_row_range = zero_row_range
    ns.zero_pad_tail = zero_pad_tail
    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# Shared CuTe DSL Building Blocks (Inlined at Trace Time)
# ---------------------------------------------------------------------------


def _load_and_validate_target(op, cutlass, dt_targets: str, p_targets, row, ignore_index, valid_vocab):
    """Load target index and compute ``(tgt_u32, is_valid_bool)`` with exact 64-bit bounds checks."""
    if cutlass.const_expr(dt_targets == "int32"):
        tgt_s32 = op.ld_g_s32(p_targets + (cutlass.Uint64(row) << cutlass.Uint64(2)))
        tgt_u = cutlass.Uint32(tgt_s32)
        is_valid = (
            (tgt_s32 != ignore_index)
            & (tgt_s32 >= cutlass.Int32(0))
            & (tgt_u < valid_vocab)
        )
        return tgt_u, is_valid
    tgt_s64 = op.ld_g_s64(p_targets + (cutlass.Uint64(row) << cutlass.Uint64(3)))
    ign_s64 = cutlass.Int64(ignore_index)
    vv_s64 = cutlass.Int64(cutlass.Uint64(valid_vocab))
    is_valid = (
        (tgt_s64 != ign_s64)
        & (tgt_s64 >= cutlass.Int64(0))
        & (tgt_s64 < vv_s64)
    )
    tgt_u = cutlass.Uint32(cutlass.Uint64(tgt_s64))
    return tgt_u, is_valid


# ---------------------------------------------------------------------------
# 1. chunk_xent_fwd
# ---------------------------------------------------------------------------


def make_chunk_xent_fwd(
    dt_targets: str = "int32",
    dt_logits: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for single-pass CTA-per-row online LSE + NLL + PDL forward."""
    _validate_dtypes(dt_targets, dt_logits, "chunk_xent_fwd")
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_bf16 = dt_logits == "bfloat16"
    use_v8_b = bool(use_v8)
    use_pdl = bool(pdl)
    unpack_x2 = op.unpack_bf16x2 if is_bf16 else op.unpack_f16x2
    unpack_u16 = op.unpack_bf16_u16 if is_bf16 else op.unpack_f16_u16

    @cute.jit
    def _online_8(
        u0,
        u1,
        u2,
        u3,
        m_cur,
        s_cur,
        sumz,
        softcap,
        inv_cap,
        has_ls,
        with_cap: cutlass.Constexpr[bool],
    ):
        log2e = cutlass.Float32(_LOG2_E_F32)
        z0, z1 = unpack_x2(u0)
        z2, z3 = unpack_x2(u1)
        z4, z5 = unpack_x2(u2)
        z6, z7 = unpack_x2(u3)
        if cutlass.const_expr(with_cap):
            t0, t1 = cute.arch.mul_packed_f32x2((z0, z1), (inv_cap, inv_cap))
            z0, z1 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t0), op.ao.tanh_approx_f32(t1)), (softcap, softcap))
            t2, t3 = cute.arch.mul_packed_f32x2((z2, z3), (inv_cap, inv_cap))
            z2, z3 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t2), op.ao.tanh_approx_f32(t3)), (softcap, softcap))
            t4, t5 = cute.arch.mul_packed_f32x2((z4, z5), (inv_cap, inv_cap))
            z4, z5 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t4), op.ao.tanh_approx_f32(t5)), (softcap, softcap))
            t6, t7 = cute.arch.mul_packed_f32x2((z6, z7), (inv_cap, inv_cap))
            z6, z7 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t6), op.ao.tanh_approx_f32(t7)), (softcap, softcap))
        if has_ls:
            sumz = sumz + ((z0 + z1) + (z2 + z3)) + ((z4 + z5) + (z6 + z7))
        mx01 = op.arch.fmax(z0, z1)
        mx23 = op.arch.fmax(z2, z3)
        mx45 = op.arch.fmax(z4, z5)
        mx67 = op.arch.fmax(z6, z7)
        mx8 = op.arch.fmax(op.arch.fmax(mx01, mx23), op.arch.fmax(mx45, mx67))
        m_new = op.arch.fmax(m_cur, mx8)
        e_a = op.ex2_approx_ftz_f32((m_cur - m_new) * log2e)
        s_cur = s_cur * e_a

        d0, d1 = cute.arch.mul_packed_f32x2(cute.arch.sub_packed_f32x2((z0, z1), (m_new, m_new)), (log2e, log2e))
        s_cur = s_cur + op.ex2_approx_ftz_f32(d0) + op.ex2_approx_ftz_f32(d1)
        d2, d3 = cute.arch.mul_packed_f32x2(cute.arch.sub_packed_f32x2((z2, z3), (m_new, m_new)), (log2e, log2e))
        s_cur = s_cur + op.ex2_approx_ftz_f32(d2) + op.ex2_approx_ftz_f32(d3)
        d4, d5 = cute.arch.mul_packed_f32x2(cute.arch.sub_packed_f32x2((z4, z5), (m_new, m_new)), (log2e, log2e))
        s_cur = s_cur + op.ex2_approx_ftz_f32(d4) + op.ex2_approx_ftz_f32(d5)
        d6, d7 = cute.arch.mul_packed_f32x2(cute.arch.sub_packed_f32x2((z6, z7), (m_new, m_new)), (log2e, log2e))
        s_cur = s_cur + op.ex2_approx_ftz_f32(d6) + op.ex2_approx_ftz_f32(d7)
        return m_new, s_cur, sumz

    @cute.kernel
    def _chunk_xent_fwd_kern(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_row_loss: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_valid: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        label_smoothing: cutlass.Float32,
        z_loss: cutlass.Float32,
        softcap: cutlass.Float32,
    ):
        tid = cutlass.Uint32(op.arch.thread_idx()[0])
        row = cutlass.Uint32(op.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        sm_m = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_s = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_sumz = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        has_cap = softcap > cutlass.Float32(0.0)
        inv_cap = op.div_rn_f32(cutlass.Float32(1.0), softcap) if has_cap else cutlass.Float32(1.0)
        has_ls = label_smoothing > cutlass.Float32(0.0)
        row_base = p_logits + ((cutlass.Uint64(row) * cutlass.Uint64(vocab)) << cutlass.Uint64(1))
        aln16 = (row_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
        aln32 = (row_base & cutlass.Uint64(31)) == cutlass.Uint64(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < rows:
            m_cur = cutlass.Float32(_NEG_FLT_MAX_F32)
            s_cur = cutlass.Float32(0.0)
            sumz = cutlass.Float32(0.0)
            vv_vec = cutlass.Uint32(0)
            log2e = cutlass.Float32(_LOG2_E_F32)

            if cutlass.const_expr(use_v8_b):
                if aln32:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF0)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3, u4, u5, u6, u7 = op.ao.ld_global_nc_v8(ptr, cutlass.Uint32, l2_256b=True)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, True)
                            m_cur, s_cur, sumz = _online_8(u4, u5, u6, u7, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, True)
                            ptr = ptr + cutlass.Uint64(8192)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3, u4, u5, u6, u7 = op.ao.ld_global_nc_v8(ptr, cutlass.Uint32, l2_256b=True)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, False)
                            m_cur, s_cur, sumz = _online_8(u4, u5, u6, u7, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, False)
                            ptr = ptr + cutlass.Uint64(8192)
                elif aln16:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=True)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, True)
                            ptr = ptr + cutlass.Uint64(4096)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=True)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, False)
                            ptr = ptr + cutlass.Uint64(4096)
            else:
                if aln16:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=False)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, True)
                            ptr = ptr + cutlass.Uint64(4096)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=False)
                            m_cur, s_cur, sumz = _online_8(u0, u1, u2, u3, m_cur, s_cur, sumz, softcap, inv_cap, has_ls, False)
                            ptr = ptr + cutlass.Uint64(4096)

            # Scalar tail [vv_vec, valid_vocab)
            ptr_t = row_base + (cutlass.Uint64(vv_vec + tid) << cutlass.Uint64(1))
            ptr_t_end = row_base + (cutlass.Uint64(valid_vocab) << cutlass.Uint64(1))
            while ptr_t < ptr_t_end:
                z = unpack_u16(op.ld_g_u16(ptr_t))
                if has_cap:
                    z = softcap * op.ao.tanh_approx_f32(z * inv_cap)
                if has_ls:
                    sumz = sumz + z
                m_new = op.arch.fmax(m_cur, z)
                e_a = op.ex2_approx_ftz_f32((m_cur - m_new) * log2e)
                e_b = op.ex2_approx_ftz_f32((z - m_new) * log2e)
                s_cur = op.fma_rn_f32(s_cur, e_a, e_b)
                m_cur = m_new
                ptr_t = ptr_t + cutlass.Uint64(512)

            # Warp butterfly merge of (m_cur, s_cur, sumz)
            for off in (16, 8, 4, 2, 1):
                m_oth = op.ao.shfl_bfly_mask(m_cur, cutlass.Int32(off))
                s_oth = op.ao.shfl_bfly_mask(s_cur, cutlass.Int32(off))
                m_new = op.arch.fmax(m_cur, m_oth)
                e_a = op.ex2_approx_ftz_f32((m_cur - m_new) * log2e)
                e_b = op.ex2_approx_ftz_f32((m_oth - m_new) * log2e)
                s_cur = op.fma_rn_f32(s_oth, e_b, s_cur * e_a)
                m_cur = m_new
                sumz = sumz + op.ao.shfl_bfly_mask(sumz, cutlass.Int32(off))

            if lane == cutlass.Uint32(0):
                w_i = cutlass.Int32(warp)
                sm_m[w_i] = m_cur
                sm_s[w_i] = s_cur
                sm_sumz[w_i] = sumz
            op.arch.sync_threads()

            if tid == cutlass.Uint32(0):
                m_cur = sm_m[0]
                s_cur = sm_s[0]
                sumz = sm_sumz[0]
                for w_i in cutlass.range_constexpr(1, 8):
                    m_oth = sm_m[w_i]
                    s_oth = sm_s[w_i]
                    m_new = op.arch.fmax(m_cur, m_oth)
                    e_a = op.ex2_approx_ftz_f32((m_cur - m_new) * log2e)
                    e_b = op.ex2_approx_ftz_f32((m_oth - m_new) * log2e)
                    s_cur = op.fma_rn_f32(s_oth, e_b, s_cur * e_a)
                    m_cur = m_new
                    sumz = sumz + sm_sumz[w_i]

                lse = op.fma_rn_f32(op.lg2_approx_f32(s_cur), cutlass.Float32(_LN2_F32), m_cur)
                row_f32_off = cutlass.Uint64(row) << cutlass.Uint64(2)
                op.st_g_f32(p_lse + row_f32_off, lse)

                tgt_u, is_valid = _load_and_validate_target(
                    op, cutlass, dt_targets, p_targets, row, ignore_index, valid_vocab
                )
                rl = cutlass.Float32(0.0)
                vf = cutlass.Float32(0.0)
                if is_valid:
                    z_tgt = unpack_u16(op.ld_g_u16(row_base + (cutlass.Uint64(tgt_u) << cutlass.Uint64(1))))
                    if has_cap:
                        z_tgt = softcap * op.ao.tanh_approx_f32(z_tgt * inv_cap)
                    nll = lse - z_tgt
                    if has_ls:
                        mean_z = op.div_rn_f32(sumz, cutlass.Float32(valid_vocab))
                        nll = op.fma_rn_f32(
                            label_smoothing,
                            lse - mean_z,
                            nll * (cutlass.Float32(1.0) - label_smoothing),
                        )
                    rl = op.fma_rn_f32(z_loss, lse * lse, nll)
                    vf = cutlass.Float32(1.0)
                op.st_g_f32(p_row_loss + row_f32_off, rl)
                op.st_g_f32(p_valid + row_f32_off, vf)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_row_loss: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_valid: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        label_smoothing: cutlass.Float32,
        z_loss: cutlass.Float32,
        softcap: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_xent_fwd_kern(
            p_logits,
            p_targets,
            p_row_loss,
            p_lse,
            p_valid,
            rows,
            vocab,
            valid_vocab,
            ignore_index,
            label_smoothing,
            z_loss,
            softcap,
        ).launch(grid=(cutlass.Int32(rows), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(-100),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 2. xent_reduce_mean
# ---------------------------------------------------------------------------


def make_xent_reduce_mean(pdl: bool = True):
    """CuTe DSL factory for 1-CTA (256-thread) vectorized ``v4.f32`` device mean reducer + PDL."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    use_pdl = bool(pdl)

    @cute.kernel
    def _xent_reduce_mean_kern(
        p_row_loss: cutlass.Uint64,
        p_valid: cutlass.Uint64,
        p_loss_out: cutlass.Uint64,
        p_inv_valid_out: cutlass.Uint64,
        m: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(op.arch.thread_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        sm_l = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_v = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        aln16 = ((p_row_loss | p_valid) & cutlass.Uint64(15)) == cutlass.Uint64(0)
        sl = cutlass.Float32(0.0)
        sv = cutlass.Float32(0.0)
        m4 = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if aln16:
            m4 = m & cutlass.Uint32(0xFFFFFFFC)
            off = cutlass.Uint64(tid) << cutlass.Uint64(4)
            off_end = cutlass.Uint64(m4) << cutlass.Uint64(2)
            while off < off_end:
                a0, a1, a2, a3 = op.ao.ld_global_nc_v4(p_row_loss + off, cutlass.Float32)
                b0, b1, b2, b3 = op.ao.ld_global_nc_v4(p_valid + off, cutlass.Float32)
                sl = sl + ((a0 + a1) + (a2 + a3))
                sv = sv + ((b0 + b1) + (b2 + b3))
                off = off + cutlass.Uint64(4096)

        off_t = cutlass.Uint64(m4 + tid) << cutlass.Uint64(2)
        off_t_end = cutlass.Uint64(m) << cutlass.Uint64(2)
        while off_t < off_t_end:
            sl = sl + op.ld_g_f32(p_row_loss + off_t)
            sv = sv + op.ld_g_f32(p_valid + off_t)
            off_t = off_t + cutlass.Uint64(1024)

        for off_s in (16, 8, 4, 2, 1):
            sl = sl + op.ao.shfl_bfly_mask(sl, cutlass.Int32(off_s))
            sv = sv + op.ao.shfl_bfly_mask(sv, cutlass.Int32(off_s))

        if lane == cutlass.Uint32(0):
            w_i = cutlass.Int32(warp)
            sm_l[w_i] = sl
            sm_v[w_i] = sv
        op.arch.sync_threads()

        if tid == cutlass.Uint32(0):
            sl = sm_l[0]
            sv = sm_v[0]
            for w_i in cutlass.range_constexpr(1, 8):
                sl = sl + sm_l[w_i]
                sv = sv + sm_v[w_i]
            inv_v = op.div_rn_f32(cutlass.Float32(1.0), sv) if (sv > cutlass.Float32(0.0)) else cutlass.Float32(0.0)
            mean_l = sl * inv_v
            op.st_g_f32(p_loss_out, mean_l)
            op.st_g_f32(p_inv_valid_out, inv_v)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_row_loss: cutlass.Uint64,
        p_valid: cutlass.Uint64,
        p_loss_out: cutlass.Uint64,
        p_inv_valid_out: cutlass.Uint64,
        m: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _xent_reduce_mean_kern(p_row_loss, p_valid, p_loss_out, p_inv_valid_out, m).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 3. chunk_xent_bwd_inplace
# ---------------------------------------------------------------------------


def make_chunk_xent_bwd_inplace(
    dt_targets: str = "int32",
    dt_logits: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for single-pass vectorized in-place CTA-per-row backward + PDL."""
    _validate_dtypes(dt_targets, dt_logits, "chunk_xent_bwd")
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_bf16 = dt_logits == "bfloat16"
    use_v8_b = bool(use_v8)
    use_pdl = bool(pdl)
    unpack_x2 = op.unpack_bf16x2 if is_bf16 else op.unpack_f16x2
    pack_x2 = op.pack_bf16x2 if is_bf16 else op.pack_f16x2
    unpack_u16 = op.unpack_bf16_u16 if is_bf16 else op.unpack_f16_u16
    pack_u16 = op.pack_bf16_u16 if is_bf16 else op.pack_f16_u16

    def _bwd_pair(u, rel, idx0: int, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, with_cap: bool):
        log2e = cutlass.Float32(_LOG2_E_F32)
        one = cutlass.Float32(1.0)
        r0, r1 = unpack_x2(u)
        if cutlass.const_expr(with_cap):
            t0, t1 = cute.arch.mul_packed_f32x2((r0, r1), (inv_cap, inv_cap))
            t0 = op.ao.tanh_approx_f32(t0)
            t1 = op.ao.tanh_approx_f32(t1)
            z0, z1 = cute.arch.mul_packed_f32x2((t0, t1), (softcap, softcap))
            dz0 = one - t0 * t0
            dz1 = one - t1 * t1
        else:
            z0, z1 = r0, r1
            dz0, dz1 = one, one
        d0, d1 = cute.arch.mul_packed_f32x2(cute.arch.sub_packed_f32x2((z0, z1), (lse, lse)), (log2e, log2e))
        p0 = op.ex2_approx_ftz_f32(d0)
        p1 = op.ex2_approx_ftz_f32(d1)
        g0 = op.fma_rn_f32(p0, z_fac, neg_ls_div_v)
        g1 = op.fma_rn_f32(p1, z_fac, neg_ls_div_v)
        g0 = op.sub_if_eq_u32_f32(g0, one_m_ls, rel, cutlass.Uint32(idx0))
        g1 = op.sub_if_eq_u32_f32(g1, one_m_ls, rel, cutlass.Uint32(idx0 + 1))
        if cutlass.const_expr(with_cap):
            g0, g1 = cute.arch.mul_packed_f32x2((g0, g1), (dz0, dz1))
        g0, g1 = cute.arch.mul_packed_f32x2((g0, g1), (scale, scale))
        return pack_x2(g0, g1)

    @cute.kernel
    def _chunk_xent_bwd_kern(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_d_loss: cutlass.Uint64,
        p_inv_valid: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        label_smoothing: cutlass.Float32,
        z_loss: cutlass.Float32,
        softcap: cutlass.Float32,
    ):
        tid = cutlass.Uint32(op.arch.thread_idx()[0])
        row = cutlass.Uint32(op.arch.block_idx()[0])

        row_base = p_logits + ((cutlass.Uint64(row) * cutlass.Uint64(vocab)) << cutlass.Uint64(1))
        aln16 = (row_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
        aln32 = (row_base & cutlass.Uint64(31)) == cutlass.Uint64(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < rows:
            tgt_u, is_valid = _load_and_validate_target(
                op, cutlass, dt_targets, p_targets, row, ignore_index, valid_vocab
            )
            if not is_valid:
                op.zero_row_range(row_base, vocab, tid, aln16, aln32, use_v8_b)
            else:
                lse = op.ld_g_f32(p_lse + (cutlass.Uint64(row) << cutlass.Uint64(2)))
                dl = op.ld_g_f32(p_d_loss)
                inv_v = op.ld_g_f32(p_inv_valid)
                scale = dl * inv_v
                one_m_ls = cutlass.Float32(1.0) - label_smoothing
                neg_ls_div_v = cutlass.Float32(0.0) - op.div_rn_f32(label_smoothing, cutlass.Float32(valid_vocab))
                z_fac = op.fma_rn_f32(cutlass.Float32(2.0), z_loss * lse, cutlass.Float32(1.0))
                has_cap = softcap > cutlass.Float32(0.0)
                inv_cap = op.div_rn_f32(cutlass.Float32(1.0), softcap) if has_cap else cutlass.Float32(1.0)
                vv_vec = cutlass.Uint32(0)

                if cutlass.const_expr(use_v8_b):
                    if aln32:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF0)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(4)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u4 = _bwd_pair(u4, rel, 8, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u5 = _bwd_pair(u5, rel, 10, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u6 = _bwd_pair(u6, rel, 12, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u7 = _bwd_pair(u7, rel, 14, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                op.ao.st_global_v8_b32(ptr, u0, u1, u2, u3, u4, u5, u6, u7)
                                ptr = ptr + cutlass.Uint64(8192)
                                col = col + cutlass.Uint32(4096)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u4 = _bwd_pair(u4, rel, 8, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u5 = _bwd_pair(u5, rel, 10, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u6 = _bwd_pair(u6, rel, 12, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u7 = _bwd_pair(u7, rel, 14, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                op.ao.st_global_v8_b32(ptr, u0, u1, u2, u3, u4, u5, u6, u7)
                                ptr = ptr + cutlass.Uint64(8192)
                                col = col + cutlass.Uint32(4096)
                    elif aln16:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(3)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                else:
                    if aln16:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(3)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, True)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                rel = tgt_u - col
                                u0 = _bwd_pair(u0, rel, 0, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u1 = _bwd_pair(u1, rel, 2, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u2 = _bwd_pair(u2, rel, 4, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                u3 = _bwd_pair(u3, rel, 6, lse, scale, one_m_ls, neg_ls_div_v, z_fac, softcap, inv_cap, False)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)

                # Scalar tail [vv_vec, valid_vocab)
                col_t = vv_vec + tid
                ptr_t = row_base + (cutlass.Uint64(col_t) << cutlass.Uint64(1))
                ptr_t_end = row_base + (cutlass.Uint64(valid_vocab) << cutlass.Uint64(1))
                log2e = cutlass.Float32(_LOG2_E_F32)
                while ptr_t < ptr_t_end:
                    raw = unpack_u16(op.ld_g_u16(ptr_t))
                    z = raw
                    dz_dr = cutlass.Float32(1.0)
                    if has_cap:
                        t_val = op.ao.tanh_approx_f32(raw * inv_cap)
                        z = softcap * t_val
                        dz_dr = cutlass.Float32(1.0) - t_val * t_val
                    p_val = op.ex2_approx_ftz_f32((z - lse) * log2e)
                    grad = op.fma_rn_f32(p_val, z_fac, neg_ls_div_v)
                    if col_t == tgt_u:
                        grad = grad - one_m_ls
                    grad = grad * dz_dr * scale
                    op.st_g_u16(ptr_t, pack_u16(grad))
                    ptr_t = ptr_t + cutlass.Uint64(512)
                    col_t = col_t + cutlass.Uint32(256)

                if valid_vocab < vocab:
                    op.zero_pad_tail(row_base, valid_vocab, vocab, tid, aln16, aln32, use_v8_b)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_d_loss: cutlass.Uint64,
        p_inv_valid: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        label_smoothing: cutlass.Float32,
        z_loss: cutlass.Float32,
        softcap: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_xent_bwd_kern(
            p_logits,
            p_targets,
            p_lse,
            p_d_loss,
            p_inv_valid,
            rows,
            vocab,
            valid_vocab,
            ignore_index,
            label_smoothing,
            z_loss,
            softcap,
        ).launch(grid=(cutlass.Int32(rows), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(-100),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 4. chunk_logprobs_fwd
# ---------------------------------------------------------------------------


def make_chunk_logprobs_fwd(
    dt_targets: str = "int32",
    dt_logits: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for single-pass online LSE + Shannon entropy + logp + PDL forward."""
    _validate_dtypes(dt_targets, dt_logits, "chunk_logprobs_fwd")
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_bf16 = dt_logits == "bfloat16"
    use_v8_b = bool(use_v8)
    use_pdl = bool(pdl)
    unpack_x2 = op.unpack_bf16x2 if is_bf16 else op.unpack_f16x2
    unpack_u16 = op.unpack_bf16_u16 if is_bf16 else op.unpack_f16_u16

    def _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, with_cap: bool):
        log2e = cutlass.Float32(_LOG2_E_F32)
        neg_1e10 = cutlass.Float32(_NEG_1E10_F32)
        zero = cutlass.Float32(0.0)
        z0, z1 = unpack_x2(u0)
        z2, z3 = unpack_x2(u1)
        z4, z5 = unpack_x2(u2)
        z6, z7 = unpack_x2(u3)
        if cutlass.const_expr(with_cap):
            t0, t1 = cute.arch.mul_packed_f32x2((z0, z1), (inv_cap, inv_cap))
            z0, z1 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t0), op.ao.tanh_approx_f32(t1)), (softcap, softcap))
            t2, t3 = cute.arch.mul_packed_f32x2((z2, z3), (inv_cap, inv_cap))
            z2, z3 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t2), op.ao.tanh_approx_f32(t3)), (softcap, softcap))
            t4, t5 = cute.arch.mul_packed_f32x2((z4, z5), (inv_cap, inv_cap))
            z4, z5 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t4), op.ao.tanh_approx_f32(t5)), (softcap, softcap))
            t6, t7 = cute.arch.mul_packed_f32x2((z6, z7), (inv_cap, inv_cap))
            z6, z7 = cute.arch.mul_packed_f32x2((op.ao.tanh_approx_f32(t6), op.ao.tanh_approx_f32(t7)), (softcap, softcap))
        z0, z1 = cute.arch.mul_packed_f32x2((z0, z1), (inv_temp, inv_temp))
        z2, z3 = cute.arch.mul_packed_f32x2((z2, z3), (inv_temp, inv_temp))
        z4, z5 = cute.arch.mul_packed_f32x2((z4, z5), (inv_temp, inv_temp))
        z6, z7 = cute.arch.mul_packed_f32x2((z6, z7), (inv_temp, inv_temp))

        mx8 = op.arch.fmax(
            op.arch.fmax(op.arch.fmax(z0, z1), op.arch.fmax(z2, z3)),
            op.arch.fmax(op.arch.fmax(z4, z5), op.arch.fmax(z6, z7)),
        )
        m_new = op.arch.fmax(m_cur, mx8)
        d_a = op.selp_gt0_f32(s_cur, op.arch.fmax(m_cur - m_new, neg_1e10), zero)
        e_a = op.ex2_approx_ftz_f32(d_a * log2e)
        q_cur = op.fma_rn_f32(s_cur, d_a, q_cur) * e_a
        s_cur = s_cur * e_a

        for za, zb in ((z0, z1), (z2, z3), (z4, z5), (z6, z7)):
            da, db = cute.arch.sub_packed_f32x2((za, zb), (m_new, m_new))
            da = op.arch.fmax(da, neg_1e10)
            db = op.arch.fmax(db, neg_1e10)
            ea = op.ex2_approx_ftz_f32(da * log2e)
            eb = op.ex2_approx_ftz_f32(db * log2e)
            s_cur = s_cur + ea + eb
            q_cur = op.fma_rn_f32(eb, db, op.fma_rn_f32(ea, da, q_cur))
        return m_new, s_cur, q_cur

    @cute.kernel
    def _chunk_logprobs_fwd_kern(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_logp: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_entropy: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        inv_temp: cutlass.Float32,
        softcap: cutlass.Float32,
        write_entropy: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(op.arch.thread_idx()[0])
        row = cutlass.Uint32(op.arch.block_idx()[0])
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        sm_m = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_s = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))
        sm_q = cute.make_tensor(op.arch.alloc_smem(cutlass.Float32, 8, alignment=16), cute.make_layout((8,)))

        has_cap = softcap > cutlass.Float32(0.0)
        inv_cap = op.div_rn_f32(cutlass.Float32(1.0), softcap) if has_cap else cutlass.Float32(1.0)
        row_base = p_logits + ((cutlass.Uint64(row) * cutlass.Uint64(vocab)) << cutlass.Uint64(1))
        aln16 = (row_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
        aln32 = (row_base & cutlass.Uint64(31)) == cutlass.Uint64(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < rows:
            m_cur = cutlass.Float32(_NEG_FLT_MAX_F32)
            s_cur = cutlass.Float32(0.0)
            q_cur = cutlass.Float32(0.0)
            vv_vec = cutlass.Uint32(0)
            log2e = cutlass.Float32(_LOG2_E_F32)
            neg_1e10 = cutlass.Float32(_NEG_1E10_F32)
            zero = cutlass.Float32(0.0)

            if cutlass.const_expr(use_v8_b):
                if aln32:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF0)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3, u4, u5, u6, u7 = op.ao.ld_global_nc_v8(ptr, cutlass.Uint32, l2_256b=True)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, True)
                            m_cur, s_cur, q_cur = _online_lp_8(u4, u5, u6, u7, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, True)
                            ptr = ptr + cutlass.Uint64(8192)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3, u4, u5, u6, u7 = op.ao.ld_global_nc_v8(ptr, cutlass.Uint32, l2_256b=True)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, False)
                            m_cur, s_cur, q_cur = _online_lp_8(u4, u5, u6, u7, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, False)
                            ptr = ptr + cutlass.Uint64(8192)
                elif aln16:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=True)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, True)
                            ptr = ptr + cutlass.Uint64(4096)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=True)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, False)
                            ptr = ptr + cutlass.Uint64(4096)
            else:
                if aln16:
                    vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                    ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                    ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                    if has_cap:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=False)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, True)
                            ptr = ptr + cutlass.Uint64(4096)
                    else:
                        while ptr < ptr_end:
                            u0, u1, u2, u3 = op.ld_g_nc_v4_b32(ptr, l2_256b=False)
                            m_cur, s_cur, q_cur = _online_lp_8(u0, u1, u2, u3, m_cur, s_cur, q_cur, inv_temp, softcap, inv_cap, False)
                            ptr = ptr + cutlass.Uint64(4096)

            # Scalar tail [vv_vec, valid_vocab)
            ptr_t = row_base + (cutlass.Uint64(vv_vec + tid) << cutlass.Uint64(1))
            ptr_t_end = row_base + (cutlass.Uint64(valid_vocab) << cutlass.Uint64(1))
            while ptr_t < ptr_t_end:
                z = unpack_u16(op.ld_g_u16(ptr_t))
                if has_cap:
                    z = softcap * op.ao.tanh_approx_f32(z * inv_cap)
                z = z * inv_temp
                m_new = op.arch.fmax(m_cur, z)
                d_a = op.arch.fmax(m_cur - m_new, neg_1e10)
                d_a = d_a if (s_cur > zero) else zero
                e_a = op.ex2_approx_ftz_f32(d_a * log2e)
                d_b = op.arch.fmax(z - m_new, neg_1e10)
                e_b = op.ex2_approx_ftz_f32(d_b * log2e)
                q_cur = op.fma_rn_f32(e_b, d_b, op.fma_rn_f32(s_cur, d_a, q_cur) * e_a)
                s_cur = op.fma_rn_f32(s_cur, e_a, e_b)
                m_cur = m_new
                ptr_t = ptr_t + cutlass.Uint64(512)

            # Warp butterfly merge of (m_cur, s_cur, q_cur)
            for off in (16, 8, 4, 2, 1):
                m_oth = op.ao.shfl_bfly_mask(m_cur, cutlass.Int32(off))
                s_oth = op.ao.shfl_bfly_mask(s_cur, cutlass.Int32(off))
                q_oth = op.ao.shfl_bfly_mask(q_cur, cutlass.Int32(off))
                m_new = op.arch.fmax(m_cur, m_oth)
                d_a = op.arch.fmax(m_cur - m_new, neg_1e10)
                d_a = d_a if (s_cur > zero) else zero
                e_a = op.ex2_approx_ftz_f32(d_a * log2e)
                d_b = op.arch.fmax(m_oth - m_new, neg_1e10)
                d_b = d_b if (s_oth > zero) else zero
                e_b = op.ex2_approx_ftz_f32(d_b * log2e)
                q_cur = op.fma_rn_f32(
                    op.fma_rn_f32(s_oth, d_b, q_oth),
                    e_b,
                    op.fma_rn_f32(s_cur, d_a, q_cur) * e_a,
                )
                s_cur = op.fma_rn_f32(s_oth, e_b, s_cur * e_a)
                m_cur = m_new

            if lane == cutlass.Uint32(0):
                w_i = cutlass.Int32(warp)
                sm_m[w_i] = m_cur
                sm_s[w_i] = s_cur
                sm_q[w_i] = q_cur
            op.arch.sync_threads()

            if tid == cutlass.Uint32(0):
                m_cur = sm_m[0]
                s_cur = sm_s[0]
                q_cur = sm_q[0]
                for w_i in cutlass.range_constexpr(1, 8):
                    m_oth = sm_m[w_i]
                    s_oth = sm_s[w_i]
                    q_oth = sm_q[w_i]
                    m_new = op.arch.fmax(m_cur, m_oth)
                    d_a = op.arch.fmax(m_cur - m_new, neg_1e10)
                    d_a = d_a if (s_cur > zero) else zero
                    e_a = op.ex2_approx_ftz_f32(d_a * log2e)
                    d_b = op.arch.fmax(m_oth - m_new, neg_1e10)
                    d_b = d_b if (s_oth > zero) else zero
                    e_b = op.ex2_approx_ftz_f32(d_b * log2e)
                    q_cur = op.fma_rn_f32(
                        op.fma_rn_f32(s_oth, d_b, q_oth),
                        e_b,
                        op.fma_rn_f32(s_cur, d_a, q_cur) * e_a,
                    )
                    s_cur = op.fma_rn_f32(s_oth, e_b, s_cur * e_a)
                    m_cur = m_new

                log_s = op.lg2_approx_f32(s_cur) * cutlass.Float32(_LN2_F32)
                lse = m_cur + log_s
                ent = log_s - op.div_rn_f32(q_cur, s_cur)
                row_f32_off = cutlass.Uint64(row) << cutlass.Uint64(2)
                op.st_g_f32(p_lse + row_f32_off, lse)

                tgt_u, is_valid = _load_and_validate_target(
                    op, cutlass, dt_targets, p_targets, row, ignore_index, valid_vocab
                )
                lp = cutlass.Float32(0.0)
                if is_valid:
                    z_tgt = unpack_u16(op.ld_g_u16(row_base + (cutlass.Uint64(tgt_u) << cutlass.Uint64(1))))
                    if has_cap:
                        z_tgt = softcap * op.ao.tanh_approx_f32(z_tgt * inv_cap)
                    lp = z_tgt * inv_temp - lse
                else:
                    ent = cutlass.Float32(0.0)
                op.st_g_f32(p_logp + row_f32_off, lp)
                if write_entropy != cutlass.Uint32(0):
                    op.st_g_f32(p_entropy + row_f32_off, ent)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_logp: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_entropy: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        inv_temp: cutlass.Float32,
        softcap: cutlass.Float32,
        write_entropy: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_logprobs_fwd_kern(
            p_logits,
            p_targets,
            p_logp,
            p_lse,
            p_entropy,
            rows,
            vocab,
            valid_vocab,
            ignore_index,
            inv_temp,
            softcap,
            write_entropy,
        ).launch(grid=(cutlass.Int32(rows), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(-100),
        cutlass.Float32(1.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 5. chunk_logprobs_bwd_inplace
# ---------------------------------------------------------------------------


def make_chunk_logprobs_bwd_inplace(
    dt_targets: str = "int32",
    dt_logits: str = "bfloat16",
    use_v8: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for single-pass vectorized in-place logp + entropy backward + PDL."""
    _validate_dtypes(dt_targets, dt_logits, "chunk_logprobs_bwd")
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    is_bf16 = dt_logits == "bfloat16"
    use_v8_b = bool(use_v8)
    use_pdl = bool(pdl)
    unpack_x2 = op.unpack_bf16x2 if is_bf16 else op.unpack_f16x2
    pack_x2 = op.pack_bf16x2 if is_bf16 else op.pack_f16x2
    unpack_u16 = op.unpack_bf16_u16 if is_bf16 else op.unpack_f16_u16
    pack_u16 = op.pack_bf16_u16 if is_bf16 else op.pack_f16_u16

    def _lp_bwd_pair(u, rel, idx0: int, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, with_cap: bool):
        log2e = cutlass.Float32(_LOG2_E_F32)
        one = cutlass.Float32(1.0)
        zero = cutlass.Float32(0.0)
        r0, r1 = unpack_x2(u)
        if cutlass.const_expr(with_cap):
            t0, t1 = cute.arch.mul_packed_f32x2((r0, r1), (inv_cap, inv_cap))
            t0 = op.ao.tanh_approx_f32(t0)
            t1 = op.ao.tanh_approx_f32(t1)
            zc0, zc1 = cute.arch.mul_packed_f32x2((t0, t1), (softcap, softcap))
            dz0 = one - t0 * t0
            dz1 = one - t1 * t1
        else:
            zc0, zc1 = r0, r1
            dz0, dz1 = one, one
        z0, z1 = cute.arch.mul_packed_f32x2((zc0, zc1), (inv_temp, inv_temp))
        lp0, lp1 = cute.arch.sub_packed_f32x2((z0, z1), (lse, lse))
        d0, d1 = cute.arch.mul_packed_f32x2((lp0, lp1), (log2e, log2e))
        p0 = op.ex2_approx_ftz_f32(d0)
        p1 = op.ex2_approx_ftz_f32(d1)
        g0 = zero - p0 * op.fma_rn_f32(g_h, lp0 + ent, g_lp)
        g1 = zero - p1 * op.fma_rn_f32(g_h, lp1 + ent, g_lp)
        g0 = op.add_if_eq_u32_f32(g0, g_lp, rel, cutlass.Uint32(idx0))
        g1 = op.add_if_eq_u32_f32(g1, g_lp, rel, cutlass.Uint32(idx0 + 1))
        if cutlass.const_expr(with_cap):
            g0, g1 = cute.arch.mul_packed_f32x2((g0, g1), (dz0, dz1))
        g0, g1 = cute.arch.mul_packed_f32x2((g0, g1), (inv_temp, inv_temp))
        return pack_x2(g0, g1)

    @cute.kernel
    def _chunk_logprobs_bwd_kern(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_entropy: cutlass.Uint64,
        p_d_logp: cutlass.Uint64,
        p_d_ent: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        inv_temp: cutlass.Float32,
        softcap: cutlass.Float32,
        has_dlp: cutlass.Uint32,
        has_dent: cutlass.Uint32,
    ):
        tid = cutlass.Uint32(op.arch.thread_idx()[0])
        row = cutlass.Uint32(op.arch.block_idx()[0])

        row_base = p_logits + ((cutlass.Uint64(row) * cutlass.Uint64(vocab)) << cutlass.Uint64(1))
        aln16 = (row_base & cutlass.Uint64(15)) == cutlass.Uint64(0)
        aln32 = (row_base & cutlass.Uint64(31)) == cutlass.Uint64(0)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_wait()

        if row < rows:
            tgt_u, is_valid = _load_and_validate_target(
                op, cutlass, dt_targets, p_targets, row, ignore_index, valid_vocab
            )
            if not is_valid:
                op.zero_row_range(row_base, vocab, tid, aln16, aln32, use_v8_b)
            else:
                row_f32_off = cutlass.Uint64(row) << cutlass.Uint64(2)
                lse = op.ld_g_f32(p_lse + row_f32_off)
                g_lp = cutlass.Float32(0.0)
                if has_dlp != cutlass.Uint32(0):
                    g_lp = op.ld_g_f32(p_d_logp + row_f32_off)
                g_h = cutlass.Float32(0.0)
                ent = cutlass.Float32(0.0)
                if has_dent != cutlass.Uint32(0):
                    g_h = op.ld_g_f32(p_d_ent + row_f32_off)
                    ent = op.ld_g_f32(p_entropy + row_f32_off)
                has_cap = softcap > cutlass.Float32(0.0)
                inv_cap = op.div_rn_f32(cutlass.Float32(1.0), softcap) if has_cap else cutlass.Float32(1.0)
                vv_vec = cutlass.Uint32(0)

                if cutlass.const_expr(use_v8_b):
                    if aln32:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF0)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(5))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(4)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u4 = _lp_bwd_pair(u4, rel, 8, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u5 = _lp_bwd_pair(u5, rel, 10, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u6 = _lp_bwd_pair(u6, rel, 12, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u7 = _lp_bwd_pair(u7, rel, 14, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                op.ao.st_global_v8_b32(ptr, u0, u1, u2, u3, u4, u5, u6, u7)
                                ptr = ptr + cutlass.Uint64(8192)
                                col = col + cutlass.Uint32(4096)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3, u4, u5, u6, u7 = op.ld_g_v8_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u4 = _lp_bwd_pair(u4, rel, 8, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u5 = _lp_bwd_pair(u5, rel, 10, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u6 = _lp_bwd_pair(u6, rel, 12, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u7 = _lp_bwd_pair(u7, rel, 14, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                op.ao.st_global_v8_b32(ptr, u0, u1, u2, u3, u4, u5, u6, u7)
                                ptr = ptr + cutlass.Uint64(8192)
                                col = col + cutlass.Uint32(4096)
                    elif aln16:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(3)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=True)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                else:
                    if aln16:
                        vv_vec = valid_vocab & cutlass.Uint32(0xFFFFFFF8)
                        ptr = row_base + (cutlass.Uint64(tid) << cutlass.Uint64(4))
                        ptr_end = row_base + (cutlass.Uint64(vv_vec) << cutlass.Uint64(1))
                        col = tid << cutlass.Uint32(3)
                        if has_cap:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, True)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)
                        else:
                            while ptr < ptr_end:
                                u0, u1, u2, u3 = op.ld_g_v4_b32(ptr, l2_256b=False)
                                rel = tgt_u - col
                                u0 = _lp_bwd_pair(u0, rel, 0, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u1 = _lp_bwd_pair(u1, rel, 2, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u2 = _lp_bwd_pair(u2, rel, 4, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                u3 = _lp_bwd_pair(u3, rel, 6, lse, ent, g_lp, g_h, inv_temp, softcap, inv_cap, False)
                                op.st_g_v4_b32(ptr, u0, u1, u2, u3)
                                ptr = ptr + cutlass.Uint64(4096)
                                col = col + cutlass.Uint32(2048)

                # Scalar tail [vv_vec, valid_vocab)
                col_t = vv_vec + tid
                ptr_t = row_base + (cutlass.Uint64(col_t) << cutlass.Uint64(1))
                ptr_t_end = row_base + (cutlass.Uint64(valid_vocab) << cutlass.Uint64(1))
                log2e = cutlass.Float32(_LOG2_E_F32)
                while ptr_t < ptr_t_end:
                    raw = unpack_u16(op.ld_g_u16(ptr_t))
                    z_cap = raw
                    dz_dr = cutlass.Float32(1.0)
                    if has_cap:
                        t_val = op.ao.tanh_approx_f32(raw * inv_cap)
                        z_cap = softcap * t_val
                        dz_dr = cutlass.Float32(1.0) - t_val * t_val
                    z = z_cap * inv_temp
                    log_p = z - lse
                    p_val = op.ex2_approx_ftz_f32(log_p * log2e)
                    grad = cutlass.Float32(0.0) - p_val * op.fma_rn_f32(g_h, log_p + ent, g_lp)
                    if col_t == tgt_u:
                        grad = grad + g_lp
                    grad = grad * dz_dr * inv_temp
                    op.st_g_u16(ptr_t, pack_u16(grad))
                    ptr_t = ptr_t + cutlass.Uint64(512)
                    col_t = col_t + cutlass.Uint32(256)

                if valid_vocab < vocab:
                    op.zero_pad_tail(row_base, valid_vocab, vocab, tid, aln16, aln32, use_v8_b)

        if cutlass.const_expr(use_pdl):
            op.ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_targets: cutlass.Uint64,
        p_lse: cutlass.Uint64,
        p_entropy: cutlass.Uint64,
        p_d_logp: cutlass.Uint64,
        p_d_ent: cutlass.Uint64,
        rows: cutlass.Uint32,
        vocab: cutlass.Uint32,
        valid_vocab: cutlass.Uint32,
        ignore_index: cutlass.Int32,
        inv_temp: cutlass.Float32,
        softcap: cutlass.Float32,
        has_dlp: cutlass.Uint32,
        has_dent: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_logprobs_bwd_kern(
            p_logits,
            p_targets,
            p_lse,
            p_entropy,
            p_d_logp,
            p_d_ent,
            rows,
            vocab,
            valid_vocab,
            ignore_index,
            inv_temp,
            softcap,
            has_dlp,
            has_dent,
        ).launch(grid=(cutlass.Int32(rows), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Int32(-100),
        cutlass.Float32(1.0),
        cutlass.Float32(0.0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


__all__ = [
    "make_chunk_xent_fwd",
    "make_xent_reduce_mean",
    "make_chunk_xent_bwd_inplace",
    "make_chunk_logprobs_fwd",
    "make_chunk_logprobs_bwd_inplace",
]
