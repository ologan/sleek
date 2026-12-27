# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Mamba-2 SSD Forward & Decode Kernels (0 B spills).

Provides 6 ``@cute.jit`` factories (covering all 7 forward/decode entries):
  1. ``make_ssd_chunk_cumsum_kernel``: warp ``shuffle_sync_up`` segmented FP32 chunk cumsum.
  2. ``make_ssd_chunk_state_kernel``: Tensor Core ``MmaF16BF16Op((16, 8, 16))`` + ``LdMatrix``
     local chunk state with XOR-swizzled static SMEM and 0-extra-barrier ``doc_id`` suffix mask.
  3. ``make_ssd_state_passing_kernel``: software-pipelined ``v4.f32`` inter-chunk state passing
     (plain + shared 4-warp ``doc_id`` 128-chunk flag builder).
  4. ``make_ssd_chunk_cb_kernel``: Tensor Core lower-triangular ``CB = C @ B^T`` Gram matrix.
  5. ``make_ssd_chunk_scan_output_kernel``: fused inter-chunk + causal intra-chunk Tensor Core
     scan output with SMEM ``X`` reuse for optional ``D`` skip and optional ``SiLU(z)`` gate.
  6. ``make_ssd_step_kernel``: 0-SMEM, 0-barrier warp-shuffle O(1) recurrent decode step.

NOTE: Intentionally omits postponed annotation evaluation (PEP 563) so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_OPS_CACHE = None

_VALID_CHUNK_SIZES = (32, 64)
_VALID_HEADDIMS = (32, 64, 128)
_VALID_DSTATES = (16, 32, 64, 128)
_IO_DTYPES = ("bfloat16", "float16")
_FP32_OR_LOWP = ("float32", "bfloat16", "float16")


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell primitives for SSD fwd & bwd."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op
    from cutlass.cute.nvgpu import warp

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    # --- Global loads / stores (side-effecting) ---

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
    def ld_g_u16(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.b32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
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
    def ld_g_v2_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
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
    def st_g_u16(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val)],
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
    def ld_g_b32_pred(addr, pred, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.b32 {$w0}, 0; @p ld.global.b32 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_b32_pred(addr, val, pred, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r2}, 0; @p st.global.b32 [{$r0}], {$r1}; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val), cutlass.Uint32(pred)],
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

    # --- Pure arithmetic & conversion primitives (has_side_effects=False) ---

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
    def exp_ftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .f32 t; mul.f32 t, {$r0}, 0f3FB8AA3B; ex2.approx.ftz.f32 {$w0}, t; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def softplus_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p_hi, p_lo; .reg .f32 c, e, t, l; "
            "setp.gtu.f32 p_hi, {$r0}, 0f41A00000; "
            "setp.lt.f32 p_lo, {$r0}, 0fC0800000; "
            "min.f32 c, {$r0}, 0f41A00000; "
            "mul.f32 e, c, 0f3FB8AA3B; "
            "ex2.approx.ftz.f32 e, e; "
            "fma.rn.f32 t, e, 0f3EAAAAAB, 0fBF000000; "
            "fma.rn.f32 t, e, t, 0f3F800000; "
            "mul.f32 t, e, t; "
            "add.f32 l, e, 0f3F800000; "
            "lg2.approx.ftz.f32 l, l; "
            "mul.f32 l, l, 0f3F317218; "
            "selp.f32 l, t, l, p_lo; "
            "selp.f32 {$w0}, {$r0}, l, p_hi; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def silu_f32(z, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p_ninf; .reg .f32 e, d, r; "
            "setp.eq.f32 p_ninf, {$r0}, 0fFF800000; "
            "neg.f32 e, {$r0}; "
            "mul.f32 e, e, 0f3FB8AA3B; "
            "ex2.approx.ftz.f32 e, e; "
            "add.f32 d, e, 0f3F800000; "
            "div.rn.f32 r, {$r0}, d; "
            "selp.f32 {$w0}, 0f00000000, r, p_ninf; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(z)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sigmoid_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p_ge; .reg .f32 e, d, inv, einv; "
            "abs.f32 e, {$r0}; neg.f32 e, e; "
            "mul.f32 e, e, 0f3FB8AA3B; ex2.approx.ftz.f32 e, e; "
            "add.f32 d, e, 0f3F800000; div.rn.f32 inv, 0f3F800000, d; "
            "mul.f32 einv, e, inv; "
            "setp.ge.f32 p_ge, {$r0}, 0f00000000; "
            "selp.f32 {$w0}, inv, einv, p_ge; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def silu_and_dsilu_f32(z, *, loc=None, ip=None):
        """Compute ``(silu(z), dsilu(z))`` in FP32 with exact ``+/-inf`` and ``NaN`` handling."""
        return _arch.inline_ptx(
            "{ .reg .pred p_ge, p_ninf; .reg .f32 e, d, inv, einv, sig, oms, silu, zc, ds; "
            "abs.f32 e, {$r0}; neg.f32 e, e; "
            "mul.f32 e, e, 0f3FB8AA3B; ex2.approx.ftz.f32 e, e; "
            "add.f32 d, e, 0f3F800000; div.rn.f32 inv, 0f3F800000, d; "
            "mul.f32 einv, e, inv; "
            "setp.ge.f32 p_ge, {$r0}, 0f00000000; "
            "selp.f32 sig, inv, einv, p_ge; "
            "selp.f32 oms, einv, inv, p_ge; "
            "mul.f32 silu, {$r0}, sig; "
            "setp.eq.f32 p_ninf, {$r0}, 0fFF800000; "
            "selp.f32 {$w0}, 0f00000000, silu, p_ninf; "
            "max.NaN.f32 zc, {$r0}, 0fC2C80000; "
            "min.NaN.f32 zc, zc, 0f42C80000; "
            "fma.rn.f32 ds, zc, oms, 0f3F800000; "
            "mul.f32 {$w1}, sig, ds; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(z)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def clamp_subgrad_f32(du, v, lo, hi, *, loc=None, ip=None):
        """Apply exact PyTorch clamp subgradient (preserving ``NaN`` in ``v``)."""
        return _arch.inline_ptx(
            "{ .reg .pred p_ge, p_le, p_in, p_nan; .reg .f32 t; "
            "setp.ge.f32 p_ge, {$r1}, {$r2}; "
            "setp.le.f32 p_le, {$r1}, {$r3}; "
            "and.pred p_in, p_ge, p_le; "
            "setp.nan.f32 p_nan, {$r1}, {$r1}; "
            "selp.f32 t, {$r0}, 0f00000000, p_in; "
            "selp.f32 {$w0}, {$r1}, t, p_nan; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[
                cutlass.Float32(du),
                cutlass.Float32(v),
                cutlass.Float32(lo),
                cutlass.Float32(hi),
            ],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def clz_u32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "clz.b32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(x)],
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
    def unpack_bf16x2(packed, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 rlo, rhi; shl.b32 rlo, {$r0}, 16; and.b32 rhi, {$r0}, 0xFFFF0000; "
            "mov.b32 {$w0}, rlo; mov.b32 {$w1}, rhi; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(packed)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(packed, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; "
            "cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(packed)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_bf16_u16_to_f32(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f16_u16_to_f32(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.f32.f16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_to_bf16_u16(f, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.bf16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_to_f16_u16(f, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.f16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def u32_to_u16x2(packed, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 { {$w0}, {$w1} }, {$r0};",
            write_only_types=[cutlass.Uint16, cutlass.Uint16],
            read_only_args=[cutlass.Uint32(packed)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def u32x2_to_u64(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b64 {$w0}, { {$r0}, {$r1} };",
            write_only_types=[cutlass.Uint64],
            read_only_args=[cutlass.Uint32(lo), cutlass.Uint32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def u16_to_bf16(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b16 {$w0}, {$r0};",
            write_only_types=[cutlass.BFloat16],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def u16_to_f16(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float16],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def ld_scalar_f32(addr, dt_str: cutlass.Constexpr[str]):
        if cutlass.const_expr(dt_str == "float32"):
            return ld_g_f32(addr)
        h = ld_g_u16(addr)
        if cutlass.const_expr(dt_str == "float16"):
            return cvt_f16_u16_to_f32(h)
        return cvt_bf16_u16_to_f32(h)

    @cute.jit
    def st_scalar_f32(addr, val, dt_str: cutlass.Constexpr[str]):
        if cutlass.const_expr(dt_str == "float32"):
            st_g_f32(addr, val)
        elif cutlass.const_expr(dt_str == "float16"):
            st_g_u16(addr, cvt_f32_to_f16_u16(val))
        else:
            st_g_u16(addr, cvt_f32_to_bf16_u16(val))

    @cute.jit
    def pack_io_x2(lo, hi, is_f16: cutlass.Constexpr[bool]):
        if cutlass.const_expr(is_f16):
            return pack_f16x2(lo, hi)
        return pack_bf16x2(lo, hi)

    @cute.jit
    def unpack_io_x2(packed, is_f16: cutlass.Constexpr[bool]):
        if cutlass.const_expr(is_f16):
            return unpack_f16x2(packed)
        return unpack_bf16x2(packed)

    @cute.jit
    def u16_to_ab(h, is_f16: cutlass.Constexpr[bool]):
        if cutlass.const_expr(is_f16):
            return u16_to_f16(h)
        return u16_to_bf16(h)

    # --- Shared CuTe Device Helpers (MMA + Swizzle + doc_id) ---

    def make_swz_layout(rows, cols):
        swz_b = 1 if cols == 16 else (2 if cols == 32 else 3)
        swz = cute.make_swizzle(swz_b, 3, 3)
        return cute.make_composed_layout(swz, 0, cute.make_layout((rows, cols), stride=(cols, 1)))

    def make_pad_layout(rows, cols):
        return cute.make_layout((rows, cols), stride=(cols + 8, 1))

    def make_mma_2x2(ab_dt, BN):
        mma_op = warp.MmaF16BF16Op(ab_dt, cutlass.Float32, (16, 8, 16))
        perm_n = 16 if BN == 16 else 32
        tiled_mma = cute.make_tiled_mma(
            mma_op,
            cute.make_layout((2, 2, 1), stride=(2, 1, 1)),
            permutation_mnk=(32, perm_n, 16),
        )
        atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), ab_dt)
        copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
        nb_mat = 2 if BN == 16 else 4
        atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, nb_mat), ab_dt)
        copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
        return tiled_mma, copy_a, copy_b

    @cute.jit
    def run_mma_k_tile(
        tiled_mma,
        copy_a,
        copy_b,
        thr_a,
        thr_b,
        sA,
        sB,
        tCrA_k,
        tCrB_k,
        tCrAv,
        tCrBv,
        tCrC,
        BK: cutlass.Constexpr[int],
    ):
        tCsA = thr_a.partition_S(sA)
        tCsB = thr_b.partition_S(sB)
        if cutlass.const_expr(BK == 64):
            for k1 in cutlass.range_constexpr(2):
                for k0 in cutlass.range_constexpr(2):
                    cute.copy(copy_a, tCsA[None, None, (k0, k1)], tCrAv[None, None, 0])
                    cute.copy(copy_b, tCsB[None, None, (k0, k1)], tCrBv[None, None, 0])
                    cute.gemm(tiled_mma, tCrC, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC)
        else:
            for ks in cutlass.range_constexpr(BK // 16):
                cute.copy(copy_a, tCsA[None, None, ks], tCrAv[None, None, 0])
                cute.copy(copy_b, tCsB[None, None, ks], tCrBv[None, None, 0])
                cute.gemm(tiled_mma, tCrC, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC)

    @cute.jit
    def run_mma_k_tile_flat(
        tiled_mma,
        copy_a,
        copy_b,
        thr_a,
        thr_b,
        sA,
        sB,
        tCrA_k,
        tCrB_k,
        tCrAv,
        tCrBv,
        tCrC,
        BK: cutlass.Constexpr[int],
    ):
        tCsA = thr_a.partition_S(sA)
        tCsB = thr_b.partition_S(sB)
        for ks in cutlass.range_constexpr(BK // 16):
            cute.copy(copy_a, tCsA[None, None, ks], tCrAv[None, None, 0])
            cute.copy(copy_b, tCsB[None, None, ks], tCrBv[None, None, 0])
            cute.gemm(tiled_mma, tCrC, tCrA_k[None, None, 0], tCrB_k[None, None, 0], tCrC)

    @cute.jit
    def build_chunk_seg_regs(Q: cutlass.Constexpr[int], tid, b, T, t0, doc_ptr, s_seg_w0):
        """Q-thread CTA (Q in {32, 64}) computing ``(doc_cur, seg_id)`` clamped to ``T - 1``."""
        tm1 = T - cutlass.Uint32(1)
        tc = t0 + tid
        tc = cutlass.select_(tc < tm1, tc, tm1)
        doc_off = (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tc)) << cutlass.Uint64(2)
        doc_cur = ld_g_s32(doc_ptr + doc_off)
        if cutlass.const_expr(Q == 64):
            if tid == cutlass.Uint32(31):
                s_seg_w0[0] = doc_cur
            _arch.sync_threads()
        lane = tid & cutlass.Uint32(31)
        doc_shf = _arch.shuffle_sync_up(doc_cur, 1, mask=0xFFFFFFFF, mask_and_clamp=0)
        doc_prev = cutlass.select_(lane > cutlass.Uint32(0), doc_shf, doc_cur)
        if cutlass.const_expr(Q == 64):
            if tid == cutlass.Uint32(32):
                doc_prev = s_seg_w0[0]
        seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
        for off in cutlass.range_constexpr(5):
            step = 1 << off
            shf = _arch.shuffle_sync_up(seg_id, step, mask=0xFFFFFFFF, mask_and_clamp=0)
            seg_id = cutlass.select_(lane >= cutlass.Uint32(step), seg_id + shf, seg_id)
        if cutlass.const_expr(Q == 64):
            if tid == cutlass.Uint32(31):
                s_seg_w0[1] = seg_id
            _arch.sync_threads()
            if tid >= cutlass.Uint32(32):
                seg_id = seg_id + s_seg_w0[1]
        return doc_cur, seg_id

    @cute.jit
    def build_sseg_128(Q: cutlass.Constexpr[int], tid, b, T, t0, doc_ptr, sSeg):
        """128-thread CTA populating ``sSeg[0..Q-1]`` with per-chunk segment IDs (``-1`` if ``doc < 0``)."""
        tm1 = T - cutlass.Uint32(1)
        lane = tid & cutlass.Uint32(31)
        if cutlass.const_expr(Q == 32):
            if tid < cutlass.Uint32(32):
                tc = t0 + tid
                tc = cutlass.select_(tc < tm1, tc, tm1)
                doc_off = (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tc)) << cutlass.Uint64(2)
                doc_cur = ld_g_s32(doc_ptr + doc_off)
                doc_shf = _arch.shuffle_sync_up(doc_cur, 1, mask=0xFFFFFFFF, mask_and_clamp=0)
                doc_prev = cutlass.select_(lane > cutlass.Uint32(0), doc_shf, doc_cur)
                seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
                for off in cutlass.range_constexpr(5):
                    step = 1 << off
                    shf = _arch.shuffle_sync_up(seg_id, step, mask=0xFFFFFFFF, mask_and_clamp=0)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(step), seg_id + shf, seg_id)
                seg_id = cutlass.select_(doc_cur < cutlass.Int32(0), cutlass.Int32(-1), seg_id)
                sSeg[cutlass.Int32(tid)] = seg_id
            _arch.sync_threads()
        else:
            doc_cur = cutlass.Int32(0)
            if tid < cutlass.Uint32(64):
                tc = t0 + tid
                tc = cutlass.select_(tc < tm1, tc, tm1)
                doc_off = (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tc)) << cutlass.Uint64(2)
                doc_cur = ld_g_s32(doc_ptr + doc_off)
                if tid == cutlass.Uint32(31):
                    sSeg[64] = doc_cur
            _arch.sync_threads()
            seg_id = cutlass.Int32(0)
            if tid < cutlass.Uint32(64):
                doc_shf = _arch.shuffle_sync_up(doc_cur, 1, mask=0xFFFFFFFF, mask_and_clamp=0)
                doc_prev = cutlass.select_(lane > cutlass.Uint32(0), doc_shf, doc_cur)
                if tid == cutlass.Uint32(32):
                    doc_prev = sSeg[64]
                seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
                for off in cutlass.range_constexpr(5):
                    step = 1 << off
                    shf = _arch.shuffle_sync_up(seg_id, step, mask=0xFFFFFFFF, mask_and_clamp=0)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(step), seg_id + shf, seg_id)
                if tid == cutlass.Uint32(31):
                    sSeg[65] = seg_id
            _arch.sync_threads()
            if tid < cutlass.Uint32(64):
                if tid >= cutlass.Uint32(32):
                    seg_id = seg_id + sSeg[65]
                seg_id = cutlass.select_(doc_cur < cutlass.Int32(0), cutlass.Int32(-1), seg_id)
                sSeg[cutlass.Int32(tid)] = seg_id
            _arch.sync_threads()

    @cute.jit
    def fill_chunk_doc_flags_tile(s_cfl, tile_base, tlen, doc_b_ptr, tm1, Q, warp_id, lane):
        """4-warp parallel fill of up to 128 chunk flags into ``s_cfl[0..tlen-1]`` (1 ``sync_threads()``)."""
        q64 = Q == cutlass.Uint32(64)
        cloc = warp_id
        while cloc < tlen:
            cfill = tile_base + cloc
            dt0 = cfill * Q
            tc = dt0 + lane
            tc = cutlass.select_(tc < tm1, tc, tm1)
            dl = ld_g_s32(doc_b_ptr + (cutlass.Uint64(tc) << cutlass.Uint64(2)))
            d0 = _arch.shuffle_sync(dl, 0, mask=0xFFFFFFFF, mask_and_clamp=31)
            deq = (d0 >= cutlass.Int32(0)) & (dl == d0)
            if q64:
                tc2 = dt0 + lane + cutlass.Uint32(32)
                tc2 = cutlass.select_(tc2 < tm1, tc2, tm1)
                dl2 = ld_g_s32(doc_b_ptr + (cutlass.Uint64(tc2) << cutlass.Uint64(2)))
                deq = deq & (dl2 == d0)
            span = _arch.vote_all_sync(deq, mask=0xFFFFFFFF)
            if lane == cutlass.Uint32(0):
                entry = d0 >= cutlass.Int32(0)
                if cfill > cutlass.Uint32(0):
                    d_prev = ld_g_s32(doc_b_ptr + (cutlass.Uint64(dt0 - cutlass.Uint32(1)) << cutlass.Uint64(2)))
                    entry = entry & (d_prev == d0)
                fl = cutlass.select_(entry, cutlass.Uint32(1), cutlass.Uint32(0)) | cutlass.select_(
                    span, cutlass.Uint32(2), cutlass.Uint32(0)
                )
                s_cfl[cutlass.Int32(cloc)] = fl
            cloc = cloc + cutlass.Uint32(4)
        _arch.sync_threads()

    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_u16 = ld_g_u16
    ns.ld_g_b32 = ld_g_b32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.st_g_f32 = st_g_f32
    ns.st_g_u16 = st_g_u16
    ns.st_g_b32 = st_g_b32
    ns.ld_g_b32_pred = ld_g_b32_pred
    ns.st_g_b32_pred = st_g_b32_pred
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.exp_ftz_f32 = exp_ftz_f32
    ns.softplus_f32 = softplus_f32
    ns.silu_f32 = silu_f32
    ns.sigmoid_f32 = sigmoid_f32
    ns.silu_and_dsilu_f32 = silu_and_dsilu_f32
    ns.clamp_subgrad_f32 = clamp_subgrad_f32
    ns.clz_u32 = clz_u32
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.cvt_bf16_u16_to_f32 = cvt_bf16_u16_to_f32
    ns.cvt_f16_u16_to_f32 = cvt_f16_u16_to_f32
    ns.cvt_f32_to_bf16_u16 = cvt_f32_to_bf16_u16
    ns.cvt_f32_to_f16_u16 = cvt_f32_to_f16_u16
    ns.u32_to_u16x2 = u32_to_u16x2
    ns.u32x2_to_u64 = u32x2_to_u64
    ns.u16_to_bf16 = u16_to_bf16
    ns.u16_to_f16 = u16_to_f16
    ns.ld_scalar_f32 = ld_scalar_f32
    ns.st_scalar_f32 = st_scalar_f32
    ns.pack_io_x2 = pack_io_x2
    ns.unpack_io_x2 = unpack_io_x2
    ns.u16_to_ab = u16_to_ab
    ns.make_swz_layout = make_swz_layout
    ns.make_pad_layout = make_pad_layout
    ns.make_mma_2x2 = make_mma_2x2
    ns.run_mma_k_tile = run_mma_k_tile
    ns.run_mma_k_tile_flat = run_mma_k_tile_flat
    ns.build_chunk_seg_regs = build_chunk_seg_regs
    ns.build_sseg_128 = build_sseg_128
    ns.fill_chunk_doc_flags_tile = fill_chunk_doc_flags_tile

    _OPS_CACHE = ns
    return ns


def _elem_shift(dt_str: str) -> int:
    return 2 if dt_str == "float32" else 1


# ---------------------------------------------------------------------------
# 1. Stage-1: Chunk Cumsum (Warp shuffle_sync_up Segmented Scan)
# ---------------------------------------------------------------------------


def make_ssd_chunk_cumsum_kernel(
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    has_doc_id: bool = False,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Mamba-2 SSD Stage-1 chunk cumsum kernel."""
    Q = int(chunk_size)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if dt_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_dtype must be in {_FP32_OR_LOWP}, got {dt_dtype!r}")
    if dt_bias_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_bias_dtype must be in {_FP32_OR_LOWP}, got {dt_bias_dtype!r}")

    has_b = bool(has_dt_bias)
    eff_bias_dt = dt_bias_dtype if has_b else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl)
    q_shift = 5 if Q == 32 else 6
    dt_sh = _elem_shift(dt_dtype)
    bias_sh = _elem_shift(eff_bias_dt)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _ssd_chunk_cumsum_kernel(
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
    ):
        if cutlass.const_expr(Q == 64):
            s_w0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 1, alignment=16), (1,))
            if cutlass.const_expr(doc):
                s_seg_w0 = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 3, alignment=16), (3,))
            else:
                s_seg_w0 = None
        else:
            s_w0 = None
            s_seg_w0 = None

        idx_i, _, _ = cute.arch.block_idx()
        l_i, _, _ = cute.arch.thread_idx()
        idx = cutlass.Uint32(idx_i)
        l_u = cutlass.Uint32(l_i)
        lane = l_u & cutlass.Uint32(31)

        h = idx % H
        bc = idx // H
        c = bc % nchunks
        b = bc // nchunks
        t0 = c << cutlass.Uint32(q_shift)
        t = t0 + l_u

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc):
            doc_cur, seg_id = op.build_chunk_seg_regs(Q, l_u, b, T, t0, doc_id_ptr, s_seg_w0)
            inb = (t < T) & (doc_cur >= cutlass.Int32(0))
        else:
            doc_cur = cutlass.Int32(0)
            seg_id = cutlass.Int32(0)
            inb = t < T

        f_dt = cutlass.Float32(0.0)
        f_dA = cutlass.Float32(0.0)
        if inb:
            h64 = cutlass.Uint64(h)
            dt_idx = (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t)) * cutlass.Uint64(H) + h64
            f_dt = op.ld_scalar_f32(dt_ptr + (dt_idx << cutlass.Uint64(dt_sh)), dt_dtype)
            if cutlass.const_expr(has_b):
                f_bias = op.ld_scalar_f32(dt_bias_ptr + (h64 << cutlass.Uint64(bias_sh)), eff_bias_dt)
                f_dt = f_dt + f_bias
            if cutlass.const_expr(sp):
                f_dt = op.softplus_f32(f_dt)
            if cutlass.const_expr(lim):
                f_dt = ao.min_nan_f32(ao.max_nan_f32(f_dt, dt_min), dt_max)
            f_A = op.ld_g_f32(A_ptr + (h64 << cutlass.Uint64(2)))
            f_dA = f_dt * f_A
            if cutlass.const_expr(doc):
                if t > cutlass.Uint32(0):
                    prev_off = (
                        cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t - cutlass.Uint32(1))
                    ) << cutlass.Uint64(2)
                    doc_prev = op.ld_g_s32(doc_id_ptr + prev_off)
                    f_dA = cutlass.select_(doc_cur == doc_prev, f_dA, cutlass.Float32(0.0))

        out_off = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift)) + cutlass.Uint64(l_u)) << cutlass.Uint64(2)
        op.st_g_f32(dt_eff_ptr + out_off, f_dt)

        for off in cutlass.range_constexpr(5):
            step = 1 << off
            shf = cute.arch.shuffle_sync_up(f_dA, step, mask=0xFFFFFFFF, mask_and_clamp=0)
            ok = lane >= cutlass.Uint32(step)
            if cutlass.const_expr(doc):
                seg_shf = cute.arch.shuffle_sync_up(seg_id, step, mask=0xFFFFFFFF, mask_and_clamp=0)
                ok = ok & (seg_id == seg_shf)
            f_dA = cutlass.select_(ok, f_dA + shf, f_dA)

        if cutlass.const_expr(Q == 64):
            if l_u == cutlass.Uint32(31):
                s_w0[0] = f_dA
                if cutlass.const_expr(doc):
                    s_seg_w0[2] = seg_id
            cute.arch.sync_threads()
            if l_u >= cutlass.Uint32(32):
                w0_v = s_w0[0]
                if cutlass.const_expr(doc):
                    ok2 = seg_id == s_seg_w0[2]
                    f_dA = cutlass.select_(ok2, f_dA + w0_v, f_dA)
                else:
                    f_dA = f_dA + w0_v

        op.st_g_f32(dA_cs_ptr + out_off, f_dA)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_chunk_cumsum_kernel(
            dt_ptr, A_ptr, dt_bias_ptr, dt_eff_ptr, dA_cs_ptr, doc_id_ptr, T, H, nchunks, dt_min, dt_max
        ).launch(grid=(grid_x, 1, 1), block=(Q, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Float32(0.0),
        cutlass.Float32(1e9),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "dt_dtype": dt_dtype,
        "has_dt_bias": has_b,
        "dt_bias_dtype": eff_bias_dt,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "has_doc_id": doc,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 2. Stage-2: Local Chunk State (Tensor Core m16n8k16 + LdMatrix + Swizzle)
# ---------------------------------------------------------------------------


def make_ssd_chunk_state_kernel(
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Mamba-2 SSD Stage-2 local chunk state kernel."""
    Q = int(chunk_size)
    P = int(headdim)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    is_f16 = io_dtype == "float16"
    doc = bool(has_doc_id)
    use_pdl = bool(pdl)

    BM = min(P, 64)
    BN = min(N, 64)
    P_tiles = P // BM
    N_tiles = N // BN
    M_rep = BM // 32
    N_rep = BN // 16
    q_shift = 5 if Q == 32 else 6

    x_step_l = 128 // BM
    x_n_iters = Q // x_step_l
    x_p_mask = BM - 1
    x_p_shift = 5 if BM == 32 else 6

    b_n_pairs = BN // 2
    b_step_l = 128 // b_n_pairs
    b_n_iters = Q // b_step_l
    b_np_mask = b_n_pairs - 1
    b_np_shift = 3 if b_n_pairs == 8 else (4 if b_n_pairs == 16 else 5)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_chunk_state_kernel(
        x_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        states_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sW = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        if cutlass.const_expr(doc):
            sValid = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Uint32, 2 if Q == 64 else 1, alignment=16),
                (2 if Q == 64 else 1,),
            )
        else:
            sValid = None
        pX = cute.arch.alloc_smem(ab_dt, BM * Q, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, BN * Q, alignment=128)
        sX = cute.make_tensor(pX, op.make_swz_layout(BM, Q))
        sB = cute.make_tensor(pB, op.make_swz_layout(BN, Q))

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        bch = cutlass.Uint32(cta_i)
        if cutlass.const_expr(N_tiles == 2):
            nt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            nt = cutlass.Uint32(0)
        if cutlass.const_expr(P_tiles == 2):
            pt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            pt = cutlass.Uint32(0)

        h = bch % H
        bc = bch // H
        c = bc % nchunks
        b = bc // nchunks
        g = h // grp_sz

        t0 = c << cutlass.Uint32(q_shift)
        p0 = pt * cutlass.Uint32(BM)
        n0 = nt * cutlass.Uint32(BN)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Precompute sW[l] = exp(dA_cs[Q-1] - dA_cs[l]) * dt_eff[l] (and doc suffix bitmask with 0 extra barriers)
        if tid < cutlass.Uint32(Q):
            w_mask_ok = cutlass.Boolean(True)
            if cutlass.const_expr(doc):
                tm1 = T - cutlass.Uint32(1)
                bT = cutlass.Uint64(b) * cutlass.Uint64(T)
                if cutlass.const_expr(Q == 32):
                    t_cur = t0 + tid
                    tc = cutlass.select_(t_cur < tm1, t_cur, tm1)
                    d_cur = op.ld_g_s32(doc_id_ptr + ((bT + cutlass.Uint64(tc)) << cutlass.Uint64(2)))
                    d_end = cute.arch.shuffle_sync(d_cur, 31, mask=0xFFFFFFFF, mask_and_clamp=31)
                    diff_m = cutlass.Uint32(cute.arch.vote_ballot_sync(d_cur != d_end, mask=0xFFFFFFFF))
                    sh = cutlass.Uint32(32) - op.clz_u32(diff_m)
                    vm = cutlass.Uint32(0xFFFFFFFF) << sh
                    vm = cutlass.select_(d_end < cutlass.Int32(0), cutlass.Uint32(0), vm)
                    inb_m = cutlass.Uint32(cute.arch.vote_ballot_sync(t_cur < T, mask=0xFFFFFFFF))
                    vm = vm & inb_m
                    if tid == cutlass.Uint32(0):
                        sValid[0] = vm
                    w_mask_ok = ((vm >> lane) & cutlass.Uint32(1)) != cutlass.Uint32(0)
                else:
                    t_hi = t0 + lane + cutlass.Uint32(32)
                    tc_hi = cutlass.select_(t_hi < tm1, t_hi, tm1)
                    d_hi = op.ld_g_s32(doc_id_ptr + ((bT + cutlass.Uint64(tc_hi)) << cutlass.Uint64(2)))
                    d_end = cute.arch.shuffle_sync(d_hi, 31, mask=0xFFFFFFFF, mask_and_clamp=31)
                    diff_hi = cutlass.Uint32(cute.arch.vote_ballot_sync(d_hi != d_end, mask=0xFFFFFFFF))
                    vm_w = cutlass.Uint32(0)
                    if warp_id == cutlass.Uint32(0):
                        t_lo = t0 + lane
                        tc_lo = cutlass.select_(t_lo < tm1, t_lo, tm1)
                        d_lo = op.ld_g_s32(doc_id_ptr + ((bT + cutlass.Uint64(tc_lo)) << cutlass.Uint64(2)))
                        diff_lo = cutlass.Uint32(cute.arch.vote_ballot_sync(d_lo != d_end, mask=0xFFFFFFFF))
                        sh = cutlass.Uint32(32) - op.clz_u32(diff_lo)
                        vm_w = cutlass.select_(
                            sh < cutlass.Uint32(32),
                            cutlass.Uint32(0xFFFFFFFF) << (sh & cutlass.Uint32(31)),
                            cutlass.Uint32(0),
                        )
                        keep_lo = (diff_hi == cutlass.Uint32(0)) & (d_end >= cutlass.Int32(0))
                        vm_w = cutlass.select_(keep_lo, vm_w, cutlass.Uint32(0))
                        inb_m = cutlass.Uint32(cute.arch.vote_ballot_sync(t_lo < T, mask=0xFFFFFFFF))
                        vm_w = vm_w & inb_m
                        if lane == cutlass.Uint32(0):
                            sValid[0] = vm_w
                    else:
                        sh = cutlass.Uint32(32) - op.clz_u32(diff_hi)
                        vm_w = cutlass.Uint32(0xFFFFFFFF) << sh
                        vm_w = cutlass.select_(d_end < cutlass.Int32(0), cutlass.Uint32(0), vm_w)
                        inb_m = cutlass.Uint32(cute.arch.vote_ballot_sync(t_hi < T, mask=0xFFFFFFFF))
                        vm_w = vm_w & inb_m
                        if lane == cutlass.Uint32(0):
                            sValid[1] = vm_w
                    w_mask_ok = ((vm_w >> lane) & cutlass.Uint32(1)) != cutlass.Uint32(0)

            bch_b = cutlass.Uint64(bch) << cutlass.Uint64(q_shift + 2)
            l_b = cutlass.Uint64(tid) << cutlass.Uint64(2)
            da_base = dA_cs_ptr + bch_b
            f_da_end = op.ld_g_f32(da_base + cutlass.Uint64((Q - 1) * 4))
            f_da_l = op.ld_g_f32(da_base + l_b)
            f_dt_l = op.ld_g_f32(dt_eff_ptr + bch_b + l_b)
            f_w = op.exp_ftz_f32(f_da_end - f_da_l) * f_dt_l
            if cutlass.const_expr(doc):
                f_w = cutlass.select_(w_mask_ok, f_w, cutlass.Float32(0.0))
            sW[cutlass.Int32(tid)] = f_w
        cute.arch.sync_threads()

        if cutlass.const_expr(doc):
            vmask_lo = sValid[0]
            vmask_hi = sValid[1] if cutlass.const_expr(Q == 64) else cutlass.Uint32(0)
        else:
            vmask_lo = cutlass.Uint32(0)
            vmask_hi = cutlass.Uint32(0)

        # Load X[b, t0 + l, h, p0 + ploc] * sW[l] -> sX[ploc, l]
        ploc = tid & cutlass.Uint32(x_p_mask)
        l0_x = tid >> cutlass.Uint32(x_p_shift)
        pabs = p0 + ploc
        xp = x_ptr + (
            (
                (
                    (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0 + l0_x)) * cutlass.Uint64(H)
                    + cutlass.Uint64(h)
                )
                * cutlass.Uint64(P)
                + cutlass.Uint64(pabs)
            )
            << cutlass.Uint64(1)
        )
        x_lstep_bytes = cutlass.Uint64(H) * cutlass.Uint64(P * 2 * x_step_l)
        for it in cutlass.range_constexpr(x_n_iters):
            l_off = it * x_step_l
            l_cur = l0_x + cutlass.Uint32(l_off)
            if cutlass.const_expr(doc):
                vm_use = vmask_hi if cutlass.const_expr(Q == 64 and l_off >= 32) else vmask_lo
                bit_pos = l_cur & cutlass.Uint32(31)
                inb_x = ((vm_use >> bit_pos) & cutlass.Uint32(1)) != cutlass.Uint32(0)
            else:
                inb_x = (t0 + l_cur) < T
            val_x = ab_dt(0.0)
            if inb_x:
                f_x = op.ld_scalar_f32(xp, io_dtype)
                val_x = ab_dt(f_x * sW[cutlass.Int32(l_cur)])
            sX[cutlass.Int32(ploc), cutlass.Int32(l_cur)] = val_x
            xp = xp + x_lstep_bytes

        # Load B_ssm[b, t0 + l, g, n0 + 2*np : +2] -> sB[2*np..+1, l] via 4B-aligned ld.global.b32
        np_loc = tid & cutlass.Uint32(b_np_mask)
        l0_b = tid >> cutlass.Uint32(b_np_shift)
        nloc0 = np_loc << cutlass.Uint32(1)
        nloc1 = nloc0 + cutlass.Uint32(1)
        bp = B_ptr + (
            (
                (
                    (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0 + l0_b)) * cutlass.Uint64(G)
                    + cutlass.Uint64(g)
                )
                * cutlass.Uint64(N)
                + cutlass.Uint64(n0 + nloc0)
            )
            << cutlass.Uint64(1)
        )
        b_lstep_bytes = cutlass.Uint64(G) * cutlass.Uint64(N * 2 * b_step_l)
        for it in cutlass.range_constexpr(b_n_iters):
            l_off = it * b_step_l
            l_cur = l0_b + cutlass.Uint32(l_off)
            if cutlass.const_expr(doc):
                vm_use = vmask_hi if cutlass.const_expr(Q == 64 and l_off >= 32) else vmask_lo
                bit_pos = l_cur & cutlass.Uint32(31)
                inb_b = ((vm_use >> bit_pos) & cutlass.Uint32(1)) != cutlass.Uint32(0)
            else:
                inb_b = (t0 + l_cur) < T
            pk_b = cutlass.Uint32(0)
            if inb_b:
                pk_b = op.ld_g_b32(bp)
            h0, h1 = op.u32_to_u16x2(pk_b)
            sB[cutlass.Int32(nloc0), cutlass.Int32(l_cur)] = op.u16_to_ab(h0, is_f16)
            sB[cutlass.Int32(nloc1), cutlass.Int32(l_cur)] = op.u16_to_ab(h1, is_f16)
            bp = bp + b_lstep_bytes
        cute.arch.sync_threads()

        # Tensor Core MMA: [BM, Q] @ [BN, Q]^T -> FP32 [BM, BN]
        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, BN)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((BM, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((BN, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)
        tCrC.fill(0.0)

        op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sX, sB, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, Q)

        # Epilogue: coalesced v2.f32 stores to chunk_states[bch, P, N]
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        out_base = states_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(P * N)) << cutlass.Uint64(2))
        for mi in cutlass.range_constexpr(M_rep):
            r0 = p0 + cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = p0 + cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            row0_ptr = out_base + ((cutlass.Uint64(r0) * cutlass.Uint64(N)) << cutlass.Uint64(2))
            row1_ptr = out_base + ((cutlass.Uint64(r1) * cutlass.Uint64(N)) << cutlass.Uint64(2))
            for ni in cutlass.range_constexpr(N_rep):
                c0 = n0 + cutlass.Uint32(tCcC[(0, 0), mi, ni][1])
                cb_off = cutlass.Uint64(c0) << cutlass.Uint64(2)
                op.st_g_v2_f32(row0_ptr + cb_off, tCrC[(0, 0), mi, ni], tCrC[(1, 0), mi, ni])
                op.st_g_v2_f32(row1_ptr + cb_off, tCrC[(0, 1), mi, ni], tCrC[(1, 1), mi, ni])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        states_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_chunk_state_kernel(
            x_ptr, B_ptr, dt_eff_ptr, dA_cs_ptr, states_ptr, doc_id_ptr, T, H, G, grp_sz, nchunks
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 3. Stage-3: Inter-Chunk FP32 State Passing (Plain + doc_id Pipelined v4.f32)
# ---------------------------------------------------------------------------


def make_ssd_state_passing_kernel(has_doc_id: bool = False, pdl: bool = True):
    """Build ``@cute.jit`` factory for Mamba-2 SSD Stage-3 pipelined FP32 state passing."""
    doc = bool(has_doc_id)
    use_pdl = bool(pdl)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _ssd_state_passing_kernel(
        states_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        init_ptr: cutlass.Uint64,
        final_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        nchunks: cutlass.Uint32,
        H: cutlass.Uint32,
        PN: cutlass.Uint32,
        Q: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        T: cutlass.Uint32,
    ):
        if cutlass.const_expr(doc):
            s_cfl = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, 128, alignment=16), (128,))
        else:
            s_cfl = None

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        pn_blk = cta % pn_blocks
        bh = cta // pn_blocks
        h = bh % H
        b = bh // H
        pn_idx = (pn_blk << cutlass.Uint32(9)) + (tid << cutlass.Uint32(2))

        if cutlass.const_expr(doc):
            doc_b_ptr = doc_id_ptr + ((cutlass.Uint64(b) * cutlass.Uint64(T)) << cutlass.Uint64(2))
            tm1 = T - cutlass.Uint32(1)
        else:
            doc_b_ptr = cutlass.Uint64(0)
            tm1 = cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Optional initial_states (scalar f32 -> no 16B alignment requirement on caller)
        h0 = cutlass.Float32(0.0)
        h1 = cutlass.Float32(0.0)
        h2 = cutlass.Float32(0.0)
        h3 = cutlass.Float32(0.0)
        if init_ptr != cutlass.Uint64(0):
            load_init = cutlass.Boolean(True)
            if cutlass.const_expr(doc):
                load_init = op.ld_g_s32(doc_b_ptr) >= cutlass.Int32(0)
            if load_init:
                ioff = (cutlass.Uint64(bh) * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2)
                ip = init_ptr + ioff
                h0 = op.ld_g_f32(ip)
                h1 = op.ld_g_f32(ip + cutlass.Uint64(4))
                h2 = op.ld_g_f32(ip + cutlass.Uint64(8))
                h3 = op.ld_g_f32(ip + cutlass.Uint64(12))

        bh0 = cutlass.Uint64(b) * cutlass.Uint64(nchunks) * cutlass.Uint64(H) + cutlass.Uint64(h)
        st_ptr = states_ptr + ((bh0 * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2))
        st_str = (cutlass.Uint64(H) * cutlass.Uint64(PN)) << cutlass.Uint64(2)
        da_ptr = dA_cs_ptr + ((bh0 * cutlass.Uint64(Q) + cutlass.Uint64(Q - cutlass.Uint32(1))) << cutlass.Uint64(2))
        da_str = (cutlass.Uint64(H) * cutlass.Uint64(Q)) << cutlass.Uint64(2)

        # Software-pipelined preload of chunk 0
        l0, l1, l2, l3 = op.ld_g_v4_f32(st_ptr)
        ncm1 = nchunks - cutlass.Uint32(1)
        c = cutlass.Uint32(0)

        if cutlass.const_expr(doc):
            while c < nchunks:
                cloc = c & cutlass.Uint32(127)
                if cloc == cutlass.Uint32(0):
                    if c > cutlass.Uint32(0):
                        cute.arch.sync_threads()
                    rem = nchunks - c
                    tlen = cutlass.select_(rem < cutlass.Uint32(128), rem, cutlass.Uint32(128))
                    op.fill_chunk_doc_flags_tile(s_cfl, c, tlen, doc_b_ptr, tm1, Q, warp_id, lane)
                fl = s_cfl[cutlass.Int32(cloc)]
                p_entry = (fl & cutlass.Uint32(1)) != cutlass.Uint32(0)
                p_span = (fl & cutlass.Uint32(2)) != cutlass.Uint32(0)

                stn = st_ptr + st_str
                has_next = c < ncm1
                n0 = cutlass.Float32(0.0)
                n1 = cutlass.Float32(0.0)
                n2 = cutlass.Float32(0.0)
                n3 = cutlass.Float32(0.0)
                if has_next:
                    n0, n1, n2, n3 = op.ld_g_v4_f32(stn)

                h0 = cutlass.select_(p_entry, h0, cutlass.Float32(0.0))
                h1 = cutlass.select_(p_entry, h1, cutlass.Float32(0.0))
                h2 = cutlass.select_(p_entry, h2, cutlass.Float32(0.0))
                h3 = cutlass.select_(p_entry, h3, cutlass.Float32(0.0))
                op.st_g_v4_f32(st_ptr, h0, h1, h2, h3)
                if p_span:
                    f_sc = op.exp_ftz_f32(op.ld_g_f32(da_ptr))
                    h0 = f_sc * h0 + l0
                    h1 = f_sc * h1 + l1
                    h2 = f_sc * h2 + l2
                    h3 = f_sc * h3 + l3
                else:
                    h0 = l0
                    h1 = l1
                    h2 = l2
                    h3 = l3
                if has_next:
                    l0 = n0
                    l1 = n1
                    l2 = n2
                    l3 = n3
                    st_ptr = stn
                    da_ptr = da_ptr + da_str
                c = c + cutlass.Uint32(1)
        else:
            while c < ncm1:
                stn = st_ptr + st_str
                n0, n1, n2, n3 = op.ld_g_v4_f32(stn)
                f_da = op.ld_g_f32(da_ptr)
                op.st_g_v4_f32(st_ptr, h0, h1, h2, h3)
                f_sc = op.exp_ftz_f32(f_da)
                h0 = f_sc * h0 + l0
                h1 = f_sc * h1 + l1
                h2 = f_sc * h2 + l2
                h3 = f_sc * h3 + l3
                l0 = n0
                l1 = n1
                l2 = n2
                l3 = n3
                st_ptr = stn
                da_ptr = da_ptr + da_str
                c = c + cutlass.Uint32(1)

            op.st_g_v4_f32(st_ptr, h0, h1, h2, h3)
            f_sc = op.exp_ftz_f32(op.ld_g_f32(da_ptr))
            h0 = f_sc * h0 + l0
            h1 = f_sc * h1 + l1
            h2 = f_sc * h2 + l2
            h3 = f_sc * h3 + l3

        # Optional final_states (scalar f32 -> no 16B alignment requirement)
        if final_ptr != cutlass.Uint64(0):
            foff = (cutlass.Uint64(bh) * cutlass.Uint64(PN) + cutlass.Uint64(pn_idx)) << cutlass.Uint64(2)
            fp = final_ptr + foff
            op.st_g_f32(fp, h0)
            op.st_g_f32(fp + cutlass.Uint64(4), h1)
            op.st_g_f32(fp + cutlass.Uint64(8), h2)
            op.st_g_f32(fp + cutlass.Uint64(12), h3)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        states_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        init_ptr: cutlass.Uint64,
        final_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        nchunks: cutlass.Uint32,
        H: cutlass.Uint32,
        PN: cutlass.Uint32,
        Q: cutlass.Uint32,
        pn_blocks: cutlass.Uint32,
        T: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_state_passing_kernel(
            states_ptr, dA_cs_ptr, init_ptr, final_ptr, doc_id_ptr, nchunks, H, PN, Q, pn_blocks, T
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(4),
        cutlass.Uint32(4096),
        cutlass.Uint32(64),
        cutlass.Uint32(8),
        cutlass.Uint32(256),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"has_doc_id": doc, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. Stage-4a: Causal Gram CB = C @ B^T (Tensor Core m16n8k16 + LdMatrix)
# ---------------------------------------------------------------------------


def make_ssd_chunk_cb_kernel(
    chunk_size: int = 64,
    dstate: int = 64,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for Mamba-2 SSD Stage-4a ``CB = C @ B^T`` kernel."""
    Q = int(chunk_size)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BK = min(N, 64)
    K_iters = N // BK
    q_shift = 5 if Q == 32 else 6
    words_per_row = BK // 2
    rows_per_step = 128 // words_per_row
    load_iters = 32 // rows_per_step
    w_mask = words_per_row - 1
    w_shift = 3 if words_per_row == 8 else (4 if words_per_row == 16 else 5)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_chunk_cb_kernel(
        C_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        G: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        pC = cute.arch.alloc_smem(ab_dt, 32 * BK, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, 32 * BK, alignment=128)
        sC = cute.make_tensor(pC, op.make_swz_layout(32, BK))
        sB = cute.make_tensor(pB, op.make_swz_layout(32, BK))
        sC_u32 = cute.recast_tensor(sC, cutlass.Uint32)
        sB_u32 = cute.recast_tensor(sB, cutlass.Uint32)

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(Q == 64):
            tile = cta % cutlass.Uint32(3)
            bcg = cta // cutlass.Uint32(3)
            i0 = cutlass.select_(tile != cutlass.Uint32(0), cutlass.Uint32(32), cutlass.Uint32(0))
            j0 = cutlass.select_(tile == cutlass.Uint32(2), cutlass.Uint32(32), cutlass.Uint32(0))
        else:
            bcg = cta
            i0 = cutlass.Uint32(0)
            j0 = cutlass.Uint32(0)

        g = bcg % G
        bc = bcg // G
        c = bc % nchunks
        b = bc // nchunks
        t0 = c << cutlass.Uint32(q_shift)
        ti0 = t0 + i0
        tj0 = t0 + j0

        wloc = tid & cutlass.Uint32(w_mask)
        row0 = tid >> cutlass.Uint32(w_shift)
        wbyte = cutlass.Uint64(wloc) << cutlass.Uint64(2)
        tstr = cutlass.Uint64(G) * cutlass.Uint64(N * 2)

        c_base = (
            C_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(ti0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
            * cutlass.Uint64(N * 2)
            + wbyte
        )
        b_base = (
            B_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(tj0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
            * cutlass.Uint64(N * 2)
            + wbyte
        )

        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, 32)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((32, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((32, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((32, 32)), cutlass.Float32)
        tCrC.fill(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        for kb in cutlass.range_constexpr(K_iters):
            n_boff = cutlass.Uint64(kb * BK * 2)
            if cutlass.const_expr(kb > 0):
                cute.arch.sync_threads()
            for it in cutlass.range_constexpr(load_iters):
                r = row0 + cutlass.Uint32(it * rows_per_step)
                val_c = cutlass.Uint32(0)
                if (ti0 + r) < T:
                    val_c = op.ld_g_b32(c_base + cutlass.Uint64(r) * tstr + n_boff)
                sC_u32[cutlass.Int32(r), cutlass.Int32(wloc)] = val_c
            for it in cutlass.range_constexpr(load_iters):
                r = row0 + cutlass.Uint32(it * rows_per_step)
                val_b = cutlass.Uint32(0)
                if (tj0 + r) < T:
                    val_b = op.ld_g_b32(b_base + cutlass.Uint64(r) * tstr + n_boff)
                sB_u32[cutlass.Int32(r), cutlass.Int32(wloc)] = val_b
            cute.arch.sync_threads()
            op.run_mma_k_tile(tiled_mma, copy_a, copy_b, thr_a, thr_b, sC, sB, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, BK)

        # Store 32x32 FP32 tile via v2.f32
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((32, 32)))
        cb_base = CB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        or0 = i0 + cutlass.Uint32(tCcC[(0, 0), 0, 0][0])
        or1 = i0 + cutlass.Uint32(tCcC[(0, 1), 0, 0][0])
        r0_ptr = cb_base + ((cutlass.Uint64(or0) << cutlass.Uint64(q_shift)) << cutlass.Uint64(2))
        r1_ptr = cb_base + ((cutlass.Uint64(or1) << cutlass.Uint64(q_shift)) << cutlass.Uint64(2))
        for ni in cutlass.range_constexpr(2):
            oc = j0 + cutlass.Uint32(tCcC[(0, 0), 0, ni][1])
            coff = cutlass.Uint64(oc) << cutlass.Uint64(2)
            op.st_g_v2_f32(r0_ptr + coff, tCrC[(0, 0), 0, ni], tCrC[(1, 0), 0, ni])
            op.st_g_v2_f32(r1_ptr + coff, tCrC[(0, 1), 0, ni], tCrC[(1, 1), 0, ni])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        C_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        G: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_chunk_cb_kernel(C_ptr, B_ptr, CB_ptr, T, G, nchunks).launch(
            grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(Q),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"chunk_size": Q, "dstate": N, "io_dtype": io_dtype, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 5. Stage-4b: Fused Chunk Scan Output (Inter + Causal Intra + D + SiLU(z))
# ---------------------------------------------------------------------------


def make_ssd_chunk_scan_output_kernel(
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for fused Mamba-2 SSD Stage-4b scan output kernel."""
    Q = int(chunk_size)
    P = int(headdim)
    N = int(dstate)
    if Q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if d_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"d_dtype must be in {_FP32_OR_LOWP}, got {d_dtype!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    has_d_flag = bool(has_D)
    eff_d_dt = d_dtype if has_d_flag else "float32"
    has_z_flag = bool(has_z)
    doc = bool(has_doc_id)
    is_f16 = io_dtype == "float16"
    use_pdl = bool(pdl)

    BM = 32
    BN = min(P, 64)
    M_tiles = Q // 32
    P_tiles = P // BN
    N_rep = BN // 16
    q_shift = 5 if Q == 32 else 6
    d_sh = _elem_shift(eff_d_dt)

    BK_n = min(N, 64)
    N_iters = N // BK_n
    p1_wpr = BK_n // 2
    p1_w_mask = p1_wpr - 1
    p1_w_shift = 3 if p1_wpr == 8 else (4 if p1_wpr == 16 else 5)
    p1_rps = 128 // p1_wpr
    p1_c_iters = BM // p1_rps
    p1_qpr = BK_n // 4
    p1_q_mask = p1_qpr - 1
    p1_q_shift = 2 if p1_qpr == 4 else (3 if p1_qpr == 8 else 4)
    p1_hrps = 128 // p1_qpr
    p1_h_iters = BN // p1_hrps

    x_p_mask = BN - 1
    x_p_shift = 5 if BN == 32 else 6
    x_j_step = 128 // BN
    x_j_iters = 32 // x_j_step

    sA_elems = max(BM * (BK_n + 8), BM * 40)
    sB_elems = max(BN * (BK_n + 8), BN * 40)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.Float16 if is_f16 else cutlass.BFloat16

    @cute.kernel
    def _ssd_chunk_scan_out_kernel(
        x_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        states_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sDA = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        sDT = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, Q, alignment=16), (Q,))
        if cutlass.const_expr(doc):
            sSeg = cute.make_tensor(
                cute.arch.alloc_smem(cutlass.Int32, Q + 4 if Q == 64 else Q, alignment=16),
                (Q + 4 if Q == 64 else Q,),
            )
        else:
            sSeg = None
        pA = cute.arch.alloc_smem(ab_dt, sA_elems, alignment=128)
        pB = cute.arch.alloc_smem(ab_dt, sB_elems, alignment=128)
        sA1 = cute.make_tensor(pA, op.make_pad_layout(BM, BK_n))
        sB1 = cute.make_tensor(pB, op.make_pad_layout(BN, BK_n))
        sA1_u32 = cute.recast_tensor(sA1, cutlass.Uint32)
        sB1_u64 = cute.recast_tensor(sB1, cutlass.Uint64)
        sA2 = cute.make_tensor(pA, op.make_pad_layout(BM, 32))
        sB2 = cute.make_tensor(pB, op.make_pad_layout(BN, 32))

        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)

        bch = cutlass.Uint32(cta_i)
        if cutlass.const_expr(P_tiles == 2):
            pt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            pt = cutlass.Uint32(0)
        if cutlass.const_expr(M_tiles == 2):
            mt = bch & cutlass.Uint32(1)
            bch = bch >> cutlass.Uint32(1)
        else:
            mt = cutlass.Uint32(0)

        h = bch % H
        bc = bch // H
        c = bc % nchunks
        b = bc // nchunks
        g = h // grp_sz
        bcg = bc * G + g

        t0 = c << cutlass.Uint32(q_shift)
        i0 = mt << cutlass.Uint32(5)
        p0 = pt * cutlass.Uint32(BN)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if tid < cutlass.Uint32(Q):
            meta_off = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            sDA[cutlass.Int32(tid)] = op.ld_g_f32(dA_cs_ptr + meta_off)
            sDT[cutlass.Int32(tid)] = op.ld_g_f32(dt_eff_ptr + meta_off)
        if cutlass.const_expr(doc):
            op.build_sseg_128(Q, tid, b, T, t0, doc_id_ptr, sSeg)

        tiled_mma, copy_a, copy_b = op.make_mma_2x2(ab_dt, BN)
        thr_mma = tiled_mma.get_slice(tid_i)
        thr_a = copy_a.get_slice(tid_i)
        thr_b = copy_b.get_slice(tid_i)

        tCrA_k = cute.make_rmem_tensor(thr_mma.partition_shape_A((BM, 16)), ab_dt)
        tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((BN, 16)), ab_dt)
        tCrAv = thr_a.retile(tCrA_k)
        tCrBv = thr_b.retile(tCrB_k)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((BM, BN)), cutlass.Float32)
        tCrC.fill(0.0)

        # --- Phase 1: Inter-chunk C[32, N] @ chunk_in_states[BN, N]^T ---
        wloc = tid & cutlass.Uint32(p1_w_mask)
        r0_ld = tid >> cutlass.Uint32(p1_w_shift)
        wbyte = cutlass.Uint64(wloc) << cutlass.Uint64(2)
        qloc = tid & cutlass.Uint32(p1_q_mask)
        r0_h = tid >> cutlass.Uint32(p1_q_shift)
        qbyte = cutlass.Uint64(qloc) << cutlass.Uint64(4)
        ti0 = t0 + i0
        c_base = (
            C_ptr
            + ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(ti0)) * cutlass.Uint64(G) + cutlass.Uint64(g))
            * cutlass.Uint64(N * 2)
            + wbyte
        )
        c_tstr = cutlass.Uint64(G) * cutlass.Uint64(N * 2)
        h_base = (
            states_ptr
            + (
                (cutlass.Uint64(bch) * cutlass.Uint64(P * N) + cutlass.Uint64(p0 + r0_h) * cutlass.Uint64(N))
                << cutlass.Uint64(2)
            )
            + qbyte
        )

        for kb in cutlass.range_constexpr(N_iters):
            c_noff = cutlass.Uint64(kb * BK_n * 2)
            h_noff = cutlass.Uint64(kb * BK_n * 4)
            if cutlass.const_expr(kb > 0):
                cute.arch.sync_threads()
            for it in cutlass.range_constexpr(p1_c_iters):
                r = r0_ld + cutlass.Uint32(it * p1_rps)
                inb_c = (ti0 + r) < T
                if cutlass.const_expr(doc):
                    inb_c = inb_c & (sSeg[cutlass.Int32(i0 + r)] == cutlass.Int32(0))
                val_c = cutlass.Uint32(0)
                if inb_c:
                    val_c = op.ld_g_b32(c_base + cutlass.Uint64(r) * c_tstr + c_noff)
                sA1_u32[cutlass.Int32(r), cutlass.Int32(wloc)] = val_c
            for it in cutlass.range_constexpr(p1_h_iters):
                r = r0_h + cutlass.Uint32(it * p1_hrps)
                f0, f1, f2, f3 = op.ld_g_v4_f32(h_base + cutlass.Uint64(it * p1_hrps * N * 4) + h_noff)
                pk0 = op.pack_io_x2(f0, f1, is_f16)
                pk1 = op.pack_io_x2(f2, f3, is_f16)
                sB1_u64[cutlass.Int32(r), cutlass.Int32(qloc)] = op.u32x2_to_u64(pk0, pk1)
            cute.arch.sync_threads()
            op.run_mma_k_tile_flat(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA1, sB1, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, BK_n)
        cute.arch.sync_threads()

        # Scale inter-chunk accumulator by exp(dA_cs[r0]) / exp(dA_cs[r1])
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        r0_loc = cutlass.Int32(tCcC[(0, 0), 0, 0][0])
        r1_loc = cutlass.Int32(tCcC[(0, 1), 0, 0][0])
        r0 = i0 + cutlass.Uint32(r0_loc)
        r1 = i0 + cutlass.Uint32(r1_loc)
        e0 = op.exp_ftz_f32(sDA[cutlass.Int32(r0)])
        e1 = op.exp_ftz_f32(sDA[cutlass.Int32(r1)])
        if cutlass.const_expr(doc):
            p_v0 = sSeg[cutlass.Int32(r0)] == cutlass.Int32(0)
            p_v1 = sSeg[cutlass.Int32(r1)] == cutlass.Int32(0)
        for ni in cutlass.range_constexpr(N_rep):
            a0 = tCrC[(0, 0), 0, ni] * e0
            a1 = tCrC[(1, 0), 0, ni] * e0
            a2 = tCrC[(0, 1), 0, ni] * e1
            a3 = tCrC[(1, 1), 0, ni] * e1
            if cutlass.const_expr(doc):
                a0 = cutlass.select_(p_v0, a0, cutlass.Float32(0.0))
                a1 = cutlass.select_(p_v0, a1, cutlass.Float32(0.0))
                a2 = cutlass.select_(p_v1, a2, cutlass.Float32(0.0))
                a3 = cutlass.select_(p_v1, a3, cutlass.Float32(0.0))
            tCrC[(0, 0), 0, ni] = a0
            tCrC[(1, 0), 0, ni] = a1
            tCrC[(0, 1), 0, ni] = a2
            tCrC[(1, 1), 0, ni] = a3

        # --- Phase 2: Intra-chunk causal (L * dt * CB) @ X^T ---
        cb_base = CB_ptr + ((cutlass.Uint64(bcg) * cutlass.Uint64(Q * Q)) << cutlass.Uint64(2))
        ploc = tid & cutlass.Uint32(x_p_mask)
        j0_ld = tid >> cutlass.Uint32(x_p_shift)
        pabs = p0 + ploc
        x_ploc_base = x_ptr + (
            (
                ((cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0)) * cutlass.Uint64(H) + cutlass.Uint64(h))
                * cutlass.Uint64(P)
                + cutlass.Uint64(pabs)
            )
            << cutlass.Uint64(1)
        )
        x_tstr = cutlass.Uint64(H) * cutlass.Uint64(P * 2)

        x_jstep_bytes = cutlass.Uint64(H) * cutlass.Uint64(P * 2 * x_j_step)

        def _intra_stage(j_base):
            jloc = tid & cutlass.Uint32(31)
            iloc0 = tid >> cutlass.Uint32(5)
            jabs = jloc + cutlass.Uint32(j_base)
            f_daj = sDA[cutlass.Int32(jabs)]
            f_dtj = sDT[cutlass.Int32(jabs)]
            if cutlass.const_expr(doc):
                seg_j = sSeg[cutlass.Int32(jabs)]
            cb_p0 = cb_base + (
                ((cutlass.Uint64(i0 + iloc0) << cutlass.Uint64(q_shift)) + cutlass.Uint64(jabs)) << cutlass.Uint64(2)
            )
            for it in cutlass.range_constexpr(8):
                iloc = iloc0 + cutlass.Uint32(it * 4)
                iabs = i0 + iloc
                valid_m = jabs <= iabs
                if cutlass.const_expr(doc):
                    seg_i = sSeg[cutlass.Int32(iabs)]
                    valid_m = valid_m & (seg_i >= cutlass.Int32(0)) & (seg_i == seg_j)
                val_m = ab_dt(0.0)
                if valid_m:
                    f_cb = op.ld_g_f32(cb_p0 + cutlass.Uint64(it * 4 * Q * 4))
                    f_dai = sDA[cutlass.Int32(iabs)]
                    val_m = ab_dt(op.exp_ftz_f32(f_dai - f_daj) * f_dtj * f_cb)
                sA2[cutlass.Int32(iloc), cutlass.Int32(jloc)] = val_m

            xp = x_ploc_base + cutlass.Uint64(j0_ld + cutlass.Uint32(j_base)) * x_tstr
            for it in cutlass.range_constexpr(x_j_iters):
                jloc_x = j0_ld + cutlass.Uint32(it * x_j_step)
                jabs_x = jloc_x + cutlass.Uint32(j_base)
                inb_x = (t0 + jabs_x) < T
                if cutlass.const_expr(doc):
                    inb_x = inb_x & (sSeg[cutlass.Int32(jabs_x)] >= cutlass.Int32(0))
                val_x = ab_dt(0.0)
                if inb_x:
                    val_x = op.u16_to_ab(op.ld_g_u16(xp), is_f16)
                sB2[cutlass.Int32(ploc), cutlass.Int32(jloc_x)] = val_x
                xp = xp + x_jstep_bytes
            cute.arch.sync_threads()
            op.run_mma_k_tile_flat(tiled_mma, copy_a, copy_b, thr_a, thr_b, sA2, sB2, tCrA_k, tCrB_k, tCrAv, tCrBv, tCrC, 32)

        _intra_stage(0)
        if cutlass.const_expr(Q == 64):
            if mt != cutlass.Uint32(0):
                cute.arch.sync_threads()
                _intra_stage(32)

        # --- Epilogue: optional + D * x (reusing sB2!), optional * silu(z), 16b x2 store ---
        if cutlass.const_expr(has_d_flag):
            f_D = op.ld_scalar_f32(D_ptr + (cutlass.Uint64(h) << cutlass.Uint64(d_sh)), eff_d_dt)
            for ni in cutlass.range_constexpr(N_rep):
                cl = cutlass.Int32(tCcC[(0, 0), 0, ni][1])
                tCrC[(0, 0), 0, ni] = tCrC[(0, 0), 0, ni] + f_D * cutlass.Float32(sB2[cl, r0_loc])
                tCrC[(1, 0), 0, ni] = tCrC[(1, 0), 0, ni] + f_D * cutlass.Float32(sB2[cl + cutlass.Int32(1), r0_loc])
                tCrC[(0, 1), 0, ni] = tCrC[(0, 1), 0, ni] + f_D * cutlass.Float32(sB2[cl, r1_loc])
                tCrC[(1, 1), 0, ni] = tCrC[(1, 1), 0, ni] + f_D * cutlass.Float32(sB2[cl + cutlass.Int32(1), r1_loc])

        t0_out = t0 + r0
        t1_out = t0 + r1
        p_t0 = t0_out < T
        p_t1 = t1_out < T
        p_v0_out = p_t0 & (sSeg[cutlass.Int32(r0)] >= cutlass.Int32(0)) if cutlass.const_expr(doc) else p_t0
        p_v1_out = p_t1 & (sSeg[cutlass.Int32(r1)] >= cutlass.Int32(0)) if cutlass.const_expr(doc) else p_t1
        u_t0 = cutlass.select_(p_t0, cutlass.Uint32(1), cutlass.Uint32(0))
        u_t1 = cutlass.select_(p_t1, cutlass.Uint32(1), cutlass.Uint32(0))
        u_v0 = cutlass.select_(p_v0_out, cutlass.Uint32(1), cutlass.Uint32(0)) if cutlass.const_expr(doc) else u_t0
        u_v1 = cutlass.select_(p_v1_out, cutlass.Uint32(1), cutlass.Uint32(0)) if cutlass.const_expr(doc) else u_t1

        col0 = cutlass.Uint32(tCcC[(0, 0), 0, 0][1])
        base_row0 = (
            (
                (cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t0_out)) * cutlass.Uint64(H)
                + cutlass.Uint64(h)
            )
            * cutlass.Uint64(P)
            + cutlass.Uint64(p0 + col0)
        ) << cutlass.Uint64(1)
        base_row1 = base_row0 + cutlass.Uint64(H) * cutlass.Uint64(8 * P * 2)

        for ni in cutlass.range_constexpr(N_rep):
            dcol_b = cutlass.Uint64(cutlass.Uint32(tCcC[(0, 0), 0, ni][1]) - col0) << cutlass.Uint64(1)
            a0 = tCrC[(0, 0), 0, ni]
            a1 = tCrC[(1, 0), 0, ni]
            a2 = tCrC[(0, 1), 0, ni]
            a3 = tCrC[(1, 1), 0, ni]
            if cutlass.const_expr(has_z_flag):
                z_pk0 = op.ld_g_b32_pred(z_ptr + base_row0 + dcol_b, u_v0)
                z_pk1 = op.ld_g_b32_pred(z_ptr + base_row1 + dcol_b, u_v1)
                z0, z1 = op.unpack_io_x2(z_pk0, is_f16)
                z2, z3 = op.unpack_io_x2(z_pk1, is_f16)
                a0 = a0 * op.silu_f32(z0)
                a1 = a1 * op.silu_f32(z1)
                a2 = a2 * op.silu_f32(z2)
                a3 = a3 * op.silu_f32(z3)
            if cutlass.const_expr(doc):
                a0 = cutlass.select_(p_v0_out, a0, cutlass.Float32(0.0))
                a1 = cutlass.select_(p_v0_out, a1, cutlass.Float32(0.0))
                a2 = cutlass.select_(p_v1_out, a2, cutlass.Float32(0.0))
                a3 = cutlass.select_(p_v1_out, a3, cutlass.Float32(0.0))
            op.st_g_b32_pred(out_ptr + base_row0 + dcol_b, op.pack_io_x2(a0, a1, is_f16), u_t0)
            op.st_g_b32_pred(out_ptr + base_row1 + dcol_b, op.pack_io_x2(a2, a3, is_f16), u_t1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        dt_eff_ptr: cutlass.Uint64,
        dA_cs_ptr: cutlass.Uint64,
        states_ptr: cutlass.Uint64,
        CB_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        doc_id_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_chunk_scan_out_kernel(
            x_ptr,
            C_ptr,
            dt_eff_ptr,
            dA_cs_ptr,
            states_ptr,
            CB_ptr,
            D_ptr,
            z_ptr,
            out_ptr,
            doc_id_ptr,
            T,
            H,
            G,
            grp_sz,
            nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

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
        cutlass.Uint32(Q),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_D": has_d_flag,
        "d_dtype": eff_d_dt,
        "has_z": has_z_flag,
        "has_doc_id": doc,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 6. Single-Token Recurrent Decode Step (0-SMEM, 0-Barrier Warp Shuffle)
# ---------------------------------------------------------------------------


def make_ssd_step_kernel(
    headdim: int = 64,
    dstate: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for 0-SMEM, 0-barrier warp-shuffle Mamba-2 SSD decode step."""
    P = int(headdim)
    N = int(dstate)
    if P not in _VALID_HEADDIMS:
        raise ValueError(f"headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    if N not in _VALID_DSTATES:
        raise ValueError(f"dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    if dt_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_dtype must be in {_FP32_OR_LOWP}, got {dt_dtype!r}")
    if dt_bias_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"dt_bias_dtype must be in {_FP32_OR_LOWP}, got {dt_bias_dtype!r}")
    if d_dtype not in _FP32_OR_LOWP:
        raise ValueError(f"d_dtype must be in {_FP32_OR_LOWP}, got {d_dtype!r}")
    if io_dtype not in _IO_DTYPES:
        raise ValueError(f"io_dtype must be in {_IO_DTYPES}, got {io_dtype!r}")

    has_b = bool(has_dt_bias)
    eff_bias_dt = dt_bias_dtype if has_b else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    has_d_flag = bool(has_D)
    eff_d_dt = d_dtype if has_d_flag else "float32"
    has_z_flag = bool(has_z)
    use_pdl = bool(pdl)

    P_chunks = P // 32
    p_shift = 0 if P_chunks == 1 else (1 if P_chunks == 2 else 2)
    dt_sh = _elem_shift(dt_dtype)
    bias_sh = _elem_shift(eff_bias_dt)
    d_sh = _elem_shift(eff_d_dt)

    if N == 16:
        n_per_lane = 1
        row_step = 16
        row_iters = 2
        bfly_offs = (8, 4, 2, 1)
    else:
        n_per_lane = N // 32
        row_step = 8
        row_iters = 4
        bfly_offs = (16, 8, 4, 2, 1)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _ssd_step_kernel(
        x_ptr: cutlass.Uint64,
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
    ):
        cta_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(cta_i)
        tid = cutlass.Uint32(tid_i)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        if cutlass.const_expr(p_shift == 0):
            p0 = cutlass.Uint32(0)
            bh = cta
        else:
            p0 = (cta & cutlass.Uint32(P_chunks - 1)) << cutlass.Uint32(5)
            bh = cta >> cutlass.Uint32(p_shift)

        h = bh % H
        b = bh // H
        g = h // grp_sz
        bg = b * G + g

        if cutlass.const_expr(N == 16):
            nidx = lane & cutlass.Uint32(15)
            row0 = (warp_id << cutlass.Uint32(1)) + (lane >> cutlass.Uint32(4))
        else:
            nidx = lane
            row0 = warp_id

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # Compute dt_eff & decay = exp(dt_eff * A[h])
        h64 = cutlass.Uint64(h)
        f_dt = op.ld_scalar_f32(dt_ptr + (cutlass.Uint64(bh) << cutlass.Uint64(dt_sh)), dt_dtype)
        if cutlass.const_expr(has_b):
            f_dt = f_dt + op.ld_scalar_f32(dt_bias_ptr + (h64 << cutlass.Uint64(bias_sh)), eff_bias_dt)
        if cutlass.const_expr(sp):
            f_dt = op.softplus_f32(f_dt)
        if cutlass.const_expr(lim):
            f_dt = ao.min_nan_f32(ao.max_nan_f32(f_dt, dt_min), dt_max)
        f_A = op.ld_g_f32(A_ptr + (h64 << cutlass.Uint64(2)))
        f_dec = op.exp_ftz_f32(f_dt * f_A)
        f_D = cutlass.Float32(0.0)
        if cutlass.const_expr(has_d_flag):
            f_D = op.ld_scalar_f32(D_ptr + (h64 << cutlass.Uint64(d_sh)), eff_d_dt)

        # Cache thread's B[b, g, n] & C[b, g, n] in scalar registers ONCE
        bc_off = (cutlass.Uint64(bg) * cutlass.Uint64(N) + cutlass.Uint64(nidx)) << cutlass.Uint64(1)
        b_base = B_ptr + bc_off
        c_base = C_ptr + bc_off
        fb0 = op.ld_scalar_f32(b_base, io_dtype)
        fc0 = op.ld_scalar_f32(c_base, io_dtype)
        fb1 = cutlass.Float32(0.0)
        fc1 = cutlass.Float32(0.0)
        fb2 = cutlass.Float32(0.0)
        fc2 = cutlass.Float32(0.0)
        fb3 = cutlass.Float32(0.0)
        fc3 = cutlass.Float32(0.0)
        if cutlass.const_expr(n_per_lane >= 2):
            fb1 = op.ld_scalar_f32(b_base + cutlass.Uint64(64), io_dtype)
            fc1 = op.ld_scalar_f32(c_base + cutlass.Uint64(64), io_dtype)
        if cutlass.const_expr(n_per_lane >= 4):
            fb2 = op.ld_scalar_f32(b_base + cutlass.Uint64(128), io_dtype)
            fc2 = op.ld_scalar_f32(c_base + cutlass.Uint64(128), io_dtype)
            fb3 = op.ld_scalar_f32(b_base + cutlass.Uint64(192), io_dtype)
            fc3 = op.ld_scalar_f32(c_base + cutlass.Uint64(192), io_dtype)

        p = p0 + row0
        xp_off = (cutlass.Uint64(bh) * cutlass.Uint64(P) + cutlass.Uint64(p)) << cutlass.Uint64(1)
        x_row_ptr = x_ptr + xp_off
        o_row_ptr = out_ptr + xp_off
        z_row_ptr = z_ptr + xp_off if cutlass.const_expr(has_z_flag) else cutlass.Uint64(0)
        st_row_ptr = state_ptr + (
            ((cutlass.Uint64(bh) * cutlass.Uint64(P) + cutlass.Uint64(p)) * cutlass.Uint64(N) + cutlass.Uint64(nidx))
            << cutlass.Uint64(2)
        )
        is_wout = nidx == cutlass.Uint32(0)

        for it in cutlass.range_constexpr(row_iters):
            x_off = cutlass.Uint64(it * row_step * 2)
            s_off_base = cutlass.Uint64(it * row_step * N * 4)
            f_x = op.ld_scalar_f32(x_row_ptr + x_off, io_dtype)
            f_dtx = f_dt * f_x

            st0_p = st_row_ptr + s_off_base
            s0 = f_dec * op.ld_g_f32(st0_p) + f_dtx * fb0
            op.st_g_f32(st0_p, s0)
            f_y = s0 * fc0

            if cutlass.const_expr(n_per_lane >= 2):
                st1_p = st0_p + cutlass.Uint64(128)
                s1 = f_dec * op.ld_g_f32(st1_p) + f_dtx * fb1
                op.st_g_f32(st1_p, s1)
                f_y = f_y + s1 * fc1

            if cutlass.const_expr(n_per_lane >= 4):
                st2_p = st0_p + cutlass.Uint64(256)
                s2 = f_dec * op.ld_g_f32(st2_p) + f_dtx * fb2
                op.st_g_f32(st2_p, s2)
                f_y = f_y + s2 * fc2

                st3_p = st0_p + cutlass.Uint64(384)
                s3 = f_dec * op.ld_g_f32(st3_p) + f_dtx * fb3
                op.st_g_f32(st3_p, s3)
                f_y = f_y + s3 * fc3

            for boff in cutlass.range_constexpr(len(bfly_offs)):
                f_y = f_y + cute.arch.shuffle_sync_bfly(f_y, bfly_offs[boff], mask=0xFFFFFFFF, mask_and_clamp=31)

            if cutlass.const_expr(has_d_flag):
                f_y = f_y + f_D * f_x

            if is_wout:
                if cutlass.const_expr(has_z_flag):
                    f_z = op.ld_scalar_f32(z_row_ptr + x_off, io_dtype)
                    f_y = f_y * op.silu_f32(f_z)
                op.st_scalar_f32(o_row_ptr + x_off, f_y, io_dtype)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        dt_ptr: cutlass.Uint64,
        A_ptr: cutlass.Uint64,
        B_ptr: cutlass.Uint64,
        C_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        D_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        dt_bias_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        H: cutlass.Uint32,
        G: cutlass.Uint32,
        grp_sz: cutlass.Uint32,
        dt_min: cutlass.Float32,
        dt_max: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _ssd_step_kernel(
            x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, state_ptr, D_ptr, z_ptr, dt_bias_ptr, out_ptr, H, G, grp_sz, dt_min, dt_max
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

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
        cutlass.Uint32(4),
        cutlass.Uint32(1),
        cutlass.Uint32(4),
        cutlass.Float32(0.0),
        cutlass.Float32(1e9),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "headdim": P,
        "dstate": N,
        "dt_dtype": dt_dtype,
        "has_dt_bias": has_b,
        "dt_bias_dtype": eff_bias_dt,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "has_D": has_d_flag,
        "d_dtype": eff_d_dt,
        "has_z": has_z_flag,
        "io_dtype": io_dtype,
        "pdl": use_pdl,
    }
