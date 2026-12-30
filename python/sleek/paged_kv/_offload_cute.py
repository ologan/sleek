# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-spill CuTe DSL GPU pack/unpack kernels for host-RAM Paged-KV offload/reload tiering.

Compresses selected BF16 ``PagedKVCache`` blocks ``[B_chunk, block_size, Hkv, D]`` on the GPU into
compact ``int8`` or ``float8_e4m3fn`` bounce buffers with per-token-head ``float32`` scales before
D2H DMA, and unpacks back into selected BF16 GPU blocks after H2D DMA.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_QUANT_CODE = {"int8": 1, "float8_e4m3fn": 2}
_QUANT_QMAX = {"int8": 127.0, "float8_e4m3fn": 448.0}
_OFFLOAD_OPS_CACHE = None


def _offload_ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell pack/unpack primitives."""
    global _OFFLOAD_OPS_CACHE
    if _OFFLOAD_OPS_CACHE is not None:
        return _OFFLOAD_OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    @dsl_user_op
    def ld_g_i32(addr, *, nc: bool = True, loc=None, ip=None):
        mod = ".nc" if nc else ""
        return _arch.inline_ptx(
            f"ld.global{mod}.s32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.f32 {$w0}, [{$r0}];",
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
    def ld_g_u16_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.u16 {$w0}, [{$r0}];",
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
    def ld_g_b32_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.b32 {$w0}, [{$r0}];",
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
    def ld_g_v2_b32_nc(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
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
    def unpack_bf16x2(u, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; "
            "mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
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
    def safe_scale_and_inv_f32(amax, inv_qmax, eps, *, loc=None, ip=None):
        """Compute ``(scale, 1/scale)`` propagating NaN canonically and preventing tiny-magnitude ``+inf`` overflow."""
        return _arch.inline_ptx(
            "{ .reg .pred p_nan; .reg .f32 am, sc, inv; "
            "setp.nan.f32 p_nan, {$r0}, {$r0}; "
            "max.NaN.f32 am, {$r0}, {$r2}; "
            "mul.rn.f32 sc, am, {$r1}; "
            "div.rn.f32 inv, 0f3F800000, sc; "
            "selp.f32 {$w0}, 0f7FC00000, sc, p_nan; "
            "selp.f32 {$w1}, 0f7FC00000, inv, p_nan; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(amax), cutlass.Float32(inv_qmax), cutlass.Float32(eps)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.ld_g_i32 = ld_g_i32
    ns.ld_g_f32_nc = ld_g_f32_nc
    ns.st_g_f32 = st_g_f32
    ns.ld_g_u16_nc = ld_g_u16_nc
    ns.st_g_u16 = st_g_u16
    ns.ld_g_b32_nc = ld_g_b32_nc
    ns.st_g_b32 = st_g_b32
    ns.ld_g_v2_b32_nc = ld_g_v2_b32_nc
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.abs_f32 = abs_f32
    ns.cvt_f32x4_i8x4 = cvt_f32x4_i8x4
    ns.cvt_i8x4_f32x4 = cvt_i8x4_f32x4
    ns.safe_scale_and_inv_f32 = safe_scale_and_inv_f32

    _OFFLOAD_OPS_CACHE = ns
    return ns


def _validate_offload_spec(head_dim: int, quant_dtype: str):
    hd = int(head_dim)
    if hd not in (64, 128):
        raise ValueError(f"paged_kv offload kernel: head_dim must be 64 or 128, got {hd}")
    qd = str(quant_dtype)
    if qd not in _QUANT_CODE:
        raise ValueError(f"paged_kv offload kernel: quant_dtype must be in {tuple(_QUANT_CODE)}, got {quant_dtype!r}")
    return hd, qd, _QUANT_CODE[qd]


def make_paged_kv_offload_pack_kernel(
    head_dim: int = 128,
    quant_dtype: str = "int8",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory packing selected BF16 GPU KV blocks into ``int8``/``float8_e4m3fn`` bounce buffers."""
    HD, qd, q_code = _validate_offload_spec(head_dim, quant_dtype)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _offload_ops()
    ao = op.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    is_fp8 = q_code == 2
    inv_qmax = 1.0 / _QUANT_QMAX[qd]
    eps_f32 = 1e-30

    @cute.jit
    def _pack_side_d128(x0, x1, x2, x3, dst_addr, sc_ptr, dst_slot, hkv, Hkv, lane):
        amax = ao.max_nan_f32(
            ao.max_nan_f32(op.abs_f32(x0), op.abs_f32(x1)),
            ao.max_nan_f32(op.abs_f32(x2), op.abs_f32(x3)),
        )
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(16)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(8)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(4)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(2)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
        sc, inv_sc = op.safe_scale_and_inv_f32(amax, cutlass.Float32(inv_qmax), cutlass.Float32(eps_f32))
        if lane == cutlass.Uint32(0):
            op.st_g_f32(sc_ptr + (cutlass.Uint64(dst_slot * Hkv + hkv) << cutlass.Uint64(2)), sc)
        if cutlass.const_expr(is_fp8):
            p01 = ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc)
            p23 = ao.cvt_f32x2_e4m3x2_sat(x2 * inv_sc, x3 * inv_sc)
            op.st_g_b32(dst_addr, cutlass.Uint32(p01) | (cutlass.Uint32(p23) << cutlass.Uint32(16)))
        else:
            op.st_g_b32(dst_addr, op.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, x2 * inv_sc, x3 * inv_sc))

    @cute.jit
    def _pack_side_d64(x0, x1, dst_addr, sc_ptr, dst_slot, hkv, Hkv, lane):
        amax = ao.max_nan_f32(op.abs_f32(x0), op.abs_f32(x1))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(16)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(8)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(4)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(2)))
        amax = ao.max_nan_f32(amax, ao.shfl_bfly_mask(amax, cutlass.Int32(1)))
        sc, inv_sc = op.safe_scale_and_inv_f32(amax, cutlass.Float32(inv_qmax), cutlass.Float32(eps_f32))
        if lane == cutlass.Uint32(0):
            op.st_g_f32(sc_ptr + (cutlass.Uint64(dst_slot * Hkv + hkv) << cutlass.Uint64(2)), sc)
        if cutlass.const_expr(is_fp8):
            op.st_g_u16(dst_addr, ao.cvt_f32x2_e4m3x2_sat(x0 * inv_sc, x1 * inv_sc))
        else:
            pk = op.cvt_f32x4_i8x4(x0 * inv_sc, x1 * inv_sc, cutlass.Float32(0.0), cutlass.Float32(0.0))
            op.st_g_u16(dst_addr, cutlass.Uint16(pk & cutlass.Uint32(0xFFFF)))

    @cute.kernel
    def _pack_kernel(
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        block_ids_ptr: cutlass.Uint64,
        kq_ptr: cutlass.Uint64,
        vq_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_flat_i, hkv_i, _ = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        tok_flat = cutlass.Uint32(tok_flat_i)
        hkv = cutlass.Uint32(hkv_i)
        lane = cutlass.Uint32(lane_i)

        bs_sh = bshift & cutlass.Uint32(31)
        ci = tok_flat >> bs_sh
        off = tok_flat & bmask
        src_blk_s = op.ld_g_i32(block_ids_ptr + (cutlass.Uint64(ci) << cutlass.Uint64(2)))
        if (src_blk_s >= cutlass.Int32(0)) & (cutlass.Uint32(src_blk_s) < max_blocks):
            src_slot = (cutlass.Uint32(src_blk_s) << bs_sh) | off
            src_lane_b = cutlass.Uint64(lane << cutlass.Uint32(3 if is_d128 else 2))
            src_off = cutlass.Uint64(src_slot * Hkv + hkv) * cutlass.Uint64(HD * 2) + src_lane_b
            dst_lane_b = cutlass.Uint64(lane << cutlass.Uint32(2 if is_d128 else 1))
            dst_off = cutlass.Uint64(tok_flat * Hkv + hkv) * cutlass.Uint64(HD) + dst_lane_b
            if cutlass.const_expr(is_d128):
                kpk0, kpk1 = op.ld_g_v2_b32_nc(kc_ptr + src_off)
                vpk0, vpk1 = op.ld_g_v2_b32_nc(vc_ptr + src_off)
                k0, k1 = op.unpack_bf16x2(kpk0)
                k2, k3 = op.unpack_bf16x2(kpk1)
                v0, v1 = op.unpack_bf16x2(vpk0)
                v2, v3 = op.unpack_bf16x2(vpk1)
                _pack_side_d128(k0, k1, k2, k3, kq_ptr + dst_off, ks_ptr, tok_flat, hkv, Hkv, lane)
                _pack_side_d128(v0, v1, v2, v3, vq_ptr + dst_off, vs_ptr, tok_flat, hkv, Hkv, lane)
            else:
                k0, k1 = op.unpack_bf16x2(op.ld_g_b32_nc(kc_ptr + src_off))
                v0, v1 = op.unpack_bf16x2(op.ld_g_b32_nc(vc_ptr + src_off))
                _pack_side_d64(k0, k1, kq_ptr + dst_off, ks_ptr, tok_flat, hkv, Hkv, lane)
                _pack_side_d64(v0, v1, vq_ptr + dst_off, vs_ptr, tok_flat, hkv, Hkv, lane)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        block_ids_ptr: cutlass.Uint64,
        kq_ptr: cutlass.Uint64,
        vq_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _pack_kernel(
            kc_ptr,
            vc_ptr,
            block_ids_ptr,
            kq_ptr,
            vq_ptr,
            ks_ptr,
            vs_ptr,
            Hkv,
            bshift,
            bmask,
            max_blocks,
        ).launch(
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
        cutlass.Uint32(4),
        cutlass.Uint32(15),
        cutlass.Uint32(8),
        cutlass.Int32(16),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "quant_dtype": qd, "pdl": use_pdl}


def make_paged_kv_offload_unpack_kernel(
    head_dim: int = 128,
    quant_dtype: str = "int8",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory unpacking ``int8``/``float8_e4m3fn`` bounce buffers into selected BF16 GPU blocks."""
    HD, qd, q_code = _validate_offload_spec(head_dim, quant_dtype)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _offload_ops()
    ao = op.ao
    use_pdl = bool(pdl)
    is_d128 = HD == 128
    is_fp8 = q_code == 2

    @cute.kernel
    def _unpack_kernel(
        kq_ptr: cutlass.Uint64,
        vq_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        block_ids_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tok_flat_i, hkv_i, _ = cute.arch.block_idx()
        lane_i, _, _ = cute.arch.thread_idx()
        tok_flat = cutlass.Uint32(tok_flat_i)
        hkv = cutlass.Uint32(hkv_i)
        lane = cutlass.Uint32(lane_i)

        bs_sh = bshift & cutlass.Uint32(31)
        ci = tok_flat >> bs_sh
        off = tok_flat & bmask
        dst_blk_s = op.ld_g_i32(block_ids_ptr + (cutlass.Uint64(ci) << cutlass.Uint64(2)))
        if (dst_blk_s >= cutlass.Int32(0)) & (cutlass.Uint32(dst_blk_s) < max_blocks):
            dst_slot = (cutlass.Uint32(dst_blk_s) << bs_sh) | off
            src_row = cutlass.Uint64(tok_flat * Hkv + hkv)
            src_lane_b = cutlass.Uint64(lane << cutlass.Uint32(2 if is_d128 else 1))
            src_off = src_row * cutlass.Uint64(HD) + src_lane_b
            dst_lane_b = cutlass.Uint64(lane << cutlass.Uint32(3 if is_d128 else 2))
            dst_off = cutlass.Uint64(dst_slot * Hkv + hkv) * cutlass.Uint64(HD * 2) + dst_lane_b
            k_sc = op.ld_g_f32_nc(ks_ptr + (src_row << cutlass.Uint64(2)))
            v_sc = op.ld_g_f32_nc(vs_ptr + (src_row << cutlass.Uint64(2)))
            if cutlass.const_expr(is_d128):
                kpk = op.ld_g_b32_nc(kq_ptr + src_off)
                vpk = op.ld_g_b32_nc(vq_ptr + src_off)
                if cutlass.const_expr(is_fp8):
                    k0, k1 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(cutlass.Uint16(kpk & cutlass.Uint32(0xFFFF))))
                    k2, k3 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(cutlass.Uint16(kpk >> cutlass.Uint32(16))))
                    v0, v1 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(cutlass.Uint16(vpk & cutlass.Uint32(0xFFFF))))
                    v2, v3 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(cutlass.Uint16(vpk >> cutlass.Uint32(16))))
                else:
                    k0, k1, k2, k3 = op.cvt_i8x4_f32x4(kpk)
                    v0, v1, v2, v3 = op.cvt_i8x4_f32x4(vpk)
                op.st_g_v2_b32(
                    kc_ptr + dst_off,
                    op.pack_bf16x2(k0 * k_sc, k1 * k_sc),
                    op.pack_bf16x2(k2 * k_sc, k3 * k_sc),
                )
                op.st_g_v2_b32(
                    vc_ptr + dst_off,
                    op.pack_bf16x2(v0 * v_sc, v1 * v_sc),
                    op.pack_bf16x2(v2 * v_sc, v3 * v_sc),
                )
            else:
                kpk16 = op.ld_g_u16_nc(kq_ptr + src_off)
                vpk16 = op.ld_g_u16_nc(vq_ptr + src_off)
                if cutlass.const_expr(is_fp8):
                    k0, k1 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(kpk16))
                    v0, v1 = op.unpack_f16x2(ao.cvt_e4m3x2_f16x2(vpk16))
                else:
                    k0, k1, _k2, _k3 = op.cvt_i8x4_f32x4(cutlass.Uint32(kpk16))
                    v0, v1, _v2, _v3 = op.cvt_i8x4_f32x4(cutlass.Uint32(vpk16))
                op.st_g_b32(kc_ptr + dst_off, op.pack_bf16x2(k0 * k_sc, k1 * k_sc))
                op.st_g_b32(vc_ptr + dst_off, op.pack_bf16x2(v0 * v_sc, v1 * v_sc))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        kq_ptr: cutlass.Uint64,
        vq_ptr: cutlass.Uint64,
        ks_ptr: cutlass.Uint64,
        vs_ptr: cutlass.Uint64,
        block_ids_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        Hkv: cutlass.Uint32,
        bshift: cutlass.Uint32,
        bmask: cutlass.Uint32,
        max_blocks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _unpack_kernel(
            kq_ptr,
            vq_ptr,
            ks_ptr,
            vs_ptr,
            block_ids_ptr,
            kc_ptr,
            vc_ptr,
            Hkv,
            bshift,
            bmask,
            max_blocks,
        ).launch(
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
        cutlass.Uint32(4),
        cutlass.Uint32(15),
        cutlass.Uint32(8),
        cutlass.Int32(16),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "quant_dtype": qd, "pdl": use_pdl}
