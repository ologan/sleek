# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe DSL 4.9 (FrontendNext) DeepSeek-V3/R1 FP8 Blockwise Quantizer Factories (0 B spills).

Implements:
  - ``make_quantize_fp8_1x128_kernel(in_dtype in {"bfloat16", "float32"})``:
    row-wise ``1x128`` E4M3FN activation quantizer (1 warp / 128-elem block, butterfly warp max,
    IEEE-safe ``[-448.0, 448.0]`` clamp, ``arch_ops.cvt_f32x2_e4m3x2_sat``).
  - ``make_quantize_fp8_128x128_kernel(in_dtype in {"bfloat16", "float32"})``:
    block-wise ``128x128`` E4M3FN weight quantizer (8 warps, 2-pass SMEM max merge, dense & MoE 3D).
  - ``list_fp8_block_quant_aot_specs(target, *, cache_dir=None)``:
    Layer-2 CuTe AOT factory specs for delegation from ``sleek.blockwise_fp8`` and ``sleek.quant``.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports. Strict Layer-2 DAG.
"""

from pathlib import Path

_FP8_MAX_F32 = 448.0
_FP8_NEG_MAX_F32 = -448.0
_MOD_NAME = "sleek.quant._blockscaled._fp8_block_cute"
_MOD_FILE = Path(__file__).resolve()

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
    def st_g_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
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
    def ld_g_v2_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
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

    # Pure math & conversions (ALL has_side_effects=False)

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
    def pack_u16x2(h0, h1, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, { {$r0}, {$r1} };",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint16(h0), cutlass.Uint16(h1)],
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
    def min_f32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "min.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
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

    ns.st_g_f32 = st_g_f32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_u16x2 = pack_u16x2
    ns.abs_f32 = abs_f32
    ns.max_f32 = max_f32
    ns.min_f32 = min_f32
    ns.div_rn_f32 = div_rn_f32

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Row-Wise 1x128 FP8 E4M3FN Quantizer (1 Warp / 128-Elem Block)
# ---------------------------------------------------------------------------


def make_quantize_fp8_1x128_kernel(in_dtype: str = "bfloat16"):
    """Build ``@cute.jit`` factory for row-wise ``1x128`` FP8 E4M3FN activation quantizer."""
    norm = str(in_dtype).strip().lower()
    if norm not in ("bfloat16", "float32"):
        raise ValueError(f"make_quantize_fp8_1x128_kernel: unsupported in_dtype {in_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    is_bf16 = norm == "bfloat16"
    elem_shift = 1 if is_bf16 else 2
    lane_shift = 3 if is_bf16 else 4

    @cute.kernel
    def _quant_1x128_kernel(
        x_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        cta_x, kb_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        m = (cutlass.Uint32(cta_x) << cutlass.Uint32(2)) + warp
        kb = cutlass.Uint32(kb_i)

        if m < M:
            row_elem = cutlass.Uint64(m) * cutlass.Uint64(K) + (cutlass.Uint64(kb) << cutlass.Uint64(7))
            x_addr = (
                x_ptr
                + (row_elem << cutlass.Uint64(elem_shift))
                + (cutlass.Uint64(lane) << cutlass.Uint64(lane_shift))
            )

            f0 = cutlass.Float32(0.0)
            f1 = cutlass.Float32(0.0)
            f2 = cutlass.Float32(0.0)
            f3 = cutlass.Float32(0.0)
            if cutlass.const_expr(is_bf16):
                pk0, pk1 = op.ld_g_v2_b32(x_addr)
                f0, f1 = op.unpack_bf16x2(pk0)
                f2, f3 = op.unpack_bf16x2(pk1)
            else:
                f0, f1, f2, f3 = op.ld_g_v4_f32(x_addr)

            fam = op.max_f32(
                op.max_f32(op.abs_f32(f0), op.abs_f32(f1)),
                op.max_f32(op.abs_f32(f2), op.abs_f32(f3)),
            )
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(16)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(8)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(4)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(2)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(1)))

            fsc = op.max_f32(op.div_rn_f32(fam, cutlass.Float32(_FP8_MAX_F32)), eps)
            finv = op.div_rn_f32(cutlass.Float32(1.0), fsc)

            lo_c = cutlass.Float32(_FP8_NEG_MAX_F32)
            hi_c = cutlass.Float32(_FP8_MAX_F32)
            f0 = op.min_f32(op.max_f32(f0 * finv, lo_c), hi_c)
            f1 = op.min_f32(op.max_f32(f1 * finv, lo_c), hi_c)
            f2 = op.min_f32(op.max_f32(f2 * finv, lo_c), hi_c)
            f3 = op.min_f32(op.max_f32(f3 * finv, lo_c), hi_c)

            h0 = ao.cvt_f32x2_e4m3x2_sat(f0, f1)
            h1 = ao.cvt_f32x2_e4m3x2_sat(f2, f3)
            out_u32 = op.pack_u16x2(h0, h1)
            op.st_g_b32(q_ptr + row_elem + (cutlass.Uint64(lane) << cutlass.Uint64(2)), out_u32)

            if lane == cutlass.Uint32(0):
                s_addr = scale_ptr + (
                    (cutlass.Uint64(m) * cutlass.Uint64(k_blocks) + cutlass.Uint64(kb)) << cutlass.Uint64(2)
                )
                op.st_g_f32(s_addr, fsc)

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _quant_1x128_kernel(x_ptr, q_ptr, scale_ptr, M, K, k_blocks, eps).launch(
            grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Float32(1e-12),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": norm}


# ---------------------------------------------------------------------------
# 2. Block-Wise 128x128 FP8 E4M3FN Weight Quantizer (8 Warps, 2-Pass)
# ---------------------------------------------------------------------------


def make_quantize_fp8_128x128_kernel(in_dtype: str = "bfloat16"):
    """Build ``@cute.jit`` factory for block-wise ``128x128`` FP8 E4M3FN weight quantizer."""
    norm = str(in_dtype).strip().lower()
    if norm not in ("bfloat16", "float32"):
        raise ValueError(f"make_quantize_fp8_128x128_kernel: unsupported in_dtype {in_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    is_bf16 = norm == "bfloat16"
    elem_shift = 1 if is_bf16 else 2
    lane_shift = 3 if is_bf16 else 4

    @cute.kernel
    def _quant_128x128_kernel(
        w_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        smem = cutlass.memory.SmemAllocator()
        s_max = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)

        kb_i, nb_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        kb = cutlass.Uint32(kb_i)
        nb = cutlass.Uint32(nb_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        nbase = nb << cutlass.Uint32(7)
        cbase = cutlass.Uint64(kb) << cutlass.Uint64(7)
        lbx = cutlass.Uint64(lane) << cutlass.Uint64(lane_shift)
        lbq = cutlass.Uint64(lane) << cutlass.Uint64(2)
        k_u64 = cutlass.Uint64(K)

        # Pass 1: single global read for BF16 (caches 16x2 uint32 pairs in regs -> zero Pass-2 GMEM reads)
        row0_elem = cutlass.Uint64(nbase + warp) * k_u64 + cbase
        x_base = w_ptr + (row0_elem << cutlass.Uint64(elem_shift)) + lbx
        q_base = q_ptr + row0_elem + lbq
        x_stride = (k_u64 << cutlass.Uint64(3)) << cutlass.Uint64(elem_shift)
        q_stride = k_u64 << cutlass.Uint64(3)

        fam = cutlass.Float32(0.0)
        if cutlass.const_expr(is_bf16):
            r_pk0 = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Uint32)
            r_pk1 = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Uint32)
            xp = x_base
            for it in cutlass.range_constexpr(16):
                pk0, pk1 = op.ld_g_v2_b32(xp)
                r_pk0[it] = pk0
                r_pk1[it] = pk1
                f0, f1 = op.unpack_bf16x2(pk0)
                f2, f3 = op.unpack_bf16x2(pk1)
                fam = op.max_f32(fam, op.max_f32(op.abs_f32(f0), op.abs_f32(f1)))
                fam = op.max_f32(fam, op.max_f32(op.abs_f32(f2), op.abs_f32(f3)))
                xp = xp + x_stride

            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(16)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(8)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(4)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(2)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(1)))

            if lane == cutlass.Uint32(0):
                s_max[cutlass.Int32(warp)] = fam
            cute.arch.barrier()

            fam = s_max[cutlass.Int32(0)]
            for w_idx in cutlass.range_constexpr(1, 8):
                fam = op.max_f32(fam, s_max[cutlass.Int32(w_idx)])

            fsc = op.max_f32(op.div_rn_f32(fam, cutlass.Float32(_FP8_MAX_F32)), eps)
            finv = op.div_rn_f32(cutlass.Float32(1.0), fsc)

            if tid == cutlass.Uint32(0):
                s_addr = scale_ptr + (
                    (cutlass.Uint64(nb) * cutlass.Uint64(k_blocks) + cutlass.Uint64(kb)) << cutlass.Uint64(2)
                )
                op.st_g_f32(s_addr, fsc)

            # Pass 2 (BF16): quantize directly from register cache (ZERO second GMEM read)
            lo_c = cutlass.Float32(_FP8_NEG_MAX_F32)
            hi_c = cutlass.Float32(_FP8_MAX_F32)
            qp = q_base
            for it in cutlass.range_constexpr(16):
                f0, f1 = op.unpack_bf16x2(r_pk0[it])
                f2, f3 = op.unpack_bf16x2(r_pk1[it])
                f0 = op.min_f32(op.max_f32(f0 * finv, lo_c), hi_c)
                f1 = op.min_f32(op.max_f32(f1 * finv, lo_c), hi_c)
                f2 = op.min_f32(op.max_f32(f2 * finv, lo_c), hi_c)
                f3 = op.min_f32(op.max_f32(f3 * finv, lo_c), hi_c)
                h0 = ao.cvt_f32x2_e4m3x2_sat(f0, f1)
                h1 = ao.cvt_f32x2_e4m3x2_sat(f2, f3)
                op.st_g_b32(qp, op.pack_u16x2(h0, h1))
                qp = qp + q_stride
        else:
            xp = x_base
            for _it in cutlass.range_constexpr(16):
                f0, f1, f2, f3 = op.ld_g_v4_f32(xp)
                fam = op.max_f32(fam, op.max_f32(op.abs_f32(f0), op.abs_f32(f1)))
                fam = op.max_f32(fam, op.max_f32(op.abs_f32(f2), op.abs_f32(f3)))
                xp = xp + x_stride

            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(16)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(8)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(4)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(2)))
            fam = op.max_f32(fam, ao.shfl_bfly_mask(fam, cutlass.Int32(1)))

            if lane == cutlass.Uint32(0):
                s_max[cutlass.Int32(warp)] = fam
            cute.arch.barrier()

            fam = s_max[cutlass.Int32(0)]
            for w_idx in cutlass.range_constexpr(1, 8):
                fam = op.max_f32(fam, s_max[cutlass.Int32(w_idx)])

            fsc = op.max_f32(op.div_rn_f32(fam, cutlass.Float32(_FP8_MAX_F32)), eps)
            finv = op.div_rn_f32(cutlass.Float32(1.0), fsc)

            if tid == cutlass.Uint32(0):
                s_addr = scale_ptr + (
                    (cutlass.Uint64(nb) * cutlass.Uint64(k_blocks) + cutlass.Uint64(kb)) << cutlass.Uint64(2)
                )
                op.st_g_f32(s_addr, fsc)

            lo_c = cutlass.Float32(_FP8_NEG_MAX_F32)
            hi_c = cutlass.Float32(_FP8_MAX_F32)
            xp = x_base
            qp = q_base
            for _it in cutlass.range_constexpr(16):
                f0, f1, f2, f3 = op.ld_g_v4_f32(xp)
                f0 = op.min_f32(op.max_f32(f0 * finv, lo_c), hi_c)
                f1 = op.min_f32(op.max_f32(f1 * finv, lo_c), hi_c)
                f2 = op.min_f32(op.max_f32(f2 * finv, lo_c), hi_c)
                f3 = op.min_f32(op.max_f32(f3 * finv, lo_c), hi_c)
                h0 = ao.cvt_f32x2_e4m3x2_sat(f0, f1)
                h1 = ao.cvt_f32x2_e4m3x2_sat(f2, f3)
                op.st_g_b32(qp, op.pack_u16x2(h0, h1))
                xp = xp + x_stride
                qp = qp + q_stride

    @cute.jit
    def _launch(
        w_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        K: cutlass.Uint32,
        k_blocks: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _quant_128x128_kernel(w_ptr, q_ptr, scale_ptr, K, k_blocks, eps).launch(
            grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Float32(1e-12),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": norm}


def list_fp8_block_quant_aot_specs(target: str, *, cache_dir=None) -> list:
    """Return Layer-2 CuTe AOT factory specs for all FP8 blockwise quantizer kernels."""
    tgt = str(target)
    specs = []
    for in_dt in ("bfloat16", "float32"):
        for qualname, export_name in (
            ("make_quantize_fp8_1x128_kernel", f"sleek_quant_fp8_1x128_{in_dt}"),
            ("make_quantize_fp8_128x128_kernel", f"sleek_quant_fp8_128x128_{in_dt}"),
        ):
            sp = {
                "mod_name": _MOD_NAME,
                "qualname": qualname,
                "factory_kwargs": {"in_dtype": in_dt},
                "target": tgt,
                "name": export_name,
                "allow_spill": False,
                "mod_file": _MOD_FILE,
                "frontend_next": True,
            }
            if cache_dir is not None:
                sp["cache_dir"] = cache_dir
            specs.append(sp)
    return specs


__all__ = [
    "list_fp8_block_quant_aot_specs",
    "make_quantize_fp8_128x128_kernel",
    "make_quantize_fp8_1x128_kernel",
]
