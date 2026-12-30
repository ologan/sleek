# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Causal Depthwise 1-D Convolution & Strided Helper Kernels.

Implements all 11 kernels for ``sleek.ssm._conv1d`` with ``0 B`` local-memory stack spills,
100% 0-bit determinism (zero floating-point atomics anywhere), hardware PDL
(``griddepcontrol.wait`` / ``griddepcontrol.launch_dependents``), and clean ``#3389`` symbols:

  1. ``make_causal_conv1d_fwd_kernel``: 128T (32 ch lanes x 4 T-warps), optional ``vec2``,
     ``K in {2, 3, 4}`` SSA shift-register window, warp-uniform ``doc_id``, optional SiLU/bias.
  2. ``make_causal_conv1d_bwd_fused_kernel``: Split-T fused ``dx`` + deterministic 4-warp SMEM
     partial ``dw``/``dbias`` reduction (128T, optional ``vec2``, zero atomics).
  3. ``make_causal_conv1d_bwd_reduce_kernel``: 256T 2x-MLP deterministic Stage-2 partial reducer.
  4. ``make_causal_conv1d_bwd_dx_kernel``: zero-scratch coalesced shift-register ``dx`` kernel.
  5. ``make_causal_conv1d_bwd_dw_kernel``: zero-scratch 512T (32 T-slices x 16 ch) ``dw``/``dbias``.
  6. ``make_causal_conv1d_step_kernel``: 256T 0-SMEM O(1) recurrent decode step (commit/read-only,
     NaN-safe per-batch reset).
  7. ``make_causal_conv1d_extract_state_kernel``: 256T post-prefill tail-state extractor.
  8. ``make_causal_conv1d_l2norm_step_kernel``: 0-SMEM 0-barrier fused batched Conv1D + SiLU +
     warp-shuffle L2-norm step on packed BF16 ``[V, K, Q]``.
  9. ``make_l2_normalize_strided_warp_kernel``: 0-SMEM 0-barrier warp-per-head vectorized L2-norm
     fast path (``head_dim in {32, 64, 128, 256}``).
 10. ``make_l2_normalize_strided_cta_kernel``: general 128T CTA-per-head L2-norm fallback.
 11. ``make_copy_col_slice_kernel``: 256T contiguous column-slice copy.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. ZERO top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_OPS_CACHE = None

_VALID_KERNEL_SIZES = (2, 3, 4)
_FP32_BF16_F16 = ("float32", "bfloat16", "float16")
_L2_WARP_DIMS = (32, 64, 128, 256)
_LOG2E_HEX = "0f3FB8AA3B"


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "float32" else 2


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _ops():
    """Return cached namespace of lazy CuTe DSL ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    # ---- SMEM pointer conversion ----

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        if isinstance(smem_ptr, (cutlass.Uint32, cutlass.Int32, int)):
            return cutlass.Uint32(smem_ptr)
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    # ---- Global memory loads & stores (side-effecting) ----

    @dsl_user_op
    def ld_g_f32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        q = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return arch.inline_ptx(
            f"ld.global{q}.f32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        q = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return arch.inline_ptx(
            f"ld.global{q}.u16 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        q = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return arch.inline_ptx(
            f"ld.global{q}.b32 {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_i32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_f32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        q = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return arch.inline_ptx(
            f"ld.global{q}.v2.f32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        q = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            f"ld.global{q}.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        if nc and not l2_256b:
            return ao.ld_global_nc_v2(cutlass.Uint64(addr), cutlass.Uint32, loc=loc, ip=ip)
        q = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return arch.inline_ptx(
            f"ld.global{q}.v2.b32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, l2_256b: bool = False, loc=None, ip=None):
        q = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            f"ld.global{q}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_u16(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_b32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.b32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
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
    def st_g_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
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

    # ---- Shared memory loads & stores (side-effecting) ----

    @dsl_user_op
    def ld_s_f32(saddr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f32(saddr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    # ---- Pure arithmetic & conversions (has_side_effects=False) ----

    @dsl_user_op
    def fma_rn_f32(a, b, c, *, loc=None, ip=None):
        return arch.inline_ptx(
            "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def rcp_rn_f32(a, *, loc=None, ip=None):
        return arch.inline_ptx(
            "rcp.rn.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def rcp_approx_ftz_f32(a, *, loc=None, ip=None):
        return arch.inline_ptx(
            "rcp.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ex2_approx_ftz_f32(a, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ex2.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def conv_silu_f32(u, *, loc=None, ip=None):
        """Fast branchless, overflow-free, ±inf/NaN-exact FP32 silu(u) using MUFU ex2+rcp."""
        return arch.inline_ptx(
            "{ .reg .pred p_sz; .reg .f32 sz0, sz1, y; "
            "setp.eq.f32 p_sz, {$r0}, 0fFF800000; "
            "neg.f32 sz0, {$r0}; "
            f"mul.f32 sz0, sz0, {_LOG2E_HEX}; "
            "ex2.approx.ftz.f32 sz0, sz0; "
            "add.f32 sz1, sz0, 0f3F800000; "
            "rcp.approx.ftz.f32 sz1, sz1; "
            "mul.f32 y, {$r0}, sz1; "
            "selp.f32 {$w0}, 0f00000000, y, p_sz; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def step_silu_f32(x, *, loc=None, ip=None):
        """Clamped FP32 silu(x) = x / (1 + exp(-clamp(x, -60, 60))) with rcp.rn (0-ULP l2norm_step, -inf -> 0.0)."""
        return arch.inline_ptx(
            "{ .reg .pred p_ninf; .reg .f32 t, y; "
            "setp.eq.f32 p_ninf, {$r0}, 0fFF800000; "
            "max.f32 t, {$r0}, 0fC2700000; "
            "min.f32 t, t, 0f42700000; "
            "neg.f32 t, t; "
            f"mul.f32 t, t, {_LOG2E_HEX}; "
            "ex2.approx.f32 t, t; "
            "add.f32 t, t, 0f3F800000; "
            "rcp.rn.f32 t, t; "
            "mul.f32 y, {$r0}, t; "
            "selp.f32 {$w0}, 0f00000000, y, p_ninf; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def dsilu_f32(u, *, loc=None, ip=None):
        """Fast branchless, overflow-free, NaN-preserving FP32 dsilu(u) = sig(u)*(1 + u*(1 - sig(u)))."""
        return arch.inline_ptx(
            "{ .reg .pred p_sg; .reg .f32 sg0, sg1, sg2, sg3, sig, oms, zc, d; "
            "abs.f32 sg0, {$r0}; "
            "neg.f32 sg0, sg0; "
            f"mul.f32 sg0, sg0, {_LOG2E_HEX}; "
            "ex2.approx.ftz.f32 sg0, sg0; "
            "add.f32 sg1, sg0, 0f3F800000; "
            "rcp.approx.ftz.f32 sg2, sg1; "
            "mul.f32 sg3, sg0, sg2; "
            "setp.ge.f32 p_sg, {$r0}, 0f00000000; "
            "selp.f32 sig, sg2, sg3, p_sg; "
            "selp.f32 oms, sg3, sg2, p_sg; "
            "max.NaN.f32 zc, {$r0}, 0fC2C80000; "
            "min.NaN.f32 zc, zc, 0f42C80000; "
            "fma.rn.f32 d, zc, oms, 0f3F800000; "
            "mul.f32 {$w0}, sig, d; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2(b32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b32 rlo, rhi; shl.b32 rlo, {$r0}, 16; and.b32 rhi, {$r0}, 0xFFFF0000; "
            "mov.b32 {$w0}, rlo; mov.b32 {$w1}, rhi; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(b32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(b32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(b32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_bf16x2(f0, f1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(f0), cutlass.Float32(f1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_f16x2(f0, f1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(f0), cutlass.Float32(f1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_bf16_u16_to_f32(h16, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h16)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f16_u16_to_f32(h16, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.f16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h16)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_to_bf16_u16(val, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.bf16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_to_f16_u16(val, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.f16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # ---- High-level dtype-dispatched load/store & warp-reduce helpers ----

    def ld1_f32(addr, dt: str, *, nc: bool = False, l2_256b: bool = False):
        if cutlass.const_expr(dt == "float32"):
            return ld_g_f32(addr, nc=nc, l2_256b=l2_256b)
        if cutlass.const_expr(dt == "float16"):
            return cvt_f16_u16_to_f32(ld_g_u16(addr, nc=nc, l2_256b=l2_256b))
        return cvt_bf16_u16_to_f32(ld_g_u16(addr, nc=nc, l2_256b=l2_256b))

    def st1_f32(addr, val, dt: str):
        if cutlass.const_expr(dt == "float32"):
            st_g_f32(addr, val)
        elif cutlass.const_expr(dt == "float16"):
            st_g_u16(addr, cvt_f32_to_f16_u16(val))
        else:
            st_g_u16(addr, cvt_f32_to_bf16_u16(val))

    def ld2_f32(addr, dt: str, *, nc: bool = False, l2_256b: bool = False):
        if cutlass.const_expr(dt == "float32"):
            return ld_g_v2_f32(addr, nc=nc, l2_256b=l2_256b)
        pair = ld_g_b32(addr, nc=nc, l2_256b=l2_256b)
        if cutlass.const_expr(dt == "float16"):
            return unpack_f16x2(pair)
        return unpack_bf16x2(pair)

    def st2_f32(addr, v0, v1, dt: str):
        if cutlass.const_expr(dt == "float32"):
            st_g_v2_f32(addr, v0, v1)
        elif cutlass.const_expr(dt == "float16"):
            st_g_b32(addr, pack_f16x2(v0, v1))
        else:
            st_g_b32(addr, pack_bf16x2(v0, v1))

    def warp_reduce_sum_f32(val):
        v = val
        v = v + ao.shfl_bfly_mask(v, cutlass.Int32(16))
        v = v + ao.shfl_bfly_mask(v, cutlass.Int32(8))
        v = v + ao.shfl_bfly_mask(v, cutlass.Int32(4))
        v = v + ao.shfl_bfly_mask(v, cutlass.Int32(2))
        v = v + ao.shfl_bfly_mask(v, cutlass.Int32(1))
        return v

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_u16 = ld_g_u16
    ns.ld_g_b32 = ld_g_b32
    ns.ld_g_i32 = ld_g_i32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_f32 = st_g_f32
    ns.st_g_u16 = st_g_u16
    ns.st_g_b32 = st_g_b32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.ld_s_f32 = ld_s_f32
    ns.st_s_f32 = st_s_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.rcp_rn_f32 = rcp_rn_f32
    ns.rcp_approx_ftz_f32 = rcp_approx_ftz_f32
    ns.ex2_approx_ftz_f32 = ex2_approx_ftz_f32
    ns.conv_silu_f32 = conv_silu_f32
    ns.step_silu_f32 = step_silu_f32
    ns.dsilu_f32 = dsilu_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2
    ns.cvt_bf16_u16_to_f32 = cvt_bf16_u16_to_f32
    ns.cvt_f16_u16_to_f32 = cvt_f16_u16_to_f32
    ns.cvt_f32_to_bf16_u16 = cvt_f32_to_bf16_u16
    ns.cvt_f32_to_f16_u16 = cvt_f32_to_f16_u16
    ns.ld1_f32 = ld1_f32
    ns.st1_f32 = st1_f32
    ns.ld2_f32 = ld2_f32
    ns.st2_f32 = st2_f32
    ns.warp_reduce_sum_f32 = warp_reduce_sum_f32
    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Causal Conv1D Forward (128T: 32 channel lanes x 4 T-warps, vec2 option)
# ---------------------------------------------------------------------------


def make_causal_conv1d_fwd_kernel(
    *,
    kernel_size: int = 4,
    dtype: str = "bfloat16",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
    vec2: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for tiled coalesced shift-register channel-last ``[B, T, D]`` forward kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    x_dt = str(dtype)
    w_dt = x_dt if weight_dtype is None else str(weight_dtype)
    b_dt = w_dt if bias_dtype is None else str(bias_dtype)
    use_bias = bool(has_bias)
    use_silu = bool(silu)
    use_doc = bool(has_doc_id)
    use_state_in = bool(has_state_in)
    st_dt = x_dt if (not use_state_in or state_in_dtype is None) else str(state_in_dtype)
    use_v2 = bool(vec2)
    use_pdl = bool(pdl)

    x_sh = _elem_shift(x_dt)
    st_eb = _elem_bytes(st_dt)
    w_sh = _elem_shift(w_dt)
    w_eb = _elem_bytes(w_dt)
    b_sh = _elem_shift(b_dt)
    b_eb = _elem_bytes(b_dt)
    block_d = 64 if use_v2 else 32
    # Non-doc, non-state_in 16-bit vec2 fwd fits 40 regs with 4x-MLP nc loads -> 12 CTAs/SM (100% occupancy on sm_120a).
    min_ctas = (
        12
        if (use_v2 and not use_doc and not use_state_in and x_dt != "float32" and w_dt != "float32")
        else 8
    )

    if use_doc and use_state_in:
        @cute.kernel
        def _conv1d_fwd_doc_state_kernel(
            x_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            bias_ptr: cutlass.Uint64,
            doc_ptr: cutlass.Uint64,
            state_in_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            T: cutlass.Uint32,
            D: cutlass.Uint32,
            tile_t: cutlass.Uint32,
            doc_slot_ids_ptr: cutlass.Uint64,
            num_docs: cutlass.Uint32,
            num_slots: cutlass.Uint32,
        ):
            db_i, st_i, b_i = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            db = cutlass.Uint32(db_i)
            st = cutlass.Uint32(st_i)
            b = cutlass.Uint32(b_i)
            tid = cutlass.Uint32(tid_i)
            lane = tid & cutlass.Uint32(31)
            warp = tid >> cutlass.Uint32(5)

            if cutlass.const_expr(use_v2):
                d = db * cutlass.Uint32(block_d) + (lane << cutlass.Uint32(1))
            else:
                d = db * cutlass.Uint32(block_d) + lane
            st_w = (st << cutlass.Uint32(2)) + warp
            t_start = st_w * tile_t
            inb = (d < D) and (t_start < T)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if inb:
                t_end = t_start + tile_t
                if t_end > T:
                    t_end = T

                d64 = cutlass.Uint64(d)
                D64 = cutlass.Uint64(D)
                row_bytes = D64 << cutlass.Uint64(x_sh)
                bt0 = cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t_start)
                elem_bytes = (bt0 * D64 + d64) << cutlass.Uint64(x_sh)
                xp = x_ptr + elem_bytes
                outp = out_ptr + elem_bytes
                docp = doc_ptr + (bt0 << cutlass.Uint64(2))

                wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
                w0_0 = op.ld1_f32(wp, w_dt, nc=True)
                w0_1 = op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt, nc=True)
                w0_2 = cutlass.Float32(0.0)
                w0_3 = cutlass.Float32(0.0)
                if cutlass.const_expr(K >= 3):
                    w0_2 = op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
                if cutlass.const_expr(K == 4):
                    w0_3 = op.ld1_f32(wp + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

                w1_0 = cutlass.Float32(0.0)
                w1_1 = cutlass.Float32(0.0)
                w1_2 = cutlass.Float32(0.0)
                w1_3 = cutlass.Float32(0.0)
                if cutlass.const_expr(use_v2):
                    wp1 = wp + cutlass.Uint64(K * w_eb)
                    w1_0 = op.ld1_f32(wp1, w_dt, nc=True)
                    w1_1 = op.ld1_f32(wp1 + cutlass.Uint64(w_eb), w_dt, nc=True)
                    if cutlass.const_expr(K >= 3):
                        w1_2 = op.ld1_f32(wp1 + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
                    if cutlass.const_expr(K == 4):
                        w1_3 = op.ld1_f32(wp1 + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

                b0 = cutlass.Float32(0.0)
                b1 = cutlass.Float32(0.0)
                if cutlass.const_expr(use_bias):
                    bp = bias_ptr + (d64 << cutlass.Uint64(b_sh))
                    b0 = op.ld1_f32(bp, b_dt, nc=True)
                    if cutlass.const_expr(use_v2):
                        b1 = op.ld1_f32(bp + cutlass.Uint64(b_eb), b_dt, nc=True)

                st_row_bytes = D64 * cutlass.Uint64(st_eb)
                st_slot_stride = st_row_bytes * cutlass.Uint64(K - 1)
                st_d_off = d64 * cutlass.Uint64(st_eb)

                x0_0 = cutlass.Float32(0.0)
                x0_1 = cutlass.Float32(0.0)
                x0_2 = cutlass.Float32(0.0)
                x0_3 = cutlass.Float32(0.0)
                x1_0 = cutlass.Float32(0.0)
                x1_1 = cutlass.Float32(0.0)
                x1_2 = cutlass.Float32(0.0)
                x1_3 = cutlass.Float32(0.0)
                doc_0 = cutlass.Int32(-1)
                doc_1 = cutlass.Int32(-1)
                doc_2 = cutlass.Int32(-1)
                doc_3 = cutlass.Int32(-1)

                # Tile halo prologue: if warp starts mid-document (match_len in 1..K-1),
                # populate matching taps from x and older missing taps from conv_state_in[slot].
                # If match_len == 0, leave doc_{K-1} == -1 so loop iteration 0 loads all K-1 rows.
                doc_p0 = op.ld_g_i32(docp)
                match_len = cutlass.Uint32(0)
                if doc_p0 >= cutlass.Int32(0):
                    if t_start >= cutlass.Uint32(1):
                        if op.ld_g_i32(docp - cutlass.Uint64(4)) == doc_p0:
                            match_len = cutlass.Uint32(1)
                            if cutlass.const_expr(K >= 3):
                                if t_start >= cutlass.Uint32(2):
                                    if op.ld_g_i32(docp - cutlass.Uint64(8)) == doc_p0:
                                        match_len = cutlass.Uint32(2)
                                        if cutlass.const_expr(K == 4):
                                            if t_start >= cutlass.Uint32(3):
                                                if op.ld_g_i32(docp - cutlass.Uint64(12)) == doc_p0:
                                                    match_len = cutlass.Uint32(3)
                if match_len >= cutlass.Uint32(1):
                    # Always load h = 1 (slot K-1) from xp - row_bytes
                    if cutlass.const_expr(K == 2):
                        doc_1 = doc_p0
                        if cutlass.const_expr(use_v2):
                            x0_1, x1_1 = op.ld2_f32(xp - row_bytes, x_dt)
                        else:
                            x0_1 = op.ld1_f32(xp - row_bytes, x_dt)
                    elif cutlass.const_expr(K == 3):
                        doc_2 = doc_p0
                        if cutlass.const_expr(use_v2):
                            x0_2, x1_2 = op.ld2_f32(xp - row_bytes, x_dt)
                        else:
                            x0_2 = op.ld1_f32(xp - row_bytes, x_dt)
                        if match_len >= cutlass.Uint32(2):
                            doc_1 = doc_p0
                            if cutlass.const_expr(use_v2):
                                x0_1, x1_1 = op.ld2_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                            else:
                                x0_1 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                        else:
                            s_raw = doc_p0
                            if doc_slot_ids_ptr != cutlass.Uint64(0):
                                if cutlass.Uint32(doc_p0) < num_docs:
                                    s_raw = op.ld_g_i32(doc_slot_ids_ptr + (cutlass.Uint64(doc_p0) << cutlass.Uint64(2)))
                                else:
                                    s_raw = cutlass.Int32(-1)
                            if (s_raw >= cutlass.Int32(0)) and (cutlass.Uint32(s_raw) < num_slots):
                                sp1 = state_in_ptr + cutlass.Uint64(s_raw) * st_slot_stride + st_row_bytes + st_d_off
                                doc_1 = doc_p0
                                if cutlass.const_expr(use_v2):
                                    x0_1, x1_1 = op.ld2_f32(sp1, st_dt)
                                else:
                                    x0_1 = op.ld1_f32(sp1, st_dt)
                    else:
                        doc_3 = doc_p0
                        if cutlass.const_expr(use_v2):
                            x0_3, x1_3 = op.ld2_f32(xp - row_bytes, x_dt)
                        else:
                            x0_3 = op.ld1_f32(xp - row_bytes, x_dt)
                        if match_len >= cutlass.Uint32(3):
                            doc_2 = doc_p0
                            doc_1 = doc_p0
                            if cutlass.const_expr(use_v2):
                                x0_2, x1_2 = op.ld2_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                                x0_1, x1_1 = op.ld2_f32(xp - row_bytes * cutlass.Uint64(3), x_dt)
                            else:
                                x0_2 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                                x0_1 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(3), x_dt)
                        else:
                            s_raw = doc_p0
                            if doc_slot_ids_ptr != cutlass.Uint64(0):
                                if cutlass.Uint32(doc_p0) < num_docs:
                                    s_raw = op.ld_g_i32(doc_slot_ids_ptr + (cutlass.Uint64(doc_p0) << cutlass.Uint64(2)))
                                else:
                                    s_raw = cutlass.Int32(-1)
                            s_ok = (s_raw >= cutlass.Int32(0)) and (cutlass.Uint32(s_raw) < num_slots)
                            sb_p = state_in_ptr + cutlass.Uint64(s_raw) * st_slot_stride + st_d_off
                            if match_len >= cutlass.Uint32(2):
                                doc_2 = doc_p0
                                if cutlass.const_expr(use_v2):
                                    x0_2, x1_2 = op.ld2_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                                else:
                                    x0_2 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(2), x_dt)
                                if s_ok:
                                    sp1 = sb_p + (st_row_bytes << cutlass.Uint64(1))
                                    doc_1 = doc_p0
                                    if cutlass.const_expr(use_v2):
                                        x0_1, x1_1 = op.ld2_f32(sp1, st_dt)
                                    else:
                                        x0_1 = op.ld1_f32(sp1, st_dt)
                            else:
                                if s_ok:
                                    sp1 = sb_p + st_row_bytes
                                    sp2 = sp1 + st_row_bytes
                                    doc_1 = doc_p0
                                    doc_2 = doc_p0
                                    if cutlass.const_expr(use_v2):
                                        x0_1, x1_1 = op.ld2_f32(sp1, st_dt)
                                        x0_2, x1_2 = op.ld2_f32(sp2, st_dt)
                                    else:
                                        x0_1 = op.ld1_f32(sp1, st_dt)
                                        x0_2 = op.ld1_f32(sp2, st_dt)

                t = t_start
                while t < t_end:
                    x0_0 = x0_1
                    if cutlass.const_expr(use_v2):
                        x1_0 = x1_1
                    doc_0 = doc_1
                    if cutlass.const_expr(K >= 3):
                        x0_1 = x0_2
                        if cutlass.const_expr(use_v2):
                            x1_1 = x1_2
                        doc_1 = doc_2
                    if cutlass.const_expr(K == 4):
                        x0_2 = x0_3
                        if cutlass.const_expr(use_v2):
                            x1_2 = x1_3
                        doc_2 = doc_3

                    doc_cur = op.ld_g_i32(docp)
                    if cutlass.const_expr(K == 2):
                        doc_prev = doc_0
                        doc_1 = doc_cur
                    elif cutlass.const_expr(K == 3):
                        doc_prev = doc_1
                        doc_2 = doc_cur
                    else:
                        doc_prev = doc_2
                        doc_3 = doc_cur
                    valid_tok = doc_cur >= cutlass.Int32(0)

                    y0 = cutlass.Float32(0.0)
                    y1 = cutlass.Float32(0.0)
                    if valid_tok:
                        # Doc-start boundary: pull all K-1 left halo rows from conv_state_in[slot].
                        if doc_prev != doc_cur:
                            s_raw = doc_cur
                            if doc_slot_ids_ptr != cutlass.Uint64(0):
                                if cutlass.Uint32(doc_cur) < num_docs:
                                    s_raw = op.ld_g_i32(doc_slot_ids_ptr + (cutlass.Uint64(doc_cur) << cutlass.Uint64(2)))
                                else:
                                    s_raw = cutlass.Int32(-1)
                            if (s_raw >= cutlass.Int32(0)) and (cutlass.Uint32(s_raw) < num_slots):
                                sbp = state_in_ptr + cutlass.Uint64(s_raw) * st_slot_stride + st_d_off
                                if cutlass.const_expr(use_v2):
                                    x0_0, x1_0 = op.ld2_f32(sbp, st_dt)
                                else:
                                    x0_0 = op.ld1_f32(sbp, st_dt)
                                doc_0 = doc_cur
                                if cutlass.const_expr(K >= 3):
                                    if cutlass.const_expr(use_v2):
                                        x0_1, x1_1 = op.ld2_f32(sbp + st_row_bytes, st_dt)
                                    else:
                                        x0_1 = op.ld1_f32(sbp + st_row_bytes, st_dt)
                                    doc_1 = doc_cur
                                if cutlass.const_expr(K == 4):
                                    if cutlass.const_expr(use_v2):
                                        x0_2, x1_2 = op.ld2_f32(sbp + (st_row_bytes << cutlass.Uint64(1)), st_dt)
                                    else:
                                        x0_2 = op.ld1_f32(sbp + (st_row_bytes << cutlass.Uint64(1)), st_dt)
                                    doc_2 = doc_cur
                            else:
                                x0_0 = cutlass.Float32(0.0)
                                doc_0 = cutlass.Int32(-1)
                                if cutlass.const_expr(use_v2):
                                    x1_0 = cutlass.Float32(0.0)
                                if cutlass.const_expr(K >= 3):
                                    x0_1 = cutlass.Float32(0.0)
                                    doc_1 = cutlass.Int32(-1)
                                    if cutlass.const_expr(use_v2):
                                        x1_1 = cutlass.Float32(0.0)
                                if cutlass.const_expr(K == 4):
                                    x0_2 = cutlass.Float32(0.0)
                                    doc_2 = cutlass.Int32(-1)
                                    if cutlass.const_expr(use_v2):
                                        x1_2 = cutlass.Float32(0.0)

                        if cutlass.const_expr(use_v2):
                            nx0, nx1 = op.ld2_f32(xp, x_dt, nc=True)
                        else:
                            nx0 = op.ld1_f32(xp, x_dt, nc=True)
                            nx1 = cutlass.Float32(0.0)

                        if cutlass.const_expr(K == 2):
                            x0_1 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_1 = nx1
                        elif cutlass.const_expr(K == 3):
                            x0_2 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_2 = nx1
                        else:
                            x0_3 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_3 = nx1

                        u0 = b0 if cutlass.const_expr(use_bias) else cutlass.Float32(0.0)
                        p0 = doc_0 == doc_cur
                        u0 = op.fma_rn_f32(w0_0, x0_0 if p0 else cutlass.Float32(0.0), u0)
                        if cutlass.const_expr(K == 2):
                            u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                        elif cutlass.const_expr(K == 3):
                            p1 = doc_1 == doc_cur
                            u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                            u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                        else:
                            p1 = doc_1 == doc_cur
                            p2 = doc_2 == doc_cur
                            u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                            u0 = op.fma_rn_f32(w0_2, x0_2 if p2 else cutlass.Float32(0.0), u0)
                            u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                        y0 = op.conv_silu_f32(u0) if cutlass.const_expr(use_silu) else u0

                        if cutlass.const_expr(use_v2):
                            u1 = b1 if cutlass.const_expr(use_bias) else cutlass.Float32(0.0)
                            u1 = op.fma_rn_f32(w1_0, x1_0 if p0 else cutlass.Float32(0.0), u1)
                            if cutlass.const_expr(K == 2):
                                u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                            elif cutlass.const_expr(K == 3):
                                u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                            else:
                                u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                u1 = op.fma_rn_f32(w1_2, x1_2 if p2 else cutlass.Float32(0.0), u1)
                                u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                            y1 = op.conv_silu_f32(u1) if cutlass.const_expr(use_silu) else u1
                    else:
                        if cutlass.const_expr(K == 2):
                            x0_1 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_1 = cutlass.Float32(0.0)
                        elif cutlass.const_expr(K == 3):
                            x0_2 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_2 = cutlass.Float32(0.0)
                        else:
                            x0_3 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_3 = cutlass.Float32(0.0)

                    if cutlass.const_expr(use_v2):
                        op.st2_f32(outp, y0, y1, x_dt)
                    else:
                        op.st1_f32(outp, y0, x_dt)

                    xp = xp + row_bytes
                    outp = outp + row_bytes
                    docp = docp + cutlass.Uint64(4)
                    t = t + cutlass.Uint32(1)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_doc_state(
            x_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            bias_ptr: cutlass.Uint64,
            doc_ptr: cutlass.Uint64,
            state_in_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            T: cutlass.Uint32,
            D: cutlass.Uint32,
            tile_t: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            grid_z: cutlass.Int32,
            doc_slot_ids_ptr: cutlass.Uint64,
            num_docs: cutlass.Uint32,
            num_slots: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _conv1d_fwd_doc_state_kernel(
                x_ptr, w_ptr, bias_ptr, doc_ptr, state_in_ptr, out_ptr, T, D, tile_t,
                doc_slot_ids_ptr, num_docs, num_slots,
            ).launch(
                grid=(grid_x, grid_y, grid_z),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
                min_blocks_per_mp=min_ctas,
            )

        fake_args_doc_state = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(64),
            cutlass.Uint32(64),
            cutlass.Uint32(32),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Uint64(0),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_doc_state, fake_args_doc_state, {
            "kernel_size": K,
            "dtype": x_dt,
            "weight_dtype": w_dt,
            "has_bias": use_bias,
            "bias_dtype": b_dt,
            "silu": use_silu,
            "has_doc_id": True,
            "has_state_in": True,
            "state_in_dtype": st_dt,
            "vec2": use_v2,
            "pdl": use_pdl,
        }

    @cute.kernel
    def _conv1d_fwd_kernel(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        state_in_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
    ):
        db_i, st_i, b_i = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        db = cutlass.Uint32(db_i)
        st = cutlass.Uint32(st_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        if cutlass.const_expr(use_v2):
            d = db * cutlass.Uint32(block_d) + (lane << cutlass.Uint32(1))
        else:
            d = db * cutlass.Uint32(block_d) + lane
        st_w = (st << cutlass.Uint32(2)) + warp
        t_start = st_w * tile_t
        inb = (d < D) and (t_start < T)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            t_end = t_start + tile_t
            if t_end > T:
                t_end = T

            d64 = cutlass.Uint64(d)
            D64 = cutlass.Uint64(D)
            row_bytes = D64 << cutlass.Uint64(x_sh)
            bt0 = cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t_start)
            elem_bytes = (bt0 * D64 + d64) << cutlass.Uint64(x_sh)
            xp = x_ptr + elem_bytes
            outp = out_ptr + elem_bytes
            docp = cutlass.Uint64(0)
            if cutlass.const_expr(use_doc):
                docp = doc_ptr + (bt0 << cutlass.Uint64(2))

            # Load weights (and optional bias) ONCE per thread
            wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
            w0_0 = op.ld1_f32(wp, w_dt, nc=True)
            w0_1 = op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt, nc=True)
            w0_2 = cutlass.Float32(0.0)
            w0_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(K >= 3):
                w0_2 = op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
            if cutlass.const_expr(K == 4):
                w0_3 = op.ld1_f32(wp + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

            w1_0 = cutlass.Float32(0.0)
            w1_1 = cutlass.Float32(0.0)
            w1_2 = cutlass.Float32(0.0)
            w1_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(use_v2):
                wp1 = wp + cutlass.Uint64(K * w_eb)
                w1_0 = op.ld1_f32(wp1, w_dt, nc=True)
                w1_1 = op.ld1_f32(wp1 + cutlass.Uint64(w_eb), w_dt, nc=True)
                if cutlass.const_expr(K >= 3):
                    w1_2 = op.ld1_f32(wp1 + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
                if cutlass.const_expr(K == 4):
                    w1_3 = op.ld1_f32(wp1 + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            if cutlass.const_expr(use_bias):
                bp = bias_ptr + (d64 << cutlass.Uint64(b_sh))
                b0 = op.ld1_f32(bp, b_dt, nc=True)
                if cutlass.const_expr(use_v2):
                    b1 = op.ld1_f32(bp + cutlass.Uint64(b_eb), b_dt, nc=True)

            # Halo prologue: populate slots 1..K-1 from t_start - (K - slot)
            x0_0 = cutlass.Float32(0.0)
            x0_1 = cutlass.Float32(0.0)
            x0_2 = cutlass.Float32(0.0)
            x0_3 = cutlass.Float32(0.0)
            x1_0 = cutlass.Float32(0.0)
            x1_1 = cutlass.Float32(0.0)
            x1_2 = cutlass.Float32(0.0)
            x1_3 = cutlass.Float32(0.0)
            doc_0 = cutlass.Int32(-1)
            doc_1 = cutlass.Int32(-1)
            doc_2 = cutlass.Int32(-1)
            doc_3 = cutlass.Int32(-1)

            st_row_bytes = cutlass.Uint64(0)
            stp_base = cutlass.Uint64(0)
            if cutlass.const_expr(use_state_in):
                st_row_bytes = D64 * cutlass.Uint64(st_eb)
                stp_base = state_in_ptr + (
                    (cutlass.Uint64(b) * cutlass.Uint64(K - 1) * D64 + d64) * cutlass.Uint64(st_eb)
                )

            # slot 1: h = K - 1
            if t_start >= cutlass.Uint32(K - 1):
                ok1 = cutlass.Boolean(True)
                if cutlass.const_expr(use_doc):
                    doc_1 = op.ld_g_i32(docp - cutlass.Uint64((K - 1) * 4))
                    ok1 = doc_1 >= cutlass.Int32(0)
                if ok1:
                    hp = xp - row_bytes * cutlass.Uint64(K - 1)
                    if cutlass.const_expr(use_v2):
                        x0_1, x1_1 = op.ld2_f32(hp, x_dt)
                    else:
                        x0_1 = op.ld1_f32(hp, x_dt)
            else:
                if cutlass.const_expr(use_state_in):
                    sp1 = stp_base + cutlass.Uint64(t_start) * st_row_bytes
                    if cutlass.const_expr(use_v2):
                        x0_1, x1_1 = op.ld2_f32(sp1, st_dt)
                    else:
                        x0_1 = op.ld1_f32(sp1, st_dt)

            # slot 2 (when K >= 3): h = K - 2
            if cutlass.const_expr(K >= 3):
                if t_start >= cutlass.Uint32(K - 2):
                    ok2 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        doc_2 = op.ld_g_i32(docp - cutlass.Uint64((K - 2) * 4))
                        ok2 = doc_2 >= cutlass.Int32(0)
                    if ok2:
                        hp = xp - row_bytes * cutlass.Uint64(K - 2)
                        if cutlass.const_expr(use_v2):
                            x0_2, x1_2 = op.ld2_f32(hp, x_dt)
                        else:
                            x0_2 = op.ld1_f32(hp, x_dt)
                else:
                    if cutlass.const_expr(use_state_in):
                        sp2 = stp_base + cutlass.Uint64(t_start + cutlass.Uint32(1)) * st_row_bytes
                        if cutlass.const_expr(use_v2):
                            x0_2, x1_2 = op.ld2_f32(sp2, st_dt)
                        else:
                            x0_2 = op.ld1_f32(sp2, st_dt)

            # slot 3 (when K == 4): h = 1
            if cutlass.const_expr(K == 4):
                if t_start >= cutlass.Uint32(1):
                    ok3 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        doc_3 = op.ld_g_i32(docp - cutlass.Uint64(4))
                        ok3 = doc_3 >= cutlass.Int32(0)
                    if ok3:
                        hp = xp - row_bytes
                        if cutlass.const_expr(use_v2):
                            x0_3, x1_3 = op.ld2_f32(hp, x_dt)
                        else:
                            x0_3 = op.ld1_f32(hp, x_dt)
                else:
                    if cutlass.const_expr(use_state_in):
                        sp3 = stp_base + (st_row_bytes << cutlass.Uint64(1))
                        if cutlass.const_expr(use_v2):
                            x0_3, x1_3 = op.ld2_f32(sp3, st_dt)
                        else:
                            x0_3 = op.ld1_f32(sp3, st_dt)

            # Main shift-register loop over t in [t_start, t_end)
            t = t_start
            while t < t_end:
                x0_0 = x0_1
                if cutlass.const_expr(use_v2):
                    x1_0 = x1_1
                if cutlass.const_expr(use_doc):
                    doc_0 = doc_1
                if cutlass.const_expr(K >= 3):
                    x0_1 = x0_2
                    if cutlass.const_expr(use_v2):
                        x1_1 = x1_2
                    if cutlass.const_expr(use_doc):
                        doc_1 = doc_2
                if cutlass.const_expr(K == 4):
                    x0_2 = x0_3
                    if cutlass.const_expr(use_v2):
                        x1_2 = x1_3
                    if cutlass.const_expr(use_doc):
                        doc_2 = doc_3

                doc_cur = cutlass.Int32(0)
                valid_tok = cutlass.Boolean(True)
                if cutlass.const_expr(use_doc):
                    doc_cur = op.ld_g_i32(docp)
                    if cutlass.const_expr(K == 2):
                        doc_1 = doc_cur
                    elif cutlass.const_expr(K == 3):
                        doc_2 = doc_cur
                    else:
                        doc_3 = doc_cur
                    valid_tok = doc_cur >= cutlass.Int32(0)

                y0 = cutlass.Float32(0.0)
                y1 = cutlass.Float32(0.0)
                if valid_tok:
                    if cutlass.const_expr(use_v2):
                        nx0, nx1 = op.ld2_f32(xp, x_dt, nc=True)
                    else:
                        nx0 = op.ld1_f32(xp, x_dt, nc=True)
                        nx1 = cutlass.Float32(0.0)

                    if cutlass.const_expr(K == 2):
                        x0_1 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_1 = nx1
                    elif cutlass.const_expr(K == 3):
                        x0_2 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_2 = nx1
                    else:
                        x0_3 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_3 = nx1

                    # Lane 0 dot + optional SiLU
                    u0 = b0 if cutlass.const_expr(use_bias) else cutlass.Float32(0.0)
                    if cutlass.const_expr(use_doc):
                        p0 = doc_0 == doc_cur
                        xe = x0_0 if p0 else cutlass.Float32(0.0)
                        u0 = op.fma_rn_f32(w0_0, xe, u0)
                        if cutlass.const_expr(K == 2):
                            u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                        elif cutlass.const_expr(K == 3):
                            p1 = doc_1 == doc_cur
                            xe1 = x0_1 if p1 else cutlass.Float32(0.0)
                            u0 = op.fma_rn_f32(w0_1, xe1, u0)
                            u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                        else:
                            p1 = doc_1 == doc_cur
                            p2 = doc_2 == doc_cur
                            xe1 = x0_1 if p1 else cutlass.Float32(0.0)
                            xe2 = x0_2 if p2 else cutlass.Float32(0.0)
                            u0 = op.fma_rn_f32(w0_1, xe1, u0)
                            u0 = op.fma_rn_f32(w0_2, xe2, u0)
                            u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                    else:
                        u0 = op.fma_rn_f32(w0_0, x0_0, u0)
                        u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                        if cutlass.const_expr(K >= 3):
                            u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                        if cutlass.const_expr(K == 4):
                            u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                    y0 = op.conv_silu_f32(u0) if cutlass.const_expr(use_silu) else u0

                    # Lane 1 dot + optional SiLU (vec2)
                    if cutlass.const_expr(use_v2):
                        u1 = b1 if cutlass.const_expr(use_bias) else cutlass.Float32(0.0)
                        if cutlass.const_expr(use_doc):
                            p0 = doc_0 == doc_cur
                            xe = x1_0 if p0 else cutlass.Float32(0.0)
                            u1 = op.fma_rn_f32(w1_0, xe, u1)
                            if cutlass.const_expr(K == 2):
                                u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                            elif cutlass.const_expr(K == 3):
                                p1 = doc_1 == doc_cur
                                xe1 = x1_1 if p1 else cutlass.Float32(0.0)
                                u1 = op.fma_rn_f32(w1_1, xe1, u1)
                                u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                            else:
                                p1 = doc_1 == doc_cur
                                p2 = doc_2 == doc_cur
                                xe1 = x1_1 if p1 else cutlass.Float32(0.0)
                                xe2 = x1_2 if p2 else cutlass.Float32(0.0)
                                u1 = op.fma_rn_f32(w1_1, xe1, u1)
                                u1 = op.fma_rn_f32(w1_2, xe2, u1)
                                u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                        else:
                            u1 = op.fma_rn_f32(w1_0, x1_0, u1)
                            u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                            if cutlass.const_expr(K >= 3):
                                u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                            if cutlass.const_expr(K == 4):
                                u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                        y1 = op.conv_silu_f32(u1) if cutlass.const_expr(use_silu) else u1
                else:
                    if cutlass.const_expr(K == 2):
                        x0_1 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_1 = cutlass.Float32(0.0)
                    elif cutlass.const_expr(K == 3):
                        x0_2 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_2 = cutlass.Float32(0.0)
                    else:
                        x0_3 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_3 = cutlass.Float32(0.0)

                if cutlass.const_expr(use_v2):
                    op.st2_f32(outp, y0, y1, x_dt)
                else:
                    op.st1_f32(outp, y0, x_dt)

                xp = xp + row_bytes
                outp = outp + row_bytes
                if cutlass.const_expr(use_doc):
                    docp = docp + cutlass.Uint64(4)
                t = t + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        state_in_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_fwd_kernel(x_ptr, w_ptr, bias_ptr, doc_ptr, state_in_ptr, out_ptr, T, D, tile_t).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
            min_blocks_per_mp=min_ctas,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": use_bias,
        "bias_dtype": b_dt,
        "silu": use_silu,
        "has_doc_id": use_doc,
        "has_state_in": use_state_in,
        "state_in_dtype": st_dt,
        "vec2": use_v2,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 2. Causal Conv1D Fused Split-T Backward (dx + CTA-reduced partial dw/dbias)
# ---------------------------------------------------------------------------


def make_causal_conv1d_bwd_fused_kernel(
    *,
    kernel_size: int = 4,
    dtype: str = "bfloat16",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    vec2: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for fused Split-T ``dx`` + deterministic 4-warp SMEM partial ``dw``/``dbias``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    x_dt = str(dtype)
    w_dt = x_dt if weight_dtype is None else str(weight_dtype)
    b_dt = w_dt if bias_dtype is None else str(bias_dtype)
    use_bias = bool(has_bias)
    use_silu = bool(silu)
    eff_bias_load = use_bias and use_silu
    use_doc = bool(has_doc_id)
    use_v2 = bool(vec2)
    use_pdl = bool(pdl)

    x_sh = _elem_shift(x_dt)
    w_sh = _elem_shift(w_dt)
    w_eb = _elem_bytes(w_dt)
    b_sh = _elem_shift(b_dt)
    b_eb = _elem_bytes(b_dt)
    block_d = 64 if use_v2 else 32
    nslots = K + (1 if use_bias else 0)
    # 3-warp 2-phase SMEM reduction (Warps 1..3 write, Warp 0 adds directly from registers):
    # 5 slots * 96 floats * 4 B = 1920 B -> 8 CTAs/SM = 15,360 B <= 16 KB SMEM carveout (112 KB L1 cache!).
    smem_elems = nslots * 96
    # Keep 8 CTAs/SM (64 regs max) on hot non-doc bf16/fp16 paths; relax to 4 CTAs/SM on heavy vec2+doc/fp32 combos.
    min_ctas = 4 if (use_v2 and (use_doc or (K >= 3 and x_dt == "float32"))) else 8

    @cute.kernel
    def _conv1d_bwd_fused_kernel(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        dw_part_ptr: cutlass.Uint64,
        db_part_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
        split_t: cutlass.Uint32,
    ):
        db_i, st_i, b_i = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        db = cutlass.Uint32(db_i)
        st = cutlass.Uint32(st_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        s_red_ptr = arch.alloc_smem(cutlass.Float32, smem_elems, alignment=16)
        sbase = op.smem_ptr_u32(s_red_ptr)

        if cutlass.const_expr(use_v2):
            d = db * cutlass.Uint32(block_d) + (lane << cutlass.Uint32(1))
        else:
            d = db * cutlass.Uint32(block_d) + lane
        inb_d = d < D
        d64 = cutlass.Uint64(d)

        aw0_0 = cutlass.Float32(0.0)
        aw0_1 = cutlass.Float32(0.0)
        aw0_2 = cutlass.Float32(0.0)
        aw0_3 = cutlass.Float32(0.0)
        aw1_0 = cutlass.Float32(0.0)
        aw1_1 = cutlass.Float32(0.0)
        aw1_2 = cutlass.Float32(0.0)
        aw1_3 = cutlass.Float32(0.0)
        ab0 = cutlass.Float32(0.0)
        ab1 = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        st_w = (st << cutlass.Uint32(2)) + warp
        t_start = st_w * tile_t
        if inb_d and (t_start < T):
            t_end = t_start + tile_t
            if t_end > T:
                t_end = T
            t_loop_end = t_end + cutlass.Uint32(K - 1)
            if t_loop_end > T:
                t_loop_end = T
            t_emit_start = t_start + cutlass.Uint32(K - 1)

            D64 = cutlass.Uint64(D)
            row_bytes = D64 << cutlass.Uint64(x_sh)
            bt0 = cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t_start)
            elem_bytes = (bt0 * D64 + d64) << cutlass.Uint64(x_sh)
            xp = x_ptr + elem_bytes
            dyp = dy_ptr + elem_bytes
            dxp = dx_ptr + elem_bytes
            docp = cutlass.Uint64(0)
            if cutlass.const_expr(use_doc):
                docp = doc_ptr + (bt0 << cutlass.Uint64(2))

            # Load weights (and bias if needed for SiLU)
            wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
            w0_0 = op.ld1_f32(wp, w_dt, nc=True)
            w0_1 = op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt, nc=True)
            w0_2 = cutlass.Float32(0.0)
            w0_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(K >= 3):
                w0_2 = op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
            if cutlass.const_expr(K == 4):
                w0_3 = op.ld1_f32(wp + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

            w1_0 = cutlass.Float32(0.0)
            w1_1 = cutlass.Float32(0.0)
            w1_2 = cutlass.Float32(0.0)
            w1_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(use_v2):
                wp1 = wp + cutlass.Uint64(K * w_eb)
                w1_0 = op.ld1_f32(wp1, w_dt, nc=True)
                w1_1 = op.ld1_f32(wp1 + cutlass.Uint64(w_eb), w_dt, nc=True)
                if cutlass.const_expr(K >= 3):
                    w1_2 = op.ld1_f32(wp1 + cutlass.Uint64(2 * w_eb), w_dt, nc=True)
                if cutlass.const_expr(K == 4):
                    w1_3 = op.ld1_f32(wp1 + cutlass.Uint64(3 * w_eb), w_dt, nc=True)

            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            if cutlass.const_expr(eff_bias_load):
                bp = bias_ptr + (d64 << cutlass.Uint64(b_sh))
                b0 = op.ld1_f32(bp, b_dt, nc=True)
                if cutlass.const_expr(use_v2):
                    b1 = op.ld1_f32(bp + cutlass.Uint64(b_eb), b_dt, nc=True)

            # Shift registers: x window & dx accumulator window & optional doc window
            x0_0 = cutlass.Float32(0.0)
            x0_1 = cutlass.Float32(0.0)
            x0_2 = cutlass.Float32(0.0)
            x0_3 = cutlass.Float32(0.0)
            x1_0 = cutlass.Float32(0.0)
            x1_1 = cutlass.Float32(0.0)
            x1_2 = cutlass.Float32(0.0)
            x1_3 = cutlass.Float32(0.0)
            dx0_0 = cutlass.Float32(0.0)
            dx0_1 = cutlass.Float32(0.0)
            dx0_2 = cutlass.Float32(0.0)
            dx0_3 = cutlass.Float32(0.0)
            dx1_0 = cutlass.Float32(0.0)
            dx1_1 = cutlass.Float32(0.0)
            dx1_2 = cutlass.Float32(0.0)
            dx1_3 = cutlass.Float32(0.0)
            doc_0 = cutlass.Int32(-1)
            doc_1 = cutlass.Int32(-1)
            doc_2 = cutlass.Int32(-1)
            doc_3 = cutlass.Int32(-1)

            # Halo prologue: slots 1..K-1
            if t_start >= cutlass.Uint32(K - 1):
                ok1 = cutlass.Boolean(True)
                if cutlass.const_expr(use_doc):
                    doc_1 = op.ld_g_i32(docp - cutlass.Uint64((K - 1) * 4))
                    ok1 = doc_1 >= cutlass.Int32(0)
                if ok1:
                    hp = xp - row_bytes * cutlass.Uint64(K - 1)
                    if cutlass.const_expr(use_v2):
                        x0_1, x1_1 = op.ld2_f32(hp, x_dt)
                    else:
                        x0_1 = op.ld1_f32(hp, x_dt)

            if cutlass.const_expr(K >= 3):
                if t_start >= cutlass.Uint32(K - 2):
                    ok2 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        doc_2 = op.ld_g_i32(docp - cutlass.Uint64((K - 2) * 4))
                        ok2 = doc_2 >= cutlass.Int32(0)
                    if ok2:
                        hp = xp - row_bytes * cutlass.Uint64(K - 2)
                        if cutlass.const_expr(use_v2):
                            x0_2, x1_2 = op.ld2_f32(hp, x_dt)
                        else:
                            x0_2 = op.ld1_f32(hp, x_dt)

            if cutlass.const_expr(K == 4):
                if t_start >= cutlass.Uint32(1):
                    ok3 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        doc_3 = op.ld_g_i32(docp - cutlass.Uint64(4))
                        ok3 = doc_3 >= cutlass.Int32(0)
                    if ok3:
                        hp = xp - row_bytes
                        if cutlass.const_expr(use_v2):
                            x0_3, x1_3 = op.ld2_f32(hp, x_dt)
                        else:
                            x0_3 = op.ld1_f32(hp, x_dt)

            # Main loop over t in [t_start, t_loop_end)
            t = t_start
            while t < t_loop_end:
                x0_0 = x0_1
                dx0_0 = dx0_1
                if cutlass.const_expr(use_v2):
                    x1_0 = x1_1
                    dx1_0 = dx1_1
                if cutlass.const_expr(use_doc):
                    doc_0 = doc_1
                if cutlass.const_expr(K >= 3):
                    x0_1 = x0_2
                    dx0_1 = dx0_2
                    if cutlass.const_expr(use_v2):
                        x1_1 = x1_2
                        dx1_1 = dx1_2
                    if cutlass.const_expr(use_doc):
                        doc_1 = doc_2
                if cutlass.const_expr(K == 4):
                    x0_2 = x0_3
                    dx0_2 = dx0_3
                    if cutlass.const_expr(use_v2):
                        x1_2 = x1_3
                        dx1_2 = dx1_3
                    if cutlass.const_expr(use_doc):
                        doc_2 = doc_3

                if cutlass.const_expr(K == 2):
                    dx0_1 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_1 = cutlass.Float32(0.0)
                elif cutlass.const_expr(K == 3):
                    dx0_2 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_2 = cutlass.Float32(0.0)
                else:
                    dx0_3 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_3 = cutlass.Float32(0.0)

                doc_cur = cutlass.Int32(0)
                valid_tok = cutlass.Boolean(True)
                if cutlass.const_expr(use_doc):
                    doc_cur = op.ld_g_i32(docp)
                    if cutlass.const_expr(K == 2):
                        doc_1 = doc_cur
                    elif cutlass.const_expr(K == 3):
                        doc_2 = doc_cur
                    else:
                        doc_3 = doc_cur
                    valid_tok = doc_cur >= cutlass.Int32(0)

                if valid_tok:
                    if cutlass.const_expr(use_v2):
                        nx0, nx1 = op.ld2_f32(xp, x_dt, nc=True)
                        du0, du1 = op.ld2_f32(dyp, x_dt, nc=True)
                    else:
                        nx0 = op.ld1_f32(xp, x_dt, nc=True)
                        du0 = op.ld1_f32(dyp, x_dt, nc=True)
                        nx1 = cutlass.Float32(0.0)
                        du1 = cutlass.Float32(0.0)

                    if cutlass.const_expr(K == 2):
                        x0_1 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_1 = nx1
                    elif cutlass.const_expr(K == 3):
                        x0_2 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_2 = nx1
                    else:
                        x0_3 = nx0
                        if cutlass.const_expr(use_v2):
                            x1_3 = nx1

                    in_tile = t < t_end

                    # Compute tap predicates once
                    p0 = cutlass.Boolean(True)
                    p1 = cutlass.Boolean(True)
                    p2 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        p0 = doc_0 == doc_cur
                        if cutlass.const_expr(K >= 3):
                            p1 = doc_1 == doc_cur
                        if cutlass.const_expr(K == 4):
                            p2 = doc_2 == doc_cur

                    # Lane 0: optional dSiLU, dw/dbias accum (in_tile), dx window accum
                    if cutlass.const_expr(use_silu):
                        u0 = b0 if cutlass.const_expr(eff_bias_load) else cutlass.Float32(0.0)
                        if cutlass.const_expr(use_doc):
                            u0 = op.fma_rn_f32(w0_0, x0_0 if p0 else cutlass.Float32(0.0), u0)
                            if cutlass.const_expr(K == 2):
                                u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                            elif cutlass.const_expr(K == 3):
                                u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                            else:
                                u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_2, x0_2 if p2 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                        else:
                            u0 = op.fma_rn_f32(w0_0, x0_0, u0)
                            u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                            if cutlass.const_expr(K >= 3):
                                u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                            if cutlass.const_expr(K == 4):
                                u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                        du0 = du0 * op.dsilu_f32(u0)

                    if in_tile:
                        if cutlass.const_expr(use_doc):
                            if p0:
                                aw0_0 = op.fma_rn_f32(du0, x0_0, aw0_0)
                            if cutlass.const_expr(K == 2):
                                aw0_1 = op.fma_rn_f32(du0, x0_1, aw0_1)
                            elif cutlass.const_expr(K == 3):
                                if p1:
                                    aw0_1 = op.fma_rn_f32(du0, x0_1, aw0_1)
                                aw0_2 = op.fma_rn_f32(du0, x0_2, aw0_2)
                            else:
                                if p1:
                                    aw0_1 = op.fma_rn_f32(du0, x0_1, aw0_1)
                                if p2:
                                    aw0_2 = op.fma_rn_f32(du0, x0_2, aw0_2)
                                aw0_3 = op.fma_rn_f32(du0, x0_3, aw0_3)
                        else:
                            aw0_0 = op.fma_rn_f32(du0, x0_0, aw0_0)
                            aw0_1 = op.fma_rn_f32(du0, x0_1, aw0_1)
                            if cutlass.const_expr(K >= 3):
                                aw0_2 = op.fma_rn_f32(du0, x0_2, aw0_2)
                            if cutlass.const_expr(K == 4):
                                aw0_3 = op.fma_rn_f32(du0, x0_3, aw0_3)
                        if cutlass.const_expr(use_bias):
                            ab0 = ab0 + du0

                    if cutlass.const_expr(use_doc):
                        if p0:
                            dx0_0 = op.fma_rn_f32(du0, w0_0, dx0_0)
                        if cutlass.const_expr(K == 2):
                            dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                        elif cutlass.const_expr(K == 3):
                            if p1:
                                dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                            dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                        else:
                            if p1:
                                dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                            if p2:
                                dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                            dx0_3 = op.fma_rn_f32(du0, w0_3, dx0_3)
                    else:
                        dx0_0 = op.fma_rn_f32(du0, w0_0, dx0_0)
                        dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                        if cutlass.const_expr(K >= 3):
                            dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                        if cutlass.const_expr(K == 4):
                            dx0_3 = op.fma_rn_f32(du0, w0_3, dx0_3)

                    # Lane 1 (vec2)
                    if cutlass.const_expr(use_v2):
                        if cutlass.const_expr(use_silu):
                            u1 = b1 if cutlass.const_expr(eff_bias_load) else cutlass.Float32(0.0)
                            if cutlass.const_expr(use_doc):
                                u1 = op.fma_rn_f32(w1_0, x1_0 if p0 else cutlass.Float32(0.0), u1)
                                if cutlass.const_expr(K == 2):
                                    u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                                elif cutlass.const_expr(K == 3):
                                    u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                                else:
                                    u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_2, x1_2 if p2 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                            else:
                                u1 = op.fma_rn_f32(w1_0, x1_0, u1)
                                u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                                if cutlass.const_expr(K >= 3):
                                    u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                                if cutlass.const_expr(K == 4):
                                    u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                            du1 = du1 * op.dsilu_f32(u1)

                        if in_tile:
                            if cutlass.const_expr(use_doc):
                                if p0:
                                    aw1_0 = op.fma_rn_f32(du1, x1_0, aw1_0)
                                if cutlass.const_expr(K == 2):
                                    aw1_1 = op.fma_rn_f32(du1, x1_1, aw1_1)
                                elif cutlass.const_expr(K == 3):
                                    if p1:
                                        aw1_1 = op.fma_rn_f32(du1, x1_1, aw1_1)
                                    aw1_2 = op.fma_rn_f32(du1, x1_2, aw1_2)
                                else:
                                    if p1:
                                        aw1_1 = op.fma_rn_f32(du1, x1_1, aw1_1)
                                    if p2:
                                        aw1_2 = op.fma_rn_f32(du1, x1_2, aw1_2)
                                    aw1_3 = op.fma_rn_f32(du1, x1_3, aw1_3)
                            else:
                                aw1_0 = op.fma_rn_f32(du1, x1_0, aw1_0)
                                aw1_1 = op.fma_rn_f32(du1, x1_1, aw1_1)
                                if cutlass.const_expr(K >= 3):
                                    aw1_2 = op.fma_rn_f32(du1, x1_2, aw1_2)
                                if cutlass.const_expr(K == 4):
                                    aw1_3 = op.fma_rn_f32(du1, x1_3, aw1_3)
                            if cutlass.const_expr(use_bias):
                                ab1 = ab1 + du1

                        if cutlass.const_expr(use_doc):
                            if p0:
                                dx1_0 = op.fma_rn_f32(du1, w1_0, dx1_0)
                            if cutlass.const_expr(K == 2):
                                dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                            elif cutlass.const_expr(K == 3):
                                if p1:
                                    dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                                dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                            else:
                                if p1:
                                    dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                                if p2:
                                    dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                                dx1_3 = op.fma_rn_f32(du1, w1_3, dx1_3)
                        else:
                            dx1_0 = op.fma_rn_f32(du1, w1_0, dx1_0)
                            dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                            if cutlass.const_expr(K >= 3):
                                dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                            if cutlass.const_expr(K == 4):
                                dx1_3 = op.fma_rn_f32(du1, w1_3, dx1_3)
                else:
                    if cutlass.const_expr(K == 2):
                        x0_1 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_1 = cutlass.Float32(0.0)
                    elif cutlass.const_expr(K == 3):
                        x0_2 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_2 = cutlass.Float32(0.0)
                    else:
                        x0_3 = cutlass.Float32(0.0)
                        if cutlass.const_expr(use_v2):
                            x1_3 = cutlass.Float32(0.0)

                if t >= t_emit_start:
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_0, dx1_0, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_0, x_dt)
                    dxp = dxp + row_bytes

                xp = xp + row_bytes
                dyp = dyp + row_bytes
                if cutlass.const_expr(use_doc):
                    docp = docp + cutlass.Uint64(4)
                t = t + cutlass.Uint32(1)

            # Post-loop flush for remaining dx_win[1..K-1]
            t_start_i = cutlass.Int32(t_start)
            t_end_i = cutlass.Int32(t_end)
            t_le_i = cutlass.Int32(t_loop_end)

            te1 = t_le_i - cutlass.Int32(K - 1)
            if (te1 >= t_start_i) and (te1 < t_end_i):
                if cutlass.const_expr(use_v2):
                    op.st2_f32(dxp, dx0_1, dx1_1, x_dt)
                else:
                    op.st1_f32(dxp, dx0_1, x_dt)
                dxp = dxp + row_bytes

            if cutlass.const_expr(K >= 3):
                te2 = t_le_i - cutlass.Int32(K - 2)
                if (te2 >= t_start_i) and (te2 < t_end_i):
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_2, dx1_2, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_2, x_dt)
                    dxp = dxp + row_bytes

            if cutlass.const_expr(K == 4):
                te3 = t_le_i - cutlass.Int32(1)
                if (te3 >= t_start_i) and (te3 < t_end_i):
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_3, dx1_3, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_3, x_dt)

        # Deterministic CTA-local 3-warp 2-phase SMEM reduction (1920 B max, <= 16 KB across 8 CTAs/SM).
        # Warps 1..3 store into s_red[slot * 96 + (warp - 1) * 32 + lane]; Warp 0 accumulates in exact
        # deterministic order (((w0 + w1) + w2) + w3) directly from its registers.
        if warp != cutlass.Uint32(0):
            sptr = sbase + (((warp - cutlass.Uint32(1)) * cutlass.Uint32(32) + lane) << cutlass.Uint32(2))
            op.st_s_f32(sptr, aw0_0)
            op.st_s_f32(sptr + cutlass.Uint32(384), aw0_1)
            if cutlass.const_expr(K >= 3):
                op.st_s_f32(sptr + cutlass.Uint32(768), aw0_2)
            if cutlass.const_expr(K == 4):
                op.st_s_f32(sptr + cutlass.Uint32(1152), aw0_3)
            if cutlass.const_expr(use_bias):
                op.st_s_f32(sptr + cutlass.Uint32(K * 384), ab0)

        arch.sync_threads()

        r0_0 = aw0_0
        r0_1 = aw0_1
        r0_2 = aw0_2
        r0_3 = aw0_3
        rb0 = ab0
        rp = sbase + (lane << cutlass.Uint32(2))
        if (warp == cutlass.Uint32(0)) and inb_d:
            r0_0 = ((r0_0 + op.ld_s_f32(rp)) + op.ld_s_f32(rp + cutlass.Uint32(128))) + op.ld_s_f32(rp + cutlass.Uint32(256))
            r0_1 = ((r0_1 + op.ld_s_f32(rp + cutlass.Uint32(384))) + op.ld_s_f32(rp + cutlass.Uint32(512))) + op.ld_s_f32(rp + cutlass.Uint32(640))
            if cutlass.const_expr(K >= 3):
                r0_2 = ((r0_2 + op.ld_s_f32(rp + cutlass.Uint32(768))) + op.ld_s_f32(rp + cutlass.Uint32(896))) + op.ld_s_f32(rp + cutlass.Uint32(1024))
            if cutlass.const_expr(K == 4):
                r0_3 = ((r0_3 + op.ld_s_f32(rp + cutlass.Uint32(1152))) + op.ld_s_f32(rp + cutlass.Uint32(1280))) + op.ld_s_f32(rp + cutlass.Uint32(1408))
            if cutlass.const_expr(use_bias):
                bo = K * 384
                rb0 = ((rb0 + op.ld_s_f32(rp + cutlass.Uint32(bo))) + op.ld_s_f32(rp + cutlass.Uint32(bo + 128))) + op.ld_s_f32(rp + cutlass.Uint32(bo + 256))

        r1_0 = aw1_0
        r1_1 = aw1_1
        r1_2 = aw1_2
        r1_3 = aw1_3
        rb1 = ab1
        if cutlass.const_expr(use_v2):
            arch.sync_threads()
            if warp != cutlass.Uint32(0):
                sptr = sbase + (((warp - cutlass.Uint32(1)) * cutlass.Uint32(32) + lane) << cutlass.Uint32(2))
                op.st_s_f32(sptr, aw1_0)
                op.st_s_f32(sptr + cutlass.Uint32(384), aw1_1)
                if cutlass.const_expr(K >= 3):
                    op.st_s_f32(sptr + cutlass.Uint32(768), aw1_2)
                if cutlass.const_expr(K == 4):
                    op.st_s_f32(sptr + cutlass.Uint32(1152), aw1_3)
                if cutlass.const_expr(use_bias):
                    op.st_s_f32(sptr + cutlass.Uint32(K * 384), ab1)
            arch.sync_threads()
            if (warp == cutlass.Uint32(0)) and inb_d:
                r1_0 = ((r1_0 + op.ld_s_f32(rp)) + op.ld_s_f32(rp + cutlass.Uint32(128))) + op.ld_s_f32(rp + cutlass.Uint32(256))
                r1_1 = ((r1_1 + op.ld_s_f32(rp + cutlass.Uint32(384))) + op.ld_s_f32(rp + cutlass.Uint32(512))) + op.ld_s_f32(rp + cutlass.Uint32(640))
                if cutlass.const_expr(K >= 3):
                    r1_2 = ((r1_2 + op.ld_s_f32(rp + cutlass.Uint32(768))) + op.ld_s_f32(rp + cutlass.Uint32(896))) + op.ld_s_f32(rp + cutlass.Uint32(1024))
                if cutlass.const_expr(K == 4):
                    r1_3 = ((r1_3 + op.ld_s_f32(rp + cutlass.Uint32(1152))) + op.ld_s_f32(rp + cutlass.Uint32(1280))) + op.ld_s_f32(rp + cutlass.Uint32(1408))
                if cutlass.const_expr(use_bias):
                    bo = K * 384
                    rb1 = ((rb1 + op.ld_s_f32(rp + cutlass.Uint32(bo))) + op.ld_s_f32(rp + cutlass.Uint32(bo + 128))) + op.ld_s_f32(rp + cutlass.Uint32(bo + 256))

        if (warp == cutlass.Uint32(0)) and inb_d:
            pidx = b * split_t + st
            D64 = cutlass.Uint64(D)
            d_f32_bytes = D64 << cutlass.Uint64(2)
            dwp = dw_part_ptr + (((cutlass.Uint64(pidx) * cutlass.Uint64(K)) * D64 + d64) << cutlass.Uint64(2))

            if cutlass.const_expr(use_v2):
                op.st_g_v2_f32(dwp, r0_0, r1_0)
                op.st_g_v2_f32(dwp + d_f32_bytes, r0_1, r1_1)
                if cutlass.const_expr(K >= 3):
                    op.st_g_v2_f32(dwp + d_f32_bytes * cutlass.Uint64(2), r0_2, r1_2)
                if cutlass.const_expr(K == 4):
                    op.st_g_v2_f32(dwp + d_f32_bytes * cutlass.Uint64(3), r0_3, r1_3)
            else:
                op.st_g_f32(dwp, r0_0)
                op.st_g_f32(dwp + d_f32_bytes, r0_1)
                if cutlass.const_expr(K >= 3):
                    op.st_g_f32(dwp + d_f32_bytes * cutlass.Uint64(2), r0_2)
                if cutlass.const_expr(K == 4):
                    op.st_g_f32(dwp + d_f32_bytes * cutlass.Uint64(3), r0_3)

            if cutlass.const_expr(use_bias):
                dbp = db_part_ptr + ((cutlass.Uint64(pidx) * D64 + d64) << cutlass.Uint64(2))
                if cutlass.const_expr(use_v2):
                    op.st_g_v2_f32(dbp, rb0, rb1)
                else:
                    op.st_g_f32(dbp, rb0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        dw_part_ptr: cutlass.Uint64,
        db_part_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
        split_t: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_bwd_fused_kernel(
            dy_ptr,
            x_ptr,
            w_ptr,
            bias_ptr,
            doc_ptr,
            dx_ptr,
            dw_part_ptr,
            db_part_ptr,
            T,
            D,
            tile_t,
            split_t,
        ).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
            min_blocks_per_mp=min_ctas,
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
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(32),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": use_bias,
        "bias_dtype": b_dt,
        "silu": use_silu,
        "has_doc_id": use_doc,
        "vec2": use_v2,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 3. Causal Conv1D Stage-2 Deterministic Partial Reduction (dw & dbias)
# ---------------------------------------------------------------------------


def make_causal_conv1d_bwd_reduce_kernel(
    *,
    kernel_size: int = 4,
    has_bias: bool = False,
    dw_dtype: str = "float32",
    dbias_dtype: str = "float32",
    pdl: bool = True,
):
    """CuTe DSL factory for 256T 2x-MLP deterministic Stage-2 partial reducer."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    use_bias = bool(has_bias)
    dw_dt = str(dw_dtype)
    db_dt = str(dbias_dtype)
    use_pdl = bool(pdl)

    dw_sh = _elem_shift(dw_dt)
    db_sh = _elem_shift(db_dt)

    @cute.kernel
    def _conv1d_bwd_reduce_kernel(
        dw_part_ptr: cutlass.Uint64,
        db_part_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        dbias_ptr: cutlass.Uint64,
        P: cutlass.Uint32,
        D: cutlass.Uint32,
    ):
        db_i, ky_i, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        db = cutlass.Uint32(db_i)
        ky = cutlass.Uint32(ky_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        s_red_ptr = arch.alloc_smem(cutlass.Float32, 256, alignment=16)
        sbase = op.smem_ptr_u32(s_red_ptr)

        d = (db << cutlass.Uint32(5)) + lane
        inb = d < D
        d64 = cutlass.Uint64(d)
        D64 = cutlass.Uint64(D)

        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        is_bias = cutlass.Boolean(False)
        if cutlass.const_expr(use_bias):
            is_bias = ky == cutlass.Uint32(K)

        if inb and (warp < P):
            ptr = cutlass.Uint64(0)
            stride_b = cutlass.Uint64(0)
            if is_bias:
                ptr = db_part_ptr + ((cutlass.Uint64(warp) * D64 + d64) << cutlass.Uint64(2))
                stride_b = D64 * cutlass.Uint64(32)
            else:
                row0 = warp * cutlass.Uint32(K) + ky
                ptr = dw_part_ptr + ((cutlass.Uint64(row0) * D64 + d64) << cutlass.Uint64(2))
                stride_b = D64 * cutlass.Uint64(8 * K * 4)

            p = warp
            while p + cutlass.Uint32(8) < P:
                v0 = op.ld_g_f32(ptr)
                ptr2 = ptr + stride_b
                v1 = op.ld_g_f32(ptr2)
                acc0 = acc0 + v0
                acc1 = acc1 + v1
                ptr = ptr2 + stride_b
                p = p + cutlass.Uint32(16)
            if p < P:
                acc0 = acc0 + op.ld_g_f32(ptr)
            acc0 = acc0 + acc1

        op.st_s_f32(sbase + (tid << cutlass.Uint32(2)), acc0)
        arch.sync_threads()

        if (warp == cutlass.Uint32(0)) and inb:
            rp = sbase + (lane << cutlass.Uint32(2))
            total = op.ld_s_f32(rp)
            for wi in cutlass.range_constexpr(1, 8):
                total = total + op.ld_s_f32(rp + cutlass.Uint32(wi * 128))
            if is_bias:
                op.st1_f32(dbias_ptr + (d64 << cutlass.Uint64(db_sh)), total, db_dt)
            else:
                out_off = (d64 * cutlass.Uint64(K) + cutlass.Uint64(ky)) << cutlass.Uint64(dw_sh)
                op.st1_f32(dw_ptr + out_off, total, dw_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dw_part_ptr: cutlass.Uint64,
        db_part_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        dbias_ptr: cutlass.Uint64,
        P: cutlass.Uint32,
        D: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_bwd_reduce_kernel(dw_part_ptr, db_part_ptr, dw_ptr, dbias_ptr, P, D).launch(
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
        cutlass.Uint32(8),
        cutlass.Uint32(64),
        cutlass.Int32(2),
        cutlass.Int32(K + (1 if use_bias else 0)),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "kernel_size": K,
        "has_bias": use_bias,
        "dw_dtype": dw_dt,
        "dbias_dtype": db_dt,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 4. Causal Conv1D Legacy Zero-Scratch Backward dx (128T, 0 B SMEM)
# ---------------------------------------------------------------------------


def make_causal_conv1d_bwd_dx_kernel(
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    vec2: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for zero-scratch coalesced tiled shift-register ``dx`` backward kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    x_dt = str(dtype)
    w_dt = x_dt if weight_dtype is None else str(weight_dtype)
    b_dt = w_dt if bias_dtype is None else str(bias_dtype)
    use_silu = bool(silu)
    eff_bias = bool(has_bias) and use_silu
    use_doc = bool(has_doc_id)
    use_v2 = bool(vec2)
    use_pdl = bool(pdl)

    x_sh = _elem_shift(x_dt)
    w_sh = _elem_shift(w_dt)
    w_eb = _elem_bytes(w_dt)
    b_sh = _elem_shift(b_dt)
    b_eb = _elem_bytes(b_dt)
    block_d = 64 if use_v2 else 32
    min_ctas = 4 if (use_v2 and use_doc) else 8

    @cute.kernel
    def _conv1d_bwd_dx_kernel(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
    ):
        db_i, st_i, b_i = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        db = cutlass.Uint32(db_i)
        st = cutlass.Uint32(st_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        if cutlass.const_expr(use_v2):
            d = db * cutlass.Uint32(block_d) + (lane << cutlass.Uint32(1))
        else:
            d = db * cutlass.Uint32(block_d) + lane
        st_w = (st << cutlass.Uint32(2)) + warp
        t_start = st_w * tile_t
        inb = (d < D) and (t_start < T)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            t_end = t_start + tile_t
            if t_end > T:
                t_end = T
            t_loop_end = t_end + cutlass.Uint32(K - 1)
            if t_loop_end > T:
                t_loop_end = T
            t_emit_start = t_start + cutlass.Uint32(K - 1)

            d64 = cutlass.Uint64(d)
            D64 = cutlass.Uint64(D)
            row_bytes = D64 << cutlass.Uint64(x_sh)
            bt0 = cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(t_start)
            elem_bytes = (bt0 * D64 + d64) << cutlass.Uint64(x_sh)
            xp = x_ptr + elem_bytes
            dyp = dy_ptr + elem_bytes
            dxp = dx_ptr + elem_bytes
            docp = cutlass.Uint64(0)
            if cutlass.const_expr(use_doc):
                docp = doc_ptr + (bt0 << cutlass.Uint64(2))

            wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
            w0_0 = op.ld1_f32(wp, w_dt)
            w0_1 = op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt)
            w0_2 = cutlass.Float32(0.0)
            w0_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(K >= 3):
                w0_2 = op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt)
            if cutlass.const_expr(K == 4):
                w0_3 = op.ld1_f32(wp + cutlass.Uint64(3 * w_eb), w_dt)

            w1_0 = cutlass.Float32(0.0)
            w1_1 = cutlass.Float32(0.0)
            w1_2 = cutlass.Float32(0.0)
            w1_3 = cutlass.Float32(0.0)
            if cutlass.const_expr(use_v2):
                wp1 = wp + cutlass.Uint64(K * w_eb)
                w1_0 = op.ld1_f32(wp1, w_dt)
                w1_1 = op.ld1_f32(wp1 + cutlass.Uint64(w_eb), w_dt)
                if cutlass.const_expr(K >= 3):
                    w1_2 = op.ld1_f32(wp1 + cutlass.Uint64(2 * w_eb), w_dt)
                if cutlass.const_expr(K == 4):
                    w1_3 = op.ld1_f32(wp1 + cutlass.Uint64(3 * w_eb), w_dt)

            b0 = cutlass.Float32(0.0)
            b1 = cutlass.Float32(0.0)
            if cutlass.const_expr(eff_bias):
                bp = bias_ptr + (d64 << cutlass.Uint64(b_sh))
                b0 = op.ld1_f32(bp, b_dt)
                if cutlass.const_expr(use_v2):
                    b1 = op.ld1_f32(bp + cutlass.Uint64(b_eb), b_dt)

            x0_0 = cutlass.Float32(0.0)
            x0_1 = cutlass.Float32(0.0)
            x0_2 = cutlass.Float32(0.0)
            x0_3 = cutlass.Float32(0.0)
            x1_0 = cutlass.Float32(0.0)
            x1_1 = cutlass.Float32(0.0)
            x1_2 = cutlass.Float32(0.0)
            x1_3 = cutlass.Float32(0.0)
            dx0_0 = cutlass.Float32(0.0)
            dx0_1 = cutlass.Float32(0.0)
            dx0_2 = cutlass.Float32(0.0)
            dx0_3 = cutlass.Float32(0.0)
            dx1_0 = cutlass.Float32(0.0)
            dx1_1 = cutlass.Float32(0.0)
            dx1_2 = cutlass.Float32(0.0)
            dx1_3 = cutlass.Float32(0.0)
            doc_0 = cutlass.Int32(-1)
            doc_1 = cutlass.Int32(-1)
            doc_2 = cutlass.Int32(-1)
            doc_3 = cutlass.Int32(-1)

            if cutlass.const_expr(use_silu or use_doc):
                if t_start >= cutlass.Uint32(K - 1):
                    ok1 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        doc_1 = op.ld_g_i32(docp - cutlass.Uint64((K - 1) * 4))
                        ok1 = doc_1 >= cutlass.Int32(0)
                    if ok1 and cutlass.const_expr(use_silu):
                        hp = xp - row_bytes * cutlass.Uint64(K - 1)
                        if cutlass.const_expr(use_v2):
                            x0_1, x1_1 = op.ld2_f32(hp, x_dt)
                        else:
                            x0_1 = op.ld1_f32(hp, x_dt)

                if cutlass.const_expr(K >= 3):
                    if t_start >= cutlass.Uint32(K - 2):
                        ok2 = cutlass.Boolean(True)
                        if cutlass.const_expr(use_doc):
                            doc_2 = op.ld_g_i32(docp - cutlass.Uint64((K - 2) * 4))
                            ok2 = doc_2 >= cutlass.Int32(0)
                        if ok2 and cutlass.const_expr(use_silu):
                            hp = xp - row_bytes * cutlass.Uint64(K - 2)
                            if cutlass.const_expr(use_v2):
                                x0_2, x1_2 = op.ld2_f32(hp, x_dt)
                            else:
                                x0_2 = op.ld1_f32(hp, x_dt)

                if cutlass.const_expr(K == 4):
                    if t_start >= cutlass.Uint32(1):
                        ok3 = cutlass.Boolean(True)
                        if cutlass.const_expr(use_doc):
                            doc_3 = op.ld_g_i32(docp - cutlass.Uint64(4))
                            ok3 = doc_3 >= cutlass.Int32(0)
                        if ok3 and cutlass.const_expr(use_silu):
                            hp = xp - row_bytes
                            if cutlass.const_expr(use_v2):
                                x0_3, x1_3 = op.ld2_f32(hp, x_dt)
                            else:
                                x0_3 = op.ld1_f32(hp, x_dt)

            t = t_start
            while t < t_loop_end:
                dx0_0 = dx0_1
                if cutlass.const_expr(use_silu):
                    x0_0 = x0_1
                if cutlass.const_expr(use_v2):
                    dx1_0 = dx1_1
                    if cutlass.const_expr(use_silu):
                        x1_0 = x1_1
                if cutlass.const_expr(use_doc):
                    doc_0 = doc_1

                if cutlass.const_expr(K >= 3):
                    dx0_1 = dx0_2
                    if cutlass.const_expr(use_silu):
                        x0_1 = x0_2
                    if cutlass.const_expr(use_v2):
                        dx1_1 = dx1_2
                        if cutlass.const_expr(use_silu):
                            x1_1 = x1_2
                    if cutlass.const_expr(use_doc):
                        doc_1 = doc_2
                if cutlass.const_expr(K == 4):
                    dx0_2 = dx0_3
                    if cutlass.const_expr(use_silu):
                        x0_2 = x0_3
                    if cutlass.const_expr(use_v2):
                        dx1_2 = dx1_3
                        if cutlass.const_expr(use_silu):
                            x1_2 = x1_3
                    if cutlass.const_expr(use_doc):
                        doc_2 = doc_3

                if cutlass.const_expr(K == 2):
                    dx0_1 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_1 = cutlass.Float32(0.0)
                elif cutlass.const_expr(K == 3):
                    dx0_2 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_2 = cutlass.Float32(0.0)
                else:
                    dx0_3 = cutlass.Float32(0.0)
                    if cutlass.const_expr(use_v2):
                        dx1_3 = cutlass.Float32(0.0)

                doc_cur = cutlass.Int32(0)
                valid_tok = cutlass.Boolean(True)
                if cutlass.const_expr(use_doc):
                    doc_cur = op.ld_g_i32(docp)
                    if cutlass.const_expr(K == 2):
                        doc_1 = doc_cur
                    elif cutlass.const_expr(K == 3):
                        doc_2 = doc_cur
                    else:
                        doc_3 = doc_cur
                    valid_tok = doc_cur >= cutlass.Int32(0)

                if valid_tok:
                    if cutlass.const_expr(use_silu):
                        if cutlass.const_expr(use_v2):
                            nx0, nx1 = op.ld2_f32(xp, x_dt)
                        else:
                            nx0 = op.ld1_f32(xp, x_dt)
                            nx1 = cutlass.Float32(0.0)
                        if cutlass.const_expr(K == 2):
                            x0_1 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_1 = nx1
                        elif cutlass.const_expr(K == 3):
                            x0_2 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_2 = nx1
                        else:
                            x0_3 = nx0
                            if cutlass.const_expr(use_v2):
                                x1_3 = nx1

                    if cutlass.const_expr(use_v2):
                        du0, du1 = op.ld2_f32(dyp, x_dt)
                    else:
                        du0 = op.ld1_f32(dyp, x_dt)
                        du1 = cutlass.Float32(0.0)

                    p0 = cutlass.Boolean(True)
                    p1 = cutlass.Boolean(True)
                    p2 = cutlass.Boolean(True)
                    if cutlass.const_expr(use_doc):
                        p0 = doc_0 == doc_cur
                        if cutlass.const_expr(K >= 3):
                            p1 = doc_1 == doc_cur
                        if cutlass.const_expr(K == 4):
                            p2 = doc_2 == doc_cur

                    if cutlass.const_expr(use_silu):
                        u0 = b0 if cutlass.const_expr(eff_bias) else cutlass.Float32(0.0)
                        if cutlass.const_expr(use_doc):
                            u0 = op.fma_rn_f32(w0_0, x0_0 if p0 else cutlass.Float32(0.0), u0)
                            if cutlass.const_expr(K == 2):
                                u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                            elif cutlass.const_expr(K == 3):
                                u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                            else:
                                u0 = op.fma_rn_f32(w0_1, x0_1 if p1 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_2, x0_2 if p2 else cutlass.Float32(0.0), u0)
                                u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                        else:
                            u0 = op.fma_rn_f32(w0_0, x0_0, u0)
                            u0 = op.fma_rn_f32(w0_1, x0_1, u0)
                            if cutlass.const_expr(K >= 3):
                                u0 = op.fma_rn_f32(w0_2, x0_2, u0)
                            if cutlass.const_expr(K == 4):
                                u0 = op.fma_rn_f32(w0_3, x0_3, u0)
                        du0 = du0 * op.dsilu_f32(u0)

                    if cutlass.const_expr(use_doc):
                        if p0:
                            dx0_0 = op.fma_rn_f32(du0, w0_0, dx0_0)
                        if cutlass.const_expr(K == 2):
                            dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                        elif cutlass.const_expr(K == 3):
                            if p1:
                                dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                            dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                        else:
                            if p1:
                                dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                            if p2:
                                dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                            dx0_3 = op.fma_rn_f32(du0, w0_3, dx0_3)
                    else:
                        dx0_0 = op.fma_rn_f32(du0, w0_0, dx0_0)
                        dx0_1 = op.fma_rn_f32(du0, w0_1, dx0_1)
                        if cutlass.const_expr(K >= 3):
                            dx0_2 = op.fma_rn_f32(du0, w0_2, dx0_2)
                        if cutlass.const_expr(K == 4):
                            dx0_3 = op.fma_rn_f32(du0, w0_3, dx0_3)

                    if cutlass.const_expr(use_v2):
                        if cutlass.const_expr(use_silu):
                            u1 = b1 if cutlass.const_expr(eff_bias) else cutlass.Float32(0.0)
                            if cutlass.const_expr(use_doc):
                                u1 = op.fma_rn_f32(w1_0, x1_0 if p0 else cutlass.Float32(0.0), u1)
                                if cutlass.const_expr(K == 2):
                                    u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                                elif cutlass.const_expr(K == 3):
                                    u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                                else:
                                    u1 = op.fma_rn_f32(w1_1, x1_1 if p1 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_2, x1_2 if p2 else cutlass.Float32(0.0), u1)
                                    u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                            else:
                                u1 = op.fma_rn_f32(w1_0, x1_0, u1)
                                u1 = op.fma_rn_f32(w1_1, x1_1, u1)
                                if cutlass.const_expr(K >= 3):
                                    u1 = op.fma_rn_f32(w1_2, x1_2, u1)
                                if cutlass.const_expr(K == 4):
                                    u1 = op.fma_rn_f32(w1_3, x1_3, u1)
                            du1 = du1 * op.dsilu_f32(u1)

                        if cutlass.const_expr(use_doc):
                            if p0:
                                dx1_0 = op.fma_rn_f32(du1, w1_0, dx1_0)
                            if cutlass.const_expr(K == 2):
                                dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                            elif cutlass.const_expr(K == 3):
                                if p1:
                                    dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                                dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                            else:
                                if p1:
                                    dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                                if p2:
                                    dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                                dx1_3 = op.fma_rn_f32(du1, w1_3, dx1_3)
                        else:
                            dx1_0 = op.fma_rn_f32(du1, w1_0, dx1_0)
                            dx1_1 = op.fma_rn_f32(du1, w1_1, dx1_1)
                            if cutlass.const_expr(K >= 3):
                                dx1_2 = op.fma_rn_f32(du1, w1_2, dx1_2)
                            if cutlass.const_expr(K == 4):
                                dx1_3 = op.fma_rn_f32(du1, w1_3, dx1_3)
                else:
                    if cutlass.const_expr(use_silu):
                        if cutlass.const_expr(K == 2):
                            x0_1 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_1 = cutlass.Float32(0.0)
                        elif cutlass.const_expr(K == 3):
                            x0_2 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_2 = cutlass.Float32(0.0)
                        else:
                            x0_3 = cutlass.Float32(0.0)
                            if cutlass.const_expr(use_v2):
                                x1_3 = cutlass.Float32(0.0)

                if t >= t_emit_start:
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_0, dx1_0, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_0, x_dt)
                    dxp = dxp + row_bytes

                if cutlass.const_expr(use_silu):
                    xp = xp + row_bytes
                dyp = dyp + row_bytes
                if cutlass.const_expr(use_doc):
                    docp = docp + cutlass.Uint64(4)
                t = t + cutlass.Uint32(1)

            t_start_i = cutlass.Int32(t_start)
            t_end_i = cutlass.Int32(t_end)
            t_le_i = cutlass.Int32(t_loop_end)

            te1 = t_le_i - cutlass.Int32(K - 1)
            if (te1 >= t_start_i) and (te1 < t_end_i):
                if cutlass.const_expr(use_v2):
                    op.st2_f32(dxp, dx0_1, dx1_1, x_dt)
                else:
                    op.st1_f32(dxp, dx0_1, x_dt)
                dxp = dxp + row_bytes

            if cutlass.const_expr(K >= 3):
                te2 = t_le_i - cutlass.Int32(K - 2)
                if (te2 >= t_start_i) and (te2 < t_end_i):
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_2, dx1_2, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_2, x_dt)
                    dxp = dxp + row_bytes

            if cutlass.const_expr(K == 4):
                te3 = t_le_i - cutlass.Int32(1)
                if (te3 >= t_start_i) and (te3 < t_end_i):
                    if cutlass.const_expr(use_v2):
                        op.st2_f32(dxp, dx0_3, dx1_3, x_dt)
                    else:
                        op.st1_f32(dxp, dx0_3, x_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dx_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        tile_t: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_bwd_dx_kernel(dy_ptr, x_ptr, w_ptr, bias_ptr, doc_ptr, dx_ptr, T, D, tile_t).launch(
            grid=(grid_x, grid_y, grid_z),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
            min_blocks_per_mp=min_ctas,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": bool(has_bias),
        "bias_dtype": b_dt,
        "silu": use_silu,
        "has_doc_id": use_doc,
        "vec2": use_v2,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 5. Causal Conv1D Legacy Zero-Scratch Backward dw & dbias (512T: 32 slices x 16 ch)
# ---------------------------------------------------------------------------


def make_causal_conv1d_bwd_dw_kernel(
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_doc_id: bool = False,
    dw_dtype: str = "float32",
    dbias_dtype: str = "float32",
    pdl: bool = True,
):
    """CuTe DSL factory for zero-scratch 512T deterministic ``dw`` & ``dbias`` backward kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    x_dt = str(dtype)
    w_dt = x_dt if weight_dtype is None else str(weight_dtype)
    b_dt = w_dt if bias_dtype is None else str(bias_dtype)
    dw_dt = str(dw_dtype)
    db_dt = str(dbias_dtype)
    use_bias = bool(has_bias)
    use_silu = bool(silu)
    use_doc = bool(has_doc_id)
    use_pdl = bool(pdl)

    x_sh = _elem_shift(x_dt)
    w_sh = _elem_shift(w_dt)
    w_eb = _elem_bytes(w_dt)
    b_sh = _elem_shift(b_dt)
    dw_sh = _elem_shift(dw_dt)
    dw_eb = _elem_bytes(dw_dt)
    db_sh = _elem_shift(db_dt)

    @cute.kernel
    def _conv1d_bwd_dw_kernel(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        dbias_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        slices: cutlass.Uint32,
        tile_t: cutlass.Uint32,
    ):
        db_i, _, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        db = cutlass.Uint32(db_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(15)

        s_red_ptr = arch.alloc_smem(cutlass.Float32, 512, alignment=16)
        sbase = op.smem_ptr_u32(s_red_ptr)

        d = (db << cutlass.Uint32(4)) + lane
        inb = d < D
        d64 = cutlass.Uint64(d)

        aw_0 = cutlass.Float32(0.0)
        aw_1 = cutlass.Float32(0.0)
        aw_2 = cutlass.Float32(0.0)
        aw_3 = cutlass.Float32(0.0)
        ab = cutlass.Float32(0.0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            D64 = cutlass.Uint64(D)
            row_bytes = D64 << cutlass.Uint64(x_sh)

            w_0 = cutlass.Float32(0.0)
            w_1 = cutlass.Float32(0.0)
            w_2 = cutlass.Float32(0.0)
            w_3 = cutlass.Float32(0.0)
            f_bias = cutlass.Float32(0.0)
            if cutlass.const_expr(use_silu):
                wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
                w_0 = op.ld1_f32(wp, w_dt)
                w_1 = op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt)
                if cutlass.const_expr(K >= 3):
                    w_2 = op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt)
                if cutlass.const_expr(K == 4):
                    w_3 = op.ld1_f32(wp + cutlass.Uint64(3 * w_eb), w_dt)
                if cutlass.const_expr(use_bias):
                    f_bias = op.ld1_f32(bias_ptr + (d64 << cutlass.Uint64(b_sh)), b_dt)

            s_idx = tid >> cutlass.Uint32(4)
            b_idx = cutlass.Uint32(0)
            while s_idx >= slices:
                s_idx = s_idx - slices
                b_idx = b_idx + cutlass.Uint32(1)

            while b_idx < B:
                t_start = s_idx * tile_t
                if t_start < T:
                    t_end = t_start + tile_t
                    if t_end > T:
                        t_end = T

                    bt0 = cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_start)
                    elem_b = (bt0 * D64 + d64) << cutlass.Uint64(x_sh)
                    xp = x_ptr + elem_b
                    dyp = dy_ptr + elem_b
                    docp = cutlass.Uint64(0)
                    if cutlass.const_expr(use_doc):
                        docp = doc_ptr + (bt0 << cutlass.Uint64(2))

                    x_0 = cutlass.Float32(0.0)
                    x_1 = cutlass.Float32(0.0)
                    x_2 = cutlass.Float32(0.0)
                    x_3 = cutlass.Float32(0.0)
                    doc_0 = cutlass.Int32(-1)
                    doc_1 = cutlass.Int32(-1)
                    doc_2 = cutlass.Int32(-1)
                    doc_3 = cutlass.Int32(-1)

                    if t_start >= cutlass.Uint32(K - 1):
                        ok1 = cutlass.Boolean(True)
                        if cutlass.const_expr(use_doc):
                            doc_1 = op.ld_g_i32(docp - cutlass.Uint64((K - 1) * 4))
                            ok1 = doc_1 >= cutlass.Int32(0)
                        if ok1:
                            x_1 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(K - 1), x_dt)

                    if cutlass.const_expr(K >= 3):
                        if t_start >= cutlass.Uint32(K - 2):
                            ok2 = cutlass.Boolean(True)
                            if cutlass.const_expr(use_doc):
                                doc_2 = op.ld_g_i32(docp - cutlass.Uint64((K - 2) * 4))
                                ok2 = doc_2 >= cutlass.Int32(0)
                            if ok2:
                                x_2 = op.ld1_f32(xp - row_bytes * cutlass.Uint64(K - 2), x_dt)

                    if cutlass.const_expr(K == 4):
                        if t_start >= cutlass.Uint32(1):
                            ok3 = cutlass.Boolean(True)
                            if cutlass.const_expr(use_doc):
                                doc_3 = op.ld_g_i32(docp - cutlass.Uint64(4))
                                ok3 = doc_3 >= cutlass.Int32(0)
                            if ok3:
                                x_3 = op.ld1_f32(xp - row_bytes, x_dt)

                    t = t_start
                    while t < t_end:
                        x_0 = x_1
                        if cutlass.const_expr(use_doc):
                            doc_0 = doc_1
                        if cutlass.const_expr(K >= 3):
                            x_1 = x_2
                            if cutlass.const_expr(use_doc):
                                doc_1 = doc_2
                        if cutlass.const_expr(K == 4):
                            x_2 = x_3
                            if cutlass.const_expr(use_doc):
                                doc_2 = doc_3

                        doc_cur = cutlass.Int32(0)
                        valid_tok = cutlass.Boolean(True)
                        if cutlass.const_expr(use_doc):
                            doc_cur = op.ld_g_i32(docp)
                            if cutlass.const_expr(K == 2):
                                doc_1 = doc_cur
                            elif cutlass.const_expr(K == 3):
                                doc_2 = doc_cur
                            else:
                                doc_3 = doc_cur
                            valid_tok = doc_cur >= cutlass.Int32(0)

                        if valid_tok:
                            nx = op.ld1_f32(xp, x_dt)
                            du = op.ld1_f32(dyp, x_dt)
                            if cutlass.const_expr(K == 2):
                                x_1 = nx
                            elif cutlass.const_expr(K == 3):
                                x_2 = nx
                            else:
                                x_3 = nx

                            p0 = cutlass.Boolean(True)
                            p1 = cutlass.Boolean(True)
                            p2 = cutlass.Boolean(True)
                            if cutlass.const_expr(use_doc):
                                p0 = doc_0 == doc_cur
                                if cutlass.const_expr(K >= 3):
                                    p1 = doc_1 == doc_cur
                                if cutlass.const_expr(K == 4):
                                    p2 = doc_2 == doc_cur

                            if cutlass.const_expr(use_silu):
                                u = f_bias
                                if cutlass.const_expr(use_doc):
                                    u = op.fma_rn_f32(w_0, x_0 if p0 else cutlass.Float32(0.0), u)
                                    if cutlass.const_expr(K == 2):
                                        u = op.fma_rn_f32(w_1, x_1, u)
                                    elif cutlass.const_expr(K == 3):
                                        u = op.fma_rn_f32(w_1, x_1 if p1 else cutlass.Float32(0.0), u)
                                        u = op.fma_rn_f32(w_2, x_2, u)
                                    else:
                                        u = op.fma_rn_f32(w_1, x_1 if p1 else cutlass.Float32(0.0), u)
                                        u = op.fma_rn_f32(w_2, x_2 if p2 else cutlass.Float32(0.0), u)
                                        u = op.fma_rn_f32(w_3, x_3, u)
                                else:
                                    u = op.fma_rn_f32(w_0, x_0, u)
                                    u = op.fma_rn_f32(w_1, x_1, u)
                                    if cutlass.const_expr(K >= 3):
                                        u = op.fma_rn_f32(w_2, x_2, u)
                                    if cutlass.const_expr(K == 4):
                                        u = op.fma_rn_f32(w_3, x_3, u)
                                du = du * op.dsilu_f32(u)

                            if cutlass.const_expr(use_doc):
                                if p0:
                                    aw_0 = op.fma_rn_f32(du, x_0, aw_0)
                                if cutlass.const_expr(K == 2):
                                    aw_1 = op.fma_rn_f32(du, x_1, aw_1)
                                elif cutlass.const_expr(K == 3):
                                    if p1:
                                        aw_1 = op.fma_rn_f32(du, x_1, aw_1)
                                    aw_2 = op.fma_rn_f32(du, x_2, aw_2)
                                else:
                                    if p1:
                                        aw_1 = op.fma_rn_f32(du, x_1, aw_1)
                                    if p2:
                                        aw_2 = op.fma_rn_f32(du, x_2, aw_2)
                                    aw_3 = op.fma_rn_f32(du, x_3, aw_3)
                            else:
                                aw_0 = op.fma_rn_f32(du, x_0, aw_0)
                                aw_1 = op.fma_rn_f32(du, x_1, aw_1)
                                if cutlass.const_expr(K >= 3):
                                    aw_2 = op.fma_rn_f32(du, x_2, aw_2)
                                if cutlass.const_expr(K == 4):
                                    aw_3 = op.fma_rn_f32(du, x_3, aw_3)
                            if cutlass.const_expr(use_bias):
                                ab = ab + du
                        else:
                            if cutlass.const_expr(K == 2):
                                x_1 = cutlass.Float32(0.0)
                            elif cutlass.const_expr(K == 3):
                                x_2 = cutlass.Float32(0.0)
                            else:
                                x_3 = cutlass.Float32(0.0)

                        xp = xp + row_bytes
                        dyp = dyp + row_bytes
                        if cutlass.const_expr(use_doc):
                            docp = docp + cutlass.Uint64(4)
                        t = t + cutlass.Uint32(1)

                s_idx = s_idx + cutlass.Uint32(32)
                while s_idx >= slices:
                    s_idx = s_idx - slices
                    b_idx = b_idx + cutlass.Uint32(1)

        # Deterministic 32-slice SMEM reduction (ALL 512 threads hit sync_threads)
        is_sl0 = tid < cutlass.Uint32(16)
        sptr = sbase + (tid << cutlass.Uint32(2))
        rp_lane = sbase + (lane << cutlass.Uint32(2))

        def _red32(val):
            op.st_s_f32(sptr, val)
            arch.sync_threads()
            out_v = val
            if is_sl0:
                acc = op.ld_s_f32(rp_lane)
                si = cutlass.Uint32(1)
                while si < cutlass.Uint32(32):
                    acc = acc + op.ld_s_f32(rp_lane + (si << cutlass.Uint32(6)))
                    si = si + cutlass.Uint32(1)
                out_v = acc
            arch.sync_threads()
            return out_v

        r_0 = _red32(aw_0)
        r_1 = _red32(aw_1)
        r_2 = _red32(aw_2) if cutlass.const_expr(K >= 3) else cutlass.Float32(0.0)
        r_3 = _red32(aw_3) if cutlass.const_expr(K == 4) else cutlass.Float32(0.0)
        r_b = _red32(ab) if cutlass.const_expr(use_bias) else cutlass.Float32(0.0)

        if is_sl0 and inb:
            dwp = dw_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(dw_sh))
            op.st1_f32(dwp, r_0, dw_dt)
            op.st1_f32(dwp + cutlass.Uint64(dw_eb), r_1, dw_dt)
            if cutlass.const_expr(K >= 3):
                op.st1_f32(dwp + cutlass.Uint64(2 * dw_eb), r_2, dw_dt)
            if cutlass.const_expr(K == 4):
                op.st1_f32(dwp + cutlass.Uint64(3 * dw_eb), r_3, dw_dt)
            if cutlass.const_expr(use_bias):
                op.st1_f32(dbias_ptr + (d64 << cutlass.Uint64(db_sh)), r_b, db_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        dy_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        dw_ptr: cutlass.Uint64,
        dbias_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        slices: cutlass.Uint32,
        tile_t: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_bwd_dw_kernel(
            dy_ptr, x_ptr, w_ptr, bias_ptr, doc_ptr, dw_ptr, dbias_ptr, B, T, D, slices, tile_t
        ).launch(
            grid=(grid_x, 1, 1),
            block=(512, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
            min_blocks_per_mp=2,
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
        cutlass.Uint32(64),
        cutlass.Uint32(16),
        cutlass.Uint32(4),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "kernel_size": K,
        "dtype": x_dt,
        "weight_dtype": w_dt,
        "has_bias": use_bias,
        "bias_dtype": b_dt,
        "silu": use_silu,
        "has_doc_id": use_doc,
        "dw_dtype": dw_dt,
        "dbias_dtype": db_dt,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 6. Causal Conv1D O(1) Recurrent Decode Step (256T, 0 B SMEM, 0 barriers)
# ---------------------------------------------------------------------------


def make_causal_conv1d_step_kernel(
    *,
    kernel_size: int = 4,
    dtype: str = "float32",
    state_dtype: str | None = None,
    weight_dtype: str | None = None,
    has_bias: bool = False,
    bias_dtype: str | None = None,
    silu: bool = True,
    has_reset: bool = False,
    commit_state: bool = True,
    has_slot_ids: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for O(1) single-token recurrent decode step (bit-identical to fwd)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    x_dt = str(dtype)
    st_dt = x_dt if state_dtype is None else str(state_dtype)
    w_dt = x_dt if weight_dtype is None else str(weight_dtype)
    b_dt = w_dt if bias_dtype is None else str(bias_dtype)
    use_bias = bool(has_bias)
    use_silu = bool(silu)
    use_rst = bool(has_reset)
    commit_f = bool(commit_state)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl)

    x_sh = _elem_shift(x_dt)
    st_sh = _elem_shift(st_dt)
    w_sh = _elem_shift(w_dt)
    w_eb = _elem_bytes(w_dt)
    b_sh = _elem_shift(b_dt)

    @cute.jit
    def _emit_step_body(x_ptr, state_ptr, w_ptr, bias_ptr, reset_ptr, out_ptr, b, slot_u, d, D):
        d64 = cutlass.Uint64(d)
        D64 = cutlass.Uint64(D)
        bd_bytes = (cutlass.Uint64(b) * D64 + d64) << cutlass.Uint64(x_sh)
        xcur = op.ld1_f32(x_ptr + bd_bytes, x_dt)

        st_base = state_ptr + ((cutlass.Uint64(slot_u) * cutlass.Uint64(K - 1) * D64 + d64) << cutlass.Uint64(st_sh))
        st_stride = D64 << cutlass.Uint64(st_sh)

        s0 = cutlass.Float32(0.0)
        s1 = cutlass.Float32(0.0)
        s2 = cutlass.Float32(0.0)
        load_st = cutlass.Boolean(True)
        if cutlass.const_expr(use_rst):
            rst = op.ld_g_i32(reset_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            load_st = rst == cutlass.Int32(0)
        if load_st:
            s0 = op.ld1_f32(st_base, st_dt)
            if cutlass.const_expr(K >= 3):
                s1 = op.ld1_f32(st_base + st_stride, st_dt)
            if cutlass.const_expr(K == 4):
                s2 = op.ld1_f32(st_base + (st_stride << cutlass.Uint64(1)), st_dt)

        u = cutlass.Float32(0.0)
        if cutlass.const_expr(use_bias):
            u = op.ld1_f32(bias_ptr + (d64 << cutlass.Uint64(b_sh)), b_dt)

        wp = w_ptr + ((d64 * cutlass.Uint64(K)) << cutlass.Uint64(w_sh))
        u = op.fma_rn_f32(op.ld1_f32(wp, w_dt), s0, u)
        if cutlass.const_expr(K >= 3):
            u = op.fma_rn_f32(op.ld1_f32(wp + cutlass.Uint64(w_eb), w_dt), s1, u)
        if cutlass.const_expr(K == 4):
            u = op.fma_rn_f32(op.ld1_f32(wp + cutlass.Uint64(2 * w_eb), w_dt), s2, u)
        u = op.fma_rn_f32(op.ld1_f32(wp + cutlass.Uint64((K - 1) * w_eb), w_dt), xcur, u)

        y = op.conv_silu_f32(u) if cutlass.const_expr(use_silu) else u

        if cutlass.const_expr(commit_f):
            if cutlass.const_expr(K == 2):
                op.st1_f32(st_base, xcur, st_dt)
            elif cutlass.const_expr(K == 3):
                op.st1_f32(st_base, s1, st_dt)
                op.st1_f32(st_base + st_stride, xcur, st_dt)
            else:
                op.st1_f32(st_base, s1, st_dt)
                op.st1_f32(st_base + st_stride, s2, st_dt)
                op.st1_f32(st_base + (st_stride << cutlass.Uint64(1)), xcur, st_dt)

        op.st1_f32(out_ptr + bd_bytes, y, x_dt)

    meta = {
        "kernel_size": K,
        "dtype": x_dt,
        "state_dtype": st_dt,
        "weight_dtype": w_dt,
        "has_bias": use_bias,
        "bias_dtype": b_dt,
        "silu": use_silu,
        "has_reset": use_rst,
        "commit_state": commit_f,
        "pdl": use_pdl,
    }
    if slots_f:
        meta["has_slot_ids"] = True

    if not slots_f:
        @cute.kernel
        def _conv1d_step_kernel(
            x_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            bias_ptr: cutlass.Uint64,
            reset_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            D: cutlass.Uint32,
        ):
            b_i, db_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            b = cutlass.Uint32(b_i)
            db = cutlass.Uint32(db_i)
            tid = cutlass.Uint32(tid_i)
            d = db * cutlass.Uint32(256) + tid
            inb = d < D

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if inb:
                _emit_step_body(x_ptr, state_ptr, w_ptr, bias_ptr, reset_ptr, out_ptr, b, b, d, D)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch(
            x_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            bias_ptr: cutlass.Uint64,
            reset_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            D: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _conv1d_step_kernel(x_ptr, state_ptr, w_ptr, bias_ptr, reset_ptr, out_ptr, D).launch(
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
            cutlass.Uint32(256),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch, fake_args, meta

    @cute.kernel
    def _conv1d_step_slots_kernel(
        x_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        reset_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        D: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
    ):
        b_i, db_i, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        b = cutlass.Uint32(b_i)
        db = cutlass.Uint32(db_i)
        tid = cutlass.Uint32(tid_i)
        d = db * cutlass.Uint32(256) + tid
        inb = d < D

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            slot_raw = op.ld_g_i32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            slot_valid = (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots)
            if slot_valid:
                _emit_step_body(
                    x_ptr, state_ptr, w_ptr, bias_ptr, reset_ptr, out_ptr, b, cutlass.Uint32(slot_raw), d, D
                )
            else:
                d64 = cutlass.Uint64(d)
                D64 = cutlass.Uint64(D)
                bd_bytes = (cutlass.Uint64(b) * D64 + d64) << cutlass.Uint64(x_sh)
                op.st1_f32(out_ptr + bd_bytes, cutlass.Float32(0.0), x_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_slots(
        x_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        bias_ptr: cutlass.Uint64,
        reset_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        D: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_step_slots_kernel(
            x_ptr, state_ptr, w_ptr, bias_ptr, reset_ptr, out_ptr, D, slot_ids_ptr, num_slots
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args_slots = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(256),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_slots, fake_args_slots, meta


# ---------------------------------------------------------------------------
# 7. Causal Conv1D Post-Prefill Tail-State Extractor (256T, 0 B SMEM)
# ---------------------------------------------------------------------------


def make_causal_conv1d_extract_state_kernel(
    *,
    dtype: str = "bfloat16",
    state_dtype: str | None = None,
    has_doc_id: bool = False,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
    pdl: bool = True,
):
    """CuTe DSL factory for race-free post-prefill tail-state extractor ``[B, T, D] -> [B|num_slots, K - 1, D]``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    x_dt = str(dtype)
    st_dt = x_dt if state_dtype is None else str(state_dtype)
    use_doc = bool(has_doc_id)
    use_state_in = bool(has_state_in)
    eff_st_in_dt = st_dt if (not use_state_in or state_in_dtype is None) else str(state_in_dtype)
    use_pdl = bool(pdl)
    x_eb = _elem_bytes(x_dt)
    st_eb = _elem_bytes(st_dt)
    st_in_eb = _elem_bytes(eff_st_in_dt)
    same_dt = (x_dt == st_dt) and ((not use_state_in) or (eff_st_in_dt == st_dt))

    if use_doc:
        @cute.kernel
        def _conv1d_extract_state_doc_kernel(
            x_ptr: cutlass.Uint64,
            state_in_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            B: cutlass.Uint32,
            T: cutlass.Uint32,
            D: cutlass.Uint32,
            Km1: cutlass.Uint32,
            doc_ptr: cutlass.Uint64,
            doc_slot_ids_ptr: cutlass.Uint64,
            num_docs: cutlass.Uint32,
            num_slots: cutlass.Uint32,
            tile_t: cutlass.Uint32,
        ):
            bx_i, st_i, b_i = arch.block_idx()
            tx_i, _, _ = arch.thread_idx()
            bx = cutlass.Uint32(bx_i)
            st = cutlass.Uint32(st_i)
            b = cutlass.Uint32(b_i)
            tx = cutlass.Uint32(tx_i)
            d = bx * cutlass.Uint32(256) + tx
            t_start = st * tile_t
            inb = (d < D) and (b < B) and (t_start < T) and (Km1 > cutlass.Uint32(0))

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if inb:
                t_end = t_start + tile_t
                if t_end > T:
                    t_end = T
                d64 = cutlass.Uint64(d)
                D64 = cutlass.Uint64(D)
                b64 = cutlass.Uint64(b)
                T64 = cutlass.Uint64(T)
                Km1_64 = cutlass.Uint64(Km1)

                x_row_b = D64 * cutlass.Uint64(x_eb)
                x_base = x_ptr + (b64 * T64 * D64 + d64) * cutlass.Uint64(x_eb)
                st_row_b = D64 * cutlass.Uint64(st_eb)
                st_slot_b = Km1_64 * st_row_b
                st_d_off = d64 * cutlass.Uint64(st_eb)
                st_in_row_b = cutlass.Uint64(0)
                st_in_slot_b = cutlass.Uint64(0)
                st_in_d_off = cutlass.Uint64(0)
                if cutlass.const_expr(use_state_in):
                    st_in_row_b = D64 * cutlass.Uint64(st_in_eb)
                    st_in_slot_b = Km1_64 * st_in_row_b
                    st_in_d_off = d64 * cutlass.Uint64(st_in_eb)

                doc_b = doc_ptr + ((b64 * T64) << cutlass.Uint64(2))
                t = t_start
                while t < t_end:
                    dc = op.ld_g_i32(doc_b + (cutlass.Uint64(t) << cutlass.Uint64(2)))
                    if dc >= cutlass.Int32(0):
                        is_end = t + cutlass.Uint32(1) == T
                        if not is_end:
                            is_end = op.ld_g_i32(doc_b + (cutlass.Uint64(t + cutlass.Uint32(1)) << cutlass.Uint64(2))) != dc
                        if is_end:
                            s_raw = dc
                            if doc_slot_ids_ptr != cutlass.Uint64(0):
                                if cutlass.Uint32(dc) < num_docs:
                                    s_raw = op.ld_g_i32(doc_slot_ids_ptr + (cutlass.Uint64(dc) << cutlass.Uint64(2)))
                                else:
                                    s_raw = cutlass.Int32(-1)
                            if (s_raw >= cutlass.Int32(0)) and (cutlass.Uint32(s_raw) < num_slots):
                                run_len = cutlass.Uint32(1)
                                if (Km1 >= cutlass.Uint32(2)) and (t >= cutlass.Uint32(1)):
                                    if op.ld_g_i32(doc_b + (cutlass.Uint64(t - cutlass.Uint32(1)) << cutlass.Uint64(2))) == dc:
                                        run_len = cutlass.Uint32(2)
                                        if (Km1 >= cutlass.Uint32(3)) and (t >= cutlass.Uint32(2)):
                                            if op.ld_g_i32(doc_b + (cutlass.Uint64(t - cutlass.Uint32(2)) << cutlass.Uint64(2))) == dc:
                                                run_len = cutlass.Uint32(3)
                                s64 = cutlass.Uint64(s_raw)
                                dst_base = state_ptr + s64 * st_slot_b + st_d_off
                                st_in_base = state_in_ptr + s64 * st_in_slot_b + st_in_d_off
                                tp1 = t + cutlass.Uint32(1)
                                # Phase 1: load all Km1 rows into registers before ANY write to state_out[slot]
                                # (race-free for conv_state_out is conv_state_in even when run_len < Km1).
                                if cutlass.const_expr(same_dt):
                                    if cutlass.const_expr(x_dt == "float32"):
                                        v0 = cutlass.Uint32(0)
                                        v1 = cutlass.Uint32(0)
                                        v2 = cutlass.Uint32(0)
                                        if Km1 >= cutlass.Uint32(1):
                                            if run_len >= Km1:
                                                v0 = op.ld_g_b32(x_base + cutlass.Uint64(tp1 - Km1) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v0 = op.ld_g_b32(st_in_base + cutlass.Uint64(run_len) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(2):
                                            need1 = Km1 - cutlass.Uint32(1)
                                            if run_len >= need1:
                                                v1 = op.ld_g_b32(x_base + cutlass.Uint64(tp1 - need1) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v1 = op.ld_g_b32(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(1)) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(3):
                                            need2 = Km1 - cutlass.Uint32(2)
                                            if run_len >= need2:
                                                v2 = op.ld_g_b32(x_base + cutlass.Uint64(tp1 - need2) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v2 = op.ld_g_b32(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(2)) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(1):
                                            op.st_g_b32(dst_base, v0)
                                        if Km1 >= cutlass.Uint32(2):
                                            op.st_g_b32(dst_base + st_row_b, v1)
                                        if Km1 >= cutlass.Uint32(3):
                                            op.st_g_b32(dst_base + (st_row_b << cutlass.Uint64(1)), v2)
                                    else:
                                        v0 = cutlass.Uint16(0)
                                        v1 = cutlass.Uint16(0)
                                        v2 = cutlass.Uint16(0)
                                        if Km1 >= cutlass.Uint32(1):
                                            if run_len >= Km1:
                                                v0 = op.ld_g_u16(x_base + cutlass.Uint64(tp1 - Km1) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v0 = op.ld_g_u16(st_in_base + cutlass.Uint64(run_len) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(2):
                                            need1 = Km1 - cutlass.Uint32(1)
                                            if run_len >= need1:
                                                v1 = op.ld_g_u16(x_base + cutlass.Uint64(tp1 - need1) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v1 = op.ld_g_u16(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(1)) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(3):
                                            need2 = Km1 - cutlass.Uint32(2)
                                            if run_len >= need2:
                                                v2 = op.ld_g_u16(x_base + cutlass.Uint64(tp1 - need2) * x_row_b)
                                            else:
                                                if cutlass.const_expr(use_state_in):
                                                    v2 = op.ld_g_u16(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(2)) * st_in_row_b)
                                        if Km1 >= cutlass.Uint32(1):
                                            op.st_g_u16(dst_base, v0)
                                        if Km1 >= cutlass.Uint32(2):
                                            op.st_g_u16(dst_base + st_row_b, v1)
                                        if Km1 >= cutlass.Uint32(3):
                                            op.st_g_u16(dst_base + (st_row_b << cutlass.Uint64(1)), v2)
                                else:
                                    v0 = cutlass.Float32(0.0)
                                    v1 = cutlass.Float32(0.0)
                                    v2 = cutlass.Float32(0.0)
                                    if Km1 >= cutlass.Uint32(1):
                                        if run_len >= Km1:
                                            v0 = op.ld1_f32(x_base + cutlass.Uint64(tp1 - Km1) * x_row_b, x_dt)
                                        else:
                                            if cutlass.const_expr(use_state_in):
                                                v0 = op.ld1_f32(st_in_base + cutlass.Uint64(run_len) * st_in_row_b, eff_st_in_dt)
                                    if Km1 >= cutlass.Uint32(2):
                                        need1 = Km1 - cutlass.Uint32(1)
                                        if run_len >= need1:
                                            v1 = op.ld1_f32(x_base + cutlass.Uint64(tp1 - need1) * x_row_b, x_dt)
                                        else:
                                            if cutlass.const_expr(use_state_in):
                                                v1 = op.ld1_f32(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(1)) * st_in_row_b, eff_st_in_dt)
                                    if Km1 >= cutlass.Uint32(3):
                                        need2 = Km1 - cutlass.Uint32(2)
                                        if run_len >= need2:
                                            v2 = op.ld1_f32(x_base + cutlass.Uint64(tp1 - need2) * x_row_b, x_dt)
                                        else:
                                            if cutlass.const_expr(use_state_in):
                                                v2 = op.ld1_f32(st_in_base + cutlass.Uint64(run_len + cutlass.Uint32(2)) * st_in_row_b, eff_st_in_dt)
                                    if Km1 >= cutlass.Uint32(1):
                                        op.st1_f32(dst_base, v0, st_dt)
                                    if Km1 >= cutlass.Uint32(2):
                                        op.st1_f32(dst_base + st_row_b, v1, st_dt)
                                    if Km1 >= cutlass.Uint32(3):
                                        op.st1_f32(dst_base + (st_row_b << cutlass.Uint64(1)), v2, st_dt)
                    t = t + cutlass.Uint32(1)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_doc(
            x_ptr: cutlass.Uint64,
            state_in_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            B: cutlass.Uint32,
            T: cutlass.Uint32,
            D: cutlass.Uint32,
            Km1: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_z: cutlass.Int32,
            doc_ptr: cutlass.Uint64,
            doc_slot_ids_ptr: cutlass.Uint64,
            num_docs: cutlass.Uint32,
            num_slots: cutlass.Uint32,
            tile_t: cutlass.Uint32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _conv1d_extract_state_doc_kernel(
                x_ptr, state_in_ptr, state_ptr, B, T, D, Km1,
                doc_ptr, doc_slot_ids_ptr, num_docs, num_slots, tile_t,
            ).launch(
                grid=(grid_x, grid_y, grid_z),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args_doc = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(1),
            cutlass.Uint32(8),
            cutlass.Uint32(256),
            cutlass.Uint32(3),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(8),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_doc, fake_args_doc, {
            "dtype": x_dt,
            "state_dtype": st_dt,
            "has_doc_id": True,
            "has_state_in": use_state_in,
            "state_in_dtype": eff_st_in_dt,
            "pdl": use_pdl,
        }

    @cute.kernel
    def _conv1d_extract_state_kernel(
        x_ptr: cutlass.Uint64,
        state_in_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        Km1: cutlass.Uint32,
    ):
        bx_i, _, b_i = arch.block_idx()
        tx_i, _, _ = arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        b = cutlass.Uint32(b_i)
        tx = cutlass.Uint32(tx_i)
        d = bx * cutlass.Uint32(256) + tx
        inb = (d < D) and (b < B)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            d64 = cutlass.Uint64(d)
            D64 = cutlass.Uint64(D)
            b64 = cutlass.Uint64(b)
            T64 = cutlass.Uint64(T)
            Km1_64 = cutlass.Uint64(Km1)

            x_row_b = D64 * cutlass.Uint64(x_eb)
            x_base = x_ptr + (b64 * T64 * D64 + d64) * cutlass.Uint64(x_eb)
            st_row_b = D64 * cutlass.Uint64(st_eb)
            dst_base = state_ptr + (b64 * Km1_64 * D64 + d64) * cutlass.Uint64(st_eb)
            st_in_row_b = cutlass.Uint64(0)
            st_in_base = cutlass.Uint64(0)
            if cutlass.const_expr(use_state_in):
                st_in_row_b = D64 * cutlass.Uint64(st_in_eb)
                st_in_base = state_in_ptr + (b64 * Km1_64 * D64 + d64) * cutlass.Uint64(st_in_eb)

            if cutlass.const_expr(same_dt):
                if cutlass.const_expr(x_dt == "float32"):
                    v0 = cutlass.Uint32(0)
                    v1 = cutlass.Uint32(0)
                    v2 = cutlass.Uint32(0)
                    # Phase 1: read all Km1 <= 3 slots into registers (race-free for in-place state_in == state_out)
                    if Km1 >= cutlass.Uint32(1):
                        if T >= Km1:
                            v0 = op.ld_g_b32(x_base + cutlass.Uint64(T - Km1) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v0 = op.ld_g_b32(st_in_base + cutlass.Uint64(T) * st_in_row_b)
                    if Km1 >= cutlass.Uint32(2):
                        need1 = Km1 - cutlass.Uint32(1)
                        if T >= need1:
                            v1 = op.ld_g_b32(x_base + cutlass.Uint64(T - need1) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v1 = op.ld_g_b32(
                                    st_in_base + cutlass.Uint64(T + cutlass.Uint32(1)) * st_in_row_b
                                )
                    if Km1 >= cutlass.Uint32(3):
                        need2 = Km1 - cutlass.Uint32(2)
                        if T >= need2:
                            v2 = op.ld_g_b32(x_base + cutlass.Uint64(T - need2) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v2 = op.ld_g_b32(
                                    st_in_base + cutlass.Uint64(T + cutlass.Uint32(2)) * st_in_row_b
                                )
                    # Phase 2: write all Km1 slots only after all reads complete
                    if Km1 >= cutlass.Uint32(1):
                        op.st_g_b32(dst_base, v0)
                    if Km1 >= cutlass.Uint32(2):
                        op.st_g_b32(dst_base + st_row_b, v1)
                    if Km1 >= cutlass.Uint32(3):
                        op.st_g_b32(dst_base + (st_row_b << cutlass.Uint64(1)), v2)
                else:
                    v0 = cutlass.Uint16(0)
                    v1 = cutlass.Uint16(0)
                    v2 = cutlass.Uint16(0)
                    # Phase 1: reads
                    if Km1 >= cutlass.Uint32(1):
                        if T >= Km1:
                            v0 = op.ld_g_u16(x_base + cutlass.Uint64(T - Km1) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v0 = op.ld_g_u16(st_in_base + cutlass.Uint64(T) * st_in_row_b)
                    if Km1 >= cutlass.Uint32(2):
                        need1 = Km1 - cutlass.Uint32(1)
                        if T >= need1:
                            v1 = op.ld_g_u16(x_base + cutlass.Uint64(T - need1) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v1 = op.ld_g_u16(
                                    st_in_base + cutlass.Uint64(T + cutlass.Uint32(1)) * st_in_row_b
                                )
                    if Km1 >= cutlass.Uint32(3):
                        need2 = Km1 - cutlass.Uint32(2)
                        if T >= need2:
                            v2 = op.ld_g_u16(x_base + cutlass.Uint64(T - need2) * x_row_b)
                        else:
                            if cutlass.const_expr(use_state_in):
                                v2 = op.ld_g_u16(
                                    st_in_base + cutlass.Uint64(T + cutlass.Uint32(2)) * st_in_row_b
                                )
                    # Phase 2: writes
                    if Km1 >= cutlass.Uint32(1):
                        op.st_g_u16(dst_base, v0)
                    if Km1 >= cutlass.Uint32(2):
                        op.st_g_u16(dst_base + st_row_b, v1)
                    if Km1 >= cutlass.Uint32(3):
                        op.st_g_u16(dst_base + (st_row_b << cutlass.Uint64(1)), v2)
            else:
                v0 = cutlass.Float32(0.0)
                v1 = cutlass.Float32(0.0)
                v2 = cutlass.Float32(0.0)
                # Phase 1: reads
                if Km1 >= cutlass.Uint32(1):
                    if T >= Km1:
                        v0 = op.ld1_f32(x_base + cutlass.Uint64(T - Km1) * x_row_b, x_dt)
                    else:
                        if cutlass.const_expr(use_state_in):
                            v0 = op.ld1_f32(
                                st_in_base + cutlass.Uint64(T) * st_in_row_b, eff_st_in_dt
                            )
                if Km1 >= cutlass.Uint32(2):
                    need1 = Km1 - cutlass.Uint32(1)
                    if T >= need1:
                        v1 = op.ld1_f32(x_base + cutlass.Uint64(T - need1) * x_row_b, x_dt)
                    else:
                        if cutlass.const_expr(use_state_in):
                            v1 = op.ld1_f32(
                                st_in_base + cutlass.Uint64(T + cutlass.Uint32(1)) * st_in_row_b,
                                eff_st_in_dt,
                            )
                if Km1 >= cutlass.Uint32(3):
                    need2 = Km1 - cutlass.Uint32(2)
                    if T >= need2:
                        v2 = op.ld1_f32(x_base + cutlass.Uint64(T - need2) * x_row_b, x_dt)
                    else:
                        if cutlass.const_expr(use_state_in):
                            v2 = op.ld1_f32(
                                st_in_base + cutlass.Uint64(T + cutlass.Uint32(2)) * st_in_row_b,
                                eff_st_in_dt,
                            )
                # Phase 2: writes
                if Km1 >= cutlass.Uint32(1):
                    op.st1_f32(dst_base, v0, st_dt)
                if Km1 >= cutlass.Uint32(2):
                    op.st1_f32(dst_base + st_row_b, v1, st_dt)
                if Km1 >= cutlass.Uint32(3):
                    op.st1_f32(dst_base + (st_row_b << cutlass.Uint64(1)), v2, st_dt)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        state_in_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        D: cutlass.Uint32,
        Km1: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_extract_state_kernel(x_ptr, state_in_ptr, state_ptr, B, T, D, Km1).launch(
            grid=(grid_x, 1, grid_z),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(8),
        cutlass.Uint32(256),
        cutlass.Uint32(3),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "dtype": x_dt,
        "state_dtype": st_dt,
        "has_state_in": use_state_in,
        "state_in_dtype": eff_st_in_dt,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 8. Fused Batched Conv1D + Warp-Shuffle L2-Norm Step (0-SMEM, 0-barrier)
# ---------------------------------------------------------------------------


def make_causal_conv1d_l2norm_step_kernel(
    *,
    kernel_size: int = 4,
    dk: int = 64,
    silu: bool = True,
    has_slot_ids: bool = False,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """CuTe DSL factory for 0-SMEM, 0-barrier fused Conv1D + SiLU + warp-shuffle L2-norm step."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    K = int(kernel_size)
    DK = int(dk)
    use_silu = bool(silu)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    epl = DK // 32  # 1 or 2

    @cute.jit
    def _conv1d_one_col(vkq_b, st_b, st_str, w_ptr, col, commit_flag):
        col64 = cutlass.Uint64(col)
        col_b = col64 << cutlass.Uint64(1)
        xp = vkq_b + col_b
        sp0 = st_b + col_b
        sp1 = sp0 + st_str
        sp2 = sp1 + st_str

        if cutlass.const_expr(K == 4):
            wp = w_ptr + (col64 << cutlass.Uint64(3))
        elif cutlass.const_expr(K == 2):
            wp = w_ptr + (col64 << cutlass.Uint64(2))
        else:
            wp = w_ptr + col64 * cutlass.Uint64(K * 2)

        h0 = op.ld_g_u16(sp0)
        h1 = op.ld_g_u16(sp1) if cutlass.const_expr(K >= 3) else op.ld_g_u16(xp)
        h2 = op.ld_g_u16(sp2) if cutlass.const_expr(K == 4) else (op.ld_g_u16(xp) if cutlass.const_expr(K == 3) else cutlass.Uint16(0))
        h3 = op.ld_g_u16(xp) if cutlass.const_expr(K == 4) else cutlass.Uint16(0)

        acc = cutlass.Float32(0.0)
        if cutlass.const_expr(K == 4):
            w01, w23 = op.ld_g_v2_b32(wp, nc=True, l2_256b=use_l2)
            fw0, fw1 = op.unpack_bf16x2(w01)
            fw2, fw3 = op.unpack_bf16x2(w23)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h0), fw0, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h1), fw1, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h2), fw2, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h3), fw3, acc)
        elif cutlass.const_expr(K == 2):
            w01 = op.ld_g_b32(wp, nc=True)
            fw0, fw1 = op.unpack_bf16x2(w01)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h0), fw0, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h1), fw1, acc)
        else:
            fw0 = op.cvt_bf16_u16_to_f32(op.ld_g_u16(wp, nc=True))
            fw1 = op.cvt_bf16_u16_to_f32(op.ld_g_u16(wp + cutlass.Uint64(2), nc=True))
            fw2 = op.cvt_bf16_u16_to_f32(op.ld_g_u16(wp + cutlass.Uint64(4), nc=True))
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h0), fw0, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h1), fw1, acc)
            acc = op.fma_rn_f32(op.cvt_bf16_u16_to_f32(h2), fw2, acc)

        if cutlass.const_expr(use_silu):
            h_out = op.cvt_f32_to_bf16_u16(op.step_silu_f32(acc))
        else:
            h_out = op.cvt_f32_to_bf16_u16(acc)

        if commit_flag:
            op.st_g_u16(sp0, h1)
            if cutlass.const_expr(K >= 3):
                op.st_g_u16(sp1, h2)
            if cutlass.const_expr(K == 4):
                op.st_g_u16(sp2, h3)

        return h_out

    @cute.jit
    def _emit_l2norm_body(vkq_ptr, w_ptr, state_ptr, v_out_ptr, k_out_ptr, q_out_ptr, b, slot_u, bx, tid, vd, D_conv, n_v_ctas, n_k_heads, n_kq_heads, commit_i, eps):
        commit_flag = commit_i != cutlass.Uint32(0)
        Dconv64 = cutlass.Uint64(D_conv)
        st_str = Dconv64 << cutlass.Uint64(1)
        row_b = (cutlass.Uint64(b) * Dconv64) << cutlass.Uint64(1)
        st_row_b = (cutlass.Uint64(slot_u) * Dconv64) << cutlass.Uint64(1)
        vkq_b = vkq_ptr + row_b
        st_b = state_ptr + st_row_b * cutlass.Uint64(K - 1)

        if bx < n_v_ctas:
            d = bx * cutlass.Uint32(256) + tid
            if d < vd:
                h_out = _conv1d_one_col(vkq_b, st_b, st_str, w_ptr, d, commit_flag)
                vo_off = (cutlass.Uint64(b) * cutlass.Uint64(vd) + cutlass.Uint64(d)) << cutlass.Uint64(1)
                op.st_g_u16(v_out_ptr + vo_off, h_out)
        else:
            kqx = bx - n_v_ctas
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            head = (kqx << cutlass.Uint32(3)) + warp
            if head < n_kq_heads:
                col0 = vd + head * cutlass.Uint32(DK) + lane
                h_x0 = _conv1d_one_col(vkq_b, st_b, st_str, w_ptr, col0, commit_flag)
                x0 = op.cvt_bf16_u16_to_f32(h_x0)
                f_sum = op.fma_rn_f32(x0, x0, cutlass.Float32(0.0))

                x1 = cutlass.Float32(0.0)
                if cutlass.const_expr(epl == 2):
                    h_x1 = _conv1d_one_col(vkq_b, st_b, st_str, w_ptr, col0 + cutlass.Uint32(32), commit_flag)
                    x1 = op.cvt_bf16_u16_to_f32(h_x1)
                    f_sum = op.fma_rn_f32(x1, x1, f_sum)

                f_sum = op.warp_reduce_sum_f32(f_sum)
                inv = op.rcp_rn_f32(ao.sqrt_rn_f32(f_sum + eps))

                dstp = cutlass.Uint64(0)
                if head < n_k_heads:
                    loc_h = b * n_k_heads + head
                    dstp = k_out_ptr + ((cutlass.Uint64(loc_h) * cutlass.Uint64(DK) + cutlass.Uint64(lane)) << cutlass.Uint64(1))
                else:
                    n_qh = n_kq_heads - n_k_heads
                    loc_h = b * n_qh + (head - n_k_heads)
                    dstp = q_out_ptr + ((cutlass.Uint64(loc_h) * cutlass.Uint64(DK) + cutlass.Uint64(lane)) << cutlass.Uint64(1))

                op.st_g_u16(dstp, op.cvt_f32_to_bf16_u16(x0 * inv))
                if cutlass.const_expr(epl == 2):
                    op.st_g_u16(dstp + cutlass.Uint64(64), op.cvt_f32_to_bf16_u16(x1 * inv))

    meta = {
        "kernel_size": K,
        "dk": DK,
        "silu": use_silu,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }
    if slots_f:
        meta["has_slot_ids"] = True

    if not slots_f:
        @cute.kernel
        def _conv1d_l2norm_step_kernel(
            vkq_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            v_out_ptr: cutlass.Uint64,
            k_out_ptr: cutlass.Uint64,
            q_out_ptr: cutlass.Uint64,
            B: cutlass.Uint32,
            vd: cutlass.Uint32,
            D_conv: cutlass.Uint32,
            n_v_ctas: cutlass.Uint32,
            n_k_heads: cutlass.Uint32,
            n_kq_heads: cutlass.Uint32,
            commit_i: cutlass.Uint32,
            eps: cutlass.Float32,
        ):
            bx_i, b_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            bx = cutlass.Uint32(bx_i)
            b = cutlass.Uint32(b_i)
            tid = cutlass.Uint32(tid_i)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if b < B:
                _emit_l2norm_body(
                    vkq_ptr, w_ptr, state_ptr, v_out_ptr, k_out_ptr, q_out_ptr,
                    b, b, bx, tid, vd, D_conv, n_v_ctas, n_k_heads, n_kq_heads, commit_i, eps,
                )

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch(
            vkq_ptr: cutlass.Uint64,
            w_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            v_out_ptr: cutlass.Uint64,
            k_out_ptr: cutlass.Uint64,
            q_out_ptr: cutlass.Uint64,
            B: cutlass.Uint32,
            vd: cutlass.Uint32,
            D_conv: cutlass.Uint32,
            n_v_ctas: cutlass.Uint32,
            n_k_heads: cutlass.Uint32,
            n_kq_heads: cutlass.Uint32,
            commit_i: cutlass.Uint32,
            eps: cutlass.Float32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _conv1d_l2norm_step_kernel(
                vkq_ptr,
                w_ptr,
                state_ptr,
                v_out_ptr,
                k_out_ptr,
                q_out_ptr,
                B,
                vd,
                D_conv,
                n_v_ctas,
                n_k_heads,
                n_kq_heads,
                commit_i,
                eps,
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
            cutlass.Uint32(1),
            cutlass.Uint32(1024),
            cutlass.Uint32(3072),
            cutlass.Uint32(4),
            cutlass.Uint32(16),
            cutlass.Uint32(32),
            cutlass.Uint32(1),
            cutlass.Float32(1e-6),
            cutlass.Int32(8),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch, fake_args, meta

    @cute.kernel
    def _conv1d_l2norm_step_slots_kernel(
        vkq_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        v_out_ptr: cutlass.Uint64,
        k_out_ptr: cutlass.Uint64,
        q_out_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        vd: cutlass.Uint32,
        D_conv: cutlass.Uint32,
        n_v_ctas: cutlass.Uint32,
        n_k_heads: cutlass.Uint32,
        n_kq_heads: cutlass.Uint32,
        commit_i: cutlass.Uint32,
        eps: cutlass.Float32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
    ):
        bx_i, b_i, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if b < B:
            slot_raw = op.ld_g_i32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            slot_valid = (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots)
            if slot_valid:
                _emit_l2norm_body(
                    vkq_ptr, w_ptr, state_ptr, v_out_ptr, k_out_ptr, q_out_ptr,
                    b, cutlass.Uint32(slot_raw), bx, tid, vd, D_conv, n_v_ctas, n_k_heads, n_kq_heads, commit_i, eps,
                )
            else:
                if bx < n_v_ctas:
                    d = bx * cutlass.Uint32(256) + tid
                    if d < vd:
                        vo_off = (cutlass.Uint64(b) * cutlass.Uint64(vd) + cutlass.Uint64(d)) << cutlass.Uint64(1)
                        op.st_g_u16(v_out_ptr + vo_off, cutlass.Uint16(0))
                else:
                    kqx = bx - n_v_ctas
                    warp = tid >> cutlass.Uint32(5)
                    lane = tid & cutlass.Uint32(31)
                    head = (kqx << cutlass.Uint32(3)) + warp
                    if head < n_kq_heads:
                        dstp = cutlass.Uint64(0)
                        if head < n_k_heads:
                            loc_h = b * n_k_heads + head
                            dstp = k_out_ptr + ((cutlass.Uint64(loc_h) * cutlass.Uint64(DK) + cutlass.Uint64(lane)) << cutlass.Uint64(1))
                        else:
                            n_qh = n_kq_heads - n_k_heads
                            loc_h = b * n_qh + (head - n_k_heads)
                            dstp = q_out_ptr + ((cutlass.Uint64(loc_h) * cutlass.Uint64(DK) + cutlass.Uint64(lane)) << cutlass.Uint64(1))
                        op.st_g_u16(dstp, cutlass.Uint16(0))
                        if cutlass.const_expr(epl == 2):
                            op.st_g_u16(dstp + cutlass.Uint64(64), cutlass.Uint16(0))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_slots(
        vkq_ptr: cutlass.Uint64,
        w_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        v_out_ptr: cutlass.Uint64,
        k_out_ptr: cutlass.Uint64,
        q_out_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        vd: cutlass.Uint32,
        D_conv: cutlass.Uint32,
        n_v_ctas: cutlass.Uint32,
        n_k_heads: cutlass.Uint32,
        n_kq_heads: cutlass.Uint32,
        commit_i: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _conv1d_l2norm_step_slots_kernel(
            vkq_ptr,
            w_ptr,
            state_ptr,
            v_out_ptr,
            k_out_ptr,
            q_out_ptr,
            B,
            vd,
            D_conv,
            n_v_ctas,
            n_k_heads,
            n_kq_heads,
            commit_i,
            eps,
            slot_ids_ptr,
            num_slots,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args_slots = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1024),
        cutlass.Uint32(3072),
        cutlass.Uint32(4),
        cutlass.Uint32(16),
        cutlass.Uint32(32),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_slots, fake_args_slots, meta


# ---------------------------------------------------------------------------
# 9. Strided L2-Norm Warp-Per-Head Fast Path (0-SMEM, 0-barrier, D in {32,64,128,256})
# ---------------------------------------------------------------------------


def make_l2_normalize_strided_warp_kernel(
    *,
    dtype: str = "bfloat16",
    out_dtype: str | None = None,
    head_dim: int = 64,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """CuTe DSL factory for 0-SMEM, 0-barrier warp-per-head vectorized strided L2-normalization."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    in_dt = str(dtype)
    out_dt = in_dt if out_dtype is None else str(out_dtype)
    D = int(head_dim)
    epl = D // 32  # 1, 2, 4, or 8
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    in_sh = _elem_shift(in_dt)
    out_sh = _elem_shift(out_dt)

    def _unpack_lowp(u32_val):
        if cutlass.const_expr(in_dt == "bfloat16"):
            return op.unpack_bf16x2(u32_val)
        return op.unpack_f16x2(u32_val)

    def _pack_lowp(f0, f1):
        if cutlass.const_expr(out_dt == "bfloat16"):
            return op.pack_bf16x2(f0, f1)
        return op.pack_f16x2(f0, f1)

    @cute.kernel
    def _l2_norm_strided_warp_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        H: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        bx_i, _, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)
        row = (bx << cutlass.Uint32(3)) + warp
        rows = M * H

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if row < rows:
            m = row // H
            h = row - m * H
            col = cutlass.Uint64(lane) * cutlass.Uint64(epl)
            sc = h * cutlass.Uint32(D) + col_off
            s_el = cutlass.Uint64(m) * cutlass.Uint64(src_stride) + cutlass.Uint64(sc) + col
            sptr = src_ptr + (s_el << cutlass.Uint64(in_sh))
            d_el = cutlass.Uint64(row) * cutlass.Uint64(D) + col
            dptr = dst_ptr + (d_el << cutlass.Uint64(out_sh))

            x0 = cutlass.Float32(0.0)
            x1 = cutlass.Float32(0.0)
            x2 = cutlass.Float32(0.0)
            x3 = cutlass.Float32(0.0)
            x4 = cutlass.Float32(0.0)
            x5 = cutlass.Float32(0.0)
            x6 = cutlass.Float32(0.0)
            x7 = cutlass.Float32(0.0)

            if cutlass.const_expr(epl == 1):
                x0 = op.ld1_f32(sptr, in_dt, l2_256b=use_l2)
            elif cutlass.const_expr(in_dt == "float32"):
                if cutlass.const_expr(epl == 2):
                    x0, x1 = op.ld_g_v2_f32(sptr, l2_256b=use_l2)
                elif cutlass.const_expr(epl == 4):
                    x0, x1, x2, x3 = op.ld_g_v4_f32(sptr, l2_256b=use_l2)
                else:
                    x0, x1, x2, x3 = op.ld_g_v4_f32(sptr, l2_256b=use_l2)
                    x4, x5, x6, x7 = op.ld_g_v4_f32(sptr + cutlass.Uint64(16), l2_256b=use_l2)
            else:
                if cutlass.const_expr(epl == 2):
                    u0 = op.ld_g_b32(sptr, l2_256b=use_l2)
                    x0, x1 = _unpack_lowp(u0)
                elif cutlass.const_expr(epl == 4):
                    u0, u1 = op.ld_g_v2_b32(sptr, l2_256b=use_l2)
                    x0, x1 = _unpack_lowp(u0)
                    x2, x3 = _unpack_lowp(u1)
                else:
                    u0, u1, u2, u3 = op.ld_g_v4_b32(sptr, l2_256b=use_l2)
                    x0, x1 = _unpack_lowp(u0)
                    x2, x3 = _unpack_lowp(u1)
                    x4, x5 = _unpack_lowp(u2)
                    x6, x7 = _unpack_lowp(u3)

            f_sum = x0 * x0
            if cutlass.const_expr(epl >= 2):
                f_sum = op.fma_rn_f32(x1, x1, f_sum)
            if cutlass.const_expr(epl >= 4):
                f_sum = op.fma_rn_f32(x2, x2, f_sum)
                f_sum = op.fma_rn_f32(x3, x3, f_sum)
            if cutlass.const_expr(epl == 8):
                f_sum = op.fma_rn_f32(x4, x4, f_sum)
                f_sum = op.fma_rn_f32(x5, x5, f_sum)
                f_sum = op.fma_rn_f32(x6, x6, f_sum)
                f_sum = op.fma_rn_f32(x7, x7, f_sum)

            f_sum = op.warp_reduce_sum_f32(f_sum)
            inv = op.rcp_rn_f32(ao.sqrt_rn_f32(f_sum + eps))

            x0 = x0 * inv
            if cutlass.const_expr(epl >= 2):
                x1 = x1 * inv
            if cutlass.const_expr(epl >= 4):
                x2 = x2 * inv
                x3 = x3 * inv
            if cutlass.const_expr(epl == 8):
                x4 = x4 * inv
                x5 = x5 * inv
                x6 = x6 * inv
                x7 = x7 * inv

            if cutlass.const_expr(epl == 1):
                op.st1_f32(dptr, x0, out_dt)
            elif cutlass.const_expr(out_dt == "float32"):
                if cutlass.const_expr(epl == 2):
                    op.st_g_v2_f32(dptr, x0, x1)
                elif cutlass.const_expr(epl == 4):
                    op.st_g_v4_f32(dptr, x0, x1, x2, x3)
                else:
                    op.st_g_v4_f32(dptr, x0, x1, x2, x3)
                    op.st_g_v4_f32(dptr + cutlass.Uint64(16), x4, x5, x6, x7)
            else:
                if cutlass.const_expr(epl == 2):
                    op.st_g_b32(dptr, _pack_lowp(x0, x1))
                elif cutlass.const_expr(epl == 4):
                    op.st_g_v2_b32(dptr, _pack_lowp(x0, x1), _pack_lowp(x2, x3))
                else:
                    op.st_g_v4_b32(
                        dptr,
                        _pack_lowp(x0, x1),
                        _pack_lowp(x2, x3),
                        _pack_lowp(x4, x5),
                        _pack_lowp(x6, x7),
                    )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        H: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _l2_norm_strided_warp_kernel(src_ptr, dst_ptr, M, H, src_stride, col_off, eps).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(4),
        cutlass.Uint32(4 * D),
        cutlass.Uint32(0),
        cutlass.Float32(1e-6),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "dtype": in_dt,
        "out_dtype": out_dt,
        "head_dim": D,
        "pdl": use_pdl,
        "l2_256b": use_l2,
    }


# ---------------------------------------------------------------------------
# 10. Strided L2-Norm General 128T CTA Fallback (arbitrary head_dim & alignment)
# ---------------------------------------------------------------------------


def make_l2_normalize_strided_cta_kernel(
    *,
    dtype: str = "bfloat16",
    out_dtype: str | None = None,
    pdl: bool = True,
):
    """CuTe DSL factory for general 128T CTA-per-head strided L2-normalization fallback."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    in_dt = str(dtype)
    out_dt = in_dt if out_dtype is None else str(out_dtype)
    use_pdl = bool(pdl)
    in_sh = _elem_shift(in_dt)
    out_sh = _elem_shift(out_dt)

    @cute.kernel
    def _l2_norm_strided_cta_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        H: cutlass.Uint32,
        D: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        m_i, h_i, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        m = cutlass.Uint32(m_i)
        h = cutlass.Uint32(h_i)
        tid = cutlass.Uint32(tid_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        s_red_ptr = arch.alloc_smem(cutlass.Float32, 4, alignment=4)
        sbase = op.smem_ptr_u32(s_red_ptr)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (m < M) and (h < H):
            s_el = cutlass.Uint64(m) * cutlass.Uint64(src_stride) + cutlass.Uint64(col_off) + cutlass.Uint64(h * D)
            sbase_g = src_ptr + (s_el << cutlass.Uint64(in_sh))
            d_el = cutlass.Uint64(m) * cutlass.Uint64(H * D) + cutlass.Uint64(h) * cutlass.Uint64(D)
            dbase_g = dst_ptr + (d_el << cutlass.Uint64(out_sh))

            f_sum = cutlass.Float32(0.0)
            d = tid
            while d < D:
                xv = op.ld1_f32(sbase_g + (cutlass.Uint64(d) << cutlass.Uint64(in_sh)), in_dt)
                f_sum = op.fma_rn_f32(xv, xv, f_sum)
                d = d + cutlass.Uint32(128)

            f_sum = op.warp_reduce_sum_f32(f_sum)
            if lane == cutlass.Uint32(0):
                op.st_s_f32(sbase + (warp << cutlass.Uint32(2)), f_sum)
            arch.sync_threads()

            tot = op.ld_s_f32(sbase)
            tot = tot + op.ld_s_f32(sbase + cutlass.Uint32(4))
            tot = tot + op.ld_s_f32(sbase + cutlass.Uint32(8))
            tot = tot + op.ld_s_f32(sbase + cutlass.Uint32(12))
            inv = op.rcp_rn_f32(ao.sqrt_rn_f32(tot + eps))

            d = tid
            while d < D:
                xv = op.ld1_f32(sbase_g + (cutlass.Uint64(d) << cutlass.Uint64(in_sh)), in_dt)
                op.st1_f32(dbase_g + (cutlass.Uint64(d) << cutlass.Uint64(out_sh)), xv * inv, out_dt)
                d = d + cutlass.Uint32(128)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        H: cutlass.Uint32,
        D: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _l2_norm_strided_cta_kernel(src_ptr, dst_ptr, M, H, D, src_stride, col_off, eps).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(4),
        cutlass.Uint32(48),
        cutlass.Uint32(200),
        cutlass.Uint32(1),
        cutlass.Float32(1e-6),
        cutlass.Int32(4),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": in_dt, "out_dtype": out_dt, "head_dim": None, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 11. Contiguous Column-Slice Copy (256T, 0 B SMEM)
# ---------------------------------------------------------------------------


def make_copy_col_slice_kernel(
    *,
    dtype: str = "bfloat16",
    pdl: bool = True,
):
    """CuTe DSL factory for contiguous column-slice copy ``src[m, col_off:+width] -> dst[m, :width]``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    dt = str(dtype)
    use_pdl = bool(pdl)
    sh = _elem_shift(dt)

    @cute.kernel
    def _copy_col_slice_kernel(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        width: cutlass.Uint32,
    ):
        m_i, by_i, _ = arch.block_idx()
        tx_i, _, _ = arch.thread_idx()
        m = cutlass.Uint32(m_i)
        by = cutlass.Uint32(by_i)
        tx = cutlass.Uint32(tx_i)
        c = by * cutlass.Uint32(256) + tx
        inb = (m < M) and (c < width)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if inb:
            s_el = cutlass.Uint64(m) * cutlass.Uint64(src_stride) + cutlass.Uint64(col_off + c)
            d_el = cutlass.Uint64(m) * cutlass.Uint64(width) + cutlass.Uint64(c)
            sp = src_ptr + (s_el << cutlass.Uint64(sh))
            dp = dst_ptr + (d_el << cutlass.Uint64(sh))
            if cutlass.const_expr(dt == "float32"):
                op.st_g_b32(dp, op.ld_g_b32(sp))
            else:
                op.st_g_u16(dp, op.ld_g_u16(sp))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        src_ptr: cutlass.Uint64,
        dst_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        src_stride: cutlass.Uint32,
        col_off: cutlass.Uint32,
        width: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _copy_col_slice_kernel(src_ptr, dst_ptr, M, src_stride, col_off, width).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(512),
        cutlass.Uint32(0),
        cutlass.Uint32(256),
        cutlass.Int32(4),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": dt, "pdl": use_pdl}
