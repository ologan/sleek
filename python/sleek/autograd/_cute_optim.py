# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT kernels for multi-tensor optimizers, BF16-SR AdamW, GradScaler, and GPU ticks.

Replaces raw PTX string generators across:
  - ``mt_adamw`` (persistent multi-tensor AdamW: f32 / bf16_master / bf16_rtn / f16_master / f16_rtn)
  - ``adamw_bf16_sr`` (masterless BF16 stochastic-rounding AdamW with exact lowbias32 + hw/sw cvt.rs)
  - ``tick_u32`` (1-thread GPU step/bias-correction/clip/grad_scale tick)
  - ``mt_grad_accum_f32`` & ``mt_grad_scale_f32`` (1-launch persistent multi-tensor FP32 grad accum/scale)
  - ``loss_accum_f32`` (1-thread GPU scalar loss accumulator/reset)
  - ``mt_grad_sumsq_s1`` & ``mt_grad_sumsq_s2`` (2-launch persistent global L2 grad norm + Inf/NaN check)
  - ``grad_scaler_tick`` & ``seed_loss_scale`` (zero-host-sync dynamic FP16 GradScaler GPU kernels)

Hard invariants:
  - ZERO top-level ``cutlass`` or ``torch`` imports (``cutlass`` is imported lazily inside factory functions).
  - NO ``from __future__ import annotations`` (required for Python 3.14 + CuTe ``FrontendNext``).
  - ZERO raw hand-written PTX entry-point strings; compiled & cached via ``sleek._aot.compile_cute_factory_aot``
    and executed directly via ``sleek._aot.load_aot_cobject`` + ``sleek._native.CEntry``.
"""
import ctypes
import re
import threading
from typing import Any

from .. import _capture, _native
from .._aot import (
    AotArtifact,
    compile_cute_factory_aot,
    dsl_ptx_for,
    load_aot_cobject,
    precompile_cute_factories,
)
from .._hosted_launch import (
    _is_foreign_cuda_tensor,
    _is_torch_tensor,
    _stream_handle_or_none,
    _torch_current_stream_handle,
)
from ..ptx import compile_ptx_to_cubin, supports_f32x2, supports_pdl

_ENTRY_NAME_RE = re.compile(r"^\s*(?:\S+\s+)?\.entry\s+([A-Za-z0-9_.$]+)", re.MULTILINE)
_VALID_MT_ADAMW_MODES: tuple[str, ...] = ("f32", "bf16_master", "bf16_rtn", "f16_master", "f16_rtn")
_VALID_GRAD_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")

_OPS_LOCK = threading.Lock()
_OPS_CACHE: Any = None


def _get_ops():
    """Lazily build and cache CuTe ``@dsl_user_op`` primitives (called ONLY inside AOT compile workers)."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE
    with _OPS_LOCK:
        if _OPS_CACHE is not None:
            return _OPS_CACHE

        import cutlass
        import cutlass.cute.arch as _arch
        from cutlass import dsl_user_op

        @dsl_user_op
        def ld_u32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.u32 {$w0}, [{$r0}];",
                write_only_types=[cutlass.Uint32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_s32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.s32 {$w0}, [{$r0}];",
                write_only_types=[cutlass.Int32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_u64(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.u64 {$w0}, [{$r0}];",
                write_only_types=[cutlass.Uint64],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_f32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.f32 {$w0}, [{$r0}];",
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_u16(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.u16 {$w0}, [{$r0}];",
                write_only_types=[cutlass.Uint16],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_u32(addr, val, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.u32 [{$r0}], {$r1};",
                read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_s32(addr, val, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.s32 [{$r0}], {$r1};",
                read_only_args=[cutlass.Uint64(addr), cutlass.Int32(val)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_u64(addr, val, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.u64 [{$r0}], {$r1};",
                read_only_args=[cutlass.Uint64(addr), cutlass.Uint64(val)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_f32(addr, val, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.f32 [{$r0}], {$r1};",
                read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_u16(addr, val, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.u16 [{$r0}], {$r1};",
                read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_v2_u64(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.v2.u64 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[cutlass.Uint64, cutlass.Uint64],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_v2_u32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.v2.u32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[cutlass.Uint32, cutlass.Uint32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_v2_f32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_v2_b32(addr, v0, v1, *, loc=None, ip=None):
            _arch.inline_ptx(
                "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
                read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def ld_v4_f32(addr, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint64(addr)],
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def st_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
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
        def add_rn_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "{ .reg .b64 d, s; mov.b64 d, {{$r0}, {$r1}}; mov.b64 s, {{$r2}, {$r3}}; "
                "add.rn.f32x2 d, d, s; mov.b64 {{$w0}, {$w1}}, d; }",
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(b0), cutlass.Float32(b1)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def mul_rn_f32x2(a0, a1, s0, s1, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "{ .reg .b64 d, s; mov.b64 d, {{$r0}, {$r1}}; mov.b64 s, {{$r2}, {$r3}}; "
                "mul.rn.f32x2 d, d, s; mov.b64 {{$w0}, {$w1}}, d; }",
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(s0), cutlass.Float32(s1)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_f32_bf16(h_u16, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.f32.bf16 {$w0}, {$r0};",
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint16(h_u16)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_f32_f16(h_u16, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.f32.f16 {$w0}, {$r0};",
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint16(h_u16)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def unpack_bf16x2(pk_u32, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.bf16 {$w0}, h0; cvt.f32.bf16 {$w1}, h1; }",
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint32(pk_u32)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def unpack_f16x2(pk_u32, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint32(pk_u32)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_rn_bf16x2(lo, hi, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[cutlass.Uint32],
                read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_rn_f16x2(lo, hi, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
                write_only_types=[cutlass.Uint32],
                read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_rn_bf16(x, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.rn.bf16.f32 {$w0}, {$r0};",
                write_only_types=[cutlass.Uint16],
                read_only_args=[cutlass.Float32(x)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def cvt_rn_f16(x, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "cvt.rn.f16.f32 {$w0}, {$r0};",
                write_only_types=[cutlass.Uint16],
                read_only_args=[cutlass.Float32(x)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def is_finite_f32(x, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "{ .reg .pred p; testp.finite.f32 p, {$r0}; selp.u32 {$w0}, 1, 0, p; }",
                write_only_types=[cutlass.Uint32],
                read_only_args=[cutlass.Float32(x)],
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
        def max_f32(a, b, *, loc=None, ip=None):
            return _arch.inline_ptx(
                "max.f32 {$w0}, {$r0}, {$r1};",
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
                has_side_effects=False,
                loc=loc,
                ip=ip,
            )

        class _Ops:
            pass

        ops = _Ops()
        ops.ld_u32 = ld_u32
        ops.ld_s32 = ld_s32
        ops.ld_u64 = ld_u64
        ops.ld_f32 = ld_f32
        ops.ld_u16 = ld_u16
        ops.st_u32 = st_u32
        ops.st_s32 = st_s32
        ops.st_u64 = st_u64
        ops.st_f32 = st_f32
        ops.st_u16 = st_u16
        ops.ld_v2_u64 = ld_v2_u64
        ops.ld_v2_u32 = ld_v2_u32
        ops.ld_v2_f32 = ld_v2_f32
        ops.st_v2_b32 = st_v2_b32
        ops.ld_v4_f32 = ld_v4_f32
        ops.st_v4_f32 = st_v4_f32
        ops.div_rn_f32 = div_rn_f32
        ops.fma_rn_f32 = fma_rn_f32
        ops.add_rn_f32x2 = add_rn_f32x2
        ops.mul_rn_f32x2 = mul_rn_f32x2
        ops.cvt_f32_bf16 = cvt_f32_bf16
        ops.cvt_f32_f16 = cvt_f32_f16
        ops.unpack_bf16x2 = unpack_bf16x2
        ops.unpack_f16x2 = unpack_f16x2
        ops.cvt_rn_bf16x2 = cvt_rn_bf16x2
        ops.cvt_rn_f16x2 = cvt_rn_f16x2
        ops.cvt_rn_bf16 = cvt_rn_bf16
        ops.cvt_rn_f16 = cvt_rn_f16
        ops.is_finite_f32 = is_finite_f32
        ops.min_f32 = min_f32
        ops.max_f32 = max_f32
        _OPS_CACHE = ops
        return ops


# ---------------------------------------------------------------------------
# 1. Persistent Multi-Tensor AdamW Factory
# ---------------------------------------------------------------------------


def make_mt_adamw_kernel(mode: str = "f32", dt_g: str = "float32", pdl: bool = True):
    """CuTe DSL factory for persistent multi-tensor decoupled ``AdamW`` (64B/tensor descriptors)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_f32 = ops.ld_f32
    ld_u16 = ops.ld_u16
    st_f32 = ops.st_f32
    st_u16 = ops.st_u16
    ld_v2_u64 = ops.ld_v2_u64
    ld_v2_u32 = ops.ld_v2_u32
    ld_v2_f32 = ops.ld_v2_f32
    st_v2_b32 = ops.st_v2_b32
    ld_v4_f32 = ops.ld_v4_f32
    st_v4_f32 = ops.st_v4_f32
    div_rn_f32 = ops.div_rn_f32
    fma_rn_f32 = ops.fma_rn_f32
    cvt_f32_bf16 = ops.cvt_f32_bf16
    cvt_f32_f16 = ops.cvt_f32_f16
    unpack_bf16x2 = ops.unpack_bf16x2
    unpack_f16x2 = ops.unpack_f16x2
    cvt_rn_bf16x2 = ops.cvt_rn_bf16x2
    cvt_rn_f16x2 = ops.cvt_rn_f16x2
    cvt_rn_bf16 = ops.cvt_rn_bf16
    cvt_rn_f16 = ops.cvt_rn_f16

    use_pdl = bool(pdl)
    use_master = mode in ("bf16_master", "f16_master")
    g_bf16 = dt_g == "bfloat16"
    g_f16 = dt_g == "float16"
    p_bf16 = mode in ("bf16_master", "bf16_rtn")
    p_f32 = mode == "f32"

    @cute.kernel
    def sleek_mt_adamw_k(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_lr: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_wd: cutlass.Float32,
        p_b1: cutlass.Float32,
        p_b2: cutlass.Float32,
        p_eps: cutlass.Float32,
        p_found_inf: cutlass.Uint64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        one_m_b1 = cutlass.Float32(1.0) - p_b1
        one_m_b2 = cutlass.Float32(1.0) - p_b2

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        skip = cutlass.Uint32(0)
        if p_found_inf != cutlass.Uint64(0):
            skip = ld_u32(p_found_inf)

        if skip == cutlass.Uint32(0):
            lr_base = ld_f32(p_lr)
            inv_bc1 = ld_f32(p_inv_bc1)
            inv_bc2 = ld_f32(p_inv_bc2)
            clip_s = ld_f32(p_clip_scale)

            c = cutlass.Uint32(bidx)
            grid_stride = cutlass.Uint32(gdim)
            cur_t = cutlass.Uint32(0)
            cur_end = cutlass.Uint32(0)
            prev_end = cutlass.Uint32(0)

            rd_p = cutlass.Uint64(0)
            rd_g = cutlass.Uint64(0)
            rd_m = cutlass.Uint64(0)
            rd_v = cutlass.Uint64(0)
            rd_w = cutlass.Uint64(0)
            numel = cutlass.Uint32(0)
            flags = cutlass.Uint32(0)
            neg_lr_eff = cutlass.Float32(0.0)
            decay = cutlass.Float32(0.0)

            while c < p_total_chunks:
                if c >= cur_end:
                    lo = cutlass.Uint32(0)
                    if cur_end != cutlass.Uint32(0):
                        lo = cur_t + cutlass.Uint32(1)
                    hi = p_n_tensors - cutlass.Uint32(1)
                    while lo < hi:
                        mid = (lo + hi) >> cutlass.Uint32(1)
                        mval = ld_u32(p_ends + cutlass.Uint64(mid) * cutlass.Uint64(4))
                        if c < mval:
                            hi = mid
                        else:
                            lo = mid + cutlass.Uint32(1)
                    cur_t = lo
                    end_addr = p_ends + cutlass.Uint64(cur_t) * cutlass.Uint64(4)
                    cur_end = ld_u32(end_addr)
                    prev_end = cutlass.Uint32(0)
                    if cur_t != cutlass.Uint32(0):
                        prev_end = ld_u32(end_addr - cutlass.Uint64(4))

                    d_addr = p_desc + cutlass.Uint64(cur_t) * cutlass.Uint64(64)
                    rd_p, rd_g = ld_v2_u64(d_addr)
                    rd_m, rd_v = ld_v2_u64(d_addr + cutlass.Uint64(16))
                    if cutlass.const_expr(use_master):
                        rd_w, rd_meta = ld_v2_u64(d_addr + cutlass.Uint64(32))
                        numel = cutlass.Uint32(rd_meta & cutlass.Uint64(0xFFFFFFFF))
                        flags = cutlass.Uint32(rd_meta >> cutlass.Uint64(32))
                    else:
                        numel, flags = ld_v2_u32(d_addr + cutlass.Uint64(40))
                    lr_scale, wd_scale = ld_v2_f32(d_addr + cutlass.Uint64(48))
                    lr_eff = lr_base * lr_scale
                    neg_lr_eff = cutlass.Float32(0.0) - lr_eff
                    decay = cutlass.Float32(1.0) - lr_eff * (p_wd * wd_scale)

                lchunk = c - prev_end
                elem0 = (lchunk << cutlass.Uint32(10)) + (cutlass.Uint32(tidx) << cutlass.Uint32(2))
                if elem0 < numel:
                    rem = numel - elem0
                    is_aln = (flags & cutlass.Uint32(2)) != cutlass.Uint32(0)
                    off4 = cutlass.Uint64(elem0) * cutlass.Uint64(4)

                    if rem >= cutlass.Uint32(4) and is_aln:
                        g0 = cutlass.Float32(0.0)
                        g1 = cutlass.Float32(0.0)
                        g2 = cutlass.Float32(0.0)
                        g3 = cutlass.Float32(0.0)
                        if cutlass.const_expr(g_bf16):
                            pk0, pk1 = ld_v2_u32(rd_g + (off4 >> cutlass.Uint64(1)))
                            g0, g1 = unpack_bf16x2(pk0)
                            g2, g3 = unpack_bf16x2(pk1)
                        elif cutlass.const_expr(g_f16):
                            pk0, pk1 = ld_v2_u32(rd_g + (off4 >> cutlass.Uint64(1)))
                            g0, g1 = unpack_f16x2(pk0)
                            g2, g3 = unpack_f16x2(pk1)
                        else:
                            g0, g1, g2, g3 = ld_v4_f32(rd_g + off4)

                        m_addr = rd_m + off4
                        m0, m1, m2, m3 = ld_v4_f32(m_addr)
                        g0 = g0 * clip_s
                        g1 = g1 * clip_s
                        g2 = g2 * clip_s
                        g3 = g3 * clip_s
                        m0 = fma_rn_f32(one_m_b1, g0, p_b1 * m0)
                        m1 = fma_rn_f32(one_m_b1, g1, p_b1 * m1)
                        m2 = fma_rn_f32(one_m_b1, g2, p_b1 * m2)
                        m3 = fma_rn_f32(one_m_b1, g3, p_b1 * m3)
                        st_v4_f32(m_addr, m0, m1, m2, m3)
                        m0 = m0 * inv_bc1
                        m1 = m1 * inv_bc1
                        m2 = m2 * inv_bc1
                        m3 = m3 * inv_bc1

                        v_addr = rd_v + off4
                        v0, v1, v2, v3 = ld_v4_f32(v_addr)
                        v0 = fma_rn_f32(one_m_b2, g0 * g0, p_b2 * v0)
                        v1 = fma_rn_f32(one_m_b2, g1 * g1, p_b2 * v1)
                        v2 = fma_rn_f32(one_m_b2, g2 * g2, p_b2 * v2)
                        v3 = fma_rn_f32(one_m_b2, g3 * g3, p_b2 * v3)
                        st_v4_f32(v_addr, v0, v1, v2, v3)

                        # Pre-issue weight load before sqrt/div to hide DRAM latency
                        w0 = cutlass.Float32(0.0)
                        w1 = cutlass.Float32(0.0)
                        w2 = cutlass.Float32(0.0)
                        w3 = cutlass.Float32(0.0)
                        wpk0 = cutlass.Uint32(0)
                        wpk1 = cutlass.Uint32(0)
                        w_addr = cutlass.Uint64(0)
                        if cutlass.const_expr(p_f32):
                            w_addr = rd_p + off4
                            w0, w1, w2, w3 = ld_v4_f32(w_addr)
                        elif cutlass.const_expr(use_master):
                            w_addr = rd_w + off4
                            w0, w1, w2, w3 = ld_v4_f32(w_addr)
                        else:
                            w_addr = rd_p + (off4 >> cutlass.Uint64(1))
                            wpk0, wpk1 = ld_v2_u32(w_addr)

                        v0 = ao.sqrt_rn_f32(v0 * inv_bc2) + p_eps
                        v1 = ao.sqrt_rn_f32(v1 * inv_bc2) + p_eps
                        v2 = ao.sqrt_rn_f32(v2 * inv_bc2) + p_eps
                        v3 = ao.sqrt_rn_f32(v3 * inv_bc2) + p_eps
                        m0 = div_rn_f32(m0, v0)
                        m1 = div_rn_f32(m1, v1)
                        m2 = div_rn_f32(m2, v2)
                        m3 = div_rn_f32(m3, v3)

                        if cutlass.const_expr((not p_f32) and (not use_master)):
                            if cutlass.const_expr(p_bf16):
                                w0, w1 = unpack_bf16x2(wpk0)
                                w2, w3 = unpack_bf16x2(wpk1)
                            else:
                                w0, w1 = unpack_f16x2(wpk0)
                                w2, w3 = unpack_f16x2(wpk1)

                        w0 = fma_rn_f32(neg_lr_eff, m0, w0 * decay)
                        w1 = fma_rn_f32(neg_lr_eff, m1, w1 * decay)
                        w2 = fma_rn_f32(neg_lr_eff, m2, w2 * decay)
                        w3 = fma_rn_f32(neg_lr_eff, m3, w3 * decay)

                        if cutlass.const_expr(p_f32):
                            st_v4_f32(w_addr, w0, w1, w2, w3)
                        elif cutlass.const_expr(use_master):
                            st_v4_f32(w_addr, w0, w1, w2, w3)
                            p_addr = rd_p + (off4 >> cutlass.Uint64(1))
                            if cutlass.const_expr(p_bf16):
                                st_v2_b32(p_addr, cvt_rn_bf16x2(w0, w1), cvt_rn_bf16x2(w2, w3))
                            else:
                                st_v2_b32(p_addr, cvt_rn_f16x2(w0, w1), cvt_rn_f16x2(w2, w3))
                        else:
                            if cutlass.const_expr(p_bf16):
                                st_v2_b32(w_addr, cvt_rn_bf16x2(w0, w1), cvt_rn_bf16x2(w2, w3))
                            else:
                                st_v2_b32(w_addr, cvt_rn_f16x2(w0, w1), cvt_rn_f16x2(w2, w3))
                    else:
                        cnt = rem
                        if cnt > cutlass.Uint32(4):
                            cnt = cutlass.Uint32(4)
                        j = cutlass.Uint32(0)
                        s_off4 = off4
                        while j < cnt:
                            gv = cutlass.Float32(0.0)
                            if cutlass.const_expr(g_bf16):
                                gv = cvt_f32_bf16(ld_u16(rd_g + (s_off4 >> cutlass.Uint64(1))))
                            elif cutlass.const_expr(g_f16):
                                gv = cvt_f32_f16(ld_u16(rd_g + (s_off4 >> cutlass.Uint64(1))))
                            else:
                                gv = ld_f32(rd_g + s_off4)
                            gv = gv * clip_s

                            ms_addr = rd_m + s_off4
                            mv = fma_rn_f32(one_m_b1, gv, p_b1 * ld_f32(ms_addr))
                            st_f32(ms_addr, mv)
                            mv = mv * inv_bc1

                            vs_addr = rd_v + s_off4
                            vv = fma_rn_f32(one_m_b2, gv * gv, p_b2 * ld_f32(vs_addr))
                            st_f32(vs_addr, vv)
                            upd = div_rn_f32(mv, ao.sqrt_rn_f32(vv * inv_bc2) + p_eps)

                            if cutlass.const_expr(p_f32):
                                ps_addr = rd_p + s_off4
                                wv = fma_rn_f32(neg_lr_eff, upd, ld_f32(ps_addr) * decay)
                                st_f32(ps_addr, wv)
                            elif cutlass.const_expr(use_master):
                                ws_addr = rd_w + s_off4
                                wv = fma_rn_f32(neg_lr_eff, upd, ld_f32(ws_addr) * decay)
                                st_f32(ws_addr, wv)
                                ps_addr = rd_p + (s_off4 >> cutlass.Uint64(1))
                                if cutlass.const_expr(p_bf16):
                                    st_u16(ps_addr, cvt_rn_bf16(wv))
                                else:
                                    st_u16(ps_addr, cvt_rn_f16(wv))
                            else:
                                ps_addr = rd_p + (s_off4 >> cutlass.Uint64(1))
                                if cutlass.const_expr(p_bf16):
                                    wv = fma_rn_f32(neg_lr_eff, upd, cvt_f32_bf16(ld_u16(ps_addr)) * decay)
                                    st_u16(ps_addr, cvt_rn_bf16(wv))
                                else:
                                    wv = fma_rn_f32(neg_lr_eff, upd, cvt_f32_f16(ld_u16(ps_addr)) * decay)
                                    st_u16(ps_addr, cvt_rn_f16(wv))

                            s_off4 = s_off4 + cutlass.Uint64(4)
                            j = j + cutlass.Uint32(1)

                c = c + grid_stride

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_lr: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_wd: cutlass.Float32,
        p_b1: cutlass.Float32,
        p_b2: cutlass.Float32,
        p_eps: cutlass.Float32,
        p_found_inf: cutlass.Uint64,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        sleek_mt_adamw_k(
            p_desc,
            p_ends,
            p_lr,
            p_inv_bc1,
            p_inv_bc2,
            p_clip_scale,
            p_n_tensors,
            p_total_chunks,
            p_wd,
            p_b1,
            p_b2,
            p_eps,
            p_found_inf,
        ).launch(
            grid=(grid_x, 1, 1),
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
        cutlass.Uint32(1),
        cutlass.Float32(0.01),
        cutlass.Float32(0.9),
        cutlass.Float32(0.999),
        cutlass.Float32(1e-8),
        cutlass.Uint64(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"mode": mode, "dt_g": dt_g, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Masterless BF16 Stochastic-Rounding AdamW Factory
# ---------------------------------------------------------------------------


def make_adamw_bf16_sr_kernel(
    dt_g: str = "bfloat16",
    use_hw_cvt_rs: bool = False,
    with_lr_scale: bool = False,
    device_seed: bool = False,
    with_found_inf: bool = False,
    pdl: bool = True,
):
    """CuTe DSL factory for Masterless BF16 Stochastic-Rounding ``AdamW`` (exact ``lowbias32`` + ``cvt_rs_bf16x2``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_f32 = ops.ld_f32
    ld_u16 = ops.ld_u16
    st_f32 = ops.st_f32
    st_u16 = ops.st_u16
    div_rn_f32 = ops.div_rn_f32
    fma_rn_f32 = ops.fma_rn_f32
    cvt_f32_bf16 = ops.cvt_f32_bf16
    cvt_f32_f16 = ops.cvt_f32_f16

    hw_rs = bool(use_hw_cvt_rs)
    use_pdl = bool(pdl)
    g_bf16 = dt_g == "bfloat16"
    g_f16 = dt_g == "float16"
    has_lrs = bool(with_lr_scale)
    has_dseed = bool(device_seed)
    has_finf = bool(with_found_inf)

    @cute.jit
    def _sr_body(
        p_param: cutlass.Uint64,
        p_grad: cutlass.Uint64,
        p_m: cutlass.Uint64,
        p_v: cutlass.Uint64,
        p_lr: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_step_u32: cutlass.Uint64,
        p_numel: cutlass.Uint32,
        seed_u64: cutlass.Uint64,
        seed_u32: cutlass.Uint32,
        p_param_id: cutlass.Uint32,
        p_lr_scale: cutlass.Float32,
        p_wd: cutlass.Float32,
        p_b1: cutlass.Float32,
        p_b2: cutlass.Float32,
        p_eps: cutlass.Float32,
        p_found_inf: cutlass.Uint64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = cutlass.Uint32(bidx) * cutlass.Uint32(bdim) + cutlass.Uint32(tidx)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        skip = cutlass.Uint32(0)
        if cutlass.const_expr(has_finf):
            if p_found_inf != cutlass.Uint64(0):
                skip = ld_u32(p_found_inf)

        if skip == cutlass.Uint32(0) and idx < p_numel:
            lr_val = ld_f32(p_lr)
            if cutlass.const_expr(has_lrs):
                lr_val = lr_val * p_lr_scale
            inv_bc1 = ld_f32(p_inv_bc1)
            inv_bc2 = ld_f32(p_inv_bc2)
            clip_s = ld_f32(p_clip_scale)
            step = ld_u32(p_step_u32)
            seed = seed_u32
            if cutlass.const_expr(has_dseed):
                seed = ld_u32(seed_u64)

            one_m_b1 = cutlass.Float32(1.0) - p_b1
            one_m_b2 = cutlass.Float32(1.0) - p_b2
            decay = cutlass.Float32(1.0) - lr_val * p_wd

            off2 = cutlass.Uint64(idx) * cutlass.Uint64(2)
            off4 = cutlass.Uint64(idx) * cutlass.Uint64(4)
            pval = cvt_f32_bf16(ld_u16(p_param + off2))

            gval = cutlass.Float32(0.0)
            if cutlass.const_expr(g_bf16):
                gval = cvt_f32_bf16(ld_u16(p_grad + off2))
            elif cutlass.const_expr(g_f16):
                gval = cvt_f32_f16(ld_u16(p_grad + off2))
            else:
                gval = ld_f32(p_grad + off4)
            gval = gval * clip_s

            m_addr = p_m + off4
            mv = fma_rn_f32(one_m_b1, gval, p_b1 * ld_f32(m_addr))
            st_f32(m_addr, mv)

            v_addr = p_v + off4
            vv = fma_rn_f32(one_m_b2, gval * gval, p_b2 * ld_f32(v_addr))
            st_f32(v_addr, vv)

            m_hat = mv * inv_bc1
            v_hat = vv * inv_bc2
            denom = ao.sqrt_rn_f32(v_hat) + p_eps
            upd = div_rn_f32(m_hat, denom)
            p_new = fma_rn_f32(lr_val, cutlass.Float32(0.0) - upd, pval * decay)

            rng_u0 = ao.lowbias32(seed, step, p_param_id, idx, cutlass.Uint32(0))
            pk = ao.cvt_rs_bf16x2(p_new, p_new, rng_u0, use_hw=hw_rs)
            st_u16(p_param + off2, cutlass.Uint16(pk & cutlass.Uint32(0xFFFF)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    # Exact ABI wrappers matching every (with_lr_scale, device_seed, with_found_inf) variant
    if has_lrs and has_dseed and has_finf:

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, cutlass.Uint32(0), p_param_id, p_lr_scale,
                p_wd, p_b1, p_b2, p_eps, p_found_inf,
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, p_param_id, p_lr_scale, p_wd, p_b1, p_b2, p_eps, p_found_inf,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cutlass.Float32(1.0), cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Uint64(0), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif has_lrs and has_dseed and (not has_finf):

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, cutlass.Uint32(0), p_param_id, p_lr_scale,
                p_wd, p_b1, p_b2, p_eps, cutlass.Uint64(0),
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, p_param_id, p_lr_scale, p_wd, p_b1, p_b2, p_eps,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cutlass.Float32(1.0), cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif has_lrs and (not has_dseed) and has_finf:

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, cutlass.Uint64(0), p_seed, p_param_id, p_lr_scale,
                p_wd, p_b1, p_b2, p_eps, p_found_inf,
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed, p_param_id, p_lr_scale, p_wd, p_b1, p_b2, p_eps, p_found_inf,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint32(0), cutlass.Uint32(1),
            cutlass.Float32(1.0), cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Uint64(0), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif has_lrs and (not has_dseed) and (not has_finf):

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, cutlass.Uint64(0), p_seed, p_param_id, p_lr_scale,
                p_wd, p_b1, p_b2, p_eps, cutlass.Uint64(0),
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_lr_scale: cutlass.Float32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed, p_param_id, p_lr_scale, p_wd, p_b1, p_b2, p_eps,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint32(0), cutlass.Uint32(1),
            cutlass.Float32(1.0), cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif (not has_lrs) and has_dseed and has_finf:

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, cutlass.Uint32(0), p_param_id, cutlass.Float32(1.0),
                p_wd, p_b1, p_b2, p_eps, p_found_inf,
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, p_param_id, p_wd, p_b1, p_b2, p_eps, p_found_inf,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Uint64(0), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif (not has_lrs) and has_dseed and (not has_finf):

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, cutlass.Uint32(0), p_param_id, cutlass.Float32(1.0),
                p_wd, p_b1, p_b2, p_eps, cutlass.Uint64(0),
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed_u32: cutlass.Uint64,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed_u32, p_param_id, p_wd, p_b1, p_b2, p_eps,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    elif (not has_lrs) and (not has_dseed) and has_finf:

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, cutlass.Uint64(0), p_seed, p_param_id, cutlass.Float32(1.0),
                p_wd, p_b1, p_b2, p_eps, p_found_inf,
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            p_found_inf: cutlass.Uint64,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed, p_param_id, p_wd, p_b1, p_b2, p_eps, p_found_inf,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint32(0), cutlass.Uint32(1),
            cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Uint64(0), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
    else:

        @cute.kernel
        def sleek_adamw_bf16_sr_k(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
        ):
            _sr_body(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, cutlass.Uint64(0), p_seed, p_param_id, cutlass.Float32(1.0),
                p_wd, p_b1, p_b2, p_eps, cutlass.Uint64(0),
            )

        @cute.jit
        def _launch(
            p_param: cutlass.Uint64,
            p_grad: cutlass.Uint64,
            p_m: cutlass.Uint64,
            p_v: cutlass.Uint64,
            p_lr: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_step_u32: cutlass.Uint64,
            p_numel: cutlass.Uint32,
            p_seed: cutlass.Uint32,
            p_param_id: cutlass.Uint32,
            p_wd: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            p_eps: cutlass.Float32,
            grid_x: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            sleek_adamw_bf16_sr_k(
                p_param, p_grad, p_m, p_v, p_lr, p_inv_bc1, p_inv_bc2, p_clip_scale,
                p_step_u32, p_numel, p_seed, p_param_id, p_wd, p_b1, p_b2, p_eps,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint32(1), cutlass.Uint32(0), cutlass.Uint32(1),
            cutlass.Float32(0.01), cutlass.Float32(0.9), cutlass.Float32(0.999),
            cutlass.Float32(1e-8), cutlass.Int32(1), cuda_driver.CUstream(0),
        )

    return _launch, fake_args, {
        "dt_g": dt_g,
        "use_hw_cvt_rs": hw_rs,
        "with_lr_scale": has_lrs,
        "device_seed": has_dseed,
        "with_found_inf": has_finf,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 3. 1-Thread GPU tick_u32 Factory
# ---------------------------------------------------------------------------


def make_tick_u32_kernel(with_clip: bool = False, with_grad_scale: bool = False, pdl: bool = True):
    """CuTe DSL factory for 1-thread GPU ``tick_u32`` step / bias-correction / clip / grad_scale kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    st_u32 = ops.st_u32
    ld_f32 = ops.ld_f32
    st_f32 = ops.st_f32
    div_rn_f32 = ops.div_rn_f32

    use_pdl = bool(pdl)
    has_clip = bool(with_clip)
    has_gs = bool(with_grad_scale)

    @cute.jit
    def _tick_body(
        p_step_u32: cutlass.Uint64,
        p_b1p: cutlass.Uint64,
        p_b2p: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_inv_bc2_next: cutlass.Uint64,
        p_total_sq: cutlass.Uint64,
        p_grad_norm: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_max_norm: cutlass.Float32,
        p_grad_scale: cutlass.Float32,
        p_b1: cutlass.Float32,
        p_b2: cutlass.Float32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        st = ld_u32(p_step_u32) + cutlass.Uint32(1)
        st_u32(p_step_u32, st)

        b1p = ld_f32(p_b1p) * p_b1
        st_f32(p_b1p, b1p)
        b2p = ld_f32(p_b2p) * p_b2
        st_f32(p_b2p, b2p)

        st_f32(p_inv_bc1, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b1p))
        st_f32(p_inv_bc2, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b2p))
        st_f32(p_inv_bc2_next, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b2p * p_b2))

        if cutlass.const_expr(has_clip):
            gn = ao.sqrt_rn_f32(ld_f32(p_total_sq))
            if cutlass.const_expr(has_gs):
                gn = gn * p_grad_scale
            st_f32(p_grad_norm, gn)
            cs = cutlass.Float32(1.0)
            if gn > p_max_norm:
                cs = div_rn_f32(p_max_norm, gn + cutlass.Float32(1e-6))
            if cutlass.const_expr(has_gs):
                cs = cs * p_grad_scale
            st_f32(p_clip_scale, cs)
        elif cutlass.const_expr(has_gs):
            st_f32(p_clip_scale, p_grad_scale)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    if has_clip and has_gs:

        @cute.kernel
        def sleek_opt_tick_k(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_total_sq: cutlass.Uint64,
            p_grad_norm: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_max_norm: cutlass.Float32,
            p_grad_scale: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
        ):
            _tick_body(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                p_total_sq, p_grad_norm, p_clip_scale, p_max_norm, p_grad_scale, p_b1, p_b2,
            )

        @cute.jit
        def _launch(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_total_sq: cutlass.Uint64,
            p_grad_norm: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_max_norm: cutlass.Float32,
            p_grad_scale: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            stream: cuda_driver.CUstream,
        ):
            sleek_opt_tick_k(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                p_total_sq, p_grad_norm, p_clip_scale, p_max_norm, p_grad_scale, p_b1, p_b2,
            ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Float32(1.0), cutlass.Float32(1.0),
            cutlass.Float32(0.9), cutlass.Float32(0.999), cuda_driver.CUstream(0),
        )
    elif has_clip and (not has_gs):

        @cute.kernel
        def sleek_opt_tick_k(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_total_sq: cutlass.Uint64,
            p_grad_norm: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_max_norm: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
        ):
            _tick_body(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                p_total_sq, p_grad_norm, p_clip_scale, p_max_norm, cutlass.Float32(1.0), p_b1, p_b2,
            )

        @cute.jit
        def _launch(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_total_sq: cutlass.Uint64,
            p_grad_norm: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_max_norm: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            stream: cuda_driver.CUstream,
        ):
            sleek_opt_tick_k(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                p_total_sq, p_grad_norm, p_clip_scale, p_max_norm, p_b1, p_b2,
            ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Float32(1.0),
            cutlass.Float32(0.9), cutlass.Float32(0.999), cuda_driver.CUstream(0),
        )
    elif (not has_clip) and has_gs:

        @cute.kernel
        def sleek_opt_tick_k(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_grad_scale: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
        ):
            _tick_body(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                cutlass.Uint64(0), cutlass.Uint64(0), p_clip_scale, cutlass.Float32(0.0), p_grad_scale, p_b1, p_b2,
            )

        @cute.jit
        def _launch(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_clip_scale: cutlass.Uint64,
            p_grad_scale: cutlass.Float32,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            stream: cuda_driver.CUstream,
        ):
            sleek_opt_tick_k(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                p_clip_scale, p_grad_scale, p_b1, p_b2,
            ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Float32(1.0),
            cutlass.Float32(0.9), cutlass.Float32(0.999), cuda_driver.CUstream(0),
        )
    else:

        @cute.kernel
        def sleek_opt_tick_k(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
        ):
            _tick_body(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
                cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Float32(0.0), cutlass.Float32(1.0), p_b1, p_b2,
            )

        @cute.jit
        def _launch(
            p_step_u32: cutlass.Uint64,
            p_b1p: cutlass.Uint64,
            p_b2p: cutlass.Uint64,
            p_inv_bc1: cutlass.Uint64,
            p_inv_bc2: cutlass.Uint64,
            p_inv_bc2_next: cutlass.Uint64,
            p_b1: cutlass.Float32,
            p_b2: cutlass.Float32,
            stream: cuda_driver.CUstream,
        ):
            sleek_opt_tick_k(
                p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next, p_b1, p_b2,
            ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream, use_pdl=use_pdl)

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Float32(0.9), cutlass.Float32(0.999), cuda_driver.CUstream(0),
        )

    return _launch, fake_args, {"with_clip": has_clip, "with_grad_scale": has_gs, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. Persistent Multi-Tensor FP32 Grad Accum & Grad Scale Factories
# ---------------------------------------------------------------------------


def make_mt_grad_accum_f32_kernel(pdl: bool = True, use_f32x2: bool = True):
    """CuTe DSL factory for 1-launch persistent multi-tensor FP32 grad accum (``dst[i] += src[i]``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_f32 = ops.ld_f32
    ld_u16 = ops.ld_u16
    st_f32 = ops.st_f32
    ld_v2_u64 = ops.ld_v2_u64
    ld_v2_u32 = ops.ld_v2_u32
    ld_v4_f32 = ops.ld_v4_f32
    st_v4_f32 = ops.st_v4_f32
    add_rn_f32x2 = ops.add_rn_f32x2
    cvt_f32_bf16 = ops.cvt_f32_bf16
    cvt_f32_f16 = ops.cvt_f32_f16
    unpack_bf16x2 = ops.unpack_bf16x2
    unpack_f16x2 = ops.unpack_f16x2

    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)

    @cute.kernel
    def sleek_mt_grad_accum_f32_k(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        c = cutlass.Uint32(bidx)
        grid_stride = cutlass.Uint32(gdim)
        cur_t = cutlass.Uint32(0)
        cur_end = cutlass.Uint32(0)
        prev_end = cutlass.Uint32(0)
        rd_dst = cutlass.Uint64(0)
        rd_src = cutlass.Uint64(0)
        numel = cutlass.Uint32(0)
        flags = cutlass.Uint32(0)

        while c < p_total_chunks:
            if c >= cur_end:
                lo = cutlass.Uint32(0)
                if cur_end != cutlass.Uint32(0):
                    lo = cur_t + cutlass.Uint32(1)
                hi = p_n_tensors - cutlass.Uint32(1)
                while lo < hi:
                    mid = (lo + hi) >> cutlass.Uint32(1)
                    mval = ld_u32(p_ends + cutlass.Uint64(mid) * cutlass.Uint64(4))
                    if c < mval:
                        hi = mid
                    else:
                        lo = mid + cutlass.Uint32(1)
                cur_t = lo
                end_addr = p_ends + cutlass.Uint64(cur_t) * cutlass.Uint64(4)
                cur_end = ld_u32(end_addr)
                prev_end = cutlass.Uint32(0)
                if cur_t != cutlass.Uint32(0):
                    prev_end = ld_u32(end_addr - cutlass.Uint64(4))

                d_addr = p_desc + cutlass.Uint64(cur_t) * cutlass.Uint64(32)
                rd_dst, rd_src = ld_v2_u64(d_addr)
                numel, flags = ld_v2_u32(d_addr + cutlass.Uint64(16))

            lchunk = c - prev_end
            elem0 = (lchunk << cutlass.Uint32(10)) + (cutlass.Uint32(tidx) << cutlass.Uint32(2))
            if elem0 < numel:
                rem = numel - elem0
                is_bf16 = (flags & cutlass.Uint32(1)) != cutlass.Uint32(0)
                is_aln = (flags & cutlass.Uint32(2)) != cutlass.Uint32(0)
                is_f16 = (flags & cutlass.Uint32(4)) != cutlass.Uint32(0)
                off4 = cutlass.Uint64(elem0) * cutlass.Uint64(4)
                ptr_d = rd_dst + off4

                if rem >= cutlass.Uint32(4) and is_aln:
                    a0, a1, a2, a3 = ld_v4_f32(ptr_d)
                    b0 = cutlass.Float32(0.0)
                    b1 = cutlass.Float32(0.0)
                    b2 = cutlass.Float32(0.0)
                    b3 = cutlass.Float32(0.0)
                    if is_bf16:
                        u0, u1 = ld_v2_u32(rd_src + (off4 >> cutlass.Uint64(1)))
                        b0, b1 = unpack_bf16x2(u0)
                        b2, b3 = unpack_bf16x2(u1)
                    elif is_f16:
                        u0, u1 = ld_v2_u32(rd_src + (off4 >> cutlass.Uint64(1)))
                        b0, b1 = unpack_f16x2(u0)
                        b2, b3 = unpack_f16x2(u1)
                    else:
                        b0, b1, b2, b3 = ld_v4_f32(rd_src + off4)

                    if cutlass.const_expr(f32x2):
                        a0, a1 = add_rn_f32x2(a0, a1, b0, b1)
                        a2, a3 = add_rn_f32x2(a2, a3, b2, b3)
                    else:
                        a0 = a0 + b0
                        a1 = a1 + b1
                        a2 = a2 + b2
                        a3 = a3 + b3
                    st_v4_f32(ptr_d, a0, a1, a2, a3)
                else:
                    cnt = rem
                    if cnt > cutlass.Uint32(4):
                        cnt = cutlass.Uint32(4)
                    j = cutlass.Uint32(0)
                    pd = ptr_d
                    if is_bf16:
                        ps = rd_src + (off4 >> cutlass.Uint64(1))
                        while j < cnt:
                            st_f32(pd, ld_f32(pd) + cvt_f32_bf16(ld_u16(ps)))
                            pd = pd + cutlass.Uint64(4)
                            ps = ps + cutlass.Uint64(2)
                            j = j + cutlass.Uint32(1)
                    elif is_f16:
                        ps = rd_src + (off4 >> cutlass.Uint64(1))
                        while j < cnt:
                            st_f32(pd, ld_f32(pd) + cvt_f32_f16(ld_u16(ps)))
                            pd = pd + cutlass.Uint64(4)
                            ps = ps + cutlass.Uint64(2)
                            j = j + cutlass.Uint32(1)
                    else:
                        ps = rd_src + off4
                        while j < cnt:
                            st_f32(pd, ld_f32(pd) + ld_f32(ps))
                            pd = pd + cutlass.Uint64(4)
                            ps = ps + cutlass.Uint64(4)
                            j = j + cutlass.Uint32(1)

            c = c + grid_stride

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        sleek_mt_grad_accum_f32_k(p_desc, p_ends, p_n_tensors, p_total_chunks).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl, "use_f32x2": f32x2}


def make_mt_grad_scale_f32_kernel(pdl: bool = True, use_f32x2: bool = True):
    """CuTe DSL factory for 1-launch persistent multi-tensor FP32 grad scale (``dst[i] *= scale``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_f32 = ops.ld_f32
    st_f32 = ops.st_f32
    ld_v2_u64 = ops.ld_v2_u64
    ld_v4_f32 = ops.ld_v4_f32
    st_v4_f32 = ops.st_v4_f32
    mul_rn_f32x2 = ops.mul_rn_f32x2

    use_pdl = bool(pdl)
    f32x2 = bool(use_f32x2)

    @cute.kernel
    def sleek_mt_grad_scale_f32_k(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        c = cutlass.Uint32(bidx)
        grid_stride = cutlass.Uint32(gdim)
        cur_t = cutlass.Uint32(0)
        cur_end = cutlass.Uint32(0)
        prev_end = cutlass.Uint32(0)
        rd_dst = cutlass.Uint64(0)
        numel = cutlass.Uint32(0)
        flags = cutlass.Uint32(0)

        while c < p_total_chunks:
            if c >= cur_end:
                lo = cutlass.Uint32(0)
                if cur_end != cutlass.Uint32(0):
                    lo = cur_t + cutlass.Uint32(1)
                hi = p_n_tensors - cutlass.Uint32(1)
                while lo < hi:
                    mid = (lo + hi) >> cutlass.Uint32(1)
                    mval = ld_u32(p_ends + cutlass.Uint64(mid) * cutlass.Uint64(4))
                    if c < mval:
                        hi = mid
                    else:
                        lo = mid + cutlass.Uint32(1)
                cur_t = lo
                end_addr = p_ends + cutlass.Uint64(cur_t) * cutlass.Uint64(4)
                cur_end = ld_u32(end_addr)
                prev_end = cutlass.Uint32(0)
                if cur_t != cutlass.Uint32(0):
                    prev_end = ld_u32(end_addr - cutlass.Uint64(4))

                d_addr = p_desc + cutlass.Uint64(cur_t) * cutlass.Uint64(16)
                rd_dst, rd_meta = ld_v2_u64(d_addr)
                numel = cutlass.Uint32(rd_meta & cutlass.Uint64(0xFFFFFFFF))
                flags = cutlass.Uint32(rd_meta >> cutlass.Uint64(32))

            lchunk = c - prev_end
            elem0 = (lchunk << cutlass.Uint32(10)) + (cutlass.Uint32(tidx) << cutlass.Uint32(2))
            if elem0 < numel:
                rem = numel - elem0
                is_aln = (flags & cutlass.Uint32(2)) != cutlass.Uint32(0)
                ptr_d = rd_dst + cutlass.Uint64(elem0) * cutlass.Uint64(4)

                if rem >= cutlass.Uint32(4) and is_aln:
                    a0, a1, a2, a3 = ld_v4_f32(ptr_d)
                    if cutlass.const_expr(f32x2):
                        a0, a1 = mul_rn_f32x2(a0, a1, p_scale, p_scale)
                        a2, a3 = mul_rn_f32x2(a2, a3, p_scale, p_scale)
                    else:
                        a0 = a0 * p_scale
                        a1 = a1 * p_scale
                        a2 = a2 * p_scale
                        a3 = a3 * p_scale
                    st_v4_f32(ptr_d, a0, a1, a2, a3)
                else:
                    cnt = rem
                    if cnt > cutlass.Uint32(4):
                        cnt = cutlass.Uint32(4)
                    j = cutlass.Uint32(0)
                    pd = ptr_d
                    while j < cnt:
                        st_f32(pd, ld_f32(pd) * p_scale)
                        pd = pd + cutlass.Uint64(4)
                        j = j + cutlass.Uint32(1)

            c = c + grid_stride

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        sleek_mt_grad_scale_f32_k(p_desc, p_ends, p_n_tensors, p_total_chunks, p_scale).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl, "use_f32x2": f32x2}


# ---------------------------------------------------------------------------
# 5. 1-Thread GPU Scalar Loss Accumulator Factory
# ---------------------------------------------------------------------------


def make_loss_accum_f32_kernel(pdl: bool = True):
    """CuTe DSL factory for 1-thread GPU scalar loss accumulation/reset kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_f32 = ops.ld_f32
    ld_u16 = ops.ld_u16
    st_f32 = ops.st_f32
    fma_rn_f32 = ops.fma_rn_f32
    cvt_f32_bf16 = ops.cvt_f32_bf16
    cvt_f32_f16 = ops.cvt_f32_f16

    use_pdl = bool(pdl)

    @cute.kernel
    def sleek_loss_accum_f32_k(
        p_loss_acc: cutlass.Uint64,
        p_loss_src: cutlass.Uint64,
        p_scale: cutlass.Float32,
        p_mode: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        op = p_mode & cutlass.Uint32(3)
        if op == cutlass.Uint32(2):
            acc = ld_f32(p_loss_acc)
            st_f32(p_loss_src, acc)
            st_f32(p_loss_acc, cutlass.Float32(0.0))
        else:
            val = cutlass.Float32(0.0)
            if (p_mode & cutlass.Uint32(4)) != cutlass.Uint32(0):
                val = cvt_f32_bf16(ld_u16(p_loss_src))
            elif (p_mode & cutlass.Uint32(8)) != cutlass.Uint32(0):
                val = cvt_f32_f16(ld_u16(p_loss_src))
            else:
                val = ld_f32(p_loss_src)

            if op == cutlass.Uint32(1):
                st_f32(p_loss_acc, val * p_scale)
            else:
                acc = ld_f32(p_loss_acc)
                st_f32(p_loss_acc, fma_rn_f32(val, p_scale, acc))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_loss_acc: cutlass.Uint64,
        p_loss_src: cutlass.Uint64,
        p_scale: cutlass.Float32,
        p_mode: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        sleek_loss_accum_f32_k(p_loss_acc, p_loss_src, p_scale, p_mode).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 6. Multi-Tensor Global L2 Grad Sum-of-Squares Stage 1 & Stage 2 Factories
# ---------------------------------------------------------------------------


def make_mt_grad_sumsq_s1_kernel(pdl: bool = True):
    """CuTe DSL factory for Stage-1 persistent multi-tensor global L2 grad sumsq + Inf/NaN detector."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_f32 = ops.ld_f32
    ld_u16 = ops.ld_u16
    st_u32 = ops.st_u32
    st_f32 = ops.st_f32
    ld_v2_u64 = ops.ld_v2_u64
    ld_v2_u32 = ops.ld_v2_u32
    ld_v4_f32 = ops.ld_v4_f32
    fma_rn_f32 = ops.fma_rn_f32
    cvt_f32_bf16 = ops.cvt_f32_bf16
    cvt_f32_f16 = ops.cvt_f32_f16
    unpack_bf16x2 = ops.unpack_bf16x2
    unpack_f16x2 = ops.unpack_f16x2
    is_finite_f32 = ops.is_finite_f32

    use_pdl = bool(pdl)

    @cute.kernel
    def sleek_mt_grad_sumsq_s1_k(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_part_sq: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_inv_scale: cutlass.Uint64,
        p_found_inf: cutlass.Uint64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        smem = cutlass.utils.SmemAllocator()
        sm_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        inv_s = cutlass.Float32(1.0)
        if p_inv_scale != cutlass.Uint64(0):
            inv_s = ld_f32(p_inv_scale)

        all_fin = cutlass.Uint32(1)
        acc = cutlass.Float32(0.0)

        c = cutlass.Uint32(bidx)
        grid_stride = cutlass.Uint32(gdim)
        cur_t = cutlass.Uint32(0)
        cur_end = cutlass.Uint32(0)
        prev_end = cutlass.Uint32(0)
        rd_g = cutlass.Uint64(0)
        numel = cutlass.Uint32(0)
        flags = cutlass.Uint32(0)

        while c < p_total_chunks:
            if c >= cur_end:
                lo = cutlass.Uint32(0)
                if cur_end != cutlass.Uint32(0):
                    lo = cur_t + cutlass.Uint32(1)
                hi = p_n_tensors - cutlass.Uint32(1)
                while lo < hi:
                    mid = (lo + hi) >> cutlass.Uint32(1)
                    mval = ld_u32(p_ends + cutlass.Uint64(mid) * cutlass.Uint64(4))
                    if c < mval:
                        hi = mid
                    else:
                        lo = mid + cutlass.Uint32(1)
                cur_t = lo
                end_addr = p_ends + cutlass.Uint64(cur_t) * cutlass.Uint64(4)
                cur_end = ld_u32(end_addr)
                prev_end = cutlass.Uint32(0)
                if cur_t != cutlass.Uint32(0):
                    prev_end = ld_u32(end_addr - cutlass.Uint64(4))

                d_addr = p_desc + cutlass.Uint64(cur_t) * cutlass.Uint64(16)
                rd_g, rd_meta = ld_v2_u64(d_addr)
                numel = cutlass.Uint32(rd_meta & cutlass.Uint64(0xFFFFFFFF))
                flags = cutlass.Uint32(rd_meta >> cutlass.Uint64(32))

            lchunk = c - prev_end
            elem0 = (lchunk << cutlass.Uint32(10)) + (cutlass.Uint32(tidx) << cutlass.Uint32(2))
            if elem0 < numel:
                rem = numel - elem0
                is_bf16 = (flags & cutlass.Uint32(1)) != cutlass.Uint32(0)
                is_aln = (flags & cutlass.Uint32(2)) != cutlass.Uint32(0)
                is_f16 = (flags & cutlass.Uint32(4)) != cutlass.Uint32(0)
                off4 = cutlass.Uint64(elem0) * cutlass.Uint64(4)

                if rem >= cutlass.Uint32(4) and is_aln:
                    v0 = cutlass.Float32(0.0)
                    v1 = cutlass.Float32(0.0)
                    v2 = cutlass.Float32(0.0)
                    v3 = cutlass.Float32(0.0)
                    if is_bf16:
                        u0, u1 = ld_v2_u32(rd_g + (off4 >> cutlass.Uint64(1)))
                        v0, v1 = unpack_bf16x2(u0)
                        v2, v3 = unpack_bf16x2(u1)
                    elif is_f16:
                        u0, u1 = ld_v2_u32(rd_g + (off4 >> cutlass.Uint64(1)))
                        v0, v1 = unpack_f16x2(u0)
                        v2, v3 = unpack_f16x2(u1)
                    else:
                        v0, v1, v2, v3 = ld_v4_f32(rd_g + off4)

                    v0 = v0 * inv_s
                    v1 = v1 * inv_s
                    v2 = v2 * inv_s
                    v3 = v3 * inv_s
                    all_fin = all_fin & is_finite_f32(v0) & is_finite_f32(v1) & is_finite_f32(v2) & is_finite_f32(v3)
                    acc = fma_rn_f32(v0, v0, acc)
                    acc = fma_rn_f32(v1, v1, acc)
                    acc = fma_rn_f32(v2, v2, acc)
                    acc = fma_rn_f32(v3, v3, acc)
                else:
                    cnt = rem
                    if cnt > cutlass.Uint32(4):
                        cnt = cutlass.Uint32(4)
                    j = cutlass.Uint32(0)
                    if is_bf16:
                        ptr = rd_g + (off4 >> cutlass.Uint64(1))
                        while j < cnt:
                            v0 = cvt_f32_bf16(ld_u16(ptr)) * inv_s
                            all_fin = all_fin & is_finite_f32(v0)
                            acc = fma_rn_f32(v0, v0, acc)
                            ptr = ptr + cutlass.Uint64(2)
                            j = j + cutlass.Uint32(1)
                    elif is_f16:
                        ptr = rd_g + (off4 >> cutlass.Uint64(1))
                        while j < cnt:
                            v0 = cvt_f32_f16(ld_u16(ptr)) * inv_s
                            all_fin = all_fin & is_finite_f32(v0)
                            acc = fma_rn_f32(v0, v0, acc)
                            ptr = ptr + cutlass.Uint64(2)
                            j = j + cutlass.Uint32(1)
                    else:
                        ptr = rd_g + off4
                        while j < cnt:
                            v0 = ld_f32(ptr) * inv_s
                            all_fin = all_fin & is_finite_f32(v0)
                            acc = fma_rn_f32(v0, v0, acc)
                            ptr = ptr + cutlass.Uint64(4)
                            j = j + cutlass.Uint32(1)

            c = c + grid_stride

        if all_fin == cutlass.Uint32(0) and p_found_inf != cutlass.Uint64(0):
            st_u32(p_found_inf, cutlass.Uint32(1))

        # 256-thread deterministic CTA FP32 sum reduction
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(16))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(8))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(4))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(2))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(1))
        if lane == cutlass.Int32(0):
            sm_red[warp] = acc
        cute.arch.sync_threads()

        if warp == cutlass.Int32(0):
            wval = cutlass.Float32(0.0)
            if lane < cutlass.Int32(8):
                wval = sm_red[lane]
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(4))
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(2))
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(1))
            if tidx == cutlass.Int32(0):
                st_f32(p_part_sq + cutlass.Uint64(bidx) * cutlass.Uint64(4), wval)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_desc: cutlass.Uint64,
        p_ends: cutlass.Uint64,
        p_part_sq: cutlass.Uint64,
        p_n_tensors: cutlass.Uint32,
        p_total_chunks: cutlass.Uint32,
        p_inv_scale: cutlass.Uint64,
        p_found_inf: cutlass.Uint64,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        sleek_mt_grad_sumsq_s1_k(
            p_desc, p_ends, p_part_sq, p_n_tensors, p_total_chunks, p_inv_scale, p_found_inf
        ).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_mt_grad_sumsq_s2_kernel(pdl: bool = True):
    """CuTe DSL factory for Stage-2 1-CTA deterministic reducer summing ``part_sq[0..num_blocks)`` -> ``total_sq``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_f32 = ops.ld_f32
    st_f32 = ops.st_f32

    use_pdl = bool(pdl)

    @cute.kernel
    def sleek_mt_grad_sumsq_s2_k(
        p_part_sq: cutlass.Uint64,
        p_total_sq: cutlass.Uint64,
        p_num_blocks: cutlass.Uint32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        smem = cutlass.utils.SmemAllocator()
        sm_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), byte_alignment=16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        acc = cutlass.Float32(0.0)
        i = cutlass.Uint32(tidx)
        while i < p_num_blocks:
            acc = acc + ld_f32(p_part_sq + cutlass.Uint64(i) * cutlass.Uint64(4))
            i = i + cutlass.Uint32(256)

        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(16))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(8))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(4))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(2))
        acc = acc + ao.shfl_bfly_mask(acc, cutlass.Int32(1))
        if lane == cutlass.Int32(0):
            sm_red[warp] = acc
        cute.arch.sync_threads()

        if warp == cutlass.Int32(0):
            wval = cutlass.Float32(0.0)
            if lane < cutlass.Int32(8):
                wval = sm_red[lane]
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(4))
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(2))
            wval = wval + ao.shfl_bfly_mask(wval, cutlass.Int32(1))
            if tidx == cutlass.Int32(0):
                st_f32(p_total_sq, wval)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part_sq: cutlass.Uint64,
        p_total_sq: cutlass.Uint64,
        p_num_blocks: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        sleek_mt_grad_sumsq_s2_k(p_part_sq, p_total_sq, p_num_blocks).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 7. GradScaler GPU Tick & Seed Loss Scale Factories
# ---------------------------------------------------------------------------


def make_grad_scaler_tick_kernel(pdl: bool = True):
    """CuTe DSL factory for 1-thread PDL ``sleek_grad_scaler_tick`` dynamic loss-scaling kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_u32 = ops.ld_u32
    ld_s32 = ops.ld_s32
    ld_u64 = ops.ld_u64
    ld_f32 = ops.ld_f32
    st_u32 = ops.st_u32
    st_s32 = ops.st_s32
    st_u64 = ops.st_u64
    st_f32 = ops.st_f32
    div_rn_f32 = ops.div_rn_f32
    is_finite_f32 = ops.is_finite_f32
    min_f32 = ops.min_f32
    max_f32 = ops.max_f32

    use_pdl = bool(pdl)

    @cute.kernel
    def sleek_grad_scaler_tick_k(
        p_found_inf: cutlass.Uint64,
        p_total_sq: cutlass.Uint64,
        p_scale: cutlass.Uint64,
        p_inv_scale: cutlass.Uint64,
        p_growth_tracker: cutlass.Uint64,
        p_skipped_steps: cutlass.Uint64,
        p_step_u32: cutlass.Uint64,
        p_b1p: cutlass.Uint64,
        p_b2p: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_inv_bc2_next: cutlass.Uint64,
        p_grad_norm: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_grad_scale: cutlass.Float32,
        p_max_grad_norm: cutlass.Float32,
        p_beta1: cutlass.Float32,
        p_beta2: cutlass.Float32,
        p_growth_factor: cutlass.Float32,
        p_backoff_factor: cutlass.Float32,
        p_growth_interval: cutlass.Int32,
        p_min_scale: cutlass.Float32,
        p_max_scale: cutlass.Float32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        finf = ld_u32(p_found_inf)
        tsq = ld_f32(p_total_sq)
        tsq_fin = is_finite_f32(tsq)
        is_bad = cutlass.Uint32(0)
        if finf != cutlass.Uint32(0) or tsq_fin == cutlass.Uint32(0):
            is_bad = cutlass.Uint32(1)
        st_u32(p_found_inf, is_bad)

        sc = ld_f32(p_scale)

        if is_bad == cutlass.Uint32(0):
            if p_step_u32 != cutlass.Uint64(0):
                st_u32(p_step_u32, ld_u32(p_step_u32) + cutlass.Uint32(1))

            b1p = ld_f32(p_b1p) * p_beta1
            st_f32(p_b1p, b1p)
            b2p = ld_f32(p_b2p) * p_beta2
            st_f32(p_b2p, b2p)
            st_f32(p_inv_bc1, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b1p))
            st_f32(p_inv_bc2, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b2p))
            if p_inv_bc2_next != cutlass.Uint64(0):
                st_f32(p_inv_bc2_next, div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(1.0) - b2p * p_beta2))

            gn = ao.sqrt_rn_f32(tsq) * p_grad_scale
            if p_grad_norm != cutlass.Uint64(0):
                st_f32(p_grad_norm, gn)

            unsc = div_rn_f32(p_grad_scale, sc)
            cs = cutlass.Float32(1.0)
            if p_max_grad_norm > cutlass.Float32(0.0) and gn > p_max_grad_norm:
                cs = div_rn_f32(p_max_grad_norm, gn + cutlass.Float32(1e-6))
            st_f32(p_clip_scale, cs * unsc)

            gt = ld_s32(p_growth_tracker) + cutlass.Int32(1)
            if gt >= p_growth_interval:
                sc = min_f32(sc * p_growth_factor, p_max_scale)
                gt = cutlass.Int32(0)
                st_f32(p_scale, sc)
            st_s32(p_growth_tracker, gt)
            st_f32(p_inv_scale, div_rn_f32(cutlass.Float32(1.0), sc))
        else:
            sc = max_f32(sc * p_backoff_factor, p_min_scale)
            st_f32(p_scale, sc)
            st_f32(p_inv_scale, div_rn_f32(cutlass.Float32(1.0), sc))
            st_s32(p_growth_tracker, cutlass.Int32(0))
            st_u64(p_skipped_steps, ld_u64(p_skipped_steps) + cutlass.Uint64(1))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_found_inf: cutlass.Uint64,
        p_total_sq: cutlass.Uint64,
        p_scale: cutlass.Uint64,
        p_inv_scale: cutlass.Uint64,
        p_growth_tracker: cutlass.Uint64,
        p_skipped_steps: cutlass.Uint64,
        p_step_u32: cutlass.Uint64,
        p_b1p: cutlass.Uint64,
        p_b2p: cutlass.Uint64,
        p_inv_bc1: cutlass.Uint64,
        p_inv_bc2: cutlass.Uint64,
        p_inv_bc2_next: cutlass.Uint64,
        p_grad_norm: cutlass.Uint64,
        p_clip_scale: cutlass.Uint64,
        p_grad_scale: cutlass.Float32,
        p_max_grad_norm: cutlass.Float32,
        p_beta1: cutlass.Float32,
        p_beta2: cutlass.Float32,
        p_growth_factor: cutlass.Float32,
        p_backoff_factor: cutlass.Float32,
        p_growth_interval: cutlass.Int32,
        p_min_scale: cutlass.Float32,
        p_max_scale: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        sleek_grad_scaler_tick_k(
            p_found_inf, p_total_sq, p_scale, p_inv_scale, p_growth_tracker, p_skipped_steps,
            p_step_u32, p_b1p, p_b2p, p_inv_bc1, p_inv_bc2, p_inv_bc2_next,
            p_grad_norm, p_clip_scale, p_grad_scale, p_max_grad_norm, p_beta1, p_beta2,
            p_growth_factor, p_backoff_factor, p_growth_interval, p_min_scale, p_max_scale,
        ).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Float32(1.0), cutlass.Float32(1.0), cutlass.Float32(0.9), cutlass.Float32(0.999),
        cutlass.Float32(2.0), cutlass.Float32(0.5), cutlass.Int32(2000),
        cutlass.Float32(1.0), cutlass.Float32(16777216.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_seed_loss_scale_kernel(pdl: bool = True):
    """CuTe DSL factory for 1-thread PDL ``sleek_seed_loss_scale_f32`` kernel."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    from sleek.dsl._device import arch_ops as ao

    ops = _get_ops()
    ld_f32 = ops.ld_f32
    st_f32 = ops.st_f32
    st_u16 = ops.st_u16
    st_u32 = ops.st_u32
    cvt_rn_bf16 = ops.cvt_rn_bf16
    cvt_rn_f16 = ops.cvt_rn_f16

    use_pdl = bool(pdl)

    @cute.kernel
    def sleek_seed_loss_scale_f32_k(
        p_dst_dloss: cutlass.Uint64,
        p_scale: cutlass.Uint64,
        p_found_inf: cutlass.Uint64,
        p_dst_dtype_flag: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if p_dst_dloss != cutlass.Uint64(0):
            sc = cutlass.Float32(1.0)
            if p_scale != cutlass.Uint64(0):
                sc = ld_f32(p_scale)
            if p_dst_dtype_flag == cutlass.Uint32(1):
                st_u16(p_dst_dloss, cvt_rn_bf16(sc))
            elif p_dst_dtype_flag == cutlass.Uint32(2):
                st_u16(p_dst_dloss, cvt_rn_f16(sc))
            else:
                st_f32(p_dst_dloss, sc)

        if p_found_inf != cutlass.Uint64(0):
            st_u32(p_found_inf, cutlass.Uint32(0))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_dst_dloss: cutlass.Uint64,
        p_scale: cutlass.Uint64,
        p_found_inf: cutlass.Uint64,
        p_dst_dtype_flag: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        sleek_seed_loss_scale_f32_k(p_dst_dloss, p_scale, p_found_inf, p_dst_dtype_flag).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# Layer-2 AOT Compile, PTX/Cubin Shim, and Direct _CObject / CEntry Launchers
# ---------------------------------------------------------------------------


_AOT_MEM_LOCK = threading.RLock()
_AOT_MEM_CACHE: dict[tuple[Any, ...], AotArtifact] = {}


def clear_cute_optim_aot_cache() -> int:
    """Clear the in-process ``AotArtifact`` cache for ``_cute_optim`` and return cleared count."""
    with _AOT_MEM_LOCK:
        n = len(_AOT_MEM_CACHE)
        _AOT_MEM_CACHE.clear()
    return n


def _extract_ptx_entry_name(ptx_text: str, fallback: str) -> str:
    m = _ENTRY_NAME_RE.search(ptx_text)
    return m.group(1) if m is not None else fallback


def _make_optim_aot_spec(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    export_name: str,
    allow_spill: bool = False,
    max_regs: int | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    ckey = (
        qualname,
        tuple(sorted(factory_kwargs.items())),
        str(target),
        export_name,
        bool(allow_spill),
        max_regs,
    )
    spec = {
        "mod_name": __name__,
        "qualname": qualname,
        "factory_kwargs": dict(factory_kwargs),
        "target": str(target),
        "max_regs": max_regs,
        "name": export_name,
        "allow_spill": bool(allow_spill),
        "mod_file": __file__,
    }
    return ckey, spec


def precompile_optim_aot_batch(
    specs: list[tuple[tuple[Any, ...], dict[str, Any]]],
    *,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile a batch of optimizer CuTe AOT specs in parallel on CPU and populate the in-process cache."""
    if not specs:
        return []
    results: list[AotArtifact | None] = [None] * len(specs)
    missing_indices: list[int] = []
    missing_specs: list[dict[str, Any]] = []
    with _AOT_MEM_LOCK:
        for idx, (ckey, spec) in enumerate(specs):
            hit = _AOT_MEM_CACHE.get(ckey)
            if hit is not None:
                results[idx] = hit
            else:
                missing_indices.append(idx)
                missing_specs.append(spec)
    if missing_specs:
        built = precompile_cute_factories(missing_specs, max_workers=max_workers)
        with _AOT_MEM_LOCK:
            for idx, art in zip(missing_indices, built, strict=True):
                ckey = specs[idx][0]
                results[idx] = _AOT_MEM_CACHE.setdefault(ckey, art)
    return [r for r in results if r is not None]


def _compile_optim_aot(
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    export_name: str,
    allow_spill: bool = False,
    max_regs: int | None = None,
) -> AotArtifact:
    ckey, _spec = _make_optim_aot_spec(
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        export_name=export_name,
        allow_spill=allow_spill,
        max_regs=max_regs,
    )
    with _AOT_MEM_LOCK:
        hit = _AOT_MEM_CACHE.get(ckey)
        if hit is not None:
            return hit
    art = compile_cute_factory_aot(
        __name__,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        max_regs=max_regs,
        name=export_name,
        allow_spill=bool(allow_spill),
        mod_file=__file__,
    )
    with _AOT_MEM_LOCK:
        existing = _AOT_MEM_CACHE.setdefault(ckey, art)
    return existing


def _aot_to_cubin_tuple(
    art: AotArtifact,
    *,
    target: str,
    allow_spill: bool = False,
    max_regs: int | None = None,
) -> tuple[str, bytes, dict[str, int], str]:
    """Assemble cached CuTe-generated PTX into ``(kname, cubin, stats, ptx)`` for ``NativeKernel`` shims."""
    ptx = dsl_ptx_for(art)
    kname = _extract_ptx_entry_name(ptx, art.name)
    extra = (f"--maxrregcount={int(max_regs)}",) if max_regs is not None else ()
    cubin, stats = compile_ptx_to_cubin(
        ptx,
        target=str(target),
        allow_spill=bool(allow_spill),
        lint=True,
        extra_flags=extra,
    )
    return kname, cubin, stats, ptx


_SCALAR_CT = {
    "u64": ctypes.c_uint64,
    "i64": ctypes.c_int64,
    "u32": ctypes.c_uint32,
    "i32": ctypes.c_int32,
    "f32": ctypes.c_float,
}


class CuteScalarLaunch:
    """Zero-allocation prepared Layer-2 ``_CObject`` + ``CEntry`` launcher for scalar/pointer-ABI CuTe kernels.

    Keeps bound tensor references alive, integrates with ``sleek._capture`` for ``CUDAGraph`` safety,
    and executes in a single Rust ``CEntry`` call on the hot path (native PDL via ``use_pdl=True``).
    """

    __slots__ = (
        "name",
        "_obj",
        "_keep",
        "_entry",
        "_addr",
        "_n",
        "_stream",
        "_ret",
        "_native_call",
        "_has_foreign",
        "_has_torch",
        "_arg_ptrs",
        "_tls",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(self, art: AotArtifact, typed_args: list[tuple[str, Any]], *, keep_tensors: tuple[Any, ...] = ()) -> None:
        obj = load_aot_cobject(art)
        self.name = art.name
        self._obj = obj
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(obj, art)
        self._has_foreign = any(_is_foreign_cuda_tensor(t) for t in keep_tensors)
        self._has_torch = any(_is_torch_tensor(t) for t in keep_tensors)
        keep: list[Any] = list(keep_tensors)
        ptrs: list[int] = []
        for kind, val in typed_args:
            ct_cls = _SCALAR_CT[kind]
            if kind == "u64" and hasattr(val, "data_ptr"):
                keep.append(val)
                if _is_foreign_cuda_tensor(val):
                    self._has_foreign = True
                if _is_torch_tensor(val):
                    self._has_torch = True
                box = ct_cls(int(val.data_ptr()))
            else:
                box = ct_cls(val)
            keep.append(box)
            ptrs.append(ctypes.addressof(box))

        self._arg_ptrs = tuple(ptrs)
        self._stream = ctypes.c_void_p(0)
        self._ret = ctypes.c_int32(0)
        keep.append(self._stream)
        keep.append(self._ret)
        ptrs.append(ctypes.addressof(self._stream))
        ptrs.append(ctypes.addressof(self._ret))

        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        keep.append(arr)
        self._keep = keep
        self._entry = obj.entry
        self._addr = ctypes.addressof(arr)
        self._n = len(ptrs)
        self._tls = threading.local()
        ce = getattr(_native, "CEntry", None)
        self._native_call = (
            None
            if ce is None
            else ce(
                ctypes.cast(obj.entry, ctypes.c_void_p).value,
                self._addr,
                self._n,
                ctypes.addressof(self._stream),
                ctypes.addressof(self._ret),
                [],
            )
        )

    def _get_tls_slot(self):
        slot = getattr(self._tls, "slot", None)
        if slot is not None:
            return slot
        stream_slot = ctypes.c_void_p(0)
        ret_slot = ctypes.c_int32(0)
        arr = (ctypes.c_void_p * self._n)(
            *self._arg_ptrs,
            ctypes.addressof(stream_slot),
            ctypes.addressof(ret_slot),
        )
        slot = (stream_slot, ret_slot, arr, ctypes.addressof(arr))
        self._tls.slot = slot
        return slot

    def launch(self, stream: Any = None) -> None:
        capturing = bool(_capture.depth)
        if capturing:
            _capture.keep(self)
        nc = self._native_call
        if stream is None:
            sleek_h = int(_native.current_stream_handle())
            if nc is not None and (capturing or sleek_h != 0 or not self._has_torch):
                st_handle = sleek_h
                r = nc()
            else:
                if not capturing and sleek_h == 0 and self._has_torch:
                    torch_h = _torch_current_stream_handle()
                    st_handle = 0 if torch_h is None else int(torch_h)
                else:
                    st_handle = sleek_h
                stream_slot, ret_slot, _arr, addr = self._get_tls_slot()
                stream_slot.value = st_handle
                ret_slot.value = 0
                self._entry(addr, self._n)
                r = ret_slot.value
        else:
            st_handle = _stream_handle_or_none(stream)
            assert st_handle is not None
            stream_slot, ret_slot, _arr, addr = self._get_tls_slot()
            stream_slot.value = st_handle
            ret_slot.value = 0
            self._entry(addr, self._n)
            r = ret_slot.value
        if r:
            raise RuntimeError(f"sleek.autograd._cute_optim: {self.name} launch returned {r}")
        if capturing:
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_handle,
            )

    __call__ = launch


# ---------------------------------------------------------------------------
# High-Level Compile + Prepare Helpers for All 10 Autograd Optimizer Kernels
# ---------------------------------------------------------------------------


def _mt_adamw_export_name(mode: str, dt_g: str, use_pdl: bool) -> str:
    g_sfx = "bf16" if dt_g == "bfloat16" else ("f16" if dt_g == "float16" else "f32")
    return f"sleek_mt_adamw_{mode}_{g_sfx}{'_pdl' if use_pdl else ''}"


def _mt_adamw_max_regs(target: str) -> int:
    return 56 if str(target).strip().lower().startswith("sm_107") else 48


def spec_mt_adamw_aot(
    *,
    target: str,
    mode: str,
    dt_g: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if mode not in _VALID_MT_ADAMW_MODES:
        raise ValueError(f"compile_mt_adamw_aot: unsupported mode {mode!r}; expected one of {_VALID_MT_ADAMW_MODES}")
    if dt_g not in _VALID_GRAD_DTYPES:
        raise ValueError(
            f"compile_mt_adamw_aot: unsupported grad dtype {dt_g!r}; expected one of {_VALID_GRAD_DTYPES}"
        )
    use_pdl = bool(pdl) and supports_pdl(target)
    return _make_optim_aot_spec(
        "make_mt_adamw_kernel",
        factory_kwargs={"mode": mode, "dt_g": dt_g, "pdl": use_pdl},
        target=target,
        export_name=_mt_adamw_export_name(mode, dt_g, use_pdl),
        allow_spill=allow_spill,
        max_regs=_mt_adamw_max_regs(target),
    )


def compile_mt_adamw_aot(
    *,
    target: str,
    mode: str,
    dt_g: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    if mode not in _VALID_MT_ADAMW_MODES:
        raise ValueError(f"compile_mt_adamw_aot: unsupported mode {mode!r}; expected one of {_VALID_MT_ADAMW_MODES}")
    if dt_g not in _VALID_GRAD_DTYPES:
        raise ValueError(
            f"compile_mt_adamw_aot: unsupported grad dtype {dt_g!r}; expected one of {_VALID_GRAD_DTYPES}"
        )
    use_pdl = bool(pdl) and supports_pdl(target)
    return _compile_optim_aot(
        "make_mt_adamw_kernel",
        factory_kwargs={"mode": mode, "dt_g": dt_g, "pdl": use_pdl},
        target=target,
        export_name=_mt_adamw_export_name(mode, dt_g, use_pdl),
        allow_spill=allow_spill,
        max_regs=_mt_adamw_max_regs(target),
    )


def spec_adamw_bf16_sr_aot(
    *,
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    with_lr_scale: bool = False,
    device_seed: bool = False,
    with_found_inf: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    from ..quant import supports_hw_bf16_sr

    if dt_g not in _VALID_GRAD_DTYPES:
        raise TypeError(f"Unsupported dtype for BF16-SR AdamW grad: {dt_g!r}")
    hw_rs = supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not supports_hw_bf16_sr(target):
        hw_rs = False
    use_pdl = bool(pdl) and supports_pdl(target)
    lrs_sfx = "_lrs" if with_lr_scale else ""
    dseed_sfx = "_dseed" if device_seed else ""
    finf_sfx = "_finf" if with_found_inf else ""
    ename = f"sleek_adamw_bf16_sr{lrs_sfx}{dseed_sfx}{finf_sfx}_{dt_g}_hw{int(hw_rs)}{'' if use_pdl else '_nopdl'}"
    return _make_optim_aot_spec(
        "make_adamw_bf16_sr_kernel",
        factory_kwargs={
            "dt_g": dt_g,
            "use_hw_cvt_rs": hw_rs,
            "with_lr_scale": bool(with_lr_scale),
            "device_seed": bool(device_seed),
            "with_found_inf": bool(with_found_inf),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_adamw_bf16_sr_aot(
    *,
    target: str,
    dt_g: str,
    use_hw_cvt_rs: bool | None = None,
    with_lr_scale: bool = False,
    device_seed: bool = False,
    with_found_inf: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    from ..quant import supports_hw_bf16_sr

    if dt_g not in _VALID_GRAD_DTYPES:
        raise TypeError(f"Unsupported dtype for BF16-SR AdamW grad: {dt_g!r}")
    hw_rs = supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not supports_hw_bf16_sr(target):
        hw_rs = False
    use_pdl = bool(pdl) and supports_pdl(target)
    lrs_sfx = "_lrs" if with_lr_scale else ""
    dseed_sfx = "_dseed" if device_seed else ""
    finf_sfx = "_finf" if with_found_inf else ""
    ename = f"sleek_adamw_bf16_sr{lrs_sfx}{dseed_sfx}{finf_sfx}_{dt_g}_hw{int(hw_rs)}{'' if use_pdl else '_nopdl'}"
    return _compile_optim_aot(
        "make_adamw_bf16_sr_kernel",
        factory_kwargs={
            "dt_g": dt_g,
            "use_hw_cvt_rs": hw_rs,
            "with_lr_scale": bool(with_lr_scale),
            "device_seed": bool(device_seed),
            "with_found_inf": bool(with_found_inf),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def spec_tick_u32_aot(
    *,
    target: str,
    with_clip: bool,
    with_grad_scale: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    use_pdl = bool(pdl) and supports_pdl(target)
    gs_sfx = "_gscale" if with_grad_scale else ""
    ename = f"sleek_opt_tick_{'clip' if with_clip else 'noclip'}{gs_sfx}{'' if use_pdl else '_nopdl'}"
    return _make_optim_aot_spec(
        "make_tick_u32_kernel",
        factory_kwargs={
            "with_clip": bool(with_clip),
            "with_grad_scale": bool(with_grad_scale),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_tick_u32_aot(
    *,
    target: str,
    with_clip: bool,
    with_grad_scale: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    gs_sfx = "_gscale" if with_grad_scale else ""
    ename = f"sleek_opt_tick_{'clip' if with_clip else 'noclip'}{gs_sfx}{'' if use_pdl else '_nopdl'}"
    return _compile_optim_aot(
        "make_tick_u32_kernel",
        factory_kwargs={
            "with_clip": bool(with_clip),
            "with_grad_scale": bool(with_grad_scale),
            "pdl": use_pdl,
        },
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_mt_grad_accum_f32_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_f32x2 = supports_f32x2(target)
    ename = "sleek_mt_grad_accum_f32_pdl" if use_pdl else "sleek_mt_grad_accum_f32"
    return _compile_optim_aot(
        "make_mt_grad_accum_f32_kernel",
        factory_kwargs={"pdl": use_pdl, "use_f32x2": use_f32x2},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_mt_grad_scale_f32_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    use_f32x2 = supports_f32x2(target)
    ename = "sleek_mt_grad_scale_f32_pdl" if use_pdl else "sleek_mt_grad_scale_f32"
    return _compile_optim_aot(
        "make_mt_grad_scale_f32_kernel",
        factory_kwargs={"pdl": use_pdl, "use_f32x2": use_f32x2},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_loss_accum_f32_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_loss_accum_f32_pdl" if use_pdl else "sleek_loss_accum_f32"
    return _compile_optim_aot(
        "make_loss_accum_f32_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=32,
    )


def spec_mt_grad_sumsq_s1_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_mt_grad_sumsq_s1_pdl" if use_pdl else "sleek_mt_grad_sumsq_s1"
    return _make_optim_aot_spec(
        "make_mt_grad_sumsq_s1_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_mt_grad_sumsq_s1_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_mt_grad_sumsq_s1_pdl" if use_pdl else "sleek_mt_grad_sumsq_s1"
    return _compile_optim_aot(
        "make_mt_grad_sumsq_s1_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def spec_mt_grad_sumsq_s2_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_mt_grad_sumsq_s2_pdl" if use_pdl else "sleek_mt_grad_sumsq_s2"
    return _make_optim_aot_spec(
        "make_mt_grad_sumsq_s2_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=32,
    )


def compile_mt_grad_sumsq_s2_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_mt_grad_sumsq_s2_pdl" if use_pdl else "sleek_mt_grad_sumsq_s2"
    return _compile_optim_aot(
        "make_mt_grad_sumsq_s2_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=32,
    )


def spec_grad_scaler_tick_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_grad_scaler_tick_pdl" if use_pdl else "sleek_grad_scaler_tick"
    return _make_optim_aot_spec(
        "make_grad_scaler_tick_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def compile_grad_scaler_tick_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_grad_scaler_tick_pdl" if use_pdl else "sleek_grad_scaler_tick"
    return _compile_optim_aot(
        "make_grad_scaler_tick_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=48,
    )


def spec_seed_loss_scale_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_seed_loss_scale_f32_pdl" if use_pdl else "sleek_seed_loss_scale_f32"
    return _make_optim_aot_spec(
        "make_seed_loss_scale_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=32,
    )


def compile_seed_loss_scale_aot(
    *,
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
) -> AotArtifact:
    use_pdl = bool(pdl) and supports_pdl(target)
    ename = "sleek_seed_loss_scale_f32_pdl" if use_pdl else "sleek_seed_loss_scale_f32"
    return _compile_optim_aot(
        "make_seed_loss_scale_kernel",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        export_name=ename,
        allow_spill=allow_spill,
        max_regs=32,
    )


__all__ = [
    "CuteScalarLaunch",
    "_aot_to_cubin_tuple",
    "_extract_ptx_entry_name",
    "_mt_adamw_max_regs",
    "clear_cute_optim_aot_cache",
    "compile_adamw_bf16_sr_aot",
    "compile_grad_scaler_tick_aot",
    "compile_loss_accum_f32_aot",
    "compile_mt_adamw_aot",
    "compile_mt_grad_accum_f32_aot",
    "compile_mt_grad_scale_f32_aot",
    "compile_mt_grad_sumsq_s1_aot",
    "compile_mt_grad_sumsq_s2_aot",
    "compile_seed_loss_scale_aot",
    "compile_tick_u32_aot",
    "make_adamw_bf16_sr_kernel",
    "make_grad_scaler_tick_kernel",
    "make_loss_accum_f32_kernel",
    "make_mt_adamw_kernel",
    "make_mt_grad_accum_f32_kernel",
    "make_mt_grad_scale_f32_kernel",
    "make_mt_grad_sumsq_s1_kernel",
    "make_mt_grad_sumsq_s2_kernel",
    "make_seed_loss_scale_kernel",
    "make_tick_u32_kernel",
    "precompile_optim_aot_batch",
    "spec_adamw_bf16_sr_aot",
    "spec_grad_scaler_tick_aot",
    "spec_mt_adamw_aot",
    "spec_mt_grad_sumsq_s1_aot",
    "spec_mt_grad_sumsq_s2_aot",
    "spec_seed_loss_scale_aot",
    "spec_tick_u32_aot",
]
