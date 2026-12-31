# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell kernels for embeddings, rerankers, and encoders.

Provides model-agnostic, zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean), zero-raw-PTX
CuTe DSL factories and zero-allocation TLS C-ABI launchers shared across causal and
bidirectional embedding / reranker / encoder models:
  - ``qkv_qknorm_rope_varlen_bf16``: fused packed QKV unpack + optional bias + optional
    pre-RoPE learned QK RMSNorm (``mode=1``) or post-RoPE unit-weight L2/RMS norm
    (``mode=2``) + optional per-token RoPE (``apply_rope=1/0``, ``interleaved=0/1``)
    with clean zero-fill on padded slots (``pos < 0``).
  - ``swiglu_packed_bf16``: fused packed ``gate_up[total_T, 2*inter] -> out[total_T, inter]``
    SwiGLU computed in FP32 with a single BF16 round (128-bit vectorized + scalar tail).
  - ``pool_slice_l2norm`` / ``pool_slice_l2norm_f32`` / ``pool_slice_l2norm_bf16``:
    ``CUDAGraph``-safe GPU ``cu_seqlens`` pooling (``last_token`` / ``mean`` / ``cls``)
    with Matryoshka ``[:out_dim]`` slicing strictly before FP32 L2 normalization
    (``x / max(sqrt(sum(x^2)), eps)``) and clean zero-fill on empty slices.
  - ``varlen_gqa_attn_bf16``: portable zero-SMEM warp-per-row varlen GQA/MHA attention
    for any ``head_dim <= 128`` (including ``D=32, 64, 128`` and short ``T < 16``),
    both causal and bidirectional, strictly isolated per ``[cu_seqlens[b], cu_seqlens[b+1])``.
  - ``encoder_embed_layernorm_bf16``: fused ``word + pos + token_type`` embedding gather
    + exact two-pass FP32 LayerNorm -> BF16 (supports ``token_type_ids=None`` or scalar int).
  - ``EMBEDDING_AOT_TARGETS``, ``list_embedding_aot_specs``, ``precompile_embedding_kernels``:
    offline CPU precompilation & multi-target CI audit helpers.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

import ctypes
import math
import sys
import threading
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import AotArtifact, compile_cute_factory_aot, load_aot_cobject, precompile_cute_factories
from .._errors import CaptureError
from .._hosted_launch import _is_torch_tensor, _record_torch_tensors_stream, _stream_handle_or_none
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)

__all__ = [
    "EMBEDDING_AOT_TARGETS",
    "POOL_MODE_CLS",
    "POOL_MODE_LAST_TOKEN",
    "POOL_MODE_MEAN",
    "QK_NORM_L2_POST_ROPE",
    "QK_NORM_NONE",
    "QK_NORM_RMSNORM_LEARNED",
    "encoder_embed_layernorm_bf16",
    "list_embedding_aot_specs",
    "make_encoder_embed_layernorm_kernel",
    "make_pool_slice_l2norm_kernel",
    "make_qkv_qknorm_rope_varlen_kernel",
    "make_swiglu_packed_kernel",
    "make_varlen_gqa_attn_kernel",
    "pool_slice_l2norm",
    "pool_slice_l2norm_bf16",
    "pool_slice_l2norm_f32",
    "precompile_embedding_kernels",
    "qkv_qknorm_rope_varlen_bf16",
    "swiglu_packed_bf16",
    "varlen_gqa_attn_bf16",
]

EMBEDDING_AOT_TARGETS = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
POOL_MODE_LAST_TOKEN = 0
POOL_MODE_MEAN = 1
POOL_MODE_CLS = 2
QK_NORM_NONE = 0
QK_NORM_RMSNORM_LEARNED = 1
QK_NORM_L2_POST_ROPE = 2

_THIS_MOD = "sleek.models._embed_cute"
_THIS_FILE = Path(__file__).resolve()
_LOG2E_F32 = 1.4426950408889634
_SMEM_CACHE_MAX_DIM = 4096
_MAX_INT32 = 0x7FFFFFFF
_MIN_INT32 = -(1 << 31)
_MAX_UINT32 = 0xFFFFFFFF

_OPS_CACHE = None


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


# ---------------------------------------------------------------------------
# Lazy CuTe DSL Primitives (ZERO top-level cutlass imports)
# ---------------------------------------------------------------------------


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
    def ld_g_u16(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.u16 {{$w0}}, [{{$r0}}];",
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
    def ld_g_v4_b32(addr, *, nc: bool = False, l2_256b: bool = False, loc=None, ip=None):
        mod = (".nc" if nc else "") + (".L2::256B" if l2_256b else "")
        return _arch.inline_ptx(
            f"ld.global{mod}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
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

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def st_s_f32(sptr_u32, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    # Pure math & bit-packing ops (ALL has_side_effects=False!)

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
            "max.NaN.f32 {$w0}, {$r0}, {$r1};",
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
    def sqrt_rn_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "sqrt.rn.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.st_s_f32 = st_s_f32
    ns.ld_s_f32 = ld_s_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.fma_rn_f32 = fma_rn_f32
    ns.max_f32 = max_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.rcp_rn_f32 = rcp_rn_f32
    ns.div_rn_f32 = div_rn_f32
    ns.sqrt_rn_f32 = sqrt_rn_f32

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. Fused Packed QKV Unpack + Bias + QK-Norm + Varlen RoPE (BF16, D <= 256)
# ---------------------------------------------------------------------------


def make_qkv_qknorm_rope_varlen_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for fused QKV unpack + bias + QK-norm + per-token RoPE."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _qkv_qknorm_rope_varlen_kernel(
        qkv_ptr: cutlass.Uint64,
        qkv_bias_ptr: cutlass.Uint64,
        q_norm_w_ptr: cutlass.Uint64,
        k_norm_w_ptr: cutlass.Uint64,
        positions_ptr: cutlass.Uint64,
        cos_sin_ptr: cutlass.Uint64,
        q_out_ptr: cutlass.Uint64,
        k_out_ptr: cutlass.Uint64,
        v_out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        has_bias: cutlass.Uint32,
        qk_norm_mode: cutlass.Uint32,
        has_pos: cutlass.Uint32,
        apply_rope: cutlass.Uint32,
        interleaved: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bidx_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bidx = cutlass.Uint32(bidx_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        total_heads = hq + (hkv << cutlass.Uint32(1))
        total_rows = total_T * total_heads
        row_g = (bidx << cutlass.Uint32(2)) + warp

        if row_g < total_rows:
            tok = row_g // total_heads
            head = row_g - tok * total_heads
            hq_hkv = hq + hkv
            is_q = head < hq
            is_k = (head >= hq) & (head < hq_hkv)
            is_v = head >= hq_hkv

            half = (hd + cutlass.Uint32(1)) >> cutlass.Uint32(1)
            qkv_cols = total_heads * hd
            in_col_base = head * hd
            in_row = qkv_ptr + ((cutlass.Uint64(tok) * cutlass.Uint64(qkv_cols) + cutlass.Uint64(in_col_base)) << cutlass.Uint64(1))
            bias_row = qkv_bias_ptr + (cutlass.Uint64(in_col_base) << cutlass.Uint64(1))

            out_base = cutlass.select_(is_q, q_out_ptr, cutlass.select_(is_k, k_out_ptr, v_out_ptr))
            out_heads = cutlass.select_(is_q, hq, hkv)
            out_head_idx = cutlass.select_(is_q, head, cutlass.select_(is_k, head - hq, head - hq_hkv))
            out_row = out_base + (
                (cutlass.Uint64(tok * out_heads + out_head_idx) * cutlass.Uint64(hd)) << cutlass.Uint64(1)
            )

            pos_s = cutlass.Int32(0)
            if has_pos != cutlass.Uint32(0):
                pos_s = op.ld_g_s32(positions_ptr + (cutlass.Uint64(tok) << cutlass.Uint64(2)))

            if pos_s < cutlass.Int32(0):
                z16 = cutlass.Uint16(0)
                for ki in cutlass.range_constexpr(4):
                    p = lane + cutlass.Uint32(32 * ki)
                    col0 = cutlass.select_(interleaved != cutlass.Uint32(0), p << cutlass.Uint32(1), p)
                    col1 = cutlass.select_(interleaved != cutlass.Uint32(0), (p << cutlass.Uint32(1)) + cutlass.Uint32(1), p + half)
                    ok0 = cutlass.select_(interleaved != cutlass.Uint32(0), col0 < hd, p < half)
                    ok1 = col1 < hd
                    if ok0:
                        op.st_g_u16(out_row + (cutlass.Uint64(col0) << cutlass.Uint64(1)), z16)
                    if ok1:
                        op.st_g_u16(out_row + (cutlass.Uint64(col1) << cutlass.Uint64(1)), z16)
            else:
                zf = cutlass.Float32(0.0)
                a0, b0, a1, b1, a2, b2, a3, b3 = zf, zf, zf, zf, zf, zf, zf, zf

                for ki in cutlass.range_constexpr(4):
                    p = lane + cutlass.Uint32(32 * ki)
                    col0 = cutlass.select_(interleaved != cutlass.Uint32(0), p << cutlass.Uint32(1), p)
                    col1 = cutlass.select_(interleaved != cutlass.Uint32(0), (p << cutlass.Uint32(1)) + cutlass.Uint32(1), p + half)
                    ok0 = cutlass.select_(interleaved != cutlass.Uint32(0), col0 < hd, p < half)
                    ok1 = col1 < hd
                    va = zf
                    vb = zf
                    if ok0:
                        bo0 = cutlass.Uint64(col0) << cutlass.Uint64(1)
                        va = op.unpack_bf16_u16(op.ld_g_u16(in_row + bo0))
                        if has_bias != cutlass.Uint32(0):
                            va = va + op.unpack_bf16_u16(op.ld_g_u16(bias_row + bo0, nc=True))
                    if ok1:
                        bo1 = cutlass.Uint64(col1) << cutlass.Uint64(1)
                        vb = op.unpack_bf16_u16(op.ld_g_u16(in_row + bo1))
                        if has_bias != cutlass.Uint32(0):
                            vb = vb + op.unpack_bf16_u16(op.ld_g_u16(bias_row + bo1, nc=True))
                    if cutlass.const_expr(ki == 0):
                        a0, b0 = va, vb
                    elif cutlass.const_expr(ki == 1):
                        a1, b1 = va, vb
                    elif cutlass.const_expr(ki == 2):
                        a2, b2 = va, vb
                    else:
                        a3, b3 = va, vb

                if not is_v:
                    inv_d = op.div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(hd))

                    # Mode 1: pre-RoPE learned RMSNorm (matches CausalLM / Qwen3)
                    if qk_norm_mode == cutlass.Uint32(1):
                        ss = op.fma_rn_f32(a0, a0, zf)
                        ss = op.fma_rn_f32(b0, b0, ss)
                        ss = op.fma_rn_f32(a1, a1, ss)
                        ss = op.fma_rn_f32(b1, b1, ss)
                        ss = op.fma_rn_f32(a2, a2, ss)
                        ss = op.fma_rn_f32(b2, b2, ss)
                        ss = op.fma_rn_f32(a3, a3, ss)
                        ss = op.fma_rn_f32(b3, b3, ss)
                        ss = ss + ao.shfl_bfly_mask(ss, cutlass.Int32(16))
                        ss = ss + ao.shfl_bfly_mask(ss, cutlass.Int32(8))
                        ss = ss + ao.shfl_bfly_mask(ss, cutlass.Int32(4))
                        ss = ss + ao.shfl_bfly_mask(ss, cutlass.Int32(2))
                        ss = ss + ao.shfl_bfly_mask(ss, cutlass.Int32(1))
                        rstd = op.div_rn_f32(cutlass.Float32(1.0), op.sqrt_rn_f32(op.fma_rn_f32(ss, inv_d, eps)))
                        nw_ptr = cutlass.select_(is_q, q_norm_w_ptr, k_norm_w_ptr)
                        for ki in cutlass.range_constexpr(4):
                            p = lane + cutlass.Uint32(32 * ki)
                            col0 = cutlass.select_(interleaved != cutlass.Uint32(0), p << cutlass.Uint32(1), p)
                            col1 = cutlass.select_(
                                interleaved != cutlass.Uint32(0), (p << cutlass.Uint32(1)) + cutlass.Uint32(1), p + half
                            )
                            ok0 = cutlass.select_(interleaved != cutlass.Uint32(0), col0 < hd, p < half)
                            ok1 = col1 < hd
                            w0 = zf
                            w1 = zf
                            if ok0:
                                w0 = op.unpack_bf16_u16(op.ld_g_u16(nw_ptr + (cutlass.Uint64(col0) << cutlass.Uint64(1)), nc=True))
                            if ok1:
                                w1 = op.unpack_bf16_u16(op.ld_g_u16(nw_ptr + (cutlass.Uint64(col1) << cutlass.Uint64(1)), nc=True))
                            if cutlass.const_expr(ki == 0):
                                a0 = a0 * rstd * w0
                                b0 = b0 * rstd * w1
                            elif cutlass.const_expr(ki == 1):
                                a1 = a1 * rstd * w0
                                b1 = b1 * rstd * w1
                            elif cutlass.const_expr(ki == 2):
                                a2 = a2 * rstd * w0
                                b2 = b2 * rstd * w1
                            else:
                                a3 = a3 * rstd * w0
                                b3 = b3 * rstd * w1

                    # Optional per-token RoPE (cos_sin[pos, :D/2] = cos, cos_sin[pos, D/2:] = sin)
                    if apply_rope != cutlass.Uint32(0):
                        pos_u = cutlass.Uint32(pos_s)
                        pos_c = cutlass.select_(pos_u < max_pos, pos_u, max_pos - cutlass.Uint32(1))
                        cs_row = cos_sin_ptr + ((cutlass.Uint64(pos_c) * cutlass.Uint64(hd)) << cutlass.Uint64(2))
                        sin_row = cs_row + (cutlass.Uint64(half) << cutlass.Uint64(2))
                        for ki in cutlass.range_constexpr(4):
                            p = lane + cutlass.Uint32(32 * ki)
                            if p < half:
                                p_off = cutlass.Uint64(p) << cutlass.Uint64(2)
                                c_v = op.ld_g_f32(cs_row + p_off, nc=True)
                                s_v = op.ld_g_f32(sin_row + p_off, nc=True)
                                if cutlass.const_expr(ki == 0):
                                    u0, u1 = a0, b0
                                    a0 = op.fma_rn_f32(u1, -s_v, u0 * c_v)
                                    b0 = op.fma_rn_f32(u0, s_v, u1 * c_v)
                                elif cutlass.const_expr(ki == 1):
                                    u0, u1 = a1, b1
                                    a1 = op.fma_rn_f32(u1, -s_v, u0 * c_v)
                                    b1 = op.fma_rn_f32(u0, s_v, u1 * c_v)
                                elif cutlass.const_expr(ki == 2):
                                    u0, u1 = a2, b2
                                    a2 = op.fma_rn_f32(u1, -s_v, u0 * c_v)
                                    b2 = op.fma_rn_f32(u0, s_v, u1 * c_v)
                                else:
                                    u0, u1 = a3, b3
                                    a3 = op.fma_rn_f32(u1, -s_v, u0 * c_v)
                                    b3 = op.fma_rn_f32(u0, s_v, u1 * c_v)

                    # Mode 2: post-RoPE unit-weight L2/RMS norm (matches CausalLM / llama4_text)
                    if qk_norm_mode == cutlass.Uint32(2):
                        ss2 = op.fma_rn_f32(a0, a0, zf)
                        ss2 = op.fma_rn_f32(b0, b0, ss2)
                        ss2 = op.fma_rn_f32(a1, a1, ss2)
                        ss2 = op.fma_rn_f32(b1, b1, ss2)
                        ss2 = op.fma_rn_f32(a2, a2, ss2)
                        ss2 = op.fma_rn_f32(b2, b2, ss2)
                        ss2 = op.fma_rn_f32(a3, a3, ss2)
                        ss2 = op.fma_rn_f32(b3, b3, ss2)
                        ss2 = ss2 + ao.shfl_bfly_mask(ss2, cutlass.Int32(16))
                        ss2 = ss2 + ao.shfl_bfly_mask(ss2, cutlass.Int32(8))
                        ss2 = ss2 + ao.shfl_bfly_mask(ss2, cutlass.Int32(4))
                        ss2 = ss2 + ao.shfl_bfly_mask(ss2, cutlass.Int32(2))
                        ss2 = ss2 + ao.shfl_bfly_mask(ss2, cutlass.Int32(1))
                        rstd2 = op.div_rn_f32(cutlass.Float32(1.0), op.sqrt_rn_f32(op.fma_rn_f32(ss2, inv_d, eps)))
                        a0 = a0 * rstd2
                        b0 = b0 * rstd2
                        a1 = a1 * rstd2
                        b1 = b1 * rstd2
                        a2 = a2 * rstd2
                        b2 = b2 * rstd2
                        a3 = a3 * rstd2
                        b3 = b3 * rstd2

                # Store contiguous BF16 outputs
                for ki in cutlass.range_constexpr(4):
                    p = lane + cutlass.Uint32(32 * ki)
                    col0 = cutlass.select_(interleaved != cutlass.Uint32(0), p << cutlass.Uint32(1), p)
                    col1 = cutlass.select_(interleaved != cutlass.Uint32(0), (p << cutlass.Uint32(1)) + cutlass.Uint32(1), p + half)
                    ok0 = cutlass.select_(interleaved != cutlass.Uint32(0), col0 < hd, p < half)
                    ok1 = col1 < hd
                    if cutlass.const_expr(ki == 0):
                        va, vb = a0, b0
                    elif cutlass.const_expr(ki == 1):
                        va, vb = a1, b1
                    elif cutlass.const_expr(ki == 2):
                        va, vb = a2, b2
                    else:
                        va, vb = a3, b3
                    if ok0:
                        op.st_g_u16(out_row + (cutlass.Uint64(col0) << cutlass.Uint64(1)), op.pack_bf16_u16(va))
                    if ok1:
                        op.st_g_u16(out_row + (cutlass.Uint64(col1) << cutlass.Uint64(1)), op.pack_bf16_u16(vb))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        qkv_ptr: cutlass.Uint64,
        qkv_bias_ptr: cutlass.Uint64,
        q_norm_w_ptr: cutlass.Uint64,
        k_norm_w_ptr: cutlass.Uint64,
        positions_ptr: cutlass.Uint64,
        cos_sin_ptr: cutlass.Uint64,
        q_out_ptr: cutlass.Uint64,
        k_out_ptr: cutlass.Uint64,
        v_out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        max_pos: cutlass.Uint32,
        has_bias: cutlass.Uint32,
        qk_norm_mode: cutlass.Uint32,
        has_pos: cutlass.Uint32,
        apply_rope: cutlass.Uint32,
        interleaved: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _qkv_qknorm_rope_varlen_kernel(
            qkv_ptr,
            qkv_bias_ptr,
            q_norm_w_ptr,
            k_norm_w_ptr,
            positions_ptr,
            cos_sin_ptr,
            q_out_ptr,
            k_out_ptr,
            v_out_ptr,
            total_T,
            hq,
            hkv,
            hd,
            max_pos,
            has_bias,
            qk_norm_mode,
            has_pos,
            apply_rope,
            interleaved,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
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
        cutlass.Uint32(16),
        cutlass.Uint32(16),
        cutlass.Uint32(8),
        cutlass.Uint32(128),
        cutlass.Uint32(512),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Float32(1e-6),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Packed SwiGLU: gate_up[total_T, 2*inter] -> out[total_T, inter] (BF16)
# ---------------------------------------------------------------------------


def make_swiglu_packed_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for vectorized BF16 packed SwiGLU ``silu(gate) * up``."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    neg_log2e = -_LOG2E_F32

    @cute.kernel
    def _swiglu_packed_kernel(
        gate_up_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        inter: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bidx_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        idx = (cutlass.Uint64(cutlass.Uint32(bidx_i)) << cutlass.Uint64(8)) + cutlass.Uint64(cutlass.Uint32(tid_i))
        groups = (inter + cutlass.Uint32(7)) >> cutlass.Uint32(3)
        total_groups = cutlass.Uint64(total_T) * cutlass.Uint64(groups)

        if idx < total_groups:
            g64 = cutlass.Uint64(groups)
            row = idx // g64
            grp = cutlass.Uint32(idx - row * g64)
            col0 = grp << cutlass.Uint32(3)

            inter64 = cutlass.Uint64(inter)
            gu_base = gate_up_ptr + (((row * (inter64 << cutlass.Uint64(1))) + cutlass.Uint64(col0)) << cutlass.Uint64(1))
            up_base = gu_base + (inter64 << cutlass.Uint64(1))
            o_base = out_ptr + ((row * inter64 + cutlass.Uint64(col0)) << cutlass.Uint64(1))

            one = cutlass.Float32(1.0)
            zero_f = cutlass.Float32(0.0)
            neg_inf = cutlass.Float32(-math.inf)
            nl2e = cutlass.Float32(neg_log2e)
            vec_ok = ((col0 + cutlass.Uint32(8)) <= inter) & (
                ((gu_base | up_base | o_base) & cutlass.Uint64(15)) == cutlass.Uint64(0)
            )

            if vec_ok:
                gw0, gw1, gw2, gw3 = op.ld_g_v4_b32(gu_base)
                uw0, uw1, uw2, uw3 = op.ld_g_v4_b32(up_base)

                ga0, gb0 = op.unpack_bf16x2(gw0)
                ua0, ub0 = op.unpack_bf16x2(uw0)
                oa0 = cutlass.select_(ga0 == neg_inf, zero_f, ga0 * op.rcp_rn_f32(one + op.ex2_ftz_f32(ga0 * nl2e))) * ua0
                ob0 = cutlass.select_(gb0 == neg_inf, zero_f, gb0 * op.rcp_rn_f32(one + op.ex2_ftz_f32(gb0 * nl2e))) * ub0
                pk0 = op.pack_bf16x2(oa0, ob0)

                ga1, gb1 = op.unpack_bf16x2(gw1)
                ua1, ub1 = op.unpack_bf16x2(uw1)
                oa1 = cutlass.select_(ga1 == neg_inf, zero_f, ga1 * op.rcp_rn_f32(one + op.ex2_ftz_f32(ga1 * nl2e))) * ua1
                ob1 = cutlass.select_(gb1 == neg_inf, zero_f, gb1 * op.rcp_rn_f32(one + op.ex2_ftz_f32(gb1 * nl2e))) * ub1
                pk1 = op.pack_bf16x2(oa1, ob1)

                ga2, gb2 = op.unpack_bf16x2(gw2)
                ua2, ub2 = op.unpack_bf16x2(uw2)
                oa2 = cutlass.select_(ga2 == neg_inf, zero_f, ga2 * op.rcp_rn_f32(one + op.ex2_ftz_f32(ga2 * nl2e))) * ua2
                ob2 = cutlass.select_(gb2 == neg_inf, zero_f, gb2 * op.rcp_rn_f32(one + op.ex2_ftz_f32(gb2 * nl2e))) * ub2
                pk2 = op.pack_bf16x2(oa2, ob2)

                ga3, gb3 = op.unpack_bf16x2(gw3)
                ua3, ub3 = op.unpack_bf16x2(uw3)
                oa3 = cutlass.select_(ga3 == neg_inf, zero_f, ga3 * op.rcp_rn_f32(one + op.ex2_ftz_f32(ga3 * nl2e))) * ua3
                ob3 = cutlass.select_(gb3 == neg_inf, zero_f, gb3 * op.rcp_rn_f32(one + op.ex2_ftz_f32(gb3 * nl2e))) * ub3
                pk3 = op.pack_bf16x2(oa3, ob3)

                op.st_g_v4_b32(o_base, pk0, pk1, pk2, pk3)
            else:
                k = cutlass.Uint32(0)
                while k < cutlass.Uint32(8):
                    c = col0 + k
                    if c < inter:
                        k_off = cutlass.Uint64(k) << cutlass.Uint64(1)
                        gf = op.unpack_bf16_u16(op.ld_g_u16(gu_base + k_off))
                        uf = op.unpack_bf16_u16(op.ld_g_u16(up_base + k_off))
                        of = cutlass.select_(gf == neg_inf, zero_f, gf * op.rcp_rn_f32(one + op.ex2_ftz_f32(gf * nl2e))) * uf
                        op.st_g_u16(o_base + k_off, op.pack_bf16_u16(of))
                    k = k + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        gate_up_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        inter: cutlass.Uint32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _swiglu_packed_kernel(gate_up_ptr, out_ptr, total_T, inter).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(1024),
        cutlass.Int32(8),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 3. CUDAGraph-Safe Pool + Matryoshka Slice + FP32 L2 Norm (F32 / BF16 out)
# ---------------------------------------------------------------------------


def make_pool_slice_l2norm_kernel(out_dtype: str = "float32", pdl: bool = True):
    """Build ``@cute.jit`` factory for varlen pool + Matryoshka slice + FP32 L2 normalization."""
    dt_s = str(out_dtype).strip().lower()
    if dt_s not in ("float32", "bfloat16"):
        raise ValueError(f"make_pool_slice_l2norm_kernel: out_dtype must be 'float32' or 'bfloat16', got {out_dtype!r}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    is_f32 = dt_s == "float32"

    @cute.kernel
    def _pool_slice_l2norm_kernel(
        hidden_ptr: cutlass.Uint64,
        cu_seqlens_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        total_T: cutlass.Uint32,
        H: cutlass.Uint32,
        out_dim: cutlass.Uint32,
        pool_mode: cutlass.Uint32,
        normalize: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
        s_buf = smem.allocate_tensor(cutlass.Float32, cute.make_layout(_SMEM_CACHE_MAX_DIM), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        b_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        if b < B:
            start_s = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            end_s = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(b + cutlass.Uint32(1)) << cutlass.Uint64(2)))
            total_t_s = cutlass.Int32(total_T)
            end_clamped = cutlass.select_(end_s < total_t_s, end_s, total_t_s)
            valid = (start_s >= cutlass.Int32(0)) & (end_clamped > start_s) & (start_s < total_t_s)

            out_row_els = cutlass.Uint64(b) * cutlass.Uint64(out_dim)
            if cutlass.const_expr(is_f32):
                out_row = out_ptr + (out_row_els << cutlass.Uint64(2))
            else:
                out_row = out_ptr + (out_row_els << cutlass.Uint64(1))

            if not valid:
                d = tid
                while d < out_dim:
                    if cutlass.const_expr(is_f32):
                        op.st_g_f32(out_row + (cutlass.Uint64(d) << cutlass.Uint64(2)), cutlass.Float32(0.0))
                    else:
                        op.st_g_u16(out_row + (cutlass.Uint64(d) << cutlass.Uint64(1)), cutlass.Uint16(0))
                    d = d + cutlass.Uint32(256)
            else:
                start_u = cutlass.Uint32(start_s)
                end_u = cutlass.Uint32(end_clamped)
                seq_len = end_u - start_u
                inv_len = op.div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(seq_len))
                h_str_b = cutlass.Uint64(H) << cutlass.Uint64(1)
                pick_row = cutlass.select_(
                    pool_mode == cutlass.Uint32(2), start_u, end_u - cutlass.Uint32(1)
                )
                pick_base = hidden_ptr + cutlass.Uint64(pick_row) * h_str_b
                mean_base = hidden_ptr + cutlass.Uint64(start_u) * h_str_b

                if out_dim <= cutlass.Uint32(_SMEM_CACHE_MAX_DIM):
                    sbuf_base = op.smem_ptr_u32(s_buf.iterator)
                    local_sq = cutlass.Float32(0.0)
                    d = tid
                    while d < out_dim:
                        val = cutlass.Float32(0.0)
                        if pool_mode == cutlass.Uint32(1):
                            acc = cutlass.Float32(0.0)
                            hp = mean_base + (cutlass.Uint64(d) << cutlass.Uint64(1))
                            for _ in cutlass.range(cutlass.Int32(seq_len), unroll=1):
                                acc = acc + op.unpack_bf16_u16(op.ld_g_u16(hp))
                                hp = hp + h_str_b
                            val = acc * inv_len
                        else:
                            val = op.unpack_bf16_u16(op.ld_g_u16(pick_base + (cutlass.Uint64(d) << cutlass.Uint64(1))))
                        op.st_s_f32(sbuf_base + (d << cutlass.Uint32(2)), val)
                        local_sq = op.fma_rn_f32(val, val, local_sq)
                        d = d + cutlass.Uint32(256)

                    inv_norm = cutlass.Float32(1.0)
                    if normalize != cutlass.Uint32(0):
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(16))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(8))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(4))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(2))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(1))
                        if lane == cutlass.Uint32(0):
                            s_red[cutlass.Int32(warp)] = local_sq
                        cute.arch.barrier()
                        tot_sq = s_red[cutlass.Int32(0)]
                        for wi in cutlass.range_constexpr(1, 8):
                            tot_sq = tot_sq + s_red[cutlass.Int32(wi)]
                        denom = op.max_f32(op.sqrt_rn_f32(tot_sq), eps)
                        inv_norm = op.div_rn_f32(cutlass.Float32(1.0), denom)

                    d = tid
                    while d < out_dim:
                        v_out = op.ld_s_f32(sbuf_base + (d << cutlass.Uint32(2))) * inv_norm
                        if cutlass.const_expr(is_f32):
                            op.st_g_f32(out_row + (cutlass.Uint64(d) << cutlass.Uint64(2)), v_out)
                        else:
                            op.st_g_u16(out_row + (cutlass.Uint64(d) << cutlass.Uint64(1)), op.pack_bf16_u16(v_out))
                        d = d + cutlass.Uint32(256)
                else:
                    # Arbitrary out_dim > 4096 fallback
                    inv_norm = cutlass.Float32(1.0)
                    if normalize != cutlass.Uint32(0):
                        local_sq = cutlass.Float32(0.0)
                        d = tid
                        while d < out_dim:
                            val = cutlass.Float32(0.0)
                            if pool_mode == cutlass.Uint32(1):
                                acc = cutlass.Float32(0.0)
                                hp = mean_base + (cutlass.Uint64(d) << cutlass.Uint64(1))
                                for _ in cutlass.range(cutlass.Int32(seq_len), unroll=1):
                                    acc = acc + op.unpack_bf16_u16(op.ld_g_u16(hp))
                                    hp = hp + h_str_b
                                val = acc * inv_len
                            else:
                                val = op.unpack_bf16_u16(op.ld_g_u16(pick_base + (cutlass.Uint64(d) << cutlass.Uint64(1))))
                            local_sq = op.fma_rn_f32(val, val, local_sq)
                            d = d + cutlass.Uint32(256)
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(16))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(8))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(4))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(2))
                        local_sq = local_sq + ao.shfl_bfly_mask(local_sq, cutlass.Int32(1))
                        if lane == cutlass.Uint32(0):
                            s_red[cutlass.Int32(warp)] = local_sq
                        cute.arch.barrier()
                        tot_sq = s_red[cutlass.Int32(0)]
                        for wi in cutlass.range_constexpr(1, 8):
                            tot_sq = tot_sq + s_red[cutlass.Int32(wi)]
                        denom = op.max_f32(op.sqrt_rn_f32(tot_sq), eps)
                        inv_norm = op.div_rn_f32(cutlass.Float32(1.0), denom)

                    d = tid
                    while d < out_dim:
                        val = cutlass.Float32(0.0)
                        if pool_mode == cutlass.Uint32(1):
                            acc = cutlass.Float32(0.0)
                            hp = mean_base + (cutlass.Uint64(d) << cutlass.Uint64(1))
                            for _ in cutlass.range(cutlass.Int32(seq_len), unroll=1):
                                acc = acc + op.unpack_bf16_u16(op.ld_g_u16(hp))
                                hp = hp + h_str_b
                            val = acc * inv_len
                        else:
                            val = op.unpack_bf16_u16(op.ld_g_u16(pick_base + (cutlass.Uint64(d) << cutlass.Uint64(1))))
                        v_out = val * inv_norm
                        if cutlass.const_expr(is_f32):
                            op.st_g_f32(out_row + (cutlass.Uint64(d) << cutlass.Uint64(2)), v_out)
                        else:
                            op.st_g_u16(out_row + (cutlass.Uint64(d) << cutlass.Uint64(1)), op.pack_bf16_u16(v_out))
                        d = d + cutlass.Uint32(256)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        hidden_ptr: cutlass.Uint64,
        cu_seqlens_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        B: cutlass.Uint32,
        total_T: cutlass.Uint32,
        H: cutlass.Uint32,
        out_dim: cutlass.Uint32,
        pool_mode: cutlass.Uint32,
        normalize: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _pool_slice_l2norm_kernel(
            hidden_ptr,
            cu_seqlens_ptr,
            out_ptr,
            B,
            total_T,
            H,
            out_dim,
            pool_mode,
            normalize,
            eps,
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
        cutlass.Uint32(4),
        cutlass.Uint32(32),
        cutlass.Uint32(1024),
        cutlass.Uint32(1024),
        cutlass.Uint32(0),
        cutlass.Uint32(1),
        cutlass.Float32(1e-12),
        cutlass.Int32(4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"out_dtype": dt_s, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. Portable Varlen GQA/MHA Attention (Causal + Bidirectional, D <= 128)
# ---------------------------------------------------------------------------


def make_varlen_gqa_attn_kernel(pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for zero-SMEM 4-warp/CTA varlen GQA/MHA attention (``D <= 128``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    log2e = _LOG2E_F32

    @cute.kernel
    def _varlen_gqa_attn_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cu_seqlens_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        B: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bidx_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bidx = cutlass.Uint32(bidx_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        total_work = total_T * hq
        work_idx = (bidx << cutlass.Uint32(2)) + warp

        if work_idx < total_work:
            row = work_idx // hq
            q_idx = work_idx - row * hq
            gqa = hq // hkv
            kv_idx = q_idx // gqa

            d0 = lane
            d1 = lane + cutlass.Uint32(32)
            d2 = lane + cutlass.Uint32(64)
            d3 = lane + cutlass.Uint32(96)
            ok0 = d0 < hd
            ok1 = d1 < hd
            ok2 = d2 < hd
            ok3 = d3 < hd

            q_row_base = (cutlass.Uint64(row * hq + q_idx) * cutlass.Uint64(hd)) << cutlass.Uint64(1)

            seq0_s = op.ld_g_s32(cu_seqlens_ptr)
            end_all_s = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(B) << cutlass.Uint64(2)))
            row_s = cutlass.Int32(row)
            in_bounds = (B > cutlass.Uint32(0)) & (row_s >= seq0_s) & (row_s < end_all_s)

            if not in_bounds:
                z16 = cutlass.Uint16(0)
                if ok0:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d0) << cutlass.Uint64(1)), z16)
                if ok1:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d1) << cutlass.Uint64(1)), z16)
                if ok2:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d2) << cutlass.Uint64(1)), z16)
                if ok3:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d3) << cutlass.Uint64(1)), z16)
            else:
                # Exact binary search for unique sequence b with cu_seqlens[b] <= row < cu_seqlens[b + 1]
                lo = cutlass.Uint32(0)
                hi = B
                while (lo + cutlass.Uint32(1)) < hi:
                    mid = (lo + hi) >> cutlass.Uint32(1)
                    mid_v = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(mid) << cutlass.Uint64(2)))
                    if row_s < mid_v:
                        hi = mid
                    else:
                        lo = mid

                s_start_s = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(lo) << cutlass.Uint64(2)))
                s_end_s = op.ld_g_s32(cu_seqlens_ptr + (cutlass.Uint64(lo + cutlass.Uint32(1)) << cutlass.Uint64(2)))
                s_start = cutlass.Uint32(cutlass.select_(s_start_s < cutlass.Int32(0), cutlass.Int32(0), s_start_s))
                s_end_u = cutlass.Uint32(cutlass.select_(s_end_s < cutlass.Int32(0), cutlass.Int32(0), s_end_s))
                s_end = cutlass.select_(s_end_u < total_T, s_end_u, total_T)
                k_end_c = row + cutlass.Uint32(1)
                k_end_causal = cutlass.select_(k_end_c < s_end, k_end_c, s_end)
                k_end = cutlass.select_(causal != cutlass.Uint32(0), k_end_causal, s_end)

                zf = cutlass.Float32(0.0)
                fq0, fq1, fq2, fq3 = zf, zf, zf, zf
                if ok0:
                    fq0 = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + q_row_base + (cutlass.Uint64(d0) << cutlass.Uint64(1)))) * scale
                if ok1:
                    fq1 = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + q_row_base + (cutlass.Uint64(d1) << cutlass.Uint64(1)))) * scale
                if ok2:
                    fq2 = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + q_row_base + (cutlass.Uint64(d2) << cutlass.Uint64(1)))) * scale
                if ok3:
                    fq3 = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + q_row_base + (cutlass.Uint64(d3) << cutlass.Uint64(1)))) * scale

                fo0, fo1, fo2, fo3 = zf, zf, zf, zf
                f_m = cutlass.Float32(-math.inf)
                f_l = zf

                if s_start < k_end:
                    kvd = hkv * hd
                    tstr_b = cutlass.Uint64(kvd) << cutlass.Uint64(1)
                    kv_init = (cutlass.Uint64(s_start) * cutlass.Uint64(kvd) + cutlass.Uint64(kv_idx * hd)) << cutlass.Uint64(1)
                    kp = k_ptr + kv_init
                    vp = v_ptr + kv_init
                    n_k = cutlass.Int32(k_end - s_start)
                    l2e = cutlass.Float32(log2e)

                    for _ in cutlass.range(n_k, unroll=1):
                        prod = zf
                        hv0 = cutlass.Uint16(0)
                        hv1 = cutlass.Uint16(0)
                        hv2 = cutlass.Uint16(0)
                        hv3 = cutlass.Uint16(0)
                        if ok0:
                            o0 = cutlass.Uint64(d0) << cutlass.Uint64(1)
                            prod = op.fma_rn_f32(fq0, op.unpack_bf16_u16(op.ld_g_u16(kp + o0, l2_256b=use_l2)), prod)
                            hv0 = op.ld_g_u16(vp + o0, l2_256b=use_l2)
                        if ok1:
                            o1 = cutlass.Uint64(d1) << cutlass.Uint64(1)
                            prod = op.fma_rn_f32(fq1, op.unpack_bf16_u16(op.ld_g_u16(kp + o1, l2_256b=use_l2)), prod)
                            hv1 = op.ld_g_u16(vp + o1, l2_256b=use_l2)
                        if ok2:
                            o2 = cutlass.Uint64(d2) << cutlass.Uint64(1)
                            prod = op.fma_rn_f32(fq2, op.unpack_bf16_u16(op.ld_g_u16(kp + o2, l2_256b=use_l2)), prod)
                            hv2 = op.ld_g_u16(vp + o2, l2_256b=use_l2)
                        if ok3:
                            o3 = cutlass.Uint64(d3) << cutlass.Uint64(1)
                            prod = op.fma_rn_f32(fq3, op.unpack_bf16_u16(op.ld_g_u16(kp + o3, l2_256b=use_l2)), prod)
                            hv3 = op.ld_g_u16(vp + o3, l2_256b=use_l2)

                        dot = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(16))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2))
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1))

                        mnew = op.max_f32(f_m, dot)
                        alpha = cutlass.select_(f_l > zf, op.ex2_ftz_f32((f_m - mnew) * l2e), zf)
                        pv = op.ex2_ftz_f32((dot - mnew) * l2e)
                        f_l = op.fma_rn_f32(f_l, alpha, pv)
                        f_m = mnew

                        if ok0:
                            fo0 = op.fma_rn_f32(pv, op.unpack_bf16_u16(hv0), fo0 * alpha)
                        if ok1:
                            fo1 = op.fma_rn_f32(pv, op.unpack_bf16_u16(hv1), fo1 * alpha)
                        if ok2:
                            fo2 = op.fma_rn_f32(pv, op.unpack_bf16_u16(hv2), fo2 * alpha)
                        if ok3:
                            fo3 = op.fma_rn_f32(pv, op.unpack_bf16_u16(hv3), fo3 * alpha)

                        kp = kp + tstr_b
                        vp = vp + tstr_b

                inv_l = cutlass.select_(f_l > zf, op.rcp_rn_f32(f_l), zf)
                if ok0:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d0) << cutlass.Uint64(1)), op.pack_bf16_u16(fo0 * inv_l))
                if ok1:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d1) << cutlass.Uint64(1)), op.pack_bf16_u16(fo1 * inv_l))
                if ok2:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d2) << cutlass.Uint64(1)), op.pack_bf16_u16(fo2 * inv_l))
                if ok3:
                    op.st_g_u16(out_ptr + q_row_base + (cutlass.Uint64(d3) << cutlass.Uint64(1)), op.pack_bf16_u16(fo3 * inv_l))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        cu_seqlens_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        total_T: cutlass.Uint32,
        B: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        causal: cutlass.Uint32,
        scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _varlen_gqa_attn_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            cu_seqlens_ptr,
            out_ptr,
            total_T,
            B,
            hq,
            hkv,
            hd,
            causal,
            scale,
        ).launch(
            grid=(grid_x, 1, 1),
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
        cutlass.Uint32(32),
        cutlass.Uint32(4),
        cutlass.Uint32(12),
        cutlass.Uint32(12),
        cutlass.Uint32(64),
        cutlass.Uint32(0),
        cutlass.Float32(0.125),
        cutlass.Int32(96),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl, "l2_256b": use_l2}


# ---------------------------------------------------------------------------
# 5. Fused Encoder Embedding Gather (word + pos + type) + FP32 LayerNorm
# ---------------------------------------------------------------------------


def make_encoder_embed_layernorm_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for fused ``word + pos + token_type`` gather + FP32 LayerNorm -> BF16."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _encoder_embed_layernorm_kernel(
        token_ids_ptr: cutlass.Uint64,
        positions_ptr: cutlass.Uint64,
        token_type_ids_ptr: cutlass.Uint64,
        word_emb_ptr: cutlass.Uint64,
        pos_emb_ptr: cutlass.Uint64,
        type_emb_ptr: cutlass.Uint64,
        ln_w_ptr: cutlass.Uint64,
        ln_b_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        D: cutlass.Uint32,
        V: cutlass.Uint32,
        P: cutlass.Uint32,
        TT: cutlass.Uint32,
        has_pos_emb: cutlass.Uint32,
        has_type_emb: cutlass.Uint32,
        has_type_ids: cutlass.Uint32,
        const_type_id: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        smem = cutlass.utils.SmemAllocator()
        # 2-slot ping-pong [16] prevents WAR hazards between mean and variance reductions
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)
        s_buf = smem.allocate_tensor(cutlass.Float32, cute.make_layout(_SMEM_CACHE_MAX_DIM), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        row_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        row = cutlass.Uint32(row_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        if (row < M) & (D > cutlass.Uint32(0)):
            r_off4 = cutlass.Uint64(row) << cutlass.Uint64(2)
            tok_raw = op.ld_g_s32(token_ids_ptr + r_off4)
            tok_ok = (tok_raw >= cutlass.Int32(0)) & (tok_raw < cutlass.Int32(V))
            tok_idx = cutlass.Uint32(cutlass.select_(tok_ok, tok_raw, cutlass.Int32(0)))

            pos_idx = cutlass.Uint32(0)
            if has_pos_emb != cutlass.Uint32(0):
                pos_raw = op.ld_g_s32(positions_ptr + r_off4)
                pos_ok = (pos_raw >= cutlass.Int32(0)) & (pos_raw < cutlass.Int32(P))
                pos_idx = cutlass.Uint32(cutlass.select_(pos_ok, pos_raw, cutlass.Int32(0)))

            type_idx = cutlass.Uint32(0)
            if has_type_emb != cutlass.Uint32(0):
                tt_raw = const_type_id
                if has_type_ids != cutlass.Uint32(0):
                    tt_raw = op.ld_g_s32(token_type_ids_ptr + r_off4)
                tt_ok = (tt_raw >= cutlass.Int32(0)) & (tt_raw < cutlass.Int32(TT))
                type_idx = cutlass.Uint32(cutlass.select_(tt_ok, tt_raw, cutlass.Int32(0)))

            d_str_b = cutlass.Uint64(D) << cutlass.Uint64(1)
            w_row = word_emb_ptr + cutlass.Uint64(tok_idx) * d_str_b
            p_row = pos_emb_ptr + cutlass.Uint64(pos_idx) * d_str_b
            t_row = type_emb_ptr + cutlass.Uint64(type_idx) * d_str_b
            o_row = out_ptr + cutlass.Uint64(row) * d_str_b
            inv_d = op.div_rn_f32(cutlass.Float32(1.0), cutlass.Float32(D))

            if D <= cutlass.Uint32(_SMEM_CACHE_MAX_DIM):
                sbuf_base = op.smem_ptr_u32(s_buf.iterator)
                l_sum = cutlass.Float32(0.0)
                d = tid
                while d < D:
                    bo = cutlass.Uint64(d) << cutlass.Uint64(1)
                    u = op.unpack_bf16_u16(op.ld_g_u16(w_row + bo))
                    if has_pos_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(p_row + bo, nc=True))
                    if has_type_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(t_row + bo, nc=True))
                    op.st_s_f32(sbuf_base + (d << cutlass.Uint32(2)), u)
                    l_sum = l_sum + u
                    d = d + cutlass.Uint32(256)

                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(16))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(8))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(4))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(2))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(1))
                if lane == cutlass.Uint32(0):
                    s_red[cutlass.Int32(warp)] = l_sum
                cute.arch.barrier()
                tot_sum = s_red[cutlass.Int32(0)]
                for wi in cutlass.range_constexpr(1, 8):
                    tot_sum = tot_sum + s_red[cutlass.Int32(wi)]
                mean = tot_sum * inv_d

                l_var = cutlass.Float32(0.0)
                d = tid
                while d < D:
                    diff = op.ld_s_f32(sbuf_base + (d << cutlass.Uint32(2))) - mean
                    l_var = op.fma_rn_f32(diff, diff, l_var)
                    d = d + cutlass.Uint32(256)

                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(16))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(8))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(4))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(2))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(1))
                if lane == cutlass.Uint32(0):
                    s_red[cutlass.Int32(8) + cutlass.Int32(warp)] = l_var
                cute.arch.barrier()
                tot_var = s_red[cutlass.Int32(8)]
                for wi in cutlass.range_constexpr(1, 8):
                    tot_var = tot_var + s_red[cutlass.Int32(8 + wi)]
                rstd = op.div_rn_f32(cutlass.Float32(1.0), op.sqrt_rn_f32(op.fma_rn_f32(tot_var, inv_d, eps)))

                d = tid
                while d < D:
                    bo = cutlass.Uint64(d) << cutlass.Uint64(1)
                    diff = op.ld_s_f32(sbuf_base + (d << cutlass.Uint32(2))) - mean
                    g_w = op.unpack_bf16_u16(op.ld_g_u16(ln_w_ptr + bo, nc=True))
                    g_b = op.unpack_bf16_u16(op.ld_g_u16(ln_b_ptr + bo, nc=True))
                    y = op.fma_rn_f32(diff * rstd, g_w, g_b)
                    op.st_g_u16(o_row + bo, op.pack_bf16_u16(y))
                    d = d + cutlass.Uint32(256)
            else:
                # Arbitrary D > 4096 fallback
                l_sum = cutlass.Float32(0.0)
                d = tid
                while d < D:
                    bo = cutlass.Uint64(d) << cutlass.Uint64(1)
                    u = op.unpack_bf16_u16(op.ld_g_u16(w_row + bo))
                    if has_pos_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(p_row + bo, nc=True))
                    if has_type_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(t_row + bo, nc=True))
                    l_sum = l_sum + u
                    d = d + cutlass.Uint32(256)

                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(16))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(8))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(4))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(2))
                l_sum = l_sum + ao.shfl_bfly_mask(l_sum, cutlass.Int32(1))
                if lane == cutlass.Uint32(0):
                    s_red[cutlass.Int32(warp)] = l_sum
                cute.arch.barrier()
                tot_sum = s_red[cutlass.Int32(0)]
                for wi in cutlass.range_constexpr(1, 8):
                    tot_sum = tot_sum + s_red[cutlass.Int32(wi)]
                mean = tot_sum * inv_d

                l_var = cutlass.Float32(0.0)
                d = tid
                while d < D:
                    bo = cutlass.Uint64(d) << cutlass.Uint64(1)
                    u = op.unpack_bf16_u16(op.ld_g_u16(w_row + bo))
                    if has_pos_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(p_row + bo, nc=True))
                    if has_type_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(t_row + bo, nc=True))
                    diff = u - mean
                    l_var = op.fma_rn_f32(diff, diff, l_var)
                    d = d + cutlass.Uint32(256)

                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(16))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(8))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(4))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(2))
                l_var = l_var + ao.shfl_bfly_mask(l_var, cutlass.Int32(1))
                if lane == cutlass.Uint32(0):
                    s_red[cutlass.Int32(8) + cutlass.Int32(warp)] = l_var
                cute.arch.barrier()
                tot_var = s_red[cutlass.Int32(8)]
                for wi in cutlass.range_constexpr(1, 8):
                    tot_var = tot_var + s_red[cutlass.Int32(8 + wi)]
                rstd = op.div_rn_f32(cutlass.Float32(1.0), op.sqrt_rn_f32(op.fma_rn_f32(tot_var, inv_d, eps)))

                d = tid
                while d < D:
                    bo = cutlass.Uint64(d) << cutlass.Uint64(1)
                    u = op.unpack_bf16_u16(op.ld_g_u16(w_row + bo))
                    if has_pos_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(p_row + bo, nc=True))
                    if has_type_emb != cutlass.Uint32(0):
                        u = u + op.unpack_bf16_u16(op.ld_g_u16(t_row + bo, nc=True))
                    g_w = op.unpack_bf16_u16(op.ld_g_u16(ln_w_ptr + bo, nc=True))
                    g_b = op.unpack_bf16_u16(op.ld_g_u16(ln_b_ptr + bo, nc=True))
                    y = op.fma_rn_f32((u - mean) * rstd, g_w, g_b)
                    op.st_g_u16(o_row + bo, op.pack_bf16_u16(y))
                    d = d + cutlass.Uint32(256)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        token_ids_ptr: cutlass.Uint64,
        positions_ptr: cutlass.Uint64,
        token_type_ids_ptr: cutlass.Uint64,
        word_emb_ptr: cutlass.Uint64,
        pos_emb_ptr: cutlass.Uint64,
        type_emb_ptr: cutlass.Uint64,
        ln_w_ptr: cutlass.Uint64,
        ln_b_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        D: cutlass.Uint32,
        V: cutlass.Uint32,
        P: cutlass.Uint32,
        TT: cutlass.Uint32,
        has_pos_emb: cutlass.Uint32,
        has_type_emb: cutlass.Uint32,
        has_type_ids: cutlass.Uint32,
        const_type_id: cutlass.Int32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _encoder_embed_layernorm_kernel(
            token_ids_ptr,
            positions_ptr,
            token_type_ids_ptr,
            word_emb_ptr,
            pos_emb_ptr,
            type_emb_ptr,
            ln_w_ptr,
            ln_b_ptr,
            out_ptr,
            M,
            D,
            V,
            P,
            TT,
            has_pos_emb,
            has_type_emb,
            has_type_ids,
            const_type_id,
            eps,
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
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(16),
        cutlass.Uint32(384),
        cutlass.Uint32(30522),
        cutlass.Uint32(512),
        cutlass.Uint32(2),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Int32(0),
        cutlass.Float32(1e-12),
        cutlass.Int32(16),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# Zero-Alloc TLS C-ABI Runner & Cache
# ---------------------------------------------------------------------------

_C_PARAM_MAP = {
    "uint64_t": ctypes.c_uint64,
    "int64_t": ctypes.c_int64,
    "uint32_t": ctypes.c_uint32,
    "int32_t": ctypes.c_int32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}


class _ScalarAotRunner:
    """Zero-allocation thread-local C-ABI launcher for scalar/pointer CuTe AOT ``_CObject``s."""

    __slots__ = ("_cobj", "_entry", "_arg_types", "_n_user", "_n_total", "_name", "_tls", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._name = name
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)
        ctypes_list = []
        for raw in cobj.params:
            toks = raw.strip().split()
            cty = " ".join(toks[:-1]) if len(toks) > 1 else toks[0]
            ct = _C_PARAM_MAP.get(cty)
            if ct is None:
                raise RuntimeError(f"{name}: unsupported AOT scalar param {raw!r}")
            ctypes_list.append(ct)
        if not ctypes_list or cobj.params[-1].strip().split()[0] != "cudaStream_t":
            raise RuntimeError(f"{name}: expected trailing cudaStream_t in {cobj.params!r}")
        self._arg_types = tuple(ctypes_list[:-1])
        self._n_user = len(self._arg_types)
        self._n_total = self._n_user + 2
        self._tls = threading.local()

    def _get_tls(self):
        st = getattr(self._tls, "state", None)
        if st is not None:
            return st
        slots = tuple(ct(0) for ct in self._arg_types)
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        ptrs = [ctypes.addressof(s) for s in slots]
        ptrs.append(ctypes.addressof(c_stream))
        ptrs.append(ctypes.addressof(c_ret))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        st = (slots, c_stream, c_ret, arr, ctypes.addressof(arr))
        self._tls.state = st
        return st

    def launch(self, stream: Any, keep_tensors: tuple[Any, ...], *values: Any) -> None:
        if len(values) != self._n_user:
            raise RuntimeError(f"{self._name}: expected {self._n_user} args, got {len(values)}")
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)
        slots, c_stream, c_ret, _arr, arr_addr = self._get_tls()
        for slot, val in zip(slots, values, strict=True):
            slot.value = val
        if stream is None:
            st_h = int(_native.current_stream_handle())
        else:
            h = _stream_handle_or_none(stream)
            st_h = int(_native.current_stream_handle()) if h is None else int(h)
        c_stream.value = st_h
        c_ret.value = 0
        self._entry(arr_addr, self._n_total)
        if c_ret.value:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed with cudaError {c_ret.value}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )
        if sys.modules.get("torch") is not None:
            torch_tensors: list[Any] | None = None
            seen_ids: set[int] | None = None
            for cand in keep_tensors:
                if cand is not None and _is_torch_tensor(cand) and getattr(cand, "is_cuda", True) is not False:
                    cid = id(cand)
                    if torch_tensors is None:
                        torch_tensors = [cand]
                        seen_ids = {cid}
                    elif cid not in seen_ids:  # type: ignore[operator]
                        seen_ids.add(cid)  # type: ignore[union-attr]
                        torch_tensors.append(cand)
            if torch_tensors is not None:
                _record_torch_tensors_stream(
                    tuple(torch_tensors),
                    st_h,
                    getattr(torch_tensors[0], "device", None),
                )


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], _ScalarAotRunner] = {}


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
) -> _ScalarAotRunner:
    r = _RUNNER_CACHE.get(key)
    if r is not None:
        return r
    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(key)
        if r is not None:
            return r
        if _capture.depth > 0:
            raise CaptureError(
                f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
                "warm up outside sleek.cuda.graph() first."
            )
        art = compile_cute_factory_aot(
            _THIS_MOD,
            qualname,
            factory_kwargs=factory_kwargs,
            target=target,
            name=export_name,
            allow_spill=False,
            mod_file=_THIS_FILE,
        )
        obj = load_aot_cobject(art)
        r = _ScalarAotRunner(obj, export_name)
        _RUNNER_CACHE[key] = r
        return r


# ---------------------------------------------------------------------------
# Mode Parsing Helpers
# ---------------------------------------------------------------------------


def _validate_int_arg(name: str, val: Any, fn: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{fn}: {name} must be an int (not bool), got {type(val).__name__} ({val!r})")
    return int(val)


def _validate_positive_finite_float(name: str, val: Any, fn: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{fn}: {name} must be a finite positive float, got {type(val).__name__} ({val!r})")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{fn}: {name} must be finite and > 0, got {val!r}")
    return f


def _validate_finite_float(name: str, val: Any, fn: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{fn}: {name} must be a finite float, got {type(val).__name__} ({val!r})")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{fn}: {name} must be finite, got {val!r}")
    return f


def _parse_qk_norm_mode(qk_norm_mode: int | str | None, fn: str) -> int:
    if qk_norm_mode is None:
        return QK_NORM_NONE
    if isinstance(qk_norm_mode, bool):
        raise ValueError(f"{fn}: qk_norm_mode must be 0/1/2 or mode name, got bool {qk_norm_mode!r}")
    if isinstance(qk_norm_mode, int):
        if qk_norm_mode not in (0, 1, 2):
            raise ValueError(f"{fn}: qk_norm_mode must be 0, 1, or 2, got {qk_norm_mode}")
        return qk_norm_mode
    s = str(qk_norm_mode).strip().lower()
    if s in ("none", ""):
        return QK_NORM_NONE
    if s == "rmsnorm_learned":
        return QK_NORM_RMSNORM_LEARNED
    if s == "l2_post_rope":
        return QK_NORM_L2_POST_ROPE
    raise ValueError(
        f"{fn}: qk_norm_mode must be 0/'none', 1/'rmsnorm_learned', or 2/'l2_post_rope', got {qk_norm_mode!r}"
    )


def _parse_pool_mode(pool_mode: int | str, fn: str) -> int:
    if isinstance(pool_mode, bool):
        raise ValueError(f"{fn}: pool_mode must be 0/1/2 or 'last_token'/'mean'/'cls', got bool {pool_mode!r}")
    if isinstance(pool_mode, int):
        if pool_mode not in (0, 1, 2):
            raise ValueError(f"{fn}: pool_mode must be 0, 1, or 2, got {pool_mode}")
        return pool_mode
    s = str(pool_mode).strip().lower()
    if s == "last_token":
        return POOL_MODE_LAST_TOKEN
    if s == "mean":
        return POOL_MODE_MEAN
    if s == "cls":
        return POOL_MODE_CLS
    raise ValueError(f"{fn}: pool_mode must be 'last_token' (0), 'mean' (1), or 'cls' (2), got {pool_mode!r}")


# ---------------------------------------------------------------------------
# Runtime Launchers
# ---------------------------------------------------------------------------


def qkv_qknorm_rope_varlen_bf16(
    qkv: Any,
    q_out: Any,
    k_out: Any,
    v_out: Any,
    *,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    qkv_bias: Any = None,
    q_norm_w: Any = None,
    k_norm_w: Any = None,
    qk_norm_mode: int | str | None = QK_NORM_NONE,
    positions: Any = None,
    cos_sin: Any = None,
    eps: float = 1e-6,
    apply_rope: bool | int = 1,
    interleaved: bool | int = 0,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any, Any]:
    """Unpack ``qkv[total_T, q_dim+2*kv_dim]`` with optional bias, QK-norm, and varlen RoPE -> ``(q_out, k_out, v_out)``."""
    fn = "sleek.models._embed_cute.qkv_qknorm_rope_varlen_bf16"
    _check_cuda_tensor("qkv", qkv, ("bfloat16",), fn)
    _check_cuda_tensor("q_out", q_out, ("bfloat16",), fn)
    _check_cuda_tensor("k_out", k_out, ("bfloat16",), fn)
    _check_cuda_tensor("v_out", v_out, ("bfloat16",), fn)
    _check_writable("q_out", q_out, fn)
    _check_writable("k_out", k_out, fn)
    _check_writable("v_out", v_out, fn)

    qkv_shape = tuple(int(v) for v in qkv.shape)
    if len(qkv_shape) != 2:
        raise ValueError(f"{fn}: qkv must be 2-D [total_T, q_dim + 2*kv_dim], got {qkv_shape}")
    total_T, qkv_cols = qkv_shape

    qo_shape = tuple(int(v) for v in q_out.shape)
    ko_shape = tuple(int(v) for v in k_out.shape)
    vo_shape = tuple(int(v) for v in v_out.shape)
    if len(qo_shape) == 3:
        inferred_hq, inferred_hd = qo_shape[1], qo_shape[2]
        hq = inferred_hq if num_heads is None else _validate_int_arg("num_heads", num_heads, fn)
        hd = inferred_hd if head_dim is None else _validate_int_arg("head_dim", head_dim, fn)
        if qo_shape != (total_T, hq, hd):
            raise ValueError(f"{fn}: q_out shape {qo_shape} != ({total_T}, {hq}, {hd})")
    elif len(qo_shape) == 2 and num_heads is not None and head_dim is not None:
        hq = _validate_int_arg("num_heads", num_heads, fn)
        hd = _validate_int_arg("head_dim", head_dim, fn)
        if qo_shape != (total_T, hq * hd):
            raise ValueError(f"{fn}: q_out shape {qo_shape} != ({total_T}, {hq * hd})")
    else:
        raise ValueError(f"{fn}: q_out must be 3-D [total_T, H_q, D] (or 2-D with num_heads & head_dim), got {qo_shape}")

    if len(ko_shape) == 3:
        hkv = ko_shape[1] if num_kv_heads is None else _validate_int_arg("num_kv_heads", num_kv_heads, fn)
        if ko_shape != (total_T, hkv, hd):
            raise ValueError(f"{fn}: k_out shape {ko_shape} != ({total_T}, {hkv}, {hd})")
    elif len(ko_shape) == 2 and num_kv_heads is not None:
        hkv = _validate_int_arg("num_kv_heads", num_kv_heads, fn)
        if ko_shape != (total_T, hkv * hd):
            raise ValueError(f"{fn}: k_out shape {ko_shape} != ({total_T}, {hkv * hd})")
    else:
        raise ValueError(f"{fn}: k_out must be 3-D [total_T, H_kv, D] (or 2-D with num_kv_heads), got {ko_shape}")

    if vo_shape != ko_shape:
        raise ValueError(f"{fn}: v_out shape {vo_shape} != k_out shape {ko_shape}")
    if hq <= 0 or hkv <= 0 or hd <= 0 or hd > 256:
        raise ValueError(f"{fn}: invalid head dims (H_q={hq}, H_kv={hkv}, D={hd}); require D in (0, 256]")
    expected_cols = (hq + 2 * hkv) * hd
    if qkv_cols != expected_cols:
        raise ValueError(f"{fn}: qkv cols {qkv_cols} != (H_q + 2*H_kv)*D = {expected_cols}")

    mode = _parse_qk_norm_mode(qk_norm_mode, fn)
    eps_f = _validate_positive_finite_float("eps", eps, fn)
    do_rope = 1 if bool(apply_rope) else 0
    do_inter = 1 if bool(interleaved) else 0
    if do_rope and (hd % 2) != 0:
        raise ValueError(f"{fn}: apply_rope=1 requires even head_dim, got {hd}")

    items: list[tuple[str, Any]] = [("qkv", qkv), ("q_out", q_out), ("k_out", k_out), ("v_out", v_out)]
    read_inputs: list[tuple[str, Any]] = [("qkv", qkv)]
    dummy_ptr = int(qkv.data_ptr())

    has_bias = 0
    bias_ptr = dummy_ptr
    if qkv_bias is not None:
        _check_cuda_tensor("qkv_bias", qkv_bias, ("bfloat16",), fn)
        if tuple(int(v) for v in qkv_bias.shape) != (qkv_cols,):
            raise ValueError(f"{fn}: qkv_bias shape {tuple(qkv_bias.shape)} != ({qkv_cols},)")
        has_bias = 1
        bias_ptr = int(qkv_bias.data_ptr())
        items.append(("qkv_bias", qkv_bias))
        read_inputs.append(("qkv_bias", qkv_bias))

    qw_ptr = dummy_ptr
    kw_ptr = dummy_ptr
    if mode == QK_NORM_RMSNORM_LEARNED:
        if q_norm_w is None or k_norm_w is None:
            raise ValueError(f"{fn}: qk_norm_mode=1 ('rmsnorm_learned') requires both q_norm_w and k_norm_w")
        _check_cuda_tensor("q_norm_w", q_norm_w, ("bfloat16",), fn)
        _check_cuda_tensor("k_norm_w", k_norm_w, ("bfloat16",), fn)
        if tuple(int(v) for v in q_norm_w.shape) != (hd,) or tuple(int(v) for v in k_norm_w.shape) != (hd,):
            raise ValueError(f"{fn}: q_norm_w/k_norm_w shapes must be ({hd},), got {tuple(q_norm_w.shape)}/{tuple(k_norm_w.shape)}")
        qw_ptr = int(q_norm_w.data_ptr())
        kw_ptr = int(k_norm_w.data_ptr())
        items.extend((("q_norm_w", q_norm_w), ("k_norm_w", k_norm_w)))
        read_inputs.extend((("q_norm_w", q_norm_w), ("k_norm_w", k_norm_w)))

    has_pos = 0
    pos_ptr = dummy_ptr
    if positions is not None:
        _check_cuda_tensor("positions", positions, ("int32",), fn)
        if int(positions.numel()) != total_T:
            raise ValueError(f"{fn}: positions numel {int(positions.numel())} != total_T={total_T}")
        has_pos = 1
        pos_ptr = int(positions.data_ptr())
        items.append(("positions", positions))
        read_inputs.append(("positions", positions))
    elif do_rope:
        raise ValueError(f"{fn}: apply_rope=1 requires int32 positions[total_T]")

    max_pos = 1
    cs_ptr = dummy_ptr
    if do_rope:
        if cos_sin is None:
            raise ValueError(f"{fn}: apply_rope=1 requires float32 cos_sin[max_pos, D]")
        _check_cuda_tensor("cos_sin", cos_sin, ("float32",), fn)
        cs_shape = tuple(int(v) for v in cos_sin.shape)
        if len(cs_shape) != 2 or cs_shape[1] != hd or cs_shape[0] <= 0:
            raise ValueError(f"{fn}: cos_sin shape must be (max_pos > 0, {hd}), got {cs_shape}")
        max_pos = cs_shape[0]
        cs_ptr = int(cos_sin.data_ptr())
        items.append(("cos_sin", cos_sin))
        read_inputs.append(("cos_sin", cos_sin))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if total_T > 0:
        for onm, obuf in (("q_out", q_out), ("k_out", k_out), ("v_out", v_out)):
            for inm, ibuf in read_inputs:
                if _ranges_overlap(obuf, ibuf):
                    raise ValueError(f"{fn}: {onm} must not overlap {inm}")
        if _ranges_overlap(q_out, k_out) or _ranges_overlap(q_out, v_out) or _ranges_overlap(k_out, v_out):
            raise ValueError(f"{fn}: q_out, k_out, and v_out must not overlap")

    if total_T == 0:
        return q_out, k_out, v_out

    total_heads = hq + 2 * hkv
    total_rows = total_T * total_heads
    grid_x = (total_rows + 3) // 4
    if (
        total_T > _MAX_UINT32
        or max_pos > _MAX_UINT32
        or qkv_cols > _MAX_UINT32
        or total_rows > _MAX_UINT32
        or grid_x > _MAX_INT32
    ):
        raise ValueError(
            f"{fn}: launch dimensions exceed 32-bit kernel bounds "
            f"(total_T={total_T}, total_heads={total_heads}, max_pos={max_pos}, grid_x={grid_x})"
        )

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_runner(
        ("qkv_qknorm_rope_varlen", eff_target, use_pdl),
        "make_qkv_qknorm_rope_varlen_kernel",
        {"pdl": use_pdl},
        f"sleek_embed_qkv_qknorm_rope_varlen{_pdl_tag(use_pdl)}",
        eff_target,
    )
    keep = (qkv, qkv_bias, q_norm_w, k_norm_w, positions, cos_sin, q_out, k_out, v_out)
    runner.launch(
        eff_stream,
        keep,
        int(qkv.data_ptr()),
        bias_ptr,
        qw_ptr,
        kw_ptr,
        pos_ptr,
        cs_ptr,
        int(q_out.data_ptr()),
        int(k_out.data_ptr()),
        int(v_out.data_ptr()),
        int(total_T),
        hq,
        hkv,
        hd,
        max_pos,
        has_bias,
        mode,
        has_pos,
        do_rope,
        do_inter,
        eps_f,
        int(grid_x),
    )
    _bump_version(q_out)
    _bump_version(k_out)
    _bump_version(v_out)
    return q_out, k_out, v_out


def swiglu_packed_bf16(
    gate_up: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Compute ``out[t, d] = BF16(silu(F32(gate_up[t, d])) * F32(gate_up[t, inter + d]))``."""
    fn = "sleek.models._embed_cute.swiglu_packed_bf16"
    _check_cuda_tensor("gate_up", gate_up, ("bfloat16",), fn)
    gu_shape = tuple(int(v) for v in gate_up.shape)
    if len(gu_shape) != 2 or (gu_shape[1] % 2) != 0:
        raise ValueError(f"{fn}: gate_up must be 2-D [total_T, 2*inter], got {gu_shape}")
    total_T = gu_shape[0]
    inter = gu_shape[1] // 2

    items: list[tuple[str, Any]] = [("gate_up", gate_up)]
    if out is not None:
        _check_cuda_tensor("out", out, ("bfloat16",), fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != (total_T, inter):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != ({total_T}, {inter})")
        items.append(("out", out))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(gate_up, eff_stream) as foreign_ext:
            out = alloc_like(gate_up, (total_T, inter), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    elif total_T > 0 and inter > 0 and _ranges_overlap(out, gate_up):
        raise ValueError(f"{fn}: out must not overlap gate_up")

    if total_T == 0 or inter == 0:
        return out

    groups = (inter + 7) // 8
    grid_x = (total_T * groups + 255) // 256
    if total_T > _MAX_UINT32 or inter > (_MAX_UINT32 - 7) or grid_x > _MAX_INT32:
        raise ValueError(
            f"{fn}: launch dimensions exceed 32-bit kernel bounds "
            f"(total_T={total_T}, inter={inter}, grid_x={grid_x})"
        )

    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_runner(
        ("swiglu_packed", eff_target, use_pdl),
        "make_swiglu_packed_kernel",
        {"pdl": use_pdl},
        f"sleek_embed_swiglu_packed{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (gate_up, out),
        int(gate_up.data_ptr()),
        int(out.data_ptr()),
        int(total_T),
        int(inter),
        int(grid_x),
    )
    _bump_version(out)
    return out


def pool_slice_l2norm(
    hidden: Any,
    cu_seqlens: Any,
    out: Any = None,
    *,
    pool_mode: int | str = "last_token",
    normalize: bool | int = True,
    eps: float = 1e-12,
    out_dim: int | None = None,
    out_dtype: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Varlen GPU ``cu_seqlens`` pooling + Matryoshka ``[:out_dim]`` slice + FP32 L2-norm (F32 or BF16 out)."""
    fn = "sleek.models._embed_cute.pool_slice_l2norm"
    _check_cuda_tensor("hidden", hidden, ("bfloat16",), fn)
    _check_cuda_tensor("cu_seqlens", cu_seqlens, ("int32",), fn)

    h_shape = tuple(int(v) for v in hidden.shape)
    if len(h_shape) != 2:
        raise ValueError(f"{fn}: hidden must be 2-D [total_T, H], got {h_shape}")
    total_T, H = h_shape

    cu_shape = tuple(int(v) for v in cu_seqlens.shape)
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError(f"{fn}: cu_seqlens must be 1-D [B + 1] with length >= 1, got {cu_shape}")
    B = cu_shape[0] - 1

    pmode = _parse_pool_mode(pool_mode, fn)
    do_norm = 1 if bool(normalize) else 0
    eps_f = _validate_positive_finite_float("eps", eps, fn)

    items: list[tuple[str, Any]] = [("hidden", hidden), ("cu_seqlens", cu_seqlens)]
    if out is not None:
        _check_cuda_tensor("out", out, ("float32", "bfloat16"), fn)
        _check_writable("out", out, fn)
        o_shape = tuple(int(v) for v in out.shape)
        if len(o_shape) != 2 or o_shape[0] != B:
            raise ValueError(f"{fn}: out shape must be (B={B}, out_dim), got {o_shape}")
        eff_dim = o_shape[1]
        if out_dim is not None and _validate_int_arg("out_dim", out_dim, fn) != eff_dim:
            raise ValueError(f"{fn}: out_dim={out_dim} != out.shape[1]={eff_dim}")
        eff_dt = dtype_name(out)
        if out_dtype is not None and str(out_dtype).strip().lower() != eff_dt:
            raise ValueError(f"{fn}: out_dtype={out_dtype!r} != out dtype {eff_dt!r}")
        items.append(("out", out))
    else:
        eff_dim = H if out_dim is None else _validate_int_arg("out_dim", out_dim, fn)
        eff_dt = "float32" if out_dtype is None else str(out_dtype).strip().lower()
        if eff_dt not in ("float32", "bfloat16"):
            raise ValueError(f"{fn}: out_dtype must be 'float32' or 'bfloat16', got {out_dtype!r}")

    if eff_dim < 0 or eff_dim > H:
        raise ValueError(f"{fn}: out_dim={eff_dim} outside [0, H={H}]")

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(hidden, eff_stream) as foreign_ext:
            out = alloc_like(hidden, (B, eff_dim), dtype=eff_dt)
            _record_foreign_stream(out, foreign_ext)
    elif B > 0 and eff_dim > 0 and (_ranges_overlap(out, hidden) or _ranges_overlap(out, cu_seqlens)):
        raise ValueError(f"{fn}: out must not overlap hidden or cu_seqlens")

    if B == 0 or eff_dim == 0:
        return out

    if B > _MAX_INT32 or total_T > _MAX_INT32 or H > _MAX_UINT32 or eff_dim > _MAX_UINT32:
        raise ValueError(
            f"{fn}: launch dimensions exceed 32-bit kernel bounds "
            f"(B={B}, total_T={total_T}, H={H}, out_dim={eff_dim})"
        )

    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    dt_tag = "f32" if eff_dt == "float32" else "bf16"
    runner = _get_runner(
        ("pool_slice_l2norm", eff_dt, eff_target, use_pdl),
        "make_pool_slice_l2norm_kernel",
        {"out_dtype": eff_dt, "pdl": use_pdl},
        f"sleek_embed_pool_slice_l2norm_{dt_tag}{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (hidden, cu_seqlens, out),
        int(hidden.data_ptr()),
        int(cu_seqlens.data_ptr()),
        int(out.data_ptr()),
        int(B),
        int(total_T),
        int(H),
        int(eff_dim),
        int(pmode),
        int(do_norm),
        eps_f,
        int(B),
    )
    _bump_version(out)
    return out


def pool_slice_l2norm_f32(
    hidden: Any,
    cu_seqlens: Any,
    out: Any = None,
    *,
    pool_mode: int | str = "last_token",
    normalize: bool | int = True,
    eps: float = 1e-12,
    out_dim: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Explicit FP32-output wrapper around :func:`pool_slice_l2norm`."""
    return pool_slice_l2norm(
        hidden,
        cu_seqlens,
        out,
        pool_mode=pool_mode,
        normalize=normalize,
        eps=eps,
        out_dim=out_dim,
        out_dtype="float32",
        target=target,
        stream=stream,
        pdl=pdl,
    )


def pool_slice_l2norm_bf16(
    hidden: Any,
    cu_seqlens: Any,
    out: Any = None,
    *,
    pool_mode: int | str = "last_token",
    normalize: bool | int = True,
    eps: float = 1e-12,
    out_dim: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Explicit BF16-output wrapper around :func:`pool_slice_l2norm`."""
    return pool_slice_l2norm(
        hidden,
        cu_seqlens,
        out,
        pool_mode=pool_mode,
        normalize=normalize,
        eps=eps,
        out_dim=out_dim,
        out_dtype="bfloat16",
        target=target,
        stream=stream,
        pdl=pdl,
    )


def varlen_gqa_attn_bf16(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens: Any,
    out: Any = None,
    *,
    scale: float | None = None,
    causal: bool | int = True,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Portable packed varlen GQA/MHA attention (causal or bidirectional, any ``head_dim <= 128``)."""
    fn = "sleek.models._embed_cute.varlen_gqa_attn_bf16"
    _check_cuda_tensor("q", q, ("bfloat16",), fn)
    _check_cuda_tensor("k", k, ("bfloat16",), fn)
    _check_cuda_tensor("v", v, ("bfloat16",), fn)
    _check_cuda_tensor("cu_seqlens", cu_seqlens, ("int32",), fn)

    q_shape = tuple(int(v) for v in q.shape)
    k_shape = tuple(int(v) for v in k.shape)
    v_shape = tuple(int(v) for v in v.shape)
    if len(q_shape) == 3:
        total_T, inferred_hq, inferred_hd = q_shape
        hq = inferred_hq if num_heads is None else _validate_int_arg("num_heads", num_heads, fn)
        hd = inferred_hd if head_dim is None else _validate_int_arg("head_dim", head_dim, fn)
        if q_shape != (total_T, hq, hd):
            raise ValueError(f"{fn}: q shape {q_shape} != ({total_T}, {hq}, {hd})")
    elif len(q_shape) == 2 and num_heads is not None and head_dim is not None:
        total_T = q_shape[0]
        hq = _validate_int_arg("num_heads", num_heads, fn)
        hd = _validate_int_arg("head_dim", head_dim, fn)
        if q_shape != (total_T, hq * hd):
            raise ValueError(f"{fn}: q shape {q_shape} != ({total_T}, {hq * hd})")
    else:
        raise ValueError(f"{fn}: q must be 3-D [total_T, H_q, D] (or 2-D with num_heads & head_dim), got {q_shape}")

    if len(k_shape) == 3:
        hkv = k_shape[1] if num_kv_heads is None else _validate_int_arg("num_kv_heads", num_kv_heads, fn)
        if k_shape != (total_T, hkv, hd):
            raise ValueError(f"{fn}: k shape {k_shape} != ({total_T}, {hkv}, {hd})")
    elif len(k_shape) == 2 and num_kv_heads is not None:
        hkv = _validate_int_arg("num_kv_heads", num_kv_heads, fn)
        if k_shape != (total_T, hkv * hd):
            raise ValueError(f"{fn}: k shape {k_shape} != ({total_T}, {hkv * hd})")
    else:
        raise ValueError(f"{fn}: k must be 3-D [total_T, H_kv, D] (or 2-D with num_kv_heads), got {k_shape}")

    if v_shape != k_shape:
        raise ValueError(f"{fn}: v shape {v_shape} != k shape {k_shape}")
    if hd <= 0 or hd > 128:
        raise ValueError(f"{fn}: head_dim must be in (0, 128], got {hd}")
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        raise ValueError(f"{fn}: num_heads={hq} must be a positive multiple of num_kv_heads={hkv}")

    cu_shape = tuple(int(v) for v in cu_seqlens.shape)
    if len(cu_shape) != 1 or cu_shape[0] < 1:
        raise ValueError(f"{fn}: cu_seqlens must be 1-D [B + 1] with length >= 1, got {cu_shape}")
    B = cu_shape[0] - 1
    sc = (1.0 / math.sqrt(float(hd))) if scale is None else _validate_finite_float("scale", scale, fn)

    items: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v), ("cu_seqlens", cu_seqlens)]
    if out is not None:
        _check_cuda_tensor("out", out, ("bfloat16",), fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != q_shape:
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != q shape {q_shape}")
        items.append(("out", out))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(q, eff_stream) as foreign_ext:
            out = alloc_like(q, q_shape, dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    elif total_T > 0:
        for nm, buf in (("q", q), ("k", k), ("v", v), ("cu_seqlens", cu_seqlens)):
            if _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not overlap {nm}")

    if total_T == 0:
        return out

    total_work = total_T * hq
    grid_x = (total_work + 3) // 4
    if (
        total_T > _MAX_INT32
        or B > _MAX_INT32
        or total_work > _MAX_UINT32
        or (hq * hd) > _MAX_UINT32
        or grid_x > _MAX_INT32
    ):
        raise ValueError(
            f"{fn}: launch dimensions exceed 32-bit kernel bounds "
            f"(total_T={total_T}, B={B}, hq={hq}, hd={hd}, grid_x={grid_x})"
        )

    do_causal = 1 if bool(causal) else 0
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)
    runner = _get_runner(
        ("varlen_gqa_attn", eff_target, use_pdl, use_l2),
        "make_varlen_gqa_attn_kernel",
        {"pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_embed_varlen_gqa_attn{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (q, k, v, cu_seqlens, out),
        int(q.data_ptr()),
        int(k.data_ptr()),
        int(v.data_ptr()),
        int(cu_seqlens.data_ptr()),
        int(out.data_ptr()),
        int(total_T),
        int(B),
        hq,
        hkv,
        hd,
        do_causal,
        sc,
        int(grid_x),
    )
    _bump_version(out)
    return out


def encoder_embed_layernorm_bf16(
    token_ids: Any,
    positions: Any,
    token_type_ids: Any,
    word_emb: Any,
    pos_emb: Any,
    type_emb: Any,
    ln_w: Any,
    ln_b: Any,
    out: Any = None,
    eps: float = 1e-12,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Fused ``word + pos + token_type`` embedding gather + exact FP32 LayerNorm -> BF16."""
    fn = "sleek.models._embed_cute.encoder_embed_layernorm_bf16"
    _check_cuda_tensor("token_ids", token_ids, ("int32",), fn)
    _check_cuda_tensor("word_emb", word_emb, ("bfloat16",), fn)
    _check_cuda_tensor("ln_w", ln_w, ("bfloat16",), fn)
    _check_cuda_tensor("ln_b", ln_b, ("bfloat16",), fn)

    we_shape = tuple(int(v) for v in word_emb.shape)
    if len(we_shape) != 2 or we_shape[0] <= 0 or we_shape[1] <= 0:
        raise ValueError(f"{fn}: word_emb must be non-empty 2-D [V, D], got {we_shape}")
    V, D = we_shape
    M = int(token_ids.numel())
    if tuple(int(v) for v in ln_w.shape) != (D,) or tuple(int(v) for v in ln_b.shape) != (D,):
        raise ValueError(f"{fn}: ln_w/ln_b shapes must be ({D},), got {tuple(ln_w.shape)}/{tuple(ln_b.shape)}")
    eps_f = _validate_positive_finite_float("eps", eps, fn)

    items: list[tuple[str, Any]] = [
        ("token_ids", token_ids),
        ("word_emb", word_emb),
        ("ln_w", ln_w),
        ("ln_b", ln_b),
    ]
    read_inputs: list[tuple[str, Any]] = list(items)
    dummy_ptr = int(word_emb.data_ptr())

    has_pos_emb = 0
    pos_ids_ptr = dummy_ptr
    pos_emb_ptr = dummy_ptr
    P = 1
    if pos_emb is not None:
        if positions is None:
            raise ValueError(f"{fn}: pos_emb provided without int32 positions[M]")
        _check_cuda_tensor("positions", positions, ("int32",), fn)
        _check_cuda_tensor("pos_emb", pos_emb, ("bfloat16",), fn)
        pe_shape = tuple(int(v) for v in pos_emb.shape)
        if len(pe_shape) != 2 or pe_shape[0] <= 0 or pe_shape[1] != D:
            raise ValueError(f"{fn}: pos_emb shape must be (P > 0, {D}), got {pe_shape}")
        if int(positions.numel()) != M:
            raise ValueError(f"{fn}: positions numel {int(positions.numel())} != M={M}")
        has_pos_emb = 1
        P = pe_shape[0]
        pos_ids_ptr = int(positions.data_ptr())
        pos_emb_ptr = int(pos_emb.data_ptr())
        items.extend((("positions", positions), ("pos_emb", pos_emb)))
        read_inputs.extend((("positions", positions), ("pos_emb", pos_emb)))

    has_type_emb = 0
    has_type_ids = 0
    const_type_id = 0
    type_ids_ptr = dummy_ptr
    type_emb_ptr = dummy_ptr
    TT = 1
    if type_emb is not None:
        _check_cuda_tensor("type_emb", type_emb, ("bfloat16",), fn)
        te_shape = tuple(int(v) for v in type_emb.shape)
        if len(te_shape) != 2 or te_shape[0] <= 0 or te_shape[1] != D:
            raise ValueError(f"{fn}: type_emb shape must be (TT > 0, {D}), got {te_shape}")
        has_type_emb = 1
        TT = te_shape[0]
        type_emb_ptr = int(type_emb.data_ptr())
        items.append(("type_emb", type_emb))
        read_inputs.append(("type_emb", type_emb))
        if token_type_ids is None:
            const_type_id = 0
        elif isinstance(token_type_ids, bool):
            raise TypeError(f"{fn}: token_type_ids must be None, int, or CUDA int32 tensor, got bool")
        elif isinstance(token_type_ids, int):
            const_type_id = int(token_type_ids)
            if const_type_id < _MIN_INT32 or const_type_id > _MAX_INT32:
                raise ValueError(f"{fn}: token_type_ids scalar {const_type_id} outside int32 range")
        else:
            _check_cuda_tensor("token_type_ids", token_type_ids, ("int32",), fn)
            if int(token_type_ids.numel()) != M:
                raise ValueError(f"{fn}: token_type_ids numel {int(token_type_ids.numel())} != M={M}")
            has_type_ids = 1
            type_ids_ptr = int(token_type_ids.data_ptr())
            items.append(("token_type_ids", token_type_ids))
            read_inputs.append(("token_type_ids", token_type_ids))

    if out is not None:
        _check_cuda_tensor("out", out, ("bfloat16",), fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != (M, D):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != ({M}, {D})")
        items.append(("out", out))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(word_emb, eff_stream) as foreign_ext:
            out = alloc_like(word_emb, (M, D), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    elif M > 0:
        for inm, ibuf in read_inputs:
            if _ranges_overlap(out, ibuf):
                raise ValueError(f"{fn}: out must not overlap {inm}")

    if M == 0:
        return out

    if M > _MAX_INT32 or D > _MAX_UINT32 or V > _MAX_INT32 or P > _MAX_INT32 or TT > _MAX_INT32:
        raise ValueError(
            f"{fn}: launch dimensions exceed 32-bit kernel bounds "
            f"(M={M}, D={D}, V={V}, P={P}, TT={TT})"
        )

    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_runner(
        ("encoder_embed_layernorm", eff_target, use_pdl),
        "make_encoder_embed_layernorm_kernel",
        {"pdl": use_pdl},
        f"sleek_embed_encoder_embed_layernorm{_pdl_tag(use_pdl)}",
        eff_target,
    )
    keep = (
        token_ids,
        positions if has_pos_emb else None,
        token_type_ids if has_type_ids else None,
        word_emb,
        pos_emb,
        type_emb,
        ln_w,
        ln_b,
        out,
    )
    runner.launch(
        eff_stream,
        keep,
        int(token_ids.data_ptr()),
        pos_ids_ptr,
        type_ids_ptr,
        int(word_emb.data_ptr()),
        pos_emb_ptr,
        type_emb_ptr,
        int(ln_w.data_ptr()),
        int(ln_b.data_ptr()),
        int(out.data_ptr()),
        int(M),
        int(D),
        int(V),
        int(P),
        int(TT),
        has_pos_emb,
        has_type_emb,
        has_type_ids,
        int(const_type_id),
        eps_f,
        int(M),
    )
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 6. AOT Inventory & Parallel CPU Precompilation
# ---------------------------------------------------------------------------


def list_embedding_aot_specs(
    target: str,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for every ``sleek.models._embed_cute`` kernel on ``target``."""
    eff_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    tag = _pdl_tag(eff_pdl)
    raw = (
        (
            "make_qkv_qknorm_rope_varlen_kernel",
            {"pdl": eff_pdl},
            f"sleek_embed_qkv_qknorm_rope_varlen{tag}",
        ),
        (
            "make_swiglu_packed_kernel",
            {"pdl": eff_pdl},
            f"sleek_embed_swiglu_packed{tag}",
        ),
        (
            "make_pool_slice_l2norm_kernel",
            {"out_dtype": "float32", "pdl": eff_pdl},
            f"sleek_embed_pool_slice_l2norm_f32{tag}",
        ),
        (
            "make_pool_slice_l2norm_kernel",
            {"out_dtype": "bfloat16", "pdl": eff_pdl},
            f"sleek_embed_pool_slice_l2norm_bf16{tag}",
        ),
        (
            "make_varlen_gqa_attn_kernel",
            {"pdl": eff_pdl, "l2_256b": use_l2},
            f"sleek_embed_varlen_gqa_attn{tag}",
        ),
        (
            "make_encoder_embed_layernorm_kernel",
            {"pdl": eff_pdl},
            f"sleek_embed_encoder_embed_layernorm{tag}",
        ),
    )
    specs: list[dict[str, Any]] = []
    for qualname, fkwargs, name in raw:
        spec: dict[str, Any] = {
            "mod_name": _THIS_MOD,
            "qualname": qualname,
            "factory_kwargs": fkwargs,
            "target": str(target),
            "name": name,
            "allow_spill": False,
            "mod_file": _THIS_FILE,
        }
        if cache_dir is not None:
            spec["cache_dir"] = cache_dir
        specs.append(spec)
    return specs


def precompile_embedding_kernels(
    target: str | None = None,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) all 6 CuTe DSL embedding kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_embedding_aot_specs(eff_target, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)
