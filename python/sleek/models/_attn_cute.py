# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell attention kernels for ``sleek.models``.

Provides model-agnostic, zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean) CuTe DSL factories
and zero-allocation TLS C-ABI launchers shared across all Sleek model families:
  - ``make_kv_write_kernel`` / ``kv_write``: direct BF16 KV cache writer supporting 2D/3D
    ``B == 1`` (including multi-token ``T >= 1`` verify writes) and 4D batched ``B >= 1``
    (``"bhsd"`` / ``"bshd"``), lockstep ``pos_dev[1]`` and per-sequence ``pos_dev[B]``.
  - ``make_gqa_decode_fused_kernel`` / ``gqa_decode_fused``: 1-pass 16-subwarp fused
    KV-write + GQA decode (``head_dim in {64, 128}``, ``B >= 1``, hoisted ``Uint64``
    pointers with ``IMAD=0`` in ``KV_LOOP``, overlapped K+V ``v4/v2`` loads, explicit
    half-warp shuffle masks, 0 ``bar.sync`` in ``KV_LOOP``, zero global scratch).
  - ``make_gqa_decode_split_kernel`` / ``make_gqa_decode_merge_kernel`` /
    ``gqa_decode_split_merge``: portable 4-target split-KV GQA decode fallback for long
    contexts or arbitrary ``head_dim <= 128``.
  - ``make_gqa_prefill_kernel`` / ``gqa_prefill_launch``: portable causal GQA prefill /
    multi-token verify supporting both scalar ``q_offset`` and ``CUDAGraph``-safe
    ``pos_dev`` in a single unified AOT kernel.
  - ``ATTENTION_AOT_TARGETS``, ``list_attention_aot_specs``, ``precompile_attention_kernels``:
    offline CPU precompilation & 4-target CI audit helpers.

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
from .._hosted_launch import _is_torch_tensor, _record_torch_tensors_stream, _stream_handle_or_none
from .._tensor_checks import (
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
)
from ..ptx import (
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)

__all__ = [
    "ATTENTION_AOT_TARGETS",
    "gqa_decode_fused",
    "gqa_decode_split_merge",
    "gqa_prefill_launch",
    "kv_write",
    "list_attention_aot_specs",
    "make_gqa_decode_fused_kernel",
    "make_gqa_decode_merge_kernel",
    "make_gqa_decode_split_kernel",
    "make_gqa_prefill_kernel",
    "make_kv_write_kernel",
    "precompile_attention_kernels",
]

ATTENTION_AOT_TARGETS = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
_THIS_MOD = "sleek.models._attn_cute"
_THIS_FILE = Path(__file__).resolve()
_LOG2E_F32 = 1.4426950408889634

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
    def ld_g_u16(addr, *, l2_256b: bool = False, loc=None, ip=None):
        mod = ".L2::256B" if l2_256b else ""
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
    def ld_g_u32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.u32 {$w0}, [{$r0}];",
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
    def ld_s_v2_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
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

    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_u32 = ld_g_u32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.st_g_b32 = st_g_b32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.ld_s_v2_f32 = ld_s_v2_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.unpack_bf16_u16 = unpack_bf16_u16
    ns.pack_bf16_u16 = pack_bf16_u16
    ns.fma_rn_f32 = fma_rn_f32
    ns.max_f32 = max_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.rcp_rn_f32 = rcp_rn_f32

    _OPS_CACHE = ns
    return ns


# ---------------------------------------------------------------------------
# 1. KV Cache Write Factory (2D/3D B=1 incl. verify, & 4D B>=1 bhsd/bshd)
# ---------------------------------------------------------------------------


def make_kv_write_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for zero-spill BF16 KV cache writer."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)

    @cute.kernel
    def _kv_write_kernel(
        k_in: cutlass.Uint64,
        v_in: cutlass.Uint64,
        pos_dev: cutlass.Uint64,
        k_cache: cutlass.Uint64,
        v_cache: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        eff_hkv: cutlass.Uint32,
        eff_hd: cutlass.Uint32,
        bph: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        pos_off: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bx_i, b_i, t_i = cute.arch.block_idx()
        tx_i, _, _ = cute.arch.thread_idx()
        bx = cutlass.Uint32(bx_i)
        b = cutlass.Uint32(b_i)
        t = cutlass.Uint32(t_i)
        tx = cutlass.Uint32(tx_i)

        if (b < B) & (t < T):
            h = cutlass.Uint32(0)
            d = cutlass.Uint32(0)
            if bph == cutlass.Uint32(1):
                h = bx
                d = tx
            elif eff_hkv == cutlass.Uint32(1):
                h = cutlass.Uint32(0)
                d = bx * cutlass.Uint32(256) + tx
            else:
                h = bx // bph
                rem = bx - h * bph
                d = rem * cutlass.Uint32(256) + tx

            if (h < eff_hkv) & (d < eff_hd):
                p_idx = cutlass.select_(pos_per_batch != cutlass.Uint32(0), b, cutlass.Uint32(0))
                pos_s = op.ld_g_s32(pos_dev + (cutlass.Uint64(p_idx) << cutlass.Uint64(2)))
                if pos_s >= cutlass.Int32(0):
                    dst_t = cutlass.Uint64(cutlass.Uint32(pos_s)) + cutlass.Uint64(pos_off) + cutlass.Uint64(t)
                    if dst_t < cutlass.Uint64(max_seq):
                        kvd = eff_hkv * eff_hd
                        row = b * T + t
                        col = h * eff_hd + d
                        s_off = (cutlass.Uint64(row) * cutlass.Uint64(kvd) + cutlass.Uint64(col)) << cutlass.Uint64(1)
                        d_off = (
                            cutlass.Uint64(d)
                            + cutlass.Uint64(b) * kv_batch_stride
                            + cutlass.Uint64(h) * kv_head_stride
                            + dst_t * kv_tok_stride
                        ) << cutlass.Uint64(1)
                        hk = op.ld_g_u16(k_in + s_off)
                        op.st_g_u16(k_cache + d_off, hk)
                        hv = op.ld_g_u16(v_in + s_off)
                        op.st_g_u16(v_cache + d_off, hv)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        k_in: cutlass.Uint64,
        v_in: cutlass.Uint64,
        pos_dev: cutlass.Uint64,
        k_cache: cutlass.Uint64,
        v_cache: cutlass.Uint64,
        B: cutlass.Uint32,
        T: cutlass.Uint32,
        eff_hkv: cutlass.Uint32,
        eff_hd: cutlass.Uint32,
        bph: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        pos_off: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _kv_write_kernel(
            k_in,
            v_in,
            pos_dev,
            k_cache,
            v_cache,
            B,
            T,
            eff_hkv,
            eff_hd,
            bph,
            max_seq,
            pos_off,
            pos_per_batch,
            kv_batch_stride,
            kv_head_stride,
            kv_tok_stride,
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
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(128),
        cutlass.Uint32(1),
        cutlass.Uint32(64),
        cutlass.Uint32(0),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(128),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 2. Fused 1-Pass 16-Subwarp KV Write + GQA Decode (head_dim in {64, 128})
# ---------------------------------------------------------------------------


def make_gqa_decode_fused_kernel(head_dim: int = 128, pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for batched 1-pass 16-subwarp fused KV-write + GQA decode."""
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"make_gqa_decode_fused_kernel: head_dim must be 64 or 128, got {HD}")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    is_d128 = HD == 128
    lane_byte_shift = 4 if is_d128 else 3  # 16 B (v4) or 8 B (v2) per sub-lane
    smem_lane_shift = 5 if is_d128 else 4  # 32 B (8 f32) or 16 B (4 f32) per sub-lane
    merge_lane_shift = 4 if is_d128 else 3  # 16 B (4 f32) or 8 B (2 f32) per warp-0 lane
    out_lane_shift = 3 if is_d128 else 2  # 8 B (v2) or 4 B (b32) per warp-0 lane
    log2e = _LOG2E_F32

    @cute.kernel
    def _gqa_decode_fused_kernel(
        q_ptr: cutlass.Uint64,
        k_cur_ptr: cutlass.Uint64,
        v_cur_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), 16)
        s_o = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16 * HD), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        q_idx_i, b_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        q_idx = cutlass.Uint32(q_idx_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)

        if (q_idx < hq) & (b < B):
            sw = tid >> cutlass.Uint32(4)
            sl = tid & cutlass.Uint32(15)
            lo_half = (tid & cutlass.Uint32(16)) == cutlass.Uint32(0)
            wmask = cutlass.select_(lo_half, cutlass.Uint32(0x0000FFFF), cutlass.Uint32(0xFFFF0000))

            gqa = hq // hkv
            kv_idx = q_idx // gqa
            lead = kv_idx * gqa

            p_idx = cutlass.select_(pos_per_batch != cutlass.Uint32(0), b, cutlass.Uint32(0))
            pos_s = op.ld_g_s32(pos_dev_ptr + (cutlass.Uint64(p_idx) << cutlass.Uint64(2)))
            pos_nn = cutlass.select_(pos_s < cutlass.Int32(0), cutlass.Uint32(0), cutlass.Uint32(pos_s))
            write_ok = (pos_s >= cutlass.Int32(0)) & (pos_nn < max_seq)
            pos_lim = cutlass.select_(pos_nn < max_seq, pos_nn, max_seq)

            kv_bh_bytes = (
                cutlass.Uint64(b) * kv_batch_stride + cutlass.Uint64(kv_idx) * kv_head_stride
            ) << cutlass.Uint64(1)
            sl_boff = cutlass.Uint64(sl << cutlass.Uint32(lane_byte_shift))

            # Step 1: leader CTA per (b, kv_idx) writes k_cur/v_cur -> cache[b, kv_idx, pos_lim]
            if (q_idx == lead) & write_ok & (tid < cutlass.Uint32(16)):
                cur_row = b * hkv + kv_idx
                cur_off = cutlass.Uint64(cur_row) * cutlass.Uint64(HD * 2) + sl_boff
                dst_off = kv_bh_bytes + ((cutlass.Uint64(pos_lim) * kv_tok_stride) << cutlass.Uint64(1)) + sl_boff
                if cutlass.const_expr(is_d128):
                    wk0, wk1, wk2, wk3 = op.ld_g_v4_b32(k_cur_ptr + cur_off)
                    wv0, wv1, wv2, wv3 = op.ld_g_v4_b32(v_cur_ptr + cur_off)
                    op.st_g_v4_b32(kc_ptr + dst_off, wk0, wk1, wk2, wk3)
                    op.st_g_v4_b32(vc_ptr + dst_off, wv0, wv1, wv2, wv3)
                else:
                    wk0, wk1 = op.ld_g_v2_b32(k_cur_ptr + cur_off)
                    wv0, wv1 = op.ld_g_v2_b32(v_cur_ptr + cur_off)
                    op.st_g_v2_b32(kc_ptr + dst_off, wk0, wk1)
                    op.st_g_v2_b32(vc_ptr + dst_off, wv0, wv1)

            # Step 2: Load Q[b, q_idx] into registers and pre-scale by scale
            q_off = cutlass.Uint64(b * hq + q_idx) * cutlass.Uint64(HD * 2) + sl_boff
            f_m = cutlass.Float32(-math.inf)
            f_l = cutlass.Float32(0.0)

            if cutlass.const_expr(is_d128):
                qr0, qr1, qr2, qr3 = op.ld_g_v4_b32(q_ptr + q_off)
                fq0, fq1 = op.unpack_bf16x2(qr0)
                fq2, fq3 = op.unpack_bf16x2(qr1)
                fq4, fq5 = op.unpack_bf16x2(qr2)
                fq6, fq7 = op.unpack_bf16x2(qr3)
                fq0 = fq0 * scale
                fq1 = fq1 * scale
                fq2 = fq2 * scale
                fq3 = fq3 * scale
                fq4 = fq4 * scale
                fq5 = fq5 * scale
                fq6 = fq6 * scale
                fq7 = fq7 * scale

                fo0 = cutlass.Float32(0.0)
                fo1 = cutlass.Float32(0.0)
                fo2 = cutlass.Float32(0.0)
                fo3 = cutlass.Float32(0.0)
                fo4 = cutlass.Float32(0.0)
                fo5 = cutlass.Float32(0.0)
                fo6 = cutlass.Float32(0.0)
                fo7 = cutlass.Float32(0.0)

                if sw < pos_lim:
                    init_off = kv_bh_bytes + ((cutlass.Uint64(sw) * kv_tok_stride) << cutlass.Uint64(1)) + sl_boff
                    kp = kc_ptr + init_off
                    vp = vc_ptr + init_off
                    stride16 = kv_tok_stride << cutlass.Uint64(5)
                    n_iters = cutlass.Int32((pos_lim - sw + cutlass.Uint32(15)) >> cutlass.Uint32(4))
                    for _ in cutlass.range(n_iters, unroll=1):
                        k0, k1, k2, k3 = op.ld_g_v4_b32(kp, nc=False, l2_256b=use_l2)
                        ka0, kb0 = op.unpack_bf16x2(k0)
                        dot = fq0 * ka0
                        dot = op.fma_rn_f32(fq1, kb0, dot)
                        v0, v1, v2, v3 = op.ld_g_v4_b32(vp, nc=False, l2_256b=use_l2)
                        ka1, kb1 = op.unpack_bf16x2(k1)
                        dot = op.fma_rn_f32(fq2, ka1, dot)
                        dot = op.fma_rn_f32(fq3, kb1, dot)
                        ka2, kb2 = op.unpack_bf16x2(k2)
                        dot = op.fma_rn_f32(fq4, ka2, dot)
                        dot = op.fma_rn_f32(fq5, kb2, dot)
                        ka3, kb3 = op.unpack_bf16x2(k3)
                        dot = op.fma_rn_f32(fq6, ka3, dot)
                        dot = op.fma_rn_f32(fq7, kb3, dot)

                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1), mask=wmask, mask_and_clamp=31)

                        mnew = op.max_f32(f_m, dot)
                        alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                        pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                        f_l = op.fma_rn_f32(f_l, alpha, pv)
                        f_m = mnew

                        va0, vb0 = op.unpack_bf16x2(v0)
                        fo0 = op.fma_rn_f32(pv, va0, fo0 * alpha)
                        fo1 = op.fma_rn_f32(pv, vb0, fo1 * alpha)
                        va1, vb1 = op.unpack_bf16x2(v1)
                        fo2 = op.fma_rn_f32(pv, va1, fo2 * alpha)
                        fo3 = op.fma_rn_f32(pv, vb1, fo3 * alpha)
                        va2, vb2 = op.unpack_bf16x2(v2)
                        fo4 = op.fma_rn_f32(pv, va2, fo4 * alpha)
                        fo5 = op.fma_rn_f32(pv, vb2, fo5 * alpha)
                        va3, vb3 = op.unpack_bf16x2(v3)
                        fo6 = op.fma_rn_f32(pv, va3, fo6 * alpha)
                        fo7 = op.fma_rn_f32(pv, vb3, fo7 * alpha)

                        kp = kp + stride16
                        vp = vp + stride16

                # Race-free current token t == pos_lim read directly from k_cur/v_cur (only when in-bounds)
                if write_ok & (sw == (pos_lim & cutlass.Uint32(15))):
                    cur_row = b * hkv + kv_idx
                    cur_off = cutlass.Uint64(cur_row) * cutlass.Uint64(HD * 2) + sl_boff
                    k0, k1, k2, k3 = op.ld_g_v4_b32(k_cur_ptr + cur_off)
                    v0, v1, v2, v3 = op.ld_g_v4_b32(v_cur_ptr + cur_off)

                    ka0, kb0 = op.unpack_bf16x2(k0)
                    dot = fq0 * ka0
                    dot = op.fma_rn_f32(fq1, kb0, dot)
                    ka1, kb1 = op.unpack_bf16x2(k1)
                    dot = op.fma_rn_f32(fq2, ka1, dot)
                    dot = op.fma_rn_f32(fq3, kb1, dot)
                    ka2, kb2 = op.unpack_bf16x2(k2)
                    dot = op.fma_rn_f32(fq4, ka2, dot)
                    dot = op.fma_rn_f32(fq5, kb2, dot)
                    ka3, kb3 = op.unpack_bf16x2(k3)
                    dot = op.fma_rn_f32(fq6, ka3, dot)
                    dot = op.fma_rn_f32(fq7, kb3, dot)

                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1), mask=wmask, mask_and_clamp=31)

                    mnew = op.max_f32(f_m, dot)
                    alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                    pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                    f_l = op.fma_rn_f32(f_l, alpha, pv)
                    f_m = mnew

                    va0, vb0 = op.unpack_bf16x2(v0)
                    fo0 = op.fma_rn_f32(pv, va0, fo0 * alpha)
                    fo1 = op.fma_rn_f32(pv, vb0, fo1 * alpha)
                    va1, vb1 = op.unpack_bf16x2(v1)
                    fo2 = op.fma_rn_f32(pv, va1, fo2 * alpha)
                    fo3 = op.fma_rn_f32(pv, vb1, fo3 * alpha)
                    va2, vb2 = op.unpack_bf16x2(v2)
                    fo4 = op.fma_rn_f32(pv, va2, fo4 * alpha)
                    fo5 = op.fma_rn_f32(pv, vb2, fo5 * alpha)
                    va3, vb3 = op.unpack_bf16x2(v3)
                    fo6 = op.fma_rn_f32(pv, va3, fo6 * alpha)
                    fo7 = op.fma_rn_f32(pv, vb3, fo7 * alpha)

                # Step 3: Store subwarp partials to SMEM
                if sl == cutlass.Uint32(0):
                    s_m[cutlass.Int32(sw)] = f_m
                    s_l[cutlass.Int32(sw)] = f_l
                so_base = op.smem_ptr_u32(s_o.iterator)
                sptr = so_base + sw * cutlass.Uint32(HD * 4) + (sl << cutlass.Uint32(smem_lane_shift))
                op.st_s_v4_f32(sptr, fo0, fo1, fo2, fo3)
                op.st_s_v4_f32(sptr + cutlass.Uint32(16), fo4, fo5, fo6, fo7)
                cute.arch.barrier()

                if tid < cutlass.Uint32(32):
                    gm = s_m[cutlass.Int32(0)]
                    for sw_i in cutlass.range(1, 16, unroll=1):
                        gm = op.max_f32(gm, s_m[sw_i])
                    gl = cutlass.Float32(0.0)
                    mo0 = cutlass.Float32(0.0)
                    mo1 = cutlass.Float32(0.0)
                    mo2 = cutlass.Float32(0.0)
                    mo3 = cutlass.Float32(0.0)
                    m_sptr = so_base + (tid << cutlass.Uint32(merge_lane_shift))
                    for sw_i in cutlass.range(16, unroll=1):
                        ll = s_l[sw_i]
                        if ~(ll == cutlass.Float32(0.0)):
                            lm = s_m[sw_i]
                            w = op.ex2_ftz_f32((lm - gm) * cutlass.Float32(log2e))
                            gl = op.fma_rn_f32(ll, w, gl)
                            lv0, lv1, lv2, lv3 = op.ld_s_v4_f32(m_sptr + cutlass.Uint32(sw_i) * cutlass.Uint32(HD * 4))
                            mo0 = op.fma_rn_f32(lv0, w, mo0)
                            mo1 = op.fma_rn_f32(lv1, w, mo1)
                            mo2 = op.fma_rn_f32(lv2, w, mo2)
                            mo3 = op.fma_rn_f32(lv3, w, mo3)
                    inv_l = cutlass.select_(~(gl == cutlass.Float32(0.0)), op.rcp_rn_f32(gl), cutlass.Float32(0.0))
                    mo0 = mo0 * inv_l
                    mo1 = mo1 * inv_l
                    mo2 = mo2 * inv_l
                    mo3 = mo3 * inv_l
                    pk0 = op.pack_bf16x2(mo0, mo1)
                    pk1 = op.pack_bf16x2(mo2, mo3)
                    o_off = cutlass.Uint64(b * hq + q_idx) * cutlass.Uint64(HD * 2) + cutlass.Uint64(
                        tid << cutlass.Uint32(out_lane_shift)
                    )
                    op.st_g_v2_b32(out_ptr + o_off, pk0, pk1)
            else:
                # head_dim == 64 (E=4, v2.b32 per sub-lane, ME=2 per warp-0 lane)
                qr0, qr1 = op.ld_g_v2_b32(q_ptr + q_off)
                fq0, fq1 = op.unpack_bf16x2(qr0)
                fq2, fq3 = op.unpack_bf16x2(qr1)
                fq0 = fq0 * scale
                fq1 = fq1 * scale
                fq2 = fq2 * scale
                fq3 = fq3 * scale

                fo0 = cutlass.Float32(0.0)
                fo1 = cutlass.Float32(0.0)
                fo2 = cutlass.Float32(0.0)
                fo3 = cutlass.Float32(0.0)

                if sw < pos_lim:
                    init_off = kv_bh_bytes + ((cutlass.Uint64(sw) * kv_tok_stride) << cutlass.Uint64(1)) + sl_boff
                    kp = kc_ptr + init_off
                    vp = vc_ptr + init_off
                    stride16 = kv_tok_stride << cutlass.Uint64(5)
                    n_iters = cutlass.Int32((pos_lim - sw + cutlass.Uint32(15)) >> cutlass.Uint32(4))
                    for _ in cutlass.range(n_iters, unroll=1):
                        k0, k1 = op.ld_g_v2_b32(kp, nc=False, l2_256b=use_l2)
                        v0, v1 = op.ld_g_v2_b32(vp, nc=False, l2_256b=use_l2)

                        ka0, kb0 = op.unpack_bf16x2(k0)
                        dot = fq0 * ka0
                        dot = op.fma_rn_f32(fq1, kb0, dot)
                        ka1, kb1 = op.unpack_bf16x2(k1)
                        dot = op.fma_rn_f32(fq2, ka1, dot)
                        dot = op.fma_rn_f32(fq3, kb1, dot)

                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2), mask=wmask, mask_and_clamp=31)
                        dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1), mask=wmask, mask_and_clamp=31)

                        mnew = op.max_f32(f_m, dot)
                        alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                        pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                        f_l = op.fma_rn_f32(f_l, alpha, pv)
                        f_m = mnew

                        va0, vb0 = op.unpack_bf16x2(v0)
                        fo0 = op.fma_rn_f32(pv, va0, fo0 * alpha)
                        fo1 = op.fma_rn_f32(pv, vb0, fo1 * alpha)
                        va1, vb1 = op.unpack_bf16x2(v1)
                        fo2 = op.fma_rn_f32(pv, va1, fo2 * alpha)
                        fo3 = op.fma_rn_f32(pv, vb1, fo3 * alpha)

                        kp = kp + stride16
                        vp = vp + stride16

                if write_ok & (sw == (pos_lim & cutlass.Uint32(15))):
                    cur_row = b * hkv + kv_idx
                    cur_off = cutlass.Uint64(cur_row) * cutlass.Uint64(HD * 2) + sl_boff
                    k0, k1 = op.ld_g_v2_b32(k_cur_ptr + cur_off)
                    v0, v1 = op.ld_g_v2_b32(v_cur_ptr + cur_off)

                    ka0, kb0 = op.unpack_bf16x2(k0)
                    dot = fq0 * ka0
                    dot = op.fma_rn_f32(fq1, kb0, dot)
                    ka1, kb1 = op.unpack_bf16x2(k1)
                    dot = op.fma_rn_f32(fq2, ka1, dot)
                    dot = op.fma_rn_f32(fq3, kb1, dot)

                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(8), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(4), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(2), mask=wmask, mask_and_clamp=31)
                    dot = dot + ao.shfl_bfly_mask(dot, cutlass.Int32(1), mask=wmask, mask_and_clamp=31)

                    mnew = op.max_f32(f_m, dot)
                    alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                    pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                    f_l = op.fma_rn_f32(f_l, alpha, pv)
                    f_m = mnew

                    va0, vb0 = op.unpack_bf16x2(v0)
                    fo0 = op.fma_rn_f32(pv, va0, fo0 * alpha)
                    fo1 = op.fma_rn_f32(pv, vb0, fo1 * alpha)
                    va1, vb1 = op.unpack_bf16x2(v1)
                    fo2 = op.fma_rn_f32(pv, va1, fo2 * alpha)
                    fo3 = op.fma_rn_f32(pv, vb1, fo3 * alpha)

                if sl == cutlass.Uint32(0):
                    s_m[cutlass.Int32(sw)] = f_m
                    s_l[cutlass.Int32(sw)] = f_l
                so_base = op.smem_ptr_u32(s_o.iterator)
                sptr = so_base + sw * cutlass.Uint32(HD * 4) + (sl << cutlass.Uint32(smem_lane_shift))
                op.st_s_v4_f32(sptr, fo0, fo1, fo2, fo3)
                cute.arch.barrier()

                if tid < cutlass.Uint32(32):
                    gm = s_m[cutlass.Int32(0)]
                    for sw_i in cutlass.range(1, 16, unroll=1):
                        gm = op.max_f32(gm, s_m[sw_i])
                    gl = cutlass.Float32(0.0)
                    mo0 = cutlass.Float32(0.0)
                    mo1 = cutlass.Float32(0.0)
                    m_sptr = so_base + (tid << cutlass.Uint32(merge_lane_shift))
                    for sw_i in cutlass.range(16, unroll=1):
                        ll = s_l[sw_i]
                        if ~(ll == cutlass.Float32(0.0)):
                            lm = s_m[sw_i]
                            w = op.ex2_ftz_f32((lm - gm) * cutlass.Float32(log2e))
                            gl = op.fma_rn_f32(ll, w, gl)
                            lv0, lv1 = op.ld_s_v2_f32(m_sptr + cutlass.Uint32(sw_i) * cutlass.Uint32(HD * 4))
                            mo0 = op.fma_rn_f32(lv0, w, mo0)
                            mo1 = op.fma_rn_f32(lv1, w, mo1)
                    inv_l = cutlass.select_(~(gl == cutlass.Float32(0.0)), op.rcp_rn_f32(gl), cutlass.Float32(0.0))
                    mo0 = mo0 * inv_l
                    mo1 = mo1 * inv_l
                    pk0 = op.pack_bf16x2(mo0, mo1)
                    o_off = cutlass.Uint64(b * hq + q_idx) * cutlass.Uint64(HD * 2) + cutlass.Uint64(
                        tid << cutlass.Uint32(out_lane_shift)
                    )
                    op.st_g_b32(out_ptr + o_off, pk0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        k_cur_ptr: cutlass.Uint64,
        v_cur_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gqa_decode_fused_kernel(
            q_ptr,
            k_cur_ptr,
            v_cur_ptr,
            kc_ptr,
            vc_ptr,
            pos_dev_ptr,
            out_ptr,
            hq,
            hkv,
            max_seq,
            B,
            pos_per_batch,
            kv_batch_stride,
            kv_head_stride,
            kv_tok_stride,
            scale,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(256, 1, 1),
            min_blocks_per_mp=6,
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
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(HD),
        cutlass.Float32(0.1),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"head_dim": HD, "pdl": use_pdl, "l2_256b": use_l2}


# ---------------------------------------------------------------------------
# 3. Portable Split-KV GQA Decode (Stage 1 Split + Stage 2 Deterministic Merge)
# ---------------------------------------------------------------------------


def make_gqa_decode_split_kernel(pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for Split-KV GQA decode Stage 1 (128 threads/CTA)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    log2e = _LOG2E_F32

    @cute.kernel
    def _gqa_decode_split_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        nsplits: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
    ):
        smem = cutlass.utils.SmemAllocator()
        # 2-slot ping-pong [8] eliminates cross-iteration WAR hazard with 1 barrier/iter
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        q_idx_i, sp_i, b_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        q_idx = cutlass.Uint32(q_idx_i)
        sp = cutlass.Uint32(sp_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)

        if (q_idx < hq) & (sp < nsplits) & (b < B):
            lane = tid & cutlass.Uint32(31)
            warp = tid >> cutlass.Uint32(5)
            in_d = tid < hd

            gqa = hq // hkv
            kv_idx = q_idx // gqa
            bq = b * hq + q_idx

            p_idx = cutlass.select_(pos_per_batch != cutlass.Uint32(0), b, cutlass.Uint32(0))
            pos_s = op.ld_g_s32(pos_dev_ptr + (cutlass.Uint64(p_idx) << cutlass.Uint64(2)))
            seq_raw = cutlass.select_(
                pos_s < cutlass.Int32(0),
                cutlass.Uint32(0),
                cutlass.Uint32(pos_s) + cutlass.Uint32(1),
            )
            seq = cutlass.select_(seq_raw < max_seq, seq_raw, max_seq)
            chunk = (seq + nsplits - cutlass.Uint32(1)) // nsplits
            t0 = sp * chunk
            t1_raw = t0 + chunk
            t1 = cutlass.select_(t1_raw < seq, t1_raw, seq)

            f_q = cutlass.Float32(0.0)
            if in_d:
                q_off = (cutlass.Uint64(bq) * cutlass.Uint64(hd) + cutlass.Uint64(tid)) << cutlass.Uint64(1)
                f_q = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + q_off)) * scale

            f_acc = cutlass.Float32(0.0)
            f_m = cutlass.Float32(-math.inf)
            f_l = cutlass.Float32(0.0)

            if t0 < t1:
                base_el = (
                    cutlass.Uint64(tid)
                    + cutlass.Uint64(b) * kv_batch_stride
                    + cutlass.Uint64(kv_idx) * kv_head_stride
                    + cutlass.Uint64(t0) * kv_tok_stride
                )
                base_off = base_el << cutlass.Uint64(1)
                kp = kc_ptr + base_off
                vp = vc_ptr + base_off
                tstr_b = kv_tok_stride << cutlass.Uint64(1)
                n_toks = cutlass.Int32(t1 - t0)
                for idx in cutlass.range(n_toks, unroll=1):
                    prod = cutlass.Float32(0.0)
                    hv = cutlass.Uint16(0)
                    if in_d:
                        hk = op.ld_g_u16(kp, l2_256b=use_l2)
                        hv = op.ld_g_u16(vp, l2_256b=use_l2)
                        prod = f_q * op.unpack_bf16_u16(hk)

                    prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(16))
                    prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(8))
                    prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(4))
                    prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(2))
                    prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(1))

                    s_base = (idx & cutlass.Int32(1)) << cutlass.Int32(2)
                    if lane == cutlass.Uint32(0):
                        s_red[s_base + cutlass.Int32(warp)] = prod
                    cute.arch.barrier()
                    dot = (
                        s_red[s_base]
                        + s_red[s_base + cutlass.Int32(1)]
                        + s_red[s_base + cutlass.Int32(2)]
                        + s_red[s_base + cutlass.Int32(3)]
                    )

                    mnew = op.max_f32(f_m, dot)
                    alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                    pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                    f_l = op.fma_rn_f32(f_l, alpha, pv)
                    f_m = mnew
                    if in_d:
                        fv = op.unpack_bf16_u16(hv)
                        f_acc = op.fma_rn_f32(pv, fv, f_acc * alpha)

                    kp = kp + tstr_b
                    vp = vp + tstr_b

            slot = bq * nsplits + sp
            if in_d:
                po_off = (cutlass.Uint64(slot) * cutlass.Uint64(hd) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                op.st_g_f32(part_o_ptr + po_off, f_acc)
            if tid == cutlass.Uint32(0):
                pml_p = part_ml_ptr + (cutlass.Uint64(slot) << cutlass.Uint64(3))
                op.st_g_f32(pml_p, f_m)
                op.st_g_f32(pml_p + cutlass.Uint64(4), f_l)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        max_seq: cutlass.Uint32,
        nsplits: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gqa_decode_split_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            pos_dev_ptr,
            part_o_ptr,
            part_ml_ptr,
            hq,
            hkv,
            hd,
            max_seq,
            nsplits,
            B,
            pos_per_batch,
            kv_batch_stride,
            kv_head_stride,
            kv_tok_stride,
            scale,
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
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(128),
        cutlass.Uint32(64),
        cutlass.Uint32(8),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(128),
        cutlass.Float32(0.1),
        cutlass.Int32(8),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl, "l2_256b": use_l2}


def make_gqa_decode_merge_kernel(pdl: bool = True):
    """Build ``@cute.jit`` factory for Split-KV GQA decode Stage 2 deterministic merge."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    log2e = _LOG2E_F32

    @cute.kernel
    def _gqa_decode_merge_kernel(
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hd: cutlass.Uint32,
        nsplits: cutlass.Uint32,
        B: cutlass.Uint32,
    ):
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        q_idx_i, b_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        q_idx = cutlass.Uint32(q_idx_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)

        if (q_idx < hq) & (b < B) & (tid < hd):
            bq = b * hq + q_idx
            slot0 = bq * nsplits
            pml_base = part_ml_ptr + (cutlass.Uint64(slot0) << cutlass.Uint64(3))
            po_p = part_o_ptr + ((cutlass.Uint64(slot0) * cutlass.Uint64(hd) + cutlass.Uint64(tid)) << cutlass.Uint64(2))
            po_str = cutlass.Uint64(hd) << cutlass.Uint64(2)

            mmax = cutlass.Float32(-math.inf)
            p = pml_base
            sp = cutlass.Uint32(0)
            while sp < nsplits:
                mmax = op.max_f32(mmax, op.ld_g_f32(p))
                p = p + cutlass.Uint64(8)
                sp = sp + cutlass.Uint32(1)

            ltot = cutlass.Float32(0.0)
            otot = cutlass.Float32(0.0)
            p = pml_base
            sp = cutlass.Uint32(0)
            while sp < nsplits:
                fm = op.ld_g_f32(p)
                fl = op.ld_g_f32(p + cutlass.Uint64(4))
                if ~(fl == cutlass.Float32(0.0)):
                    w = op.ex2_ftz_f32((fm - mmax) * cutlass.Float32(log2e))
                    ltot = op.fma_rn_f32(fl, w, ltot)
                    fo = op.ld_g_f32(po_p)
                    otot = op.fma_rn_f32(fo, w, otot)
                p = p + cutlass.Uint64(8)
                po_p = po_p + po_str
                sp = sp + cutlass.Uint32(1)

            inv_l = cutlass.select_(~(ltot == cutlass.Float32(0.0)), op.rcp_rn_f32(ltot), cutlass.Float32(0.0))
            hv = op.pack_bf16_u16(otot * inv_l)
            o_off = (cutlass.Uint64(bq) * cutlass.Uint64(hd) + cutlass.Uint64(tid)) << cutlass.Uint64(1)
            op.st_g_u16(out_ptr + o_off, hv)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        part_o_ptr: cutlass.Uint64,
        part_ml_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        hq: cutlass.Uint32,
        hd: cutlass.Uint32,
        nsplits: cutlass.Uint32,
        B: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gqa_decode_merge_kernel(part_o_ptr, part_ml_ptr, out_ptr, hq, hd, nsplits, B).launch(
            grid=(grid_x, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(8),
        cutlass.Uint32(128),
        cutlass.Uint32(8),
        cutlass.Uint32(1),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. Portable Causal GQA Prefill / Multi-Token Verify (unified scalar + pos_dev)
# ---------------------------------------------------------------------------


def make_gqa_prefill_kernel(pdl: bool = True, l2_256b: bool = False):
    """Build ``@cute.jit`` factory for batched causal GQA prefill / verify (scalar ``q_offset`` or ``pos_dev``)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)
    log2e = _LOG2E_F32

    @cute.kernel
    def _gqa_prefill_kernel(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        qoff_in: cutlass.Uint32,
        tkv_cap: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
    ):
        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        q_idx_i, row_i, b_i = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        q_idx = cutlass.Uint32(q_idx_i)
        row = cutlass.Uint32(row_i)
        b = cutlass.Uint32(b_i)
        tid = cutlass.Uint32(tid_i)

        if (q_idx < hq) & (row < T) & (b < B):
            lane = tid & cutlass.Uint32(31)
            warp = tid >> cutlass.Uint32(5)
            in_d = tid < hd

            gqa = hq // hkv
            kv_idx = q_idx // gqa
            qd64 = cutlass.Uint64(hq) * cutlass.Uint64(hd)
            qcol64 = cutlass.Uint64(q_idx) * cutlass.Uint64(hd) + cutlass.Uint64(tid)
            q_row64 = cutlass.Uint64(b) * cutlass.Uint64(T) + cutlass.Uint64(row)
            qo_off = (q_row64 * qd64 + qcol64) << cutlass.Uint64(1)

            qoff_s = cutlass.Int32(qoff_in)
            if pos_dev_ptr != cutlass.Uint64(0):
                p_idx = cutlass.select_(pos_per_batch != cutlass.Uint32(0), b, cutlass.Uint32(0))
                qoff_s = op.ld_g_s32(pos_dev_ptr + (cutlass.Uint64(p_idx) << cutlass.Uint64(2)))
            qoff_nn = cutlass.select_(qoff_s < cutlass.Int32(0), cutlass.Uint32(0), cutlass.Uint32(qoff_s))
            t_end_64 = cutlass.Uint64(qoff_nn) + cutlass.Uint64(row) + cutlass.Uint64(1)
            tkv_64 = cutlass.Uint64(tkv_cap)
            t_end = cutlass.Uint32(cutlass.select_(t_end_64 < tkv_64, t_end_64, tkv_64))

            f_q = cutlass.Float32(0.0)
            if in_d:
                f_q = op.unpack_bf16_u16(op.ld_g_u16(q_ptr + qo_off)) * scale

            f_acc = cutlass.Float32(0.0)
            f_m = cutlass.Float32(-math.inf)
            f_l = cutlass.Float32(0.0)

            kv_init = (
                cutlass.Uint64(b) * kv_batch_stride
                + cutlass.Uint64(kv_idx) * kv_head_stride
                + cutlass.Uint64(tid)
            ) << cutlass.Uint64(1)
            kp = kc_ptr + kv_init
            vp = vc_ptr + kv_init
            tstr_b = kv_tok_stride << cutlass.Uint64(1)
            for idx in cutlass.range(cutlass.Int32(t_end), unroll=1):
                prod = cutlass.Float32(0.0)
                hv = cutlass.Uint16(0)
                if in_d:
                    hk = op.ld_g_u16(kp, l2_256b=use_l2)
                    hv = op.ld_g_u16(vp, l2_256b=use_l2)
                    prod = f_q * op.unpack_bf16_u16(hk)

                prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(16))
                prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(8))
                prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(4))
                prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(2))
                prod = prod + ao.shfl_bfly_mask(prod, cutlass.Int32(1))

                s_base = (idx & cutlass.Int32(1)) << cutlass.Int32(2)
                if lane == cutlass.Uint32(0):
                    s_red[s_base + cutlass.Int32(warp)] = prod
                cute.arch.barrier()
                dot = (
                    s_red[s_base]
                    + s_red[s_base + cutlass.Int32(1)]
                    + s_red[s_base + cutlass.Int32(2)]
                    + s_red[s_base + cutlass.Int32(3)]
                )

                mnew = op.max_f32(f_m, dot)
                alpha = op.ex2_ftz_f32((f_m - mnew) * cutlass.Float32(log2e))
                pv = op.ex2_ftz_f32((dot - mnew) * cutlass.Float32(log2e))
                f_l = op.fma_rn_f32(f_l, alpha, pv)
                f_m = mnew
                if in_d:
                    fv = op.unpack_bf16_u16(hv)
                    f_acc = op.fma_rn_f32(pv, fv, f_acc * alpha)

                kp = kp + tstr_b
                vp = vp + tstr_b

            if in_d:
                inv_l = cutlass.select_(~(f_l == cutlass.Float32(0.0)), op.rcp_rn_f32(f_l), cutlass.Float32(0.0))
                hv_out = op.pack_bf16_u16(f_acc * inv_l)
                op.st_g_u16(out_ptr + qo_off, hv_out)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        q_ptr: cutlass.Uint64,
        kc_ptr: cutlass.Uint64,
        vc_ptr: cutlass.Uint64,
        pos_dev_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        hq: cutlass.Uint32,
        hkv: cutlass.Uint32,
        hd: cutlass.Uint32,
        qoff_in: cutlass.Uint32,
        tkv_cap: cutlass.Uint32,
        B: cutlass.Uint32,
        pos_per_batch: cutlass.Uint32,
        kv_batch_stride: cutlass.Uint64,
        kv_head_stride: cutlass.Uint64,
        kv_tok_stride: cutlass.Uint64,
        scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        grid_z: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gqa_prefill_kernel(
            q_ptr,
            kc_ptr,
            vc_ptr,
            pos_dev_ptr,
            out_ptr,
            T,
            hq,
            hkv,
            hd,
            qoff_in,
            tkv_cap,
            B,
            pos_per_batch,
            kv_batch_stride,
            kv_head_stride,
            kv_tok_stride,
            scale,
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
        cutlass.Uint32(16),
        cutlass.Uint32(8),
        cutlass.Uint32(2),
        cutlass.Uint32(128),
        cutlass.Uint32(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(0),
        cutlass.Uint64(0),
        cutlass.Uint64(128),
        cutlass.Uint64(256),
        cutlass.Float32(0.1),
        cutlass.Int32(8),
        cutlass.Int32(16),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl, "l2_256b": use_l2}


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
        from .._errors import CaptureError

        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} was not warmed before CUDA Graph capture; "
            "warm up outside sleek.cuda.graph() first."
        )
    with _RUNNER_LOCK:
        r = _RUNNER_CACHE.get(key)
        if r is not None:
            return r
        if _capture.depth > 0:
            from .._errors import CaptureError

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
# Stride & Validation Helpers
# ---------------------------------------------------------------------------


def _resolve_kv_cache_strides(
    k_cache: Any,
    v_cache: Any,
    *,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    kv_layout: str,
    fn: str,
) -> tuple[int, int, int, int]:
    """Validate KV cache shapes and return ``(max_seq, b_stride, h_stride, t_stride)`` in elements."""
    k_shape = tuple(int(v) for v in k_cache.shape)
    v_shape = tuple(int(v) for v in v_cache.shape)
    if k_shape != v_shape:
        raise ValueError(f"{fn}: k_cache shape {k_shape} != v_cache shape {v_shape}")
    if len(k_shape) == 4:
        layout = str(kv_layout).strip().lower()
        if layout not in ("bhsd", "bshd"):
            raise ValueError(f"{fn}: kv_layout must be 'bhsd' or 'bshd', got {kv_layout!r}")
        if layout == "bhsd":
            if k_shape[0] != batch_size or k_shape[1] != num_kv_heads or k_shape[3] != head_dim:
                raise ValueError(
                    f"{fn}: k_cache shape {k_shape} != expected bhsd "
                    f"(B={batch_size}, H_kv={num_kv_heads}, max_seq, HD={head_dim}); "
                    f"pass kv_layout='bshd' for (B, max_seq, H_kv, HD)"
                )
            max_seq = k_shape[2]
            return max_seq, num_kv_heads * max_seq * head_dim, max_seq * head_dim, head_dim
        if k_shape[0] != batch_size or k_shape[2] != num_kv_heads or k_shape[3] != head_dim:
            raise ValueError(
                f"{fn}: k_cache shape {k_shape} != expected bshd "
                f"(B={batch_size}, max_seq, H_kv={num_kv_heads}, HD={head_dim})"
            )
        max_seq = k_shape[1]
        return max_seq, max_seq * num_kv_heads * head_dim, head_dim, num_kv_heads * head_dim
    if len(k_shape) in (2, 3):
        if batch_size != 1:
            raise ValueError(f"{fn}: 2D/3D k_cache {k_shape} only supports B == 1; pass 4D cache for B={batch_size}")
        max_seq = k_shape[0]
        if k_shape not in ((max_seq, num_kv_heads * head_dim), (max_seq, num_kv_heads, head_dim)):
            raise ValueError(
                f"{fn}: 2D/3D k_cache shape {k_shape} != expected ({max_seq}, {num_kv_heads * head_dim}) "
                f"or ({max_seq}, {num_kv_heads}, {head_dim})"
            )
        return max_seq, 0, head_dim, num_kv_heads * head_dim
    raise ValueError(f"{fn}: k_cache must be 2D/3D (B=1) or 4D (B>=1), got shape {k_shape}")


def _resolve_pos_per_batch(pos_dev: Any, batch_size: int, fn: str) -> int:
    pn = int(pos_dev.numel())
    if pn == 1:
        return 0
    if pn == batch_size:
        return 1
    raise ValueError(f"{fn}: pos_dev numel {pn} must be 1 or B={batch_size}")


def _check_no_overlap(
    outputs: tuple[tuple[str, Any], ...],
    inputs: tuple[tuple[str, Any], ...],
    fn: str,
) -> None:
    for i, (out_name, out_t) in enumerate(outputs):
        if out_t is None:
            continue
        for other_name, other_t in outputs[i + 1 :]:
            if other_t is not None and _ranges_overlap(out_t, other_t):
                raise ValueError(f"{fn}: {out_name} must not alias or overlap {other_name} in memory")
        for in_name, in_t in inputs:
            if in_t is not None and _ranges_overlap(out_t, in_t):
                raise ValueError(f"{fn}: {out_name} must not alias or overlap {in_name} in memory")


def _check_ptr_align(name: str, t: Any, align: int, fn: str) -> None:
    if t is None or int(t.numel()) == 0:
        return
    if (int(t.data_ptr()) & (align - 1)) != 0:
        raise ValueError(f"{fn}: {name} data_ptr must be {align}-byte aligned")


# ---------------------------------------------------------------------------
# Runtime Launchers
# ---------------------------------------------------------------------------


def kv_write(
    k_in: Any,
    v_in: Any,
    pos_dev: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    pos_offset: int = 0,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Write ``k_in``/``v_in`` into ``k_cache``/``v_cache`` at ``pos_dev[b or 0] + pos_offset``."""
    fn = "sleek.models.attention.kv_write"
    if isinstance(pos_offset, bool) or not isinstance(pos_offset, int) or pos_offset < 0:
        raise ValueError(f"{fn}: pos_offset must be a non-negative int, got {pos_offset!r}")
    _check_cuda_tensor("k_in", k_in, ("bfloat16",), fn)
    _check_cuda_tensor("v_in", v_in, ("bfloat16",), fn)
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_cuda_tensor("k_cache", k_cache, ("bfloat16",), fn)
    _check_cuda_tensor("v_cache", v_cache, ("bfloat16",), fn)
    _check_writable("k_cache", k_cache, fn)
    _check_writable("v_cache", v_cache, fn)
    items = (("k_in", k_in), ("v_in", v_in), ("pos_dev", pos_dev), ("k_cache", k_cache), ("v_cache", v_cache))
    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_no_overlap(
        (("k_cache", k_cache), ("v_cache", v_cache)),
        (("k_in", k_in), ("v_in", v_in), ("pos_dev", pos_dev)),
        fn,
    )
    for nm, t in (("k_in", k_in), ("v_in", v_in), ("k_cache", k_cache), ("v_cache", v_cache)):
        _check_ptr_align(nm, t, 2, fn)
    _check_ptr_align("pos_dev", pos_dev, 4, fn)

    k_shape = tuple(int(v) for v in k_cache.shape)
    v_shape = tuple(int(v) for v in v_cache.shape)
    if k_shape != v_shape:
        raise ValueError(f"{fn}: k_cache shape {k_shape} != v_cache shape {v_shape}")
    kin_shape = tuple(int(v) for v in k_in.shape)
    vin_shape = tuple(int(v) for v in v_in.shape)
    if kin_shape != vin_shape:
        raise ValueError(f"{fn}: k_in shape {kin_shape} != v_in shape {vin_shape}")

    if len(k_shape) == 4:
        layout = str(kv_layout).strip().lower()
        if layout not in ("bhsd", "bshd"):
            raise ValueError(f"{fn}: kv_layout must be 'bhsd' or 'bshd', got {kv_layout!r}")
        if layout == "bhsd":
            B, hkv, max_seq, hd = k_shape
            kv_dim = hkv * hd
            eff_hkv, eff_hd = hkv, hd
            b_stride = hkv * max_seq * hd
            h_stride = max_seq * hd
            t_stride = hd
        else:
            B, max_seq, hkv, hd = k_shape
            kv_dim = hkv * hd
            eff_hkv, eff_hd = 1, kv_dim
            b_stride = max_seq * kv_dim
            h_stride = 0
            t_stride = kv_dim

        if len(kin_shape) == 2 and kin_shape == (B, kv_dim):
            T = 1
        elif len(kin_shape) == 3 and kin_shape == (B, hkv, hd):
            T = 1
        elif len(kin_shape) == 3 and kin_shape[0] == B and kin_shape[2] == kv_dim:
            T = kin_shape[1]
        elif len(kin_shape) == 4 and kin_shape[0] == B and kin_shape[2] == hkv and kin_shape[3] == hd:
            T = kin_shape[1]
        else:
            raise ValueError(
                f"{fn}: 4D k_cache ({layout} {k_shape}) expects k_in shape ({B}, {kv_dim}), "
                f"({B}, {hkv}, {hd}), ({B}, T, {kv_dim}), or ({B}, T, {hkv}, {hd}), got {kin_shape}"
            )
        pos_per_batch = _resolve_pos_per_batch(pos_dev, B, fn)
    elif len(k_shape) in (2, 3):
        B = 1
        max_seq = k_shape[0]
        if len(kin_shape) == 2:
            T, kv_dim = kin_shape
        elif len(kin_shape) == 3:
            T = kin_shape[0]
            kv_dim = kin_shape[1] * kin_shape[2]
        else:
            raise ValueError(f"{fn}: expected 2-D or 3-D k_in for 2D/3D cache, got {kin_shape}")
        if int(k_cache.numel()) != max_seq * kv_dim:
            raise ValueError(f"{fn}: k_cache numel {int(k_cache.numel())} != max_seq * kv_dim = {max_seq * kv_dim}")
        if int(pos_dev.numel()) != 1:
            raise ValueError(f"{fn}: pos_dev numel must be 1 for 2D/3D cache, got {int(pos_dev.numel())}")
        eff_hkv, eff_hd = 1, kv_dim
        pos_per_batch = 0
        b_stride = 0
        h_stride = 0
        t_stride = kv_dim
    else:
        raise ValueError(f"{fn}: k_cache must be 2D/3D (B=1) or 4D (B>=1), got shape {k_shape}")

    if B == 0 or T == 0 or eff_hkv == 0 or eff_hd == 0:
        return

    bph = (eff_hd + 255) // 256
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    runner = _get_runner(
        ("kv_write", eff_target, use_pdl),
        "make_kv_write_kernel",
        {"pdl": use_pdl},
        f"sleek_attn_kv_write{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (k_in, v_in, pos_dev, k_cache, v_cache),
        int(k_in.data_ptr()),
        int(v_in.data_ptr()),
        int(pos_dev.data_ptr()),
        int(k_cache.data_ptr()),
        int(v_cache.data_ptr()),
        int(B),
        int(T),
        int(eff_hkv),
        int(eff_hd),
        int(bph),
        int(max_seq),
        int(pos_offset),
        int(pos_per_batch),
        int(b_stride),
        int(h_stride),
        int(t_stride),
        int(eff_hkv * bph),
        int(B),
        int(T),
    )
    _bump_version(k_cache)
    _bump_version(v_cache)


def gqa_decode_fused(
    q: Any,
    k_cur: Any,
    v_cur: Any,
    k_cache: Any,
    v_cache: Any,
    pos_dev: Any,
    out: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Single-launch batched (``B >= 1``) fused KV-write + 1-pass 16-subwarp GQA decode (``head_dim in {64, 128}``)."""
    fn = "sleek.models.attention.decode_fused"
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    HD = int(head_dim)
    if HD not in (64, 128):
        raise ValueError(f"{fn}: head_dim must be 64 or 128, got {HD}")
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        raise ValueError(f"{fn}: num_heads={hq} must be a positive multiple of num_kv_heads={hkv}")
    _check_cuda_tensor("q", q, ("bfloat16",), fn)
    _check_cuda_tensor("k_cur", k_cur, ("bfloat16",), fn)
    _check_cuda_tensor("v_cur", v_cur, ("bfloat16",), fn)
    _check_cuda_tensor("k_cache", k_cache, ("bfloat16",), fn)
    _check_cuda_tensor("v_cache", v_cache, ("bfloat16",), fn)
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_cuda_tensor("out", out, ("bfloat16",), fn)
    _check_writable("k_cache", k_cache, fn)
    _check_writable("v_cache", v_cache, fn)
    _check_writable("out", out, fn)
    items = (
        ("q", q),
        ("k_cur", k_cur),
        ("v_cur", v_cur),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("pos_dev", pos_dev),
        ("out", out),
    )
    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_no_overlap(
        (("k_cache", k_cache), ("v_cache", v_cache), ("out", out)),
        (("q", q), ("k_cur", k_cur), ("v_cur", v_cur), ("pos_dev", pos_dev)),
        fn,
    )

    q_numel = int(q.numel())
    if q_numel == 0 or (q_numel % (hq * HD)) != 0:
        raise ValueError(f"{fn}: q numel {q_numel} must be a positive multiple of num_heads * head_dim = {hq * HD}")
    B = q_numel // (hq * HD)
    if int(k_cur.numel()) != B * hkv * HD or int(v_cur.numel()) != B * hkv * HD:
        raise ValueError(
            f"{fn}: k_cur/v_cur numel ({int(k_cur.numel())}, {int(v_cur.numel())}) != "
            f"B * num_kv_heads * head_dim = {B * hkv * HD}"
        )
    if int(out.numel()) != B * hq * HD:
        raise ValueError(f"{fn}: out numel {int(out.numel())} != B * num_heads * head_dim = {B * hq * HD}")

    align_mask = 15 if HD == 128 else 7
    for nm, t in (("q", q), ("k_cur", k_cur), ("v_cur", v_cur), ("k_cache", k_cache), ("v_cache", v_cache)):
        if int(t.numel()) > 0 and (int(t.data_ptr()) & align_mask) != 0:
            raise ValueError(f"{fn}: {nm} data_ptr must be {align_mask + 1}-byte aligned for HD={HD}")
    if int(out.numel()) > 0 and (int(out.data_ptr()) & (7 if HD == 128 else 3)) != 0:
        raise ValueError(f"{fn}: out data_ptr must be {8 if HD == 128 else 4}-byte aligned for HD={HD}")
    _check_ptr_align("pos_dev", pos_dev, 4, fn)

    max_seq, b_stride, h_stride, t_stride = _resolve_kv_cache_strides(
        k_cache, v_cache, batch_size=B, num_kv_heads=hkv, head_dim=HD, kv_layout=kv_layout, fn=fn
    )
    pos_per_batch = _resolve_pos_per_batch(pos_dev, B, fn)

    sc = (1.0 / math.sqrt(float(HD))) if scale is None else float(scale)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)
    runner = _get_runner(
        ("gqa_decode_fused", eff_target, HD, use_pdl, use_l2),
        "make_gqa_decode_fused_kernel",
        {"head_dim": HD, "pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_attn_gqa_decode_fused_d{HD}{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (q, k_cur, v_cur, k_cache, v_cache, pos_dev, out),
        int(q.data_ptr()),
        int(k_cur.data_ptr()),
        int(v_cur.data_ptr()),
        int(k_cache.data_ptr()),
        int(v_cache.data_ptr()),
        int(pos_dev.data_ptr()),
        int(out.data_ptr()),
        hq,
        hkv,
        max_seq,
        B,
        pos_per_batch,
        int(b_stride),
        int(h_stride),
        int(t_stride),
        sc,
        hq,
        B,
    )
    _bump_version(k_cache)
    _bump_version(v_cache)
    _bump_version(out)
    return out


def gqa_decode_split_merge(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    pos_dev: Any,
    part_o: Any,
    part_ml: Any,
    out: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    n_splits: int = 8,
    scale: float | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Portable 4-target split-KV GQA decode (``B >= 1``, 2D/3D ``B=1`` or 4D ``"bhsd"``/``"bshd"``)."""
    fn = "sleek.models.attention.decode"
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    HD = int(head_dim)
    nsp = int(n_splits)
    if HD <= 0 or HD > 128:
        raise ValueError(f"{fn}: head_dim must be in (0, 128], got {HD}")
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        raise ValueError(f"{fn}: num_heads={hq} must be a positive multiple of num_kv_heads={hkv}")
    if nsp <= 0:
        raise ValueError(f"{fn}: n_splits must be > 0, got {nsp}")
    _check_cuda_tensor("q", q, ("bfloat16",), fn)
    _check_cuda_tensor("k_cache", k_cache, ("bfloat16",), fn)
    _check_cuda_tensor("v_cache", v_cache, ("bfloat16",), fn)
    _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    _check_cuda_tensor("part_o", part_o, ("float32",), fn)
    _check_cuda_tensor("part_ml", part_ml, ("float32",), fn)
    _check_cuda_tensor("out", out, ("bfloat16",), fn)
    _check_writable("part_o", part_o, fn)
    _check_writable("part_ml", part_ml, fn)
    _check_writable("out", out, fn)
    items = (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("pos_dev", pos_dev),
        ("part_o", part_o),
        ("part_ml", part_ml),
        ("out", out),
    )
    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    _check_no_overlap(
        (("part_o", part_o), ("part_ml", part_ml), ("out", out)),
        (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("pos_dev", pos_dev)),
        fn,
    )
    for nm, t in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("out", out)):
        _check_ptr_align(nm, t, 2, fn)
    for nm, t in (("pos_dev", pos_dev), ("part_o", part_o), ("part_ml", part_ml)):
        _check_ptr_align(nm, t, 4, fn)

    q_numel = int(q.numel())
    if q_numel == 0 or (q_numel % (hq * HD)) != 0:
        raise ValueError(f"{fn}: q numel {q_numel} must be a positive multiple of num_heads * head_dim = {hq * HD}")
    B = q_numel // (hq * HD)
    if int(out.numel()) != B * hq * HD:
        raise ValueError(f"{fn}: out numel {int(out.numel())} != B * num_heads * head_dim = {B * hq * HD}")
    if int(part_o.numel()) < B * hq * nsp * HD:
        raise ValueError(f"{fn}: part_o numel {int(part_o.numel())} < B * hq * n_splits * HD = {B * hq * nsp * HD}")
    if int(part_ml.numel()) < B * hq * nsp * 2:
        raise ValueError(f"{fn}: part_ml numel {int(part_ml.numel())} < B * hq * n_splits * 2 = {B * hq * nsp * 2}")

    max_seq, b_stride, h_stride, t_stride = _resolve_kv_cache_strides(
        k_cache, v_cache, batch_size=B, num_kv_heads=hkv, head_dim=HD, kv_layout=kv_layout, fn=fn
    )
    pos_per_batch = _resolve_pos_per_batch(pos_dev, B, fn)

    sc = (1.0 / math.sqrt(float(HD))) if scale is None else float(scale)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)

    r_split = _get_runner(
        ("gqa_decode_split", eff_target, use_pdl, use_l2),
        "make_gqa_decode_split_kernel",
        {"pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_attn_gqa_decode_split{_pdl_tag(use_pdl)}",
        eff_target,
    )
    r_merge = _get_runner(
        ("gqa_decode_merge", eff_target, use_pdl),
        "make_gqa_decode_merge_kernel",
        {"pdl": use_pdl},
        f"sleek_attn_gqa_decode_merge{_pdl_tag(use_pdl)}",
        eff_target,
    )
    r_split.launch(
        eff_stream,
        (q, k_cache, v_cache, pos_dev, part_o, part_ml),
        int(q.data_ptr()),
        int(k_cache.data_ptr()),
        int(v_cache.data_ptr()),
        int(pos_dev.data_ptr()),
        int(part_o.data_ptr()),
        int(part_ml.data_ptr()),
        hq,
        hkv,
        HD,
        int(max_seq),
        nsp,
        B,
        pos_per_batch,
        int(b_stride),
        int(h_stride),
        int(t_stride),
        sc,
        hq,
        nsp,
        B,
    )
    r_merge.launch(
        eff_stream,
        (part_o, part_ml, out),
        int(part_o.data_ptr()),
        int(part_ml.data_ptr()),
        int(out.data_ptr()),
        hq,
        HD,
        nsp,
        B,
        hq,
        B,
    )
    _bump_version(part_o)
    _bump_version(part_ml)
    _bump_version(out)
    return out


def gqa_prefill_launch(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    out: Any,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_offset: int = 0,
    pos_dev: Any = None,
    scale: float | None = None,
    kv_layout: str = "bhsd",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Launch the portable CuTe DSL causal GQA prefill / multi-token verify kernel (2D/3D ``B=1`` or 4D ``B>=1``)."""
    fn = "sleek.models.attention.prefill"
    for arg_name, arg_val in (
        ("num_heads", num_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("q_offset", q_offset),
    ):
        if isinstance(arg_val, bool) or not isinstance(arg_val, int):
            raise ValueError(f"{fn}: {arg_name} must be an int, got {arg_val!r}")
    hq = int(num_heads)
    hkv = int(num_kv_heads)
    HD = int(head_dim)
    qoff = int(q_offset)
    if HD <= 0 or HD > 128:
        raise ValueError(f"{fn}: head_dim must be in (0, 128], got {HD}")
    if hq <= 0 or hkv <= 0 or (hq % hkv) != 0:
        raise ValueError(f"{fn}: num_heads={hq} must be a positive multiple of num_kv_heads={hkv}")
    if hq > 0x7FFFFFFF:
        raise ValueError(f"{fn}: num_heads={hq} exceeds limit ({0x7FFFFFFF})")
    if qoff < 0 or qoff > 0x7FFFFFFF:
        raise ValueError(f"{fn}: q_offset must be in [0, {0x7FFFFFFF}], got {qoff}")
    use_pdev = pos_dev is not None
    if use_pdev and qoff != 0:
        raise ValueError(f"{fn}: q_offset must be 0 when pos_dev is provided, got q_offset={qoff}")

    _check_cuda_tensor("q", q, ("bfloat16",), fn)
    _check_cuda_tensor("k_cache", k_cache, ("bfloat16",), fn)
    _check_cuda_tensor("v_cache", v_cache, ("bfloat16",), fn)
    _check_cuda_tensor("out", out, ("bfloat16",), fn)
    _check_writable("out", out, fn)
    if use_pdev:
        _check_cuda_tensor("pos_dev", pos_dev, ("int32", "uint32"), fn)
    items = (
        ("q", q),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("out", out),
        ("pos_dev", pos_dev),
    )
    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    _check_no_overlap(
        (("out", out),),
        (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("pos_dev", pos_dev)),
        fn,
    )
    for nm, t in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("out", out)):
        _check_ptr_align(nm, t, 2, fn)
    if use_pdev:
        _check_ptr_align("pos_dev", pos_dev, 4, fn)

    q_shape = tuple(int(v) for v in q.shape)
    out_shape = tuple(int(v) for v in out.shape)
    k_shape = tuple(int(v) for v in k_cache.shape)
    v_shape = tuple(int(v) for v in v_cache.shape)
    if k_shape != v_shape:
        raise ValueError(f"{fn}: k_cache shape {k_shape} != v_cache shape {v_shape}")

    if len(k_shape) in (2, 3):
        B = 1
        tkv_cap = k_shape[0]
        if k_shape not in ((tkv_cap, hkv * HD), (tkv_cap, hkv, HD)):
            raise ValueError(
                f"{fn}: 2D/3D k_cache shape {k_shape} != expected ({tkv_cap}, {hkv * HD}) "
                f"or ({tkv_cap}, {hkv}, {HD})"
            )
        if len(q_shape) not in (2, 3):
            raise ValueError(
                f"{fn}: 2D/3D k_cache expects 2D [T, H_q*D] or 3D [T, H_q, D] q, got {q_shape}"
            )
        T = q_shape[0]
        if q_shape not in ((T, hq * HD), (T, hq, HD)):
            raise ValueError(
                f"{fn}: q shape {q_shape} != expected ({T}, {hq * HD}) or ({T}, {hq}, {HD})"
            )
        if out_shape not in ((T, hq * HD), (T, hq, HD)):
            raise ValueError(
                f"{fn}: out shape {out_shape} != expected ({T}, {hq * HD}) or ({T}, {hq}, {HD})"
            )
        if use_pdev and int(pos_dev.numel()) != 1:
            raise ValueError(f"{fn}: pos_dev numel must be 1 for 2D/3D k_cache, got {int(pos_dev.numel())}")
        b_stride = 0
        h_stride = HD
        t_stride = hkv * HD
        pos_per_batch = 0
    elif len(k_shape) == 4:
        B = k_shape[0]
        tkv_cap, b_stride, h_stride, t_stride = _resolve_kv_cache_strides(
            k_cache, v_cache, batch_size=B, num_kv_heads=hkv, head_dim=HD, kv_layout=kv_layout, fn=fn
        )
        if len(q_shape) not in (3, 4):
            raise ValueError(
                f"{fn}: 4D k_cache expects 3D [B, T, H_q*D] or 4D [B, T, H_q, D] q, got {q_shape}"
            )
        T = q_shape[1]
        if q_shape not in ((B, T, hq * HD), (B, T, hq, HD)):
            raise ValueError(
                f"{fn}: q shape {q_shape} != expected ({B}, {T}, {hq * HD}) or ({B}, {T}, {hq}, {HD})"
            )
        if out_shape not in ((B, T, hq * HD), (B, T, hq, HD)):
            raise ValueError(
                f"{fn}: out shape {out_shape} != expected ({B}, {T}, {hq * HD}) or ({B}, {T}, {hq}, {HD})"
            )
        pos_per_batch = _resolve_pos_per_batch(pos_dev, B, fn) if use_pdev else 0
    else:
        raise ValueError(f"{fn}: k_cache must be 2D/3D (B=1) or 4D (B>=1), got shape {k_shape}")

    if T > 65535:
        raise ValueError(f"{fn}: T={T} exceeds grid_y limit (65535)")
    if B > 65535:
        raise ValueError(f"{fn}: B={B} exceeds grid_z limit (65535)")
    if tkv_cap > 0x7FFFFFFF:
        raise ValueError(f"{fn}: k_cache sequence capacity {tkv_cap} exceeds limit ({0x7FFFFFFF})")
    if B == 0 or T == 0:
        return out
    if not use_pdev and tkv_cap < qoff + T:
        raise ValueError(f"{fn}: k_cache rows ({tkv_cap}) < q_offset + T ({qoff + T})")
    if use_pdev and tkv_cap < T:
        raise ValueError(f"{fn}: k_cache rows ({tkv_cap}) < T ({T})")

    sc = (1.0 / math.sqrt(float(HD))) if scale is None else float(scale)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)
    runner = _get_runner(
        ("gqa_prefill", eff_target, use_pdl, use_l2),
        "make_gqa_prefill_kernel",
        {"pdl": use_pdl, "l2_256b": use_l2},
        f"sleek_attn_gqa_prefill_v2{_pdl_tag(use_pdl)}",
        eff_target,
    )
    runner.launch(
        eff_stream,
        (q, k_cache, v_cache, pos_dev, out),
        int(q.data_ptr()),
        int(k_cache.data_ptr()),
        int(v_cache.data_ptr()),
        int(pos_dev.data_ptr()) if use_pdev else 0,
        int(out.data_ptr()),
        int(T),
        hq,
        hkv,
        HD,
        0 if use_pdev else qoff,
        int(tkv_cap),
        int(B),
        int(pos_per_batch),
        int(b_stride),
        int(h_stride),
        int(t_stride),
        sc,
        hq,
        int(T),
        int(B),
    )
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 5. AOT Inventory & Parallel CPU Precompilation
# ---------------------------------------------------------------------------


def list_attention_aot_specs(
    target: str,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for every ``sleek.models.attention`` kernel on ``target``."""
    eff_pdl = bool(pdl) and supports_pdl(target)
    use_l2 = supports_v8_256b(target)
    tag = _pdl_tag(eff_pdl)
    raw = (
        ("make_kv_write_kernel", {"pdl": eff_pdl}, f"sleek_attn_kv_write{tag}"),
        (
            "make_gqa_decode_fused_kernel",
            {"head_dim": 64, "pdl": eff_pdl, "l2_256b": use_l2},
            f"sleek_attn_gqa_decode_fused_d64{tag}",
        ),
        (
            "make_gqa_decode_fused_kernel",
            {"head_dim": 128, "pdl": eff_pdl, "l2_256b": use_l2},
            f"sleek_attn_gqa_decode_fused_d128{tag}",
        ),
        (
            "make_gqa_decode_split_kernel",
            {"pdl": eff_pdl, "l2_256b": use_l2},
            f"sleek_attn_gqa_decode_split{tag}",
        ),
        ("make_gqa_decode_merge_kernel", {"pdl": eff_pdl}, f"sleek_attn_gqa_decode_merge{tag}"),
        (
            "make_gqa_prefill_kernel",
            {"pdl": eff_pdl, "l2_256b": use_l2},
            f"sleek_attn_gqa_prefill_v2{tag}",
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


def precompile_attention_kernels(
    target: str | None = None,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) all 6 CuTe DSL attention kernels on CPU in parallel."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_attention_aot_specs(eff_target, pdl=pdl, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)
