# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Portable Layer-4 Unified CuTe DSL Blackwell fused ``[res_add +] AdaLN-RMSNorm + low-rank adapter``.

Single-launch decode (``M == 1``) fusion with zero PyTorch imports (``SLEEK_DSL_BLOCK=torch`` clean):
  - Phase 0: optional gated/ungated residual add (BF16-rounded, CTA 0 writes ``out_res``) +
    deterministic 256-thread AdaLN-RMSNorm into SMEM ``s_normed[D]``.
  - Phase 1: cooperative ``wpr = 2`` ``down_proj[R, D] @ s_normed * adapter_gate -> mid_buf[R]``
    using ``arch_ops.st_global_cg_u16`` (L1-bypass coherent global store) and shared
    ``sleek.quant._cute_ops._ops().smem_bf16_row_dot``.
  - Monotonic ticket grid barrier on ``bar_slot[0]`` using ``arch_ops.atomic_add_acq_rel_gpu_u32``
    and ``arch_ops.ld_acquire_gpu_u32`` (0 resets across ``CUDAGraph`` replays).
  - Phase 2: ``arch_ops.ld_global_cg_u16`` load ``mid_buf -> s_mid[R]`` + sub-warp
    ``up_proj[D, R] @ s_mid + s_normed -> out_norm``.

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` for CuTe 4.9.0 FrontendNext.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports.
  - Supports all 18 ``(down_fmt, up_fmt, has_res_add)`` combos across ``bf16``/``mxfp8``/``nvfp4``
    on ``sm_120a``, ``sm_100f``, ``sm_100a``, and ``sm_103f`` (``0 B`` spills, ``fence_lint=PASS``,
    ``pdl_lint=PASS``, #3389 clean symbols).
"""

import math
import threading
from pathlib import Path
from typing import Any

from .. import _capture
from .._aot import AotArtifact, precompile_cute_factories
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
    pdl_tag,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ..quant._cute_ops import (
    _ops,
    get_quant_runner,
    resolve_stream_handle,
    tensor_ptr_u64,
)

__all__ = [
    "ADAPTER_AOT_TARGETS",
    "ADAPTER_FORMATS",
    "fused_res_adaln_adapter",
    "list_adapter_aot_specs",
    "make_fused_res_adaln_adapter_kernel",
    "precompile_adapter_kernels",
]

ADAPTER_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_100a", "sm_103f", "sm_103a")
ADAPTER_FORMATS: tuple[str, ...] = ("bf16", "mxfp8", "nvfp4")
_THIS_MOD = "sleek.models._adapter_cute"
_THIS_FILE = Path(__file__).resolve()

_ADAPTER_THREADS_PER_CTA = 256
_ADAPTER_STATIC_SMEM_BYTES = 2048 * 4 + 256 * 4 + 8 * 4  # 9248 B (s_normed + s_mid + s_red)
_DEVICE_OCC_LOCK = threading.Lock()
# dev_idx -> (sm_count, max_thr_sm, max_regs_sm, max_smem_sm, max_blk_sm, max_smem_blk, reserved_smem)
_DEVICE_OCC_CACHE: dict[int, tuple[int, int, int, int, int, int, int]] = {}


def _clear_device_occ_cache() -> None:
    """Clear the cached device occupancy attributes (for testing)."""
    with _DEVICE_OCC_LOCK:
        _DEVICE_OCC_CACHE.clear()


def _query_device_occ_attrs(dev_idx: int) -> tuple[int, int, int, int, int, int, int] | None:
    """Return cached CUDA occupancy attributes for ``dev_idx``; never queries driver during capture."""
    cached = _DEVICE_OCC_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        return None
    _check_primary_cuda_device(dev_idx, "_query_device_occ_attrs")
    try:
        from .. import _native, cuda

        if not cuda.is_available():
            return None
        a = _native.device_attribute
        sm_count = int(a(16))       # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        max_thr_sm = int(a(39))     # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
        max_regs_sm = int(a(82))    # CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR
        max_smem_sm = int(a(81))    # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
        max_blk_sm = int(a(106))    # CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR
        max_smem_blk = int(a(8))    # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
        try:
            reserved_smem = max(0, int(a(111)))  # CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK
        except Exception:
            reserved_smem = 1024
        if min(sm_count, max_thr_sm, max_regs_sm, max_smem_sm, max_blk_sm, max_smem_blk) <= 0:
            return None
        attrs = (sm_count, max_thr_sm, max_regs_sm, max_smem_sm, max_blk_sm, max_smem_blk, reserved_smem)
        with _DEVICE_OCC_LOCK:
            _DEVICE_OCC_CACHE[dev_idx] = attrs
        return attrs
    except Exception:
        return None


def _max_coresident_ctas(
    dev_idx: int,
    *,
    regs: int | None = None,
    stream_sm_count: int | None = None,
) -> int:
    """Compute a conservative upper bound on co-resident 256-thread adapter CTAs for the active device/stream."""
    attrs = _query_device_occ_attrs(dev_idx)
    if attrs is None:
        if stream_sm_count is not None and int(stream_sm_count) > 0:
            return max(1, int(stream_sm_count))
        return 1
    dev_sms, max_thr_sm, max_regs_sm, max_smem_sm, max_blk_sm, max_smem_blk, reserved_smem = attrs
    eff_sms = (
        min(dev_sms, int(stream_sm_count))
        if (stream_sm_count is not None and int(stream_sm_count) > 0)
        else dev_sms
    )
    by_threads = max_thr_sm // _ADAPTER_THREADS_PER_CTA
    by_blocks = max_blk_sm
    eff_regs = max(1, int(regs)) if (regs is not None and int(regs) > 0) else 64
    # Warp register allocation granularity is 256 regs/warp across 4 SM sub-partitions (2 warps/part for 256T).
    regs_per_warp = ((eff_regs + 7) // 8) * 256
    warps_per_part = (max_regs_sm // 4) // regs_per_warp
    by_regs = warps_per_part // 2
    smem_per_cta = ((_ADAPTER_STATIC_SMEM_BYTES + reserved_smem + 1023) // 1024) * 1024
    by_smem = min(max_smem_sm, max_smem_blk) // smem_per_cta
    max_ctas_per_sm = max(1, min(by_threads, by_blocks, by_regs, by_smem))
    return max(1, eff_sms * max_ctas_per_sm)


def _compute_adapter_grid_size(R: int, *, max_coresident: int) -> int:
    """Clamp grid size ``G`` to ``min(64, R // 4, max_coresident)`` and round down to a power of 2 (>= 1).

    Power-of-2 ``G`` guarantees ``2^32 % G == 0`` so the monotonic ``uint32`` ticket barrier wraps cleanly
    across unlimited ``CUDAGraph`` replays, while co-residency clamping prevents non-cooperative grid-barrier
    deadlock on small GPUs, MIG slices, and Green Contexts.
    """
    raw = min(64, int(R) // 4, max(1, int(max_coresident)))
    if raw <= 1:
        return 1
    return 1 << (raw.bit_length() - 1)

# fmt -> (k_div, w_dtypes, w_k_div, s_dtypes_or_None, s_k_div, align_k_div)
_FMT_SPEC: dict[str, tuple[int, tuple[str, ...], int, tuple[str, ...] | None, int, int]] = {
    "bf16": (1, ("bfloat16",), 1, None, 0, 8),
    "mxfp8": (32, ("float8_e4m3fn", "uint8"), 1, ("uint8", "float8_e8m0fnu"), 32, 32),
    "nvfp4": (16, ("uint8", "float4_e2m1fn_x2"), 2, ("float8_e4m3fn", "uint8"), 16, 32),
}


def make_fused_res_adaln_adapter_kernel(
    *,
    down_fmt: str = "bf16",
    up_fmt: str = "bf16",
    has_res_add: bool = True,
    pdl: bool = True,
    l2_256b: bool = False,
):
    """Build CuTe DSL fused ``[res_add +] AdaLN-RMSNorm + low-rank adapter`` kernel factory."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    dfmt = str(down_fmt).strip().lower()
    ufmt = str(up_fmt).strip().lower()
    res_add = bool(has_res_add)
    use_pdl = bool(pdl)
    use_l2 = bool(l2_256b)

    @cute.jit
    def _res_accum_pair(
        xr: cutlass.Uint32,
        mr: cutlass.Uint32,
        gr: cutlass.Uint32,
        f_sum: cutlass.Float32,
        gated: cutlass.Constexpr[bool],
    ):
        xa, xb = op.unpack_bf16x2(xr)
        ma, mb = op.unpack_bf16x2(mr)
        if cutlass.const_expr(gated):
            ga, gb = op.unpack_bf16x2(gr)
            ga = op.add_f32(ga, cutlass.Float32(1.0))
            gb = op.add_f32(gb, cutlass.Float32(1.0))
            xa = op.fma_rn_f32(ga, ma, xa)
            xb = op.fma_rn_f32(gb, mb, xb)
        else:
            xa = op.add_f32(xa, ma)
            xb = op.add_f32(xb, mb)
        pk = op.pack_bf16x2(xa, xb)
        ra, rb = op.unpack_bf16x2(pk)
        f_sum = op.fma_rn_f32(ra, ra, f_sum)
        f_sum = op.fma_rn_f32(rb, rb, f_sum)
        return pk, f_sum

    @cute.kernel
    def _adapter_kernel(
        x_ptr: cutlass.Uint64,
        mixer_ptr: cutlass.Uint64,
        gate_ptr: cutlass.Uint64,
        out_res_ptr: cutlass.Uint64,
        norm_w_ptr: cutlass.Uint64,
        gamma_ptr: cutlass.Uint64,
        beta_ptr: cutlass.Uint64,
        down_w_ptr: cutlass.Uint64,
        down_s_ptr: cutlass.Uint64,
        down_s2_ptr: cutlass.Uint64,
        agate_ptr: cutlass.Uint64,
        up_w_ptr: cutlass.Uint64,
        up_s_ptr: cutlass.Uint64,
        up_s2_ptr: cutlass.Uint64,
        mid_ptr: cutlass.Uint64,
        out_norm_ptr: cutlass.Uint64,
        bar_ptr: cutlass.Uint64,
        D: cutlass.Uint32,
        R: cutlass.Uint32,
        G: cutlass.Uint32,
        eps: cutlass.Float32,
    ):
        tid_i, _, _ = arch.thread_idx()
        bx_i, _, _ = arch.block_idx()
        tid = cutlass.Uint32(tid_i)
        bx = cutlass.Uint32(bx_i)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        s_normed_ptr = arch.alloc_smem(cutlass.Uint32, 2048, alignment=16)  # 8192 B
        s_mid_ptr = arch.alloc_smem(cutlass.Uint32, 256, alignment=16)  # 1024 B
        s_red_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=4)  # 32 B
        base_sn = op.smem_ptr_u32(s_normed_ptr)
        base_sm = op.smem_ptr_u32(s_mid_ptr)
        base_sr = op.smem_ptr_u32(s_red_ptr)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # ---- Phase 0: Optional [Gated] Residual Add + AdaLN-RMSNorm -> s_normed[0..D-1] ----
        f_sum = cutlass.Float32(0.0)
        d = tid << cutlass.Uint32(3)
        while d < D:
            d_off_u32 = d << cutlass.Uint32(1)
            d_off = cutlass.Uint64(d_off_u32)
            sptr = base_sn + d_off_u32
            x0, x1, x2, x3 = op.ld_g_v4_b32(x_ptr + d_off)
            if cutlass.const_expr(res_add):
                m0, m1, m2, m3 = op.ld_g_v4_b32(mixer_ptr + d_off)
                if gate_ptr != cutlass.Uint64(0):
                    g0, g1, g2, g3 = op.ld_g_nc_v4(gate_ptr + d_off, l2_256b=use_l2)
                    x0, f_sum = _res_accum_pair(x0, m0, g0, f_sum, True)
                    x1, f_sum = _res_accum_pair(x1, m1, g1, f_sum, True)
                    x2, f_sum = _res_accum_pair(x2, m2, g2, f_sum, True)
                    x3, f_sum = _res_accum_pair(x3, m3, g3, f_sum, True)
                else:
                    z = cutlass.Uint32(0)
                    x0, f_sum = _res_accum_pair(x0, m0, z, f_sum, False)
                    x1, f_sum = _res_accum_pair(x1, m1, z, f_sum, False)
                    x2, f_sum = _res_accum_pair(x2, m2, z, f_sum, False)
                    x3, f_sum = _res_accum_pair(x3, m3, z, f_sum, False)
                op.st_s_v4_b32(sptr, x0, x1, x2, x3)
                if bx == cutlass.Uint32(0):
                    op.st_g_v4_b32(out_res_ptr + d_off, x0, x1, x2, x3)
            else:
                op.st_s_v4_b32(sptr, x0, x1, x2, x3)
                h0, h1 = op.unpack_bf16x2(x0)
                f_sum = op.fma_rn_f32(h0, h0, f_sum)
                f_sum = op.fma_rn_f32(h1, h1, f_sum)
                h2, h3 = op.unpack_bf16x2(x1)
                f_sum = op.fma_rn_f32(h2, h2, f_sum)
                f_sum = op.fma_rn_f32(h3, h3, f_sum)
                h4, h5 = op.unpack_bf16x2(x2)
                f_sum = op.fma_rn_f32(h4, h4, f_sum)
                f_sum = op.fma_rn_f32(h5, h5, f_sum)
                h6, h7 = op.unpack_bf16x2(x3)
                f_sum = op.fma_rn_f32(h6, h6, f_sum)
                f_sum = op.fma_rn_f32(h7, h7, f_sum)
            d = d + cutlass.Uint32(2048)

        # Deterministic 256-thread CTA sum reduction
        f_sum = op.subwarp_reduce_sum(f_sum, subwarp=32)
        if lane == cutlass.Uint32(0):
            op.st_s_f32(base_sr + (warp << cutlass.Uint32(2)), f_sum)
        arch.sync_threads()
        tot_sq = op.ld_s_f32(base_sr)
        for wi in cutlass.range_constexpr(1, 8):
            tot_sq = op.add_f32(tot_sq, op.ld_s_f32(base_sr + cutlass.Uint32(wi * 4)))
        inv_d = op.rcp_rn_f32(cutlass.Float32(D))
        f_rstd = op.rcp_rn_f32(ao.sqrt_rn_f32(op.fma_rn_f32(tot_sq, inv_d, eps)))

        d = tid << cutlass.Uint32(3)
        while d < D:
            d_off_u32 = d << cutlass.Uint32(1)
            d_off = cutlass.Uint64(d_off_u32)
            sptr = base_sn + d_off_u32
            x0, x1, x2, x3 = op.ld_s_v4_b32(sptr)
            w0, w1, w2, w3 = op.ld_g_nc_v4(norm_w_ptr + d_off, l2_256b=use_l2)
            ga0, ga1, ga2, ga3 = op.ld_g_nc_v4(gamma_ptr + d_off, l2_256b=use_l2)
            be0, be1, be2, be3 = op.ld_g_nc_v4(beta_ptr + d_off, l2_256b=use_l2)

            # Pair 0
            h0, h1 = op.unpack_bf16x2(x0)
            nw0, nw1 = op.unpack_bf16x2(w0)
            h0 = op.mul_f32(op.mul_f32(h0, f_rstd), nw0)
            h1 = op.mul_f32(op.mul_f32(h1, f_rstd), nw1)
            g_a, g_b = op.unpack_bf16x2(ga0)
            b_a, b_b = op.unpack_bf16x2(be0)
            o0 = op.pack_bf16x2(
                op.fma_rn_f32(op.add_f32(g_a, cutlass.Float32(1.0)), h0, b_a),
                op.fma_rn_f32(op.add_f32(g_b, cutlass.Float32(1.0)), h1, b_b),
            )
            # Pair 1
            h0, h1 = op.unpack_bf16x2(x1)
            nw0, nw1 = op.unpack_bf16x2(w1)
            h0 = op.mul_f32(op.mul_f32(h0, f_rstd), nw0)
            h1 = op.mul_f32(op.mul_f32(h1, f_rstd), nw1)
            g_a, g_b = op.unpack_bf16x2(ga1)
            b_a, b_b = op.unpack_bf16x2(be1)
            o1 = op.pack_bf16x2(
                op.fma_rn_f32(op.add_f32(g_a, cutlass.Float32(1.0)), h0, b_a),
                op.fma_rn_f32(op.add_f32(g_b, cutlass.Float32(1.0)), h1, b_b),
            )
            # Pair 2
            h0, h1 = op.unpack_bf16x2(x2)
            nw0, nw1 = op.unpack_bf16x2(w2)
            h0 = op.mul_f32(op.mul_f32(h0, f_rstd), nw0)
            h1 = op.mul_f32(op.mul_f32(h1, f_rstd), nw1)
            g_a, g_b = op.unpack_bf16x2(ga2)
            b_a, b_b = op.unpack_bf16x2(be2)
            o2 = op.pack_bf16x2(
                op.fma_rn_f32(op.add_f32(g_a, cutlass.Float32(1.0)), h0, b_a),
                op.fma_rn_f32(op.add_f32(g_b, cutlass.Float32(1.0)), h1, b_b),
            )
            # Pair 3
            h0, h1 = op.unpack_bf16x2(x3)
            nw0, nw1 = op.unpack_bf16x2(w3)
            h0 = op.mul_f32(op.mul_f32(h0, f_rstd), nw0)
            h1 = op.mul_f32(op.mul_f32(h1, f_rstd), nw1)
            g_a, g_b = op.unpack_bf16x2(ga3)
            b_a, b_b = op.unpack_bf16x2(be3)
            o3 = op.pack_bf16x2(
                op.fma_rn_f32(op.add_f32(g_a, cutlass.Float32(1.0)), h0, b_a),
                op.fma_rn_f32(op.add_f32(g_b, cutlass.Float32(1.0)), h1, b_b),
            )
            op.st_s_v4_b32(sptr, o0, o1, o2, o3)
            d = d + cutlass.Uint32(2048)
        arch.sync_threads()

        # ---- Phase 1: Cooperative wpr=2 down_proj[R, D] @ s_normed * adapter_gate -> mid_buf[R] (.cg) ----
        rlocal = warp >> cutlass.Uint32(1)
        tir = tid & cutlass.Uint32(63)
        rb = bx << cutlass.Uint32(2)
        wtot = G << cutlass.Uint32(2)
        while rb < R:
            r_row = rb + rlocal
            f_acc = op.smem_bf16_row_dot(
                r_row, tir, D, base_sn, down_w_ptr, down_s_ptr, dfmt, 64, 4, False, use_l2
            )
            f_acc = op.subwarp_reduce_sum(f_acc, subwarp=32)
            if lane == cutlass.Uint32(0):
                op.st_s_f32(base_sr + (warp << cutlass.Uint32(2)), f_acc)
            arch.sync_threads()
            if tid == cutlass.Uint32(0):
                f_s2 = cutlass.Float32(1.0)
                if cutlass.const_expr(dfmt == "nvfp4"):
                    if down_s2_ptr != cutlass.Uint64(0):
                        f_s2 = op.ld_g_f32(down_s2_ptr, nc=True)
                rb_off = cutlass.Uint64(rb) << cutlass.Uint64(1)
                ag_p = agate_ptr + rb_off
                md_p = mid_ptr + rb_off
                for ri in cutlass.range_constexpr(4):
                    v = op.add_f32(
                        op.ld_s_f32(base_sr + cutlass.Uint32(ri * 8)),
                        op.ld_s_f32(base_sr + cutlass.Uint32(ri * 8 + 4)),
                    )
                    if cutlass.const_expr(dfmt == "nvfp4"):
                        v = op.mul_f32(v, f_s2)
                    gv = op.cvt_bf16_u16_to_f32(op.ld_g_u16(ag_p + cutlass.Uint64(ri * 2), nc=True))
                    h_out = op.cvt_f32_to_bf16_u16(op.mul_f32(v, gv))
                    ao.st_global_cg_u16(md_p + cutlass.Uint64(ri * 2), h_out)
            rb = rb + wtot
            if rb < R:
                arch.sync_threads()

        # ---- Monotonic Ticket Grid Barrier (0 resets across CUDAGraph replays) ----
        if tid == cutlass.Uint32(0):
            old = ao.atomic_add_acq_rel_gpu_u32(bar_ptr, cutlass.Uint32(1))
            tgt = ((old // G) + cutlass.Uint32(1)) * G
            cur = ao.ld_acquire_gpu_u32(bar_ptr)
            while cutlass.Int32(cur - tgt) < cutlass.Int32(0):
                cur = ao.ld_acquire_gpu_u32(bar_ptr)
        arch.sync_threads()

        # ---- Load mid_buf[0..R-1] -> s_mid[0..R-1] via L1-bypass .cg ----
        md_i = tid
        while md_i < R:
            m_off = md_i << cutlass.Uint32(1)
            hv = ao.ld_global_cg_u16(mid_ptr + cutlass.Uint64(m_off))
            op.st_s_u16(base_sm + m_off, hv)
            md_i = md_i + cutlass.Uint32(256)
        arch.sync_threads()

        # ---- Phase 2: Sub-warp up_proj[D, R] @ s_mid + s_normed -> out_norm ----
        if cutlass.const_expr(ufmt == "nvfp4"):
            if (R & cutlass.Uint32(31)) == cutlass.Uint32(0):
                swid = tid >> cutlass.Uint32(3)
                swl = tid & cutlass.Uint32(7)
                j = (bx << cutlass.Uint32(5)) + swid
                j_step = G << cutlass.Uint32(5)
                while j < D:
                    f_acc = op.smem_bf16_row_dot(
                        j, swl, R, base_sm, up_w_ptr, up_s_ptr, "nvfp4", 8, 4, False, use_l2
                    )
                    f_acc = op.subwarp_reduce_sum(f_acc, subwarp=8)
                    if swl == cutlass.Uint32(0):
                        f_s2 = cutlass.Float32(1.0)
                        if up_s2_ptr != cutlass.Uint64(0):
                            f_s2 = op.ld_g_f32(up_s2_ptr, nc=True)
                        f_acc = op.mul_f32(f_acc, f_s2)
                        j_off = j << cutlass.Uint32(1)
                        sn_v = op.cvt_bf16_u16_to_f32(op.ld_s_u16(base_sn + j_off))
                        op.st_g_u16(out_norm_ptr + cutlass.Uint64(j_off), op.cvt_f32_to_bf16_u16(op.add_f32(f_acc, sn_v)))
                    j = j + j_step
            else:
                swid = tid >> cutlass.Uint32(4)
                swl = tid & cutlass.Uint32(15)
                j = (bx << cutlass.Uint32(4)) + swid
                j_step = G << cutlass.Uint32(4)
                while j < D:
                    f_acc = op.smem_bf16_row_dot(
                        j, swl, R, base_sm, up_w_ptr, up_s_ptr, "nvfp4", 16, 2, False, use_l2
                    )
                    f_acc = op.subwarp_reduce_sum(f_acc, subwarp=16)
                    if swl == cutlass.Uint32(0):
                        f_s2 = cutlass.Float32(1.0)
                        if up_s2_ptr != cutlass.Uint64(0):
                            f_s2 = op.ld_g_f32(up_s2_ptr, nc=True)
                        f_acc = op.mul_f32(f_acc, f_s2)
                        j_off = j << cutlass.Uint32(1)
                        sn_v = op.cvt_bf16_u16_to_f32(op.ld_s_u16(base_sn + j_off))
                        op.st_g_u16(out_norm_ptr + cutlass.Uint64(j_off), op.cvt_f32_to_bf16_u16(op.add_f32(f_acc, sn_v)))
                    j = j + j_step
        elif cutlass.const_expr(ufmt == "mxfp8"):
            swid = tid >> cutlass.Uint32(4)
            swl = tid & cutlass.Uint32(15)
            j = (bx << cutlass.Uint32(4)) + swid
            j_step = G << cutlass.Uint32(4)
            while j < D:
                f_acc = op.smem_bf16_row_dot(
                    j, swl, R, base_sm, up_w_ptr, up_s_ptr, "mxfp8", 16, 4, False, use_l2
                )
                f_acc = op.subwarp_reduce_sum(f_acc, subwarp=16)
                if swl == cutlass.Uint32(0):
                    j_off = j << cutlass.Uint32(1)
                    sn_v = op.cvt_bf16_u16_to_f32(op.ld_s_u16(base_sn + j_off))
                    op.st_g_u16(out_norm_ptr + cutlass.Uint64(j_off), op.cvt_f32_to_bf16_u16(op.add_f32(f_acc, sn_v)))
                j = j + j_step
        else:
            swid = tid >> cutlass.Uint32(4)
            swl = tid & cutlass.Uint32(15)
            j = (bx << cutlass.Uint32(4)) + swid
            j_step = G << cutlass.Uint32(4)
            r_div8 = (R & cutlass.Uint32(7)) == cutlass.Uint32(0)
            while j < D:
                f_acc = cutlass.Float32(0.0)
                if r_div8:
                    f_acc = op.smem_bf16_row_dot(
                        j, swl, R, base_sm, up_w_ptr, up_s_ptr, "bf16", 16, 4, False, use_l2
                    )
                else:
                    f_acc = op.smem_bf16_row_dot(
                        j, swl, R, base_sm, up_w_ptr, up_s_ptr, "bf16", 16, 2, False, use_l2
                    )
                f_acc = op.subwarp_reduce_sum(f_acc, subwarp=16)
                if swl == cutlass.Uint32(0):
                    j_off = j << cutlass.Uint32(1)
                    sn_v = op.cvt_bf16_u16_to_f32(op.ld_s_u16(base_sn + j_off))
                    op.st_g_u16(out_norm_ptr + cutlass.Uint64(j_off), op.cvt_f32_to_bf16_u16(op.add_f32(f_acc, sn_v)))
                j = j + j_step

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        x_ptr: cutlass.Uint64,
        mixer_ptr: cutlass.Uint64,
        gate_ptr: cutlass.Uint64,
        out_res_ptr: cutlass.Uint64,
        norm_w_ptr: cutlass.Uint64,
        gamma_ptr: cutlass.Uint64,
        beta_ptr: cutlass.Uint64,
        down_w_ptr: cutlass.Uint64,
        down_s_ptr: cutlass.Uint64,
        down_s2_ptr: cutlass.Uint64,
        agate_ptr: cutlass.Uint64,
        up_w_ptr: cutlass.Uint64,
        up_s_ptr: cutlass.Uint64,
        up_s2_ptr: cutlass.Uint64,
        mid_ptr: cutlass.Uint64,
        out_norm_ptr: cutlass.Uint64,
        bar_ptr: cutlass.Uint64,
        D: cutlass.Uint32,
        R: cutlass.Uint32,
        G: cutlass.Uint32,
        eps: cutlass.Float32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _adapter_kernel(
            x_ptr,
            mixer_ptr,
            gate_ptr,
            out_res_ptr,
            norm_w_ptr,
            gamma_ptr,
            beta_ptr,
            down_w_ptr,
            down_s_ptr,
            down_s2_ptr,
            agate_ptr,
            up_w_ptr,
            up_s_ptr,
            up_s2_ptr,
            mid_ptr,
            out_norm_ptr,
            bar_ptr,
            D,
            R,
            G,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        *(cutlass.Uint64(0) for _ in range(17)),
        cutlass.Uint32(3072),
        cutlass.Uint32(128),
        cutlass.Uint32(32),
        cutlass.Float32(1e-5),
        cutlass.Int32(32),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def _check_shape(nm: str, t: Any, allowed: tuple[tuple[int, ...], ...], fn: str) -> None:
    got = tuple(int(v) for v in t.shape)
    if got not in allowed:
        exp = allowed[0] if len(allowed) == 1 else " or ".join(str(s) for s in allowed)
        raise ValueError(f"{fn}: {nm} shape {got} != {exp}")


def _validate_adapter_linear(
    prefix: str, fmt: str, w: Any, s: Any, s2: Any, N: int, K: int, fn: str
) -> tuple[int, int, list[tuple[str, Any]]]:
    k_div, w_dts, w_k_div, s_dts, s_k_div, align_k_div = _FMT_SPEC[fmt]
    if (K % k_div) != 0:
        raise ValueError(f"{fn}: {prefix}_fmt={fmt!r} requires K % {k_div} == 0, got K={K}")
    _check_cuda_tensor(f"{prefix}_w", w, w_dts, fn)
    _check_shape(f"{prefix}_w", w, ((N, K // w_k_div),), fn)
    align = 15 if (K % align_k_div) == 0 else 7
    if (int(w.data_ptr()) & align) != 0:
        raise ValueError(f"{fn}: {prefix}_w data_ptr must be {align + 1}-byte aligned")
    items: list[tuple[str, Any]] = [(f"{prefix}_w", w)]
    if s_dts is None:
        return 0, 0, items
    if s is None:
        raise ValueError(f"{fn}: {prefix}_fmt={fmt!r} requires {prefix}_s")
    _check_cuda_tensor(f"{prefix}_s", s, s_dts, fn)
    _check_shape(f"{prefix}_s", s, ((N, K // s_k_div),), fn)
    if fmt == "nvfp4" and (K % 32) == 0 and (int(s.data_ptr()) & 1) != 0:
        raise ValueError(f"{fn}: {prefix}_s data_ptr must be 2-byte aligned when K % 32 == 0")
    items.append((f"{prefix}_s", s))
    if fmt != "nvfp4" or s2 is None:
        return tensor_ptr_u64(s), 0, items
    _check_cuda_tensor(f"{prefix}_s2", s2, ("float32",), fn)
    if int(s2.numel()) != 1:
        raise ValueError(f"{fn}: {prefix}_s2 must have 1 element, got shape {tuple(s2.shape)}")
    if (int(s2.data_ptr()) & 3) != 0:
        raise ValueError(f"{fn}: {prefix}_s2 data_ptr must be 4-byte aligned")
    items.append((f"{prefix}_s2", s2))
    return tensor_ptr_u64(s), tensor_ptr_u64(s2), items


def _adapter_export_name(dfmt: str, ufmt: str, has_res_add: bool, use_pdl: bool) -> str:
    return f"sleek_fused_{'res_' if has_res_add else ''}adaln_adapter_{dfmt}_{ufmt}{pdl_tag(use_pdl)}"


def fused_res_adaln_adapter(
    x: Any,
    norm_w: Any,
    gamma: Any,
    beta: Any,
    down_w: Any,
    down_s: Any,
    down_s2: Any,
    adapter_gate: Any,
    up_w: Any,
    up_s: Any,
    up_s2: Any,
    mid_buf: Any,
    out_norm: Any,
    bar_slot: Any,
    *,
    down_fmt: str,
    up_fmt: str,
    mixer_out: Any = None,
    gate: Any = None,
    out_res: Any = None,
    eps: float = 1e-5,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Single-launch decode (``M == 1``) fusion of optional gated residual-add + AdaLN-RMSNorm + low-rank adapter.

    Grid-barrier contract (``bar_slot``):
      - ``bar_slot`` must be a 4-byte aligned CUDA ``uint32`` tensor with ``>= 1`` element, zero-initialized
        before first use.
      - The kernel uses a monotonic ticket grid barrier whose grid size ``G`` is clamped to actual device/stream
        co-residency (``sm_count * max_ctas_per_sm``, respecting Green Context ``stream.sm_count``) and rounded
        down to a power of 2 (``G in {1, 2, 4, 8, 16, 32, 64}``, so ``2^32 % G == 0``).
      - ``bar_slot`` requires zero resets across repeated calls or ``CUDAGraph`` replays, PROVIDED it remains
        dedicated to a single fixed ``G`` (i.e. fixed ``R`` and SM partition). Re-zero ``bar_slot`` before
        reusing it with a different ``R`` or device/stream SM partition.
    """
    fn = "fused_res_adaln_adapter"
    dfmt, ufmt = str(down_fmt).strip().lower(), str(up_fmt).strip().lower()
    if dfmt not in ADAPTER_FORMATS or ufmt not in ADAPTER_FORMATS:
        raise ValueError(f"{fn}: down_fmt/up_fmt must be in {ADAPTER_FORMATS}, got {(down_fmt, up_fmt)!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"{fn}: eps must be finite and >= 0, got {eps!r}")

    bf16_req = (
        ("x", x),
        ("norm_w", norm_w),
        ("gamma", gamma),
        ("beta", beta),
        ("adapter_gate", adapter_gate),
        ("mid_buf", mid_buf),
        ("out_norm", out_norm),
    )
    for nm, t in bf16_req:
        _check_cuda_tensor(nm, t, ("bfloat16",), fn)
    _check_cuda_tensor("bar_slot", bar_slot, ("uint32",), fn)
    for nm, t in (("mid_buf", mid_buf), ("out_norm", out_norm), ("bar_slot", bar_slot)):
        _check_writable(nm, t, fn)
    if len(x.shape) != 2 or int(x.shape[0]) != 1:
        raise ValueError(f"{fn}: requires M == 1 (x shape [1, D]), got {tuple(x.shape)}")
    D, R = int(x.shape[1]), int(adapter_gate.shape[0])
    if D <= 0 or (D % 128) != 0 or D > 4096:
        raise ValueError(f"{fn}: requires 0 < D <= 4096 and D % 128 == 0, got D={D}")
    if len(adapter_gate.shape) != 1 or R <= 0 or (R % 4) != 0 or R > 512:
        raise ValueError(
            f"{fn}: requires 1-D adapter_gate[R] with 0 < R <= 512 and R % 4 == 0, got {tuple(adapter_gate.shape)}"
        )
    if int(bar_slot.numel()) < 1 or (int(bar_slot.data_ptr()) & 3) != 0:
        raise ValueError(
            f"{fn}: bar_slot must be 4-byte aligned with >= 1 uint32 element, got shape {tuple(bar_slot.shape)}"
        )
    for nm, t in (("norm_w", norm_w), ("gamma", gamma), ("beta", beta)):
        _check_shape(nm, t, ((D,),), fn)
    if int(mid_buf.numel()) != R:
        raise ValueError(f"{fn}: mid_buf numel {int(mid_buf.numel())} != R={R}")
    _check_shape("out_norm", out_norm, ((1, D), (D,)), fn)
    if (mixer_out is None) != (out_res is None):
        raise ValueError(f"{fn}: mixer_out and out_res must both be provided or both be None")
    has_res_add = (mixer_out is not None) and (out_res is not None)
    if not has_res_add and gate is not None:
        raise ValueError(f"{fn}: gate requires mixer_out and out_res")

    vec16: list[tuple[str, Any]] = [("x", x), ("norm_w", norm_w), ("gamma", gamma), ("beta", beta)]
    dev_items: list[tuple[str, Any]] = [*bf16_req, ("bar_slot", bar_slot)]
    read_items: list[tuple[str, Any]] = [
        ("x", x),
        ("norm_w", norm_w),
        ("gamma", gamma),
        ("beta", beta),
        ("adapter_gate", adapter_gate),
    ]
    if has_res_add:
        for nm, t in (("mixer_out", mixer_out), ("out_res", out_res)):
            _check_cuda_tensor(nm, t, ("bfloat16",), fn)
            _check_shape(nm, t, ((1, D), (D,)), fn)
        _check_writable("out_res", out_res, fn)
        read_items.append(("mixer_out", mixer_out))
        if gate is not None:
            _check_cuda_tensor("gate", gate, ("bfloat16",), fn)
            _check_shape("gate", gate, ((D,),), fn)
            read_items.append(("gate", gate))
            vec16.append(("gate", gate))
            dev_items.append(("gate", gate))
        vec16.extend((("mixer_out", mixer_out), ("out_res", out_res)))
        dev_items.extend((("mixer_out", mixer_out), ("out_res", out_res)))
    for nm, t in vec16:
        if (int(t.data_ptr()) & 15) != 0:
            raise ValueError(f"{fn}: {nm} data_ptr must be 16-byte aligned for vectorized loads/stores")
    for nm, t in (("adapter_gate", adapter_gate), ("mid_buf", mid_buf), ("out_norm", out_norm)):
        if (int(t.data_ptr()) & 1) != 0:
            raise ValueError(f"{fn}: {nm} data_ptr must be 2-byte aligned")

    ds_ptr, ds2_ptr, d_items = _validate_adapter_linear("down", dfmt, down_w, down_s, down_s2, R, D, fn)
    us_ptr, us2_ptr, u_items = _validate_adapter_linear("up", ufmt, up_w, up_s, up_s2, D, R, fn)
    read_items.extend((*d_items, *u_items))
    dev_items.extend((*d_items, *u_items))

    write_items: list[tuple[str, Any]] = [("mid_buf", mid_buf), ("out_norm", out_norm), ("bar_slot", bar_slot)]
    if has_res_add:
        write_items.append(("out_res", out_res))
    for i, (wn, wt) in enumerate(write_items):
        for j in range(i + 1, len(write_items)):
            wn2, wt2 = write_items[j]
            if _ranges_overlap(wt, wt2):
                raise ValueError(f"{fn}: {wn} must not alias {wn2} (overlapping buffers)")
        for rn, rt in read_items:
            if _ranges_overlap(wt, rt):
                raise ValueError(f"{fn}: {wn} must not alias {rn} (overlapping buffers)")

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)
    ename = _adapter_export_name(dfmt, ufmt, has_res_add, use_pdl)
    runner = get_quant_runner(
        ("fused_res_adaln_adapter", eff_target, dfmt, ufmt, has_res_add, use_pdl),
        _THIS_MOD,
        "make_fused_res_adaln_adapter_kernel",
        dict(down_fmt=dfmt, up_fmt=ufmt, has_res_add=has_res_add, pdl=use_pdl, l2_256b=use_l2),
        target=eff_target,
        export_name=ename,
        mod_file=_THIS_FILE,
    )
    stream_sms = getattr(eff_stream, "sm_count", None)
    if eff_stream is None:
        try:
            from .. import _native

            if _native.is_initialized():
                stream_sms = getattr(_native.current_stream(), "sm_count", None)
        except Exception:
            stream_sms = None
    art_regs = getattr(getattr(runner, "artifact", None), "regs", None)
    max_coresident = _max_coresident_ctas(dev_idx, regs=art_regs, stream_sm_count=stream_sms)
    G = _compute_adapter_grid_size(R, max_coresident=max_coresident)
    if _capture.depth > 0:
        _capture.keep(*(t for _, t in dev_items))
    runner.launch(
        st_handle,
        tensor_ptr_u64(x),
        tensor_ptr_u64(mixer_out) if has_res_add else 0,
        tensor_ptr_u64(gate) if (has_res_add and gate is not None) else 0,
        tensor_ptr_u64(out_res) if has_res_add else 0,
        tensor_ptr_u64(norm_w),
        tensor_ptr_u64(gamma),
        tensor_ptr_u64(beta),
        tensor_ptr_u64(down_w),
        ds_ptr,
        ds2_ptr,
        tensor_ptr_u64(adapter_gate),
        tensor_ptr_u64(up_w),
        us_ptr,
        us2_ptr,
        tensor_ptr_u64(mid_buf),
        tensor_ptr_u64(out_norm),
        tensor_ptr_u64(bar_slot),
        int(D),
        int(R),
        int(G),
        eps_f,
        int(G),
    )
    for t in (mid_buf, out_norm, bar_slot, *([out_res] if has_res_add else [])):
        _bump_version(t)
    return out_norm


def list_adapter_aot_specs(target: str, *, pdl: bool = True) -> list[dict[str, Any]]:
    """Return all 18 CuTe AOT factory spec dicts for ``fused_res_adaln_adapter`` on ``target``."""
    eff_target = str(resolve_target(target))
    eff_pdl = bool(pdl) and supports_pdl(eff_target)
    use_l2 = supports_v8_256b(eff_target)
    return [
        {
            "mod_name": _THIS_MOD,
            "qualname": "make_fused_res_adaln_adapter_kernel",
            "factory_kwargs": dict(
                down_fmt=dfmt,
                up_fmt=ufmt,
                has_res_add=has_res,
                pdl=eff_pdl,
                l2_256b=use_l2,
            ),
            "target": eff_target,
            "name": _adapter_export_name(dfmt, ufmt, has_res, eff_pdl),
            "allow_spill": False,
            "mod_file": str(_THIS_FILE),
        }
        for has_res in (False, True)
        for dfmt in ADAPTER_FORMATS
        for ufmt in ADAPTER_FORMATS
    ]


def precompile_adapter_kernels(
    target: str,
    *,
    pdl: bool = True,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Precompile all 18 CuTe AOT fused adapter kernels on CPU for ``target``."""
    return precompile_cute_factories(list_adapter_aot_specs(target, pdl=pdl), max_workers=max_workers)
