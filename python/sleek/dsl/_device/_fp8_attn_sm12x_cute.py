# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL factory for SM12x Blackwell warp-MMA FP8 (E4M3) Attention Forward.

Uses native Blackwell warp Tensor Core ``warp.MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32))``,
``warp.LdMatrix8x8x16bOp`` (Q/K), ``warp.LdMatrix16x16x8bOp(transpose=True, num_matrices=2)``
(bank-conflict-free transposed V loads), 2-stage ``cp.async.cg`` double-buffered KV pipeline,
``2^8``-biased E4M3 online softmax with zero-SMEM register quad-shuffle P packing, and optional
``warp.MmaF16BF16Op`` diagonal-band causal BF16 path.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext`` resolves
lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level third-party imports.
"""

import ctypes
import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from .._core.base import EmitError, Where
from .._core.emit.sm12x.attn_fp8 import validate_fp8_attn_sm12x
from .._core.softmax_order import FP8_P_BIAS_LOG2, LN2_F32, LOG2_E_F32

__all__ = [
    "SM12X_FP8_ATTN_ARG_TYPES",
    "fp8_attn_sm12x_aot_ptx",
    "fp8_attn_sm12x_export_name",
    "fp8_attn_sm12x_factory_kwargs",
    "make_fp8_attn_sm12x_kernel",
]

_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")
_THIS_MOD = "sleek.dsl._device._fp8_attn_sm12x_cute"
_THIS_FILE = Path(__file__).resolve()

SM12X_FP8_ATTN_ARG_TYPES = (
    ctypes.c_int64,   # q_ptr
    ctypes.c_int64,   # k_ptr
    ctypes.c_int64,   # v_ptr
    ctypes.c_int64,   # o_ptr
    ctypes.c_int64,   # lse_ptr
    ctypes.c_int64,   # q_scale_ptr
    ctypes.c_int64,   # k_scale_ptr
    ctypes.c_int64,   # v_scale_ptr
    ctypes.c_int64,   # v_bf16_ptr
    ctypes.c_int32,   # T
    ctypes.c_int32,   # TKV
    ctypes.c_int32,   # Hq
    ctypes.c_int32,   # Hkv
    ctypes.c_int32,   # gqa_group
    ctypes.c_int32,   # q_offset
    ctypes.c_float,   # sm_scale
    ctypes.c_float,   # v_scale_scalar
    ctypes.c_int32,   # qs_bs
    ctypes.c_int32,   # qs_hs
    ctypes.c_int32,   # ks_bs
    ctypes.c_int32,   # ks_hs
    ctypes.c_int32,   # vs_bs
    ctypes.c_int32,   # vs_hs
    ctypes.c_int32,   # n_q_tiles
    ctypes.c_int32,   # B
)

_OPS_CACHE = None
_CTL_PTX_LOCK = threading.Lock()
_CTL_PTX_MEMO: dict[tuple[Any, ...], str] = {}


def fp8_attn_sm12x_export_name(
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    if isinstance(head_dim, bool):
        raise TypeError(f"fp8_attn_sm12x_export_name: head_dim must be an int, got bool ({head_dim!r})")
    bd = int(head_dim)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_sm12x_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    tag_r = "_racy" if allow_racy else ""
    return f"sleek_fp8_attn_sm12x_{tag_c}_{tag_b}_d{bd}_{v_scale_granularity}{tag_d}{tag_r}"


def fp8_attn_sm12x_factory_kwargs(
    *,
    target: str = "sm_120a",
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> dict[str, Any]:
    """Canonical ``factory_kwargs`` for ``make_fp8_attn_sm12x_kernel`` across all callers.

    Validates target and parameters via ``validate_fp8_attn_sm12x``. Datacenter SM10x
    targets (``sm_100*``/``sm_103*``/``sm_107*``) lack native warp FP8
    ``mma.sync.m16n8k32.e4m3`` (QMMA); ``ptxas`` macro-emulates it with extra accumulators
    and spills on ``head_dim=128``. Setting ``emulate_fp8_mma=True`` on non-SM12x targets
    unpacks E4M3 -> FP16 (exact 0-ULP via ``cvt.rn.f16x2.e4m3x2``) directly into native
    in-place ``HMMA.16816.F32``, achieving 0 B spills across all Blackwell targets while
    leaving SM12x targets (``sm_120*``/``sm_121*``) 100% native QMMA.
    """
    eff_target, bd, use_diag = validate_fp8_attn_sm12x(
        "" if target is None else target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_racy=allow_racy,
    )
    assert eff_target is not None
    fkw: dict[str, Any] = {
        "head_dim": bd,
        "causal": bool(causal),
        "batched": bool(batched),
        "v_scale_granularity": str(v_scale_granularity),
        "bf16_diagonal_band": use_diag,
        "allow_racy": bool(allow_racy),
    }
    if not eff_target.startswith("sm_12"):
        fkw["emulate_fp8_mma"] = True
    return fkw


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    from . import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def cp_async_cg_u32(smem_u32, gmem_u64, src_size, *, loc=None, ip=None):
        _arch.inline_ptx(
            "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
            read_only_args=[cutlass.Uint32(smem_u32), cutlass.Uint64(gmem_u64), cutlass.Int32(src_size)],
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
    def ld_g_v2_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16_pred(addr, pred, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.b16 {$w0}, 0; @p ld.global.u16 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr), cutlass.Int32(pred)],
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
    def st_g_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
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
    def lg2_ftz_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "lg2.approx.ftz.f32 {$w0}, {$r0};",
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
    def pack_u16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mov.b32 {$w0}, { {$r0}, {$r1} };",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint16(lo), cutlass.Uint16(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; "
            "cvt.rn.satfinite.e4m3x2.f32 h0, {$r1}, {$r0}; "
            "cvt.rn.satfinite.e4m3x2.f32 h1, {$r3}, {$r2}; "
            "mov.b32 {$w0}, {h0, h1}; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_idx_u32(val, src_lane, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "shfl.sync.idx.b32 {$w0}, {$r0}, {$r1}, 31, 0xFFFFFFFF;",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(val), cutlass.Int32(src_lane)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_bfly_f32(val, offset, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "shfl.sync.bfly.b32 {$w0}, {$r0}, {$r1}, 31, 0xFFFFFFFF;",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val), cutlass.Int32(offset)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def prmt_u32(a, b, sel, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b), cutlass.Uint32(sel)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_e4m3x4_to_f16x2_pair(packed_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; "
            "mov.b32 {h0, h1}, {$r0}; "
            "cvt.rn.f16x2.e4m3x2 {$w0}, h0; "
            "cvt.rn.f16x2.e4m3x2 {$w1}, h1; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(packed_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.cp_async_cg_u32 = cp_async_cg_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.ld_g_u16_pred = ld_g_u16_pred
    ns.st_g_b32 = st_g_b32
    ns.st_g_f32 = st_g_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.lg2_ftz_f32 = lg2_ftz_f32
    ns.max_f32 = max_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.div_rn_f32 = div_rn_f32
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_u16x2 = pack_u16x2
    ns.pack_e4m3x4 = pack_e4m3x4
    ns.shfl_idx_u32 = shfl_idx_u32
    ns.shfl_bfly_f32 = shfl_bfly_f32
    ns.prmt_u32 = prmt_u32
    ns.unpack_e4m3x4_to_f16x2_pair = unpack_e4m3x4_to_f16x2_pair
    _OPS_CACHE = ns
    return ns


def make_fp8_attn_sm12x_kernel(
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
    emulate_fp8_mma: bool = False,
):
    """Build CuTe DSL Blackwell FP8 warp-MMA attention forward kernel (0 B spills; 2 CTAs/SM on native SM12x, in-place HMMA.16816 unpack on SM10x)."""
    bd = int(head_dim)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_sm12x_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp
    from cutlass.memory import SmemAllocator

    op = _ops()

    is_causal = bool(causal)
    is_batched = bool(batched)
    v_gran = str(v_scale_granularity)
    use_diag = bool(bf16_diagonal_band and is_causal)
    per_tile_vscale = (v_gran == "per_block") or use_diag
    is_racy = bool(allow_racy)
    use_fp16_mma = bool(emulate_fp8_mma)

    n_out_tiles = bd // 8      # 16 for D=128, 8 for D=64
    n_out_pairs = bd // 16     # 8 for D=128, 4 for D=64
    k_slices = bd // 32        # 4 for D=128, 2 for D=64
    row_shift = 7 if bd == 128 else 6
    swz_bits = 3 if bd == 128 else 2
    swz_mask = 7 if bd == 128 else 3
    trow_shift = 3 if bd == 128 else 2
    row_offsets = (0, 16, 32, 48) if bd == 128 else (0, 32)
    neg_inf = float("-inf")

    @cute.jit
    def _load_q_tile(
        sQ_base: cutlass.Uint32,
        Q_head: cutlass.Uint64,
        q_start: cutlass.Int32,
        t_last: cutlass.Int32,
        T: cutlass.Int32,
        q_rstride: cutlass.Int32,
        trow: cutlass.Int32,
        tc_bytes_u64: cutlass.Uint64,
        smem_swz_t0: cutlass.Uint32,
    ):
        dq = sQ_base + smem_swz_t0
        for r_off in cutlass.range_constexpr(len(row_offsets)):
            roff = row_offsets[r_off]
            smem_off = cutlass.Uint32(roff * bd)
            qr = q_start + trow + cutlass.Int32(roff)
            sz = cutlass.Int32(16) if qr < T else cutlass.Int32(0)
            qr_s = qr if qr < t_last else t_last
            if cutlass.const_expr(is_batched):
                row_b = cutlass.Uint64(qr_s) * cutlass.Uint64(bd)
            else:
                row_b = cutlass.Uint64(qr_s) * cutlass.Uint64(q_rstride)
            op.cp_async_cg_u32(dq + smem_off, Q_head + row_b + tc_bytes_u64, sz)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_kv_stage(
        sK_base: cutlass.Uint32,
        sV_base: cutlass.Uint32,
        K_head: cutlass.Uint64,
        V_head: cutlass.Uint64,
        kb: cutlass.Int32,
        tkv_last: cutlass.Int32,
        TKV: cutlass.Int32,
        kv_rstride: cutlass.Int32,
        trow: cutlass.Int32,
        tc_bytes_u64: cutlass.Uint64,
        smem_swz_t0: cutlass.Uint32,
    ):
        kbase = kb << cutlass.Int32(6)
        dk = sK_base + smem_swz_t0
        dv = sV_base + smem_swz_t0
        for r_off in cutlass.range_constexpr(len(row_offsets)):
            roff = row_offsets[r_off]
            smem_off = cutlass.Uint32(roff * bd)
            kr = kbase + trow + cutlass.Int32(roff)
            sz = cutlass.Int32(16) if kr < TKV else cutlass.Int32(0)
            kr_s = kr if kr < tkv_last else tkv_last
            if cutlass.const_expr(is_batched):
                row_b = cutlass.Uint64(kr_s) * cutlass.Uint64(bd)
            else:
                row_b = cutlass.Uint64(kr_s) * cutlass.Uint64(kv_rstride)
            op.cp_async_cg_u32(dk + smem_off, K_head + row_b + tc_bytes_u64, sz)
            op.cp_async_cg_u32(dv + smem_off, V_head + row_b + tc_bytes_u64, sz)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _gemm_fp8_pair(
        mma_fp8: cute.TiledMma,
        mma_f16: cute.TiledMma,
        acc_pair: cute.Tensor,
        rA_e4m3: cute.Tensor,
        rB_pair: cute.Tensor,
    ):
        if cutlass.const_expr(not use_fp16_mma):
            cute.gemm(mma_fp8, acc_pair, rA_e4m3, rB_pair, acc_pair)
        else:
            rA_u32 = cute.make_tensor(
                cute.recast_ptr(rA_e4m3.iterator, dtype=cutlass.Uint32),
                cute.make_layout((4,)),
            )
            rB_u32 = cute.make_tensor(
                cute.recast_ptr(rB_pair.iterator, dtype=cutlass.Uint32),
                cute.make_layout((4,)),
            )
            rA_f16 = cute.make_rmem_tensor(
                cute.make_layout(((2, 2, 2), 1), stride=((1, 2, 4), 0)),
                cutlass.Float16,
            )
            rA_f16_u32 = cute.make_tensor(
                cute.recast_ptr(rA_f16.iterator, dtype=cutlass.Uint32),
                cute.make_layout((4,)),
            )
            rB_f16 = cute.make_rmem_tensor(
                cute.make_layout(((2, 2), 1), stride=((1, 2), 0)),
                cutlass.Float16,
            )
            rB_f16_u32 = cute.make_tensor(
                cute.recast_ptr(rB_f16.iterator, dtype=cutlass.Uint32),
                cute.make_layout((2,)),
            )
            for kh in cutlass.range_constexpr(2):
                fa0_lo, fa0_hi = op.unpack_e4m3x4_to_f16x2_pair(rA_u32[2 * kh + 0])
                fa1_lo, fa1_hi = op.unpack_e4m3x4_to_f16x2_pair(rA_u32[2 * kh + 1])
                rA_f16_u32[0] = fa0_lo
                rA_f16_u32[1] = fa1_lo
                rA_f16_u32[2] = fa0_hi
                rA_f16_u32[3] = fa1_hi
                for sub_n in cutlass.range_constexpr(2):
                    fb_lo, fb_hi = op.unpack_e4m3x4_to_f16x2_pair(rB_u32[2 * sub_n + kh])
                    rB_f16_u32[0] = fb_lo
                    rB_f16_u32[1] = fb_hi
                    acc_sub = cute.make_tensor(
                        acc_pair.iterator + (4 * sub_n),
                        cute.make_layout(((2, 2), 1, 1), stride=((1, 2), 0, 0)),
                    )
                    cute.gemm(mma_f16, acc_sub, rA_f16, rB_f16, acc_sub)

    @cute.jit
    def _compute_tile(
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sVt: cute.Tensor,
        rO: cute.Tensor,
        m0: cutlass.Float32,
        m1: cutlass.Float32,
        d0: cutlass.Float32,
        d1: cutlass.Float32,
        kb: cutlass.Int32,
        tid: cutlass.Int32,
        lane: cutlass.Int32,
        gid: cutlass.Int32,
        tig: cutlass.Int32,
        tig2: cutlass.Int32,
        TKV: cutlass.Int32,
        q0_oob: cutlass.Boolean,
        q1_oob: cutlass.Boolean,
        qpos0: cutlass.Int32,
        qpos1: cutlass.Int32,
        q_start_pos: cutlass.Int32,
        l2scale: cutlass.Float32,
        vsc_scalar: cutlass.Float32,
        vsc_head: cutlass.Float32,
        vs_row_ptr: cutlass.Uint64,
        v_bf16_ptr: cutlass.Uint64,
        bh_kv: cutlass.Int32,
        hkv: cutlass.Int32,
        kv_rstride: cutlass.Int32,
        mma_fp8: cute.TiledMma,
        copy_q: cute.TiledCopy,
        copy_k: cute.TiledCopy,
        copy_vt: cute.TiledCopy,
        mma_bf16: cute.TiledMma,
        mma_f16: cute.TiledMma,
    ):
        k_start = kb << cutlass.Int32(6)
        thr_fp8 = mma_fp8.get_slice(tid)

        # 1. QK GEMM: sQ[warp*16..+16, D] @ sK[0..64, D]^T -> rS[64, 64]
        rS = cute.make_rmem_tensor(mma_fp8.partition_shape_C((64, 64)), cutlass.Float32)
        rS.fill(cutlass.Float32(0.0))
        rS_f = cute.make_tensor(rS.iterator, cute.make_layout((32,)))
        rO_f = cute.make_tensor(rO.iterator, cute.make_layout((n_out_tiles * 4,)))

        tq = copy_q.get_slice(tid)
        tk = copy_k.get_slice(tid)
        tsQ = tq.partition_S(sQ)
        tsK = tk.partition_S(sK)

        # Stream 1 k-slice of Q (4 regs) and 2 N-tiles (1 ldmatrix.x4 = 4 regs) of K at a time
        rQ_s = cute.make_rmem_tensor(
            cute.make_layout(((4, 2, 2), 1), stride=((1, 4, 8), 0)),
            cutlass.Float8E4M3FN,
        )
        rQ_s_cp = cute.make_tensor(rQ_s.iterator, cute.make_layout(((16, 1),), stride=((1, 0),)))
        rK_p = cute.make_rmem_tensor(
            cute.make_layout(((4, 2), 2), stride=((1, 4), 8)),
            cutlass.Float8E4M3FN,
        )
        rK_p_cp = cute.make_tensor(rK_p.iterator, cute.make_layout((((8, 2), 1),), stride=(((1, 8), 0),)))
        for ks in cutlass.range_constexpr(k_slices):
            cute.copy(copy_q, tsQ[None, 0, ks], rQ_s_cp)
            for np_i in cutlass.range_constexpr(4):
                cute.copy(copy_k, tsK[None, np_i, ks], rK_p_cp)
                rS_p = cute.make_tensor(
                    rS.iterator + (8 * np_i),
                    cute.make_layout(((2, 2), 1, 2), stride=((1, 2), 0, 4)),
                )
                _gemm_fp8_pair(mma_fp8, mma_f16, rS_p, rQ_s, rK_p)

        # 2. Scale scores, apply bounds + causal mask, quad row max
        mb0 = cutlass.Float32(neg_inf)
        mb1 = cutlass.Float32(neg_inf)
        for j in cutlass.range_constexpr(8):
            for sub in cutlass.range_constexpr(2):
                col_off = cutlass.Int32(8 * j + sub)
                kj = k_start + tig2 + col_off
                koob = kj >= TKV

                idx0 = 4 * j + sub
                s0 = rS_f[idx0] * l2scale
                if cutlass.const_expr(is_causal):
                    msk0 = koob or (kj > qpos0) or q0_oob
                else:
                    msk0 = koob or q0_oob
                s0 = cutlass.Float32(neg_inf) if msk0 else s0
                rS_f[idx0] = s0
                mb0 = op.max_f32(mb0, s0)

                idx1 = 4 * j + sub + 2
                s1 = rS_f[idx1] * l2scale
                if cutlass.const_expr(is_causal):
                    msk1 = koob or (kj > qpos1) or q1_oob
                else:
                    msk1 = koob or q1_oob
                s1 = cutlass.Float32(neg_inf) if msk1 else s1
                rS_f[idx1] = s1
                mb1 = op.max_f32(mb1, s1)

        mb0 = op.max_f32(mb0, op.shfl_bfly_f32(mb0, cutlass.Int32(2)))
        mb0 = op.max_f32(mb0, op.shfl_bfly_f32(mb0, cutlass.Int32(1)))
        mb1 = op.max_f32(mb1, op.shfl_bfly_f32(mb1, cutlass.Int32(2)))
        mb1 = op.max_f32(mb1, op.shfl_bfly_f32(mb1, cutlass.Int32(1)))

        # 3. Online max update & rescale running O accumulator + denom
        mn0 = op.max_f32(m0, mb0)
        noa0 = (m0 == cutlass.Float32(neg_inf)) or (mn0 == cutlass.Float32(neg_inf))
        a0 = cutlass.Float32(0.0) if noa0 else op.ex2_ftz_f32(m0 - mn0)
        d0 = d0 * a0
        m0 = mn0

        mn1 = op.max_f32(m1, mb1)
        noa1 = (m1 == cutlass.Float32(neg_inf)) or (mn1 == cutlass.Float32(neg_inf))
        a1 = cutlass.Float32(0.0) if noa1 else op.ex2_ftz_f32(m1 - mn1)
        d1 = d1 * a1
        m1 = mn1

        for n_i in cutlass.range_constexpr(n_out_tiles):
            b_i = 4 * n_i
            rO_f[b_i] = rO_f[b_i] * a0
            rO_f[b_i + 1] = rO_f[b_i + 1] * a0
            rO_f[b_i + 2] = rO_f[b_i + 2] * a1
            rO_f[b_i + 3] = rO_f[b_i + 3] * a1

        # 4. 2^8-biased probabilities p_scaled = exp2(s - m + 8.0) and quad row sum
        db0 = cutlass.Float32(0.0)
        db1 = cutlass.Float32(0.0)
        p_bias = cutlass.Float32(FP8_P_BIAS_LOG2)
        for j in cutlass.range_constexpr(8):
            for sub in cutlass.range_constexpr(2):
                idx0 = 4 * j + sub
                sv0 = rS_f[idx0]
                p0 = cutlass.Float32(0.0) if (sv0 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv0 - m0) + p_bias)
                rS_f[idx0] = p0
                db0 = db0 + p0

                idx1 = 4 * j + sub + 2
                sv1 = rS_f[idx1]
                p1 = cutlass.Float32(0.0) if (sv1 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv1 - m1) + p_bias)
                rS_f[idx1] = p1
                db1 = db1 + p1

        db0 = db0 + op.shfl_bfly_f32(db0, cutlass.Int32(2))
        db0 = db0 + op.shfl_bfly_f32(db0, cutlass.Int32(1))
        db1 = db1 + op.shfl_bfly_f32(db1, cutlass.Int32(2))
        db1 = db1 + op.shfl_bfly_f32(db1, cutlass.Int32(1))
        d0 = d0 + db0
        d1 = d1 + db1

        # 5. PV path: optional BF16 diagonal-band OR fast FP8 E4M3 PV
        is_diag_tile = cutlass.Boolean(False)
        if cutlass.const_expr(use_diag):
            is_diag_tile = (k_start + cutlass.Int32(64)) > q_start_pos

        if cutlass.const_expr(use_diag) and is_diag_tile:
            # Pack all 32 FP32 P scores into 16 scalar BF16x2 u32 regs immediately (kills all 32 rS regs)
            pb00 = op.pack_bf16x2(rS_f[0], rS_f[1])
            pb01 = op.pack_bf16x2(rS_f[2], rS_f[3])
            pb02 = op.pack_bf16x2(rS_f[4], rS_f[5])
            pb03 = op.pack_bf16x2(rS_f[6], rS_f[7])
            pb10 = op.pack_bf16x2(rS_f[8], rS_f[9])
            pb11 = op.pack_bf16x2(rS_f[10], rS_f[11])
            pb12 = op.pack_bf16x2(rS_f[12], rS_f[13])
            pb13 = op.pack_bf16x2(rS_f[14], rS_f[15])
            pb20 = op.pack_bf16x2(rS_f[16], rS_f[17])
            pb21 = op.pack_bf16x2(rS_f[18], rS_f[19])
            pb22 = op.pack_bf16x2(rS_f[20], rS_f[21])
            pb23 = op.pack_bf16x2(rS_f[22], rS_f[23])
            pb30 = op.pack_bf16x2(rS_f[24], rS_f[25])
            pb31 = op.pack_bf16x2(rS_f[26], rS_f[27])
            pb32 = op.pack_bf16x2(rS_f[28], rS_f[29])
            pb33 = op.pack_bf16x2(rS_f[30], rS_f[31])

            rsub = k_start + tig2
            if cutlass.const_expr(is_batched):
                v_base = (
                    v_bf16_ptr
                    + (cutlass.Uint64(bh_kv) * cutlass.Uint64(TKV) + cutlass.Uint64(rsub)) * cutlass.Uint64(bd * 2)
                    + cutlass.Uint64(gid) * cutlass.Uint64(2)
                )
                vbf_rstride_b = cutlass.Uint64(bd * 2)
            else:
                vbf_rstride_b = cutlass.Uint64(kv_rstride) * cutlass.Uint64(2)
                v_base = (
                    v_bf16_ptr
                    + cutlass.Uint64(hkv) * cutlass.Uint64(bd * 2)
                    + cutlass.Uint64(rsub) * vbf_rstride_b
                    + cutlass.Uint64(gid) * cutlass.Uint64(2)
                )

            rP_bf_g = cute.make_rmem_tensor(cute.make_layout(((2, 2, 2), 1), stride=((1, 2, 4), 0)), cutlass.BFloat16)
            rP_bf_u32 = cute.make_tensor(
                cute.recast_ptr(rP_bf_g.iterator, dtype=cutlass.Uint32),
                cute.make_layout((4,)),
            )
            rV_bf = cute.make_rmem_tensor(cute.make_layout(((2, 2), 1), stride=((1, 2), 0)), cutlass.BFloat16)
            rV_bf_u32 = cute.make_tensor(
                cute.recast_ptr(rV_bf.iterator, dtype=cutlass.Uint32),
                cute.make_layout((2,)),
            )

            rk = rsub
            vp_g = v_base
            for g in range(4):
                g_even = (g & cutlass.Int32(1)) == cutlass.Int32(0)
                g_lo = g < cutlass.Int32(2)
                rP_bf_u32[0] = (pb00 if g_even else pb10) if g_lo else (pb20 if g_even else pb30)
                rP_bf_u32[1] = (pb01 if g_even else pb11) if g_lo else (pb21 if g_even else pb31)
                rP_bf_u32[2] = (pb02 if g_even else pb12) if g_lo else (pb22 if g_even else pb32)
                rP_bf_u32[3] = (pb03 if g_even else pb13) if g_lo else (pb23 if g_even else pb33)

                vk0 = cutlass.Int32(1) if rk < TKV else cutlass.Int32(0)
                vk1 = cutlass.Int32(1) if (rk + cutlass.Int32(1)) < TKV else cutlass.Int32(0)
                vk8 = cutlass.Int32(1) if (rk + cutlass.Int32(8)) < TKV else cutlass.Int32(0)
                vk9 = cutlass.Int32(1) if (rk + cutlass.Int32(9)) < TKV else cutlass.Int32(0)
                for n_i in cutlass.range_constexpr(n_out_tiles):
                    col_b = cutlass.Uint64(n_i * 16)
                    h0 = op.ld_g_u16_pred(vp_g + col_b, vk0)
                    h1 = op.ld_g_u16_pred(vp_g + vbf_rstride_b + col_b, vk1)
                    rV_bf_u32[0] = op.pack_u16x2(h0, h1)
                    h8 = op.ld_g_u16_pred(vp_g + cutlass.Uint64(8) * vbf_rstride_b + col_b, vk8)
                    h9 = op.ld_g_u16_pred(vp_g + cutlass.Uint64(9) * vbf_rstride_b + col_b, vk9)
                    rV_bf_u32[1] = op.pack_u16x2(h8, h9)
                    rO_n = cute.make_tensor(
                        rO.iterator + (4 * n_i),
                        cute.make_layout(((2, 2), 1, 1), stride=((1, 2), 0, 0)),
                    )
                    cute.gemm(mma_bf16, rO_n, rP_bf_g, rV_bf, rO_n)
                rk = rk + cutlass.Int32(16)
                vp_g = vp_g + cutlass.Uint64(16) * vbf_rstride_b
        else:
            # Fast FP8 PV path: quantize P -> E4M3x4 + quad-shuffle into rP (zero SMEM!)
            qbase = lane & cutlass.Int32(0xFFFFFFFC)
            qsrc0 = qbase | ((tig & cutlass.Int32(1)) << cutlass.Int32(1))
            qsrc1 = qsrc0 | cutlass.Int32(1)
            qprmt = cutlass.Uint32(0x5410) if tig < cutlass.Int32(2) else cutlass.Uint32(0x7632)

            rP = cute.make_rmem_tensor(mma_fp8.partition_shape_A((64, 64)), cutlass.Float8E4M3FN)
            rP_u32 = cute.make_tensor(
                cute.recast_ptr(rP.iterator, dtype=cutlass.Uint32),
                cute.make_layout((8,)),
            )
            for g in cutlass.range_constexpr(4):
                je = 4 * (2 * g)
                jo = 4 * (2 * g + 1)
                ks = g >> 1
                idx_top = ks * 4 + (0 if (g & 1) == 0 else 2)
                idx_bot = ks * 4 + (1 if (g & 1) == 0 else 3)

                pk_top = op.pack_e4m3x4(rS_f[je + 0], rS_f[je + 1], rS_f[jo + 0], rS_f[jo + 1])
                qa_t = op.shfl_idx_u32(pk_top, qsrc0)
                qb_t = op.shfl_idx_u32(pk_top, qsrc1)
                rP_u32[idx_top] = op.prmt_u32(qa_t, qb_t, qprmt)

                pk_bot = op.pack_e4m3x4(rS_f[je + 2], rS_f[je + 3], rS_f[jo + 2], rS_f[jo + 3])
                qa_b = op.shfl_idx_u32(pk_bot, qsrc0)
                qb_b = op.shfl_idx_u32(pk_bot, qsrc1)
                rP_u32[idx_bot] = op.prmt_u32(qa_b, qb_b, qprmt)

            tv = copy_vt.get_slice(tid)
            tsVt = tv.partition_S(sVt)

            # Tiny 4-reg transposed V fragment (2 N-tiles x 32 K = 16 bytes -> 1 ldmatrix.m16n16.x2.trans.b8!)
            rV_pair = cute.make_rmem_tensor(
                cute.make_layout(((4, 2), 2), stride=((1, 4), 8)),
                cutlass.Float8E4M3FN,
            )
            rV_pair_re = cute.make_tensor(
                rV_pair.iterator,
                cute.make_layout((((4, 2, 2), 1),), stride=(((1, 8, 4), 0),)),
            )

            if cutlass.const_expr(per_tile_vscale):
                vsc_blk = vsc_head
                if cutlass.const_expr(v_gran == "per_block"):
                    vsc_blk = vsc_scalar
                    if vs_row_ptr != cutlass.Uint64(0):
                        vsc_blk = op.ld_g_f32(vs_row_ptr + cutlass.Uint64(kb) * cutlass.Uint64(4))

                rPV_pair = cute.make_rmem_tensor(
                    cute.make_layout(((2, 2), 1, 2), stride=((1, 2), 0, 4)),
                    cutlass.Float32,
                )
                rPV_f = cute.make_tensor(rPV_pair.iterator, cute.make_layout((8,)))
                for p_i in cutlass.range_constexpr(n_out_pairs):
                    n0 = 2 * p_i
                    rPV_pair.fill(cutlass.Float32(0.0))
                    for ks in cutlass.range_constexpr(2):
                        cute.copy(copy_vt, tsVt[None, p_i, ks], rV_pair_re)
                        _gemm_fp8_pair(mma_fp8, mma_f16, rPV_pair, rP[None, None, ks], rV_pair)

                    if cutlass.const_expr(v_gran == "per_channel"):
                        for sub_n in cutlass.range_constexpr(2):
                            ni = n0 + sub_n
                            bi = 4 * ni
                            pi = 4 * sub_n
                            vs0 = vsc_scalar
                            vs1 = vsc_scalar
                            if vs_row_ptr != cutlass.Uint64(0):
                                vs0, vs1 = op.ld_g_v2_f32(
                                    vs_row_ptr + cutlass.Uint64(tig2 + cutlass.Int32(ni * 8)) * cutlass.Uint64(4)
                                )
                            rO_f[bi + 0] = op.fma_rn_f32(rPV_f[pi + 0], vs0, rO_f[bi + 0])
                            rO_f[bi + 1] = op.fma_rn_f32(rPV_f[pi + 1], vs1, rO_f[bi + 1])
                            rO_f[bi + 2] = op.fma_rn_f32(rPV_f[pi + 2], vs0, rO_f[bi + 2])
                            rO_f[bi + 3] = op.fma_rn_f32(rPV_f[pi + 3], vs1, rO_f[bi + 3])
                    else:
                        for sub_n in cutlass.range_constexpr(2):
                            ni = n0 + sub_n
                            bi = 4 * ni
                            pi = 4 * sub_n
                            rO_f[bi + 0] = op.fma_rn_f32(rPV_f[pi + 0], vsc_blk, rO_f[bi + 0])
                            rO_f[bi + 1] = op.fma_rn_f32(rPV_f[pi + 1], vsc_blk, rO_f[bi + 1])
                            rO_f[bi + 2] = op.fma_rn_f32(rPV_f[pi + 2], vsc_blk, rO_f[bi + 2])
                            rO_f[bi + 3] = op.fma_rn_f32(rPV_f[pi + 3], vsc_blk, rO_f[bi + 3])
            else:
                for ks in cutlass.range_constexpr(2):
                    for p_i in cutlass.range_constexpr(n_out_pairs):
                        cute.copy(copy_vt, tsVt[None, p_i, ks], rV_pair_re)
                        rO_p = cute.make_tensor(
                            rO.iterator + (8 * p_i),
                            cute.make_layout(((2, 2), 1, 2), stride=((1, 2), 0, 4)),
                        )
                        _gemm_fp8_pair(mma_fp8, mma_f16, rO_p, rP[None, None, ks], rV_pair)

        return m0, m1, d0, d1

    @cute.kernel
    def _fp8_attn_sm12x_kernel(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        o_ptr: cutlass.Int64,
        lse_ptr: cutlass.Int64,
        q_scale_ptr: cutlass.Int64,
        k_scale_ptr: cutlass.Int64,
        v_scale_ptr: cutlass.Int64,
        v_bf16_ptr: cutlass.Int64,
        T: cutlass.Int32,
        TKV: cutlass.Int32,
        Hq: cutlass.Int32,
        Hkv: cutlass.Int32,
        gqa_group: cutlass.Int32,
        q_offset: cutlass.Int32,
        sm_scale: cutlass.Float32,
        v_scale_scalar: cutlass.Float32,
        qs_bs: cutlass.Int32,
        qs_hs: cutlass.Int32,
        ks_bs: cutlass.Int32,
        ks_hs: cutlass.Int32,
        vs_bs: cutlass.Int32,
        vs_hs: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        q_tile, hq, b = cute.arch.block_idx()

        warp_id = tid >> cutlass.Int32(5)
        lane = tid & cutlass.Int32(31)
        gid = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        tig2 = tig << cutlass.Int32(1)

        hkv = hq // gqa_group
        bh_q = b * Hq + hq
        bh_kv = b * Hkv + hkv
        q_start = q_tile << cutlass.Int32(6)
        q_start_pos = q_start + q_offset

        row0 = q_start + (warp_id << cutlass.Int32(4)) + gid
        row1 = row0 + cutlass.Int32(8)
        q0_oob = row0 >= T
        q1_oob = row1 >= T
        qpos0 = row0 + q_offset
        qpos1 = row1 + q_offset

        t_last = (T if T > cutlass.Int32(1) else cutlass.Int32(1)) - cutlass.Int32(1)
        tkv_last = (TKV if TKV > cutlass.Int32(1) else cutlass.Int32(1)) - cutlass.Int32(1)

        q_rstride = Hq * cutlass.Int32(bd)
        kv_rstride = Hkv * cutlass.Int32(bd)
        if cutlass.const_expr(is_batched):
            Q_head = cutlass.Uint64(q_ptr) + cutlass.Uint64(bh_q) * cutlass.Uint64(T) * cutlass.Uint64(bd)
            K_head = cutlass.Uint64(k_ptr) + cutlass.Uint64(bh_kv) * cutlass.Uint64(TKV) * cutlass.Uint64(bd)
            V_head = cutlass.Uint64(v_ptr) + cutlass.Uint64(bh_kv) * cutlass.Uint64(TKV) * cutlass.Uint64(bd)
        else:
            Q_head = cutlass.Uint64(q_ptr) + cutlass.Uint64(hq) * cutlass.Uint64(bd)
            K_head = cutlass.Uint64(k_ptr) + cutlass.Uint64(hkv) * cutlass.Uint64(bd)
            V_head = cutlass.Uint64(v_ptr) + cutlass.Uint64(hkv) * cutlass.Uint64(bd)

        n_kv_blk = (TKV + cutlass.Int32(63)) >> cutlass.Int32(6)
        n_it = n_kv_blk
        if cutlass.const_expr(is_causal):
            q_end = q_start + cutlass.Int32(63)
            if q_end > t_last:
                q_end = t_last
            max_qpos = q_end + q_offset
            if (max_qpos < cutlass.Int32(0)) or (TKV == cutlass.Int32(0)):
                n_it = cutlass.Int32(0)
            else:
                lim = (max_qpos + cutlass.Int32(64)) >> cutlass.Int32(6)
                n_it = n_kv_blk if n_kv_blk < lim else lim

        # Allocate swizzled SMEM tiles (sQ + double-buffered sK0/sV0/sK1/sV1 = 40 KiB for D=128, 20 KiB for D=64)
        smem = SmemAllocator()
        swz = cute.make_swizzle(swz_bits, 4, swz_bits)
        tile_lay = cute.make_layout((64, bd), stride=(bd, 1))
        vt_lay = cute.make_layout((bd, 64), stride=(1, bd))

        sQ = smem.allocate_tensor(cutlass.Float8E4M3FN, tile_lay, 128, swizzle=swz)
        sK0 = smem.allocate_tensor(cutlass.Float8E4M3FN, tile_lay, 128, swizzle=swz)
        sV0 = smem.allocate_tensor(cutlass.Float8E4M3FN, tile_lay, 128, swizzle=swz)
        sK1 = smem.allocate_tensor(cutlass.Float8E4M3FN, tile_lay, 128, swizzle=swz)
        sV1 = smem.allocate_tensor(cutlass.Float8E4M3FN, tile_lay, 128, swizzle=swz)
        sVt0 = cute.make_tensor(sV0.iterator, vt_lay)
        sVt1 = cute.make_tensor(sV1.iterator, vt_lay)

        mma_fp8 = cute.make_tiled_mma(
            warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, (16, 8, 32)),
            cute.make_layout((4, 1, 1)),
            permutation_mnk=(64, 16, 32),
        )
        mma_bf16 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((4, 1, 1)),
            permutation_mnk=(64, 16, 16),
        )
        mma_f16 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((4, 1, 1)),
            permutation_mnk=(64, 16, 16),
        )
        atom_ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.Float8E4M3FN)
        copy_q = cute.make_tiled_copy_A(atom_ldm, mma_fp8)
        copy_k = cute.make_tiled_copy_B(atom_ldm, mma_fp8)
        atom_vt = cute.make_copy_atom(warp.LdMatrix16x16x8bOp(transpose=True, num_matrices=2), cutlass.Float8E4M3FN)
        copy_vt = cute.make_tiled_copy(
            atom_vt,
            cute.make_layout(((4, 8, 4, 1), (4, 2, 2)), stride=((64, 1, 0, 16), (16, 8, 256))),
            (16, 32),
        )

        # Output accumulator & softmax state
        rO = cute.make_rmem_tensor(mma_fp8.partition_shape_C((64, bd)), cutlass.Float32)
        rO.fill(cutlass.Float32(0.0))
        m0 = cutlass.Float32(neg_inf)
        m1 = cutlass.Float32(neg_inf)
        d0 = cutlass.Float32(0.0)
        d1 = cutlass.Float32(0.0)

        vsc_head = v_scale_scalar
        vs_row_ptr = cutlass.Uint64(0)

        if n_it > cutlass.Int32(0):
            # Resolve Q/K/V scales
            qs_val = cutlass.Float32(1.0)
            if q_scale_ptr != cutlass.Int64(0):
                qs_idx = cutlass.Uint64(b) * cutlass.Uint64(qs_bs) + cutlass.Uint64(hq) * cutlass.Uint64(qs_hs)
                qs_val = op.ld_g_f32(cutlass.Uint64(q_scale_ptr) + qs_idx * cutlass.Uint64(4))

            ks_val = cutlass.Float32(1.0)
            if k_scale_ptr != cutlass.Int64(0):
                ks_idx = cutlass.Uint64(b) * cutlass.Uint64(ks_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(ks_hs)
                ks_val = op.ld_g_f32(cutlass.Uint64(k_scale_ptr) + ks_idx * cutlass.Uint64(4))

            l2scale = sm_scale * qs_val * ks_val * cutlass.Float32(LOG2_E_F32)

            if v_scale_ptr != cutlass.Int64(0):
                if cutlass.const_expr(v_gran in ("per_channel", "per_block")):
                    vs_idx = cutlass.Uint64(b) * cutlass.Uint64(vs_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(vs_hs)
                    vs_row_ptr = cutlass.Uint64(v_scale_ptr) + vs_idx * cutlass.Uint64(4)
                elif cutlass.const_expr(v_gran == "per_head"):
                    vs_idx = cutlass.Uint64(b) * cutlass.Uint64(vs_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(vs_hs)
                    vsc_head = op.ld_g_f32(cutlass.Uint64(v_scale_ptr) + vs_idx * cutlass.Uint64(4))
                else:
                    vsc_head = op.ld_g_f32(cutlass.Uint64(v_scale_ptr))

            # Precompute SMEM bases & XOR-swizzled thread-0 load offsets
            sQ_base = op.smem_ptr_u32(sQ.iterator)
            sK0_base = op.smem_ptr_u32(sK0.iterator)
            sV0_base = op.smem_ptr_u32(sV0.iterator)
            sK1_base = op.smem_ptr_u32(sK1.iterator)
            sV1_base = op.smem_ptr_u32(sV1.iterator)

            trow = tid >> cutlass.Int32(trow_shift)
            tchunk = tid & cutlass.Int32(swz_mask)
            tc_bytes_u64 = cutlass.Uint64(tchunk << cutlass.Int32(4))
            swz_chunk = tchunk ^ (trow & cutlass.Int32(swz_mask))
            smem_swz_t0 = cutlass.Uint32((trow << cutlass.Int32(row_shift)) + (swz_chunk << cutlass.Int32(4)))

            # Load Q once + prefetch KV stage 0
            _load_q_tile(sQ_base, Q_head, q_start, t_last, T, q_rstride, trow, tc_bytes_u64, smem_swz_t0)
            kb = cutlass.Int32(0)
            _load_kv_stage(sK0_base, sV0_base, K_head, V_head, kb, tkv_last, TKV, kv_rstride, trow, tc_bytes_u64, smem_swz_t0)

            # 2-stage double-buffered KV mainloop
            last_stage = cutlass.Int32(0)
            keep_going = cutlass.Boolean(True)
            while keep_going:
                kb_next = kb + cutlass.Int32(1)
                if kb_next >= n_it:
                    last_stage = cutlass.Int32(0)
                    keep_going = cutlass.Boolean(False)
                else:
                    _load_kv_stage(sK1_base, sV1_base, K_head, V_head, kb_next, tkv_last, TKV, kv_rstride, trow, tc_bytes_u64, smem_swz_t0)
                    cute.arch.cp_async_wait_group(1)
                    if cutlass.const_expr(not is_racy):
                        cute.arch.barrier()
                    m0, m1, d0, d1 = _compute_tile(
                        sQ, sK0, sVt0, rO, m0, m1, d0, d1, kb,
                        tid, lane, gid, tig, tig2, TKV, q0_oob, q1_oob, qpos0, qpos1, q_start_pos,
                        l2scale, v_scale_scalar, vsc_head, vs_row_ptr, cutlass.Uint64(v_bf16_ptr),
                        bh_kv, hkv, kv_rstride, mma_fp8, copy_q, copy_k, copy_vt, mma_bf16, mma_f16,
                    )
                    if cutlass.const_expr(not is_racy):
                        cute.arch.barrier()

                    kb = kb_next
                    kb_next2 = kb + cutlass.Int32(1)
                    if kb_next2 >= n_it:
                        last_stage = cutlass.Int32(1)
                        keep_going = cutlass.Boolean(False)
                    else:
                        _load_kv_stage(sK0_base, sV0_base, K_head, V_head, kb_next2, tkv_last, TKV, kv_rstride, trow, tc_bytes_u64, smem_swz_t0)
                        cute.arch.cp_async_wait_group(1)
                        if cutlass.const_expr(not is_racy):
                            cute.arch.barrier()
                        m0, m1, d0, d1 = _compute_tile(
                            sQ, sK1, sVt1, rO, m0, m1, d0, d1, kb,
                            tid, lane, gid, tig, tig2, TKV, q0_oob, q1_oob, qpos0, qpos1, q_start_pos,
                            l2scale, v_scale_scalar, vsc_head, vs_row_ptr, cutlass.Uint64(v_bf16_ptr),
                            bh_kv, hkv, kv_rstride, mma_fp8, copy_q, copy_k, copy_vt, mma_bf16, mma_f16,
                        )
                        if cutlass.const_expr(not is_racy):
                            cute.arch.barrier()
                        kb = kb_next2

            # Drain final prefetched KV stage
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(not is_racy):
                cute.arch.barrier()
            if last_stage == cutlass.Int32(0):
                m0, m1, d0, d1 = _compute_tile(
                    sQ, sK0, sVt0, rO, m0, m1, d0, d1, kb,
                    tid, lane, gid, tig, tig2, TKV, q0_oob, q1_oob, qpos0, qpos1, q_start_pos,
                    l2scale, v_scale_scalar, vsc_head, vs_row_ptr, cutlass.Uint64(v_bf16_ptr),
                    bh_kv, hkv, kv_rstride, mma_fp8, copy_q, copy_k, copy_vt, mma_bf16, mma_f16,
                )
            else:
                m0, m1, d0, d1 = _compute_tile(
                    sQ, sK1, sVt1, rO, m0, m1, d0, d1, kb,
                    tid, lane, gid, tig, tig2, TKV, q0_oob, q1_oob, qpos0, qpos1, q_start_pos,
                    l2scale, v_scale_scalar, vsc_head, vs_row_ptr, cutlass.Uint64(v_bf16_ptr),
                    bh_kv, hkv, kv_rstride, mma_fp8, copy_q, copy_k, copy_vt, mma_bf16, mma_f16,
                )

        # Epilogue: recompute output & LSE row coordinates late to keep mainloop registers tight
        ep_row0 = (q_tile << cutlass.Int32(6)) + (warp_id << cutlass.Int32(4)) + gid
        ep_row1 = ep_row0 + cutlass.Int32(8)
        ep_bh_q = b * Hq + hq
        if cutlass.const_expr(is_batched):
            ep_bh_q_t = cutlass.Uint64(ep_bh_q) * cutlass.Uint64(T)
            O_head = cutlass.Uint64(o_ptr) + ep_bh_q_t * cutlass.Uint64(bd * 2)
            LSE_head = cutlass.Uint64(lse_ptr) + ep_bh_q_t * cutlass.Uint64(4)
            o0_ptr = O_head + cutlass.Uint64(ep_row0) * cutlass.Uint64(bd * 2) + cutlass.Uint64(tig2 * 2)
            o1_ptr = O_head + cutlass.Uint64(ep_row1) * cutlass.Uint64(bd * 2) + cutlass.Uint64(tig2 * 2)
            lse0_ptr = LSE_head + cutlass.Uint64(ep_row0) * cutlass.Uint64(4)
            lse1_ptr = LSE_head + cutlass.Uint64(ep_row1) * cutlass.Uint64(4)
        else:
            O_head = cutlass.Uint64(o_ptr) + cutlass.Uint64(hq) * cutlass.Uint64(bd * 2)
            LSE_head = cutlass.Uint64(lse_ptr) + cutlass.Uint64(hq) * cutlass.Uint64(4)
            o_row_bytes = cutlass.Uint64(Hq) * cutlass.Uint64(bd * 2)
            o0_ptr = O_head + cutlass.Uint64(ep_row0) * o_row_bytes + cutlass.Uint64(tig2 * 2)
            o1_ptr = O_head + cutlass.Uint64(ep_row1) * o_row_bytes + cutlass.Uint64(tig2 * 2)
            lse_row_bytes = cutlass.Uint64(Hq) * cutlass.Uint64(4)
            lse0_ptr = LSE_head + cutlass.Uint64(ep_row0) * lse_row_bytes
            lse1_ptr = LSE_head + cutlass.Uint64(ep_row1) * lse_row_bytes

        d0_pos = d0 > cutlass.Float32(0.0)
        sd0 = d0 if d0_pos else cutlass.Float32(1.0)
        inv0 = op.div_rn_f32(cutlass.Float32(1.0), sd0) if d0_pos else cutlass.Float32(0.0)

        d1_pos = d1 > cutlass.Float32(0.0)
        sd1 = d1 if d1_pos else cutlass.Float32(1.0)
        inv1 = op.div_rn_f32(cutlass.Float32(1.0), sd1) if d1_pos else cutlass.Float32(0.0)

        if cutlass.const_expr((not per_tile_vscale) and (v_gran in ("per_head", "per_tensor"))):
            inv0 = inv0 * vsc_head
            inv1 = inv1 * vsc_head

        rO_epi = cute.make_tensor(rO.iterator, cute.make_layout((n_out_tiles * 4,)))
        for n_i in cutlass.range_constexpr(n_out_tiles):
            bi = 4 * n_i
            off_b = cutlass.Uint64(n_i * 16)
            if cutlass.const_expr((not per_tile_vscale) and (v_gran == "per_channel")):
                vs0 = v_scale_scalar
                vs1 = v_scale_scalar
                if vs_row_ptr != cutlass.Uint64(0):
                    vs0, vs1 = op.ld_g_v2_f32(
                        vs_row_ptr + cutlass.Uint64(tig2 + cutlass.Int32(n_i * 8)) * cutlass.Uint64(4)
                    )
                y00 = rO_epi[bi + 0] * (inv0 * vs0)
                y01 = rO_epi[bi + 1] * (inv0 * vs1)
                y10 = rO_epi[bi + 2] * (inv1 * vs0)
                y11 = rO_epi[bi + 3] * (inv1 * vs1)
            else:
                y00 = rO_epi[bi + 0] * inv0
                y01 = rO_epi[bi + 1] * inv0
                y10 = rO_epi[bi + 2] * inv1
                y11 = rO_epi[bi + 3] * inv1

            pk0 = op.pack_bf16x2(y00, y01)
            if not q0_oob:
                op.st_g_b32(o0_ptr + off_b, pk0)
            pk1 = op.pack_bf16x2(y10, y11)
            if not q1_oob:
                op.st_g_b32(o1_ptr + off_b, pk1)

        if (tig == cutlass.Int32(0)) and (lse_ptr != cutlass.Int64(0)):
            lse0 = (
                ((m0 + op.lg2_ftz_f32(sd0)) - cutlass.Float32(FP8_P_BIAS_LOG2)) * cutlass.Float32(LN2_F32)
                if d0_pos
                else cutlass.Float32(neg_inf)
            )
            if not q0_oob:
                op.st_g_f32(lse0_ptr, lse0)
            lse1 = (
                ((m1 + op.lg2_ftz_f32(sd1)) - cutlass.Float32(FP8_P_BIAS_LOG2)) * cutlass.Float32(LN2_F32)
                if d1_pos
                else cutlass.Float32(neg_inf)
            )
            if not q1_oob:
                op.st_g_f32(lse1_ptr, lse1)

    @cute.jit
    def _launch(
        q_ptr: cutlass.Int64,
        k_ptr: cutlass.Int64,
        v_ptr: cutlass.Int64,
        o_ptr: cutlass.Int64,
        lse_ptr: cutlass.Int64,
        q_scale_ptr: cutlass.Int64,
        k_scale_ptr: cutlass.Int64,
        v_scale_ptr: cutlass.Int64,
        v_bf16_ptr: cutlass.Int64,
        T: cutlass.Int32,
        TKV: cutlass.Int32,
        Hq: cutlass.Int32,
        Hkv: cutlass.Int32,
        gqa_group: cutlass.Int32,
        q_offset: cutlass.Int32,
        sm_scale: cutlass.Float32,
        v_scale_scalar: cutlass.Float32,
        qs_bs: cutlass.Int32,
        qs_hs: cutlass.Int32,
        ks_bs: cutlass.Int32,
        ks_hs: cutlass.Int32,
        vs_bs: cutlass.Int32,
        vs_hs: cutlass.Int32,
        n_q_tiles: cutlass.Int32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        k_call = _fp8_attn_sm12x_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            o_ptr,
            lse_ptr,
            q_scale_ptr,
            k_scale_ptr,
            v_scale_ptr,
            v_bf16_ptr,
            T,
            TKV,
            Hq,
            Hkv,
            gqa_group,
            q_offset,
            sm_scale,
            v_scale_scalar,
            qs_bs,
            qs_hs,
            ks_bs,
            ks_hs,
            vs_bs,
            vs_hs,
        )
        if cutlass.const_expr(use_fp16_mma):
            k_call.launch(
                grid=(n_q_tiles, Hq, B),
                block=(128, 1, 1),
                stream=stream,
            )
        else:
            k_call.launch(
                grid=(n_q_tiles, Hq, B),
                block=(128, 1, 1),
                min_blocks_per_mp=2,
                stream=stream,
            )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(64),
        cutlass.Int32(64),
        cutlass.Int32(8),
        cutlass.Int32(8),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Float32(0.08838835),
        cutlass.Float32(1.0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def fp8_attn_sm12x_aot_ptx(
    target: str = "sm_120a",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Compile (or fetch cached) CuTe AOT PTX for SM12x FP8 attention (normal or racy control)."""
    from ..._aot import (
        _compile_cute_factory_via_worker,
        compile_cute_factory_aot,
        default_aot_cache_dir,
        dsl_ptx_for,
    )

    eff_target, bd, use_diag = validate_fp8_attn_sm12x(
        "" if target is None else target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_racy=allow_racy,
    )
    assert eff_target is not None
    export_name = fp8_attn_sm12x_export_name(
        head_dim=bd,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=allow_racy,
    )
    fkw = fp8_attn_sm12x_factory_kwargs(
        target=eff_target,
        head_dim=bd,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=allow_racy,
    )
    if not allow_racy:
        art = compile_cute_factory_aot(
            _THIS_MOD,
            "make_fp8_attn_sm12x_kernel",
            factory_kwargs=fkw,
            target=eff_target,
            name=export_name,
            allow_spill=False,
            mod_file=_THIS_FILE,
        )
        return dsl_ptx_for(art)

    # Control build (allow_racy=True): cached PTX dump without lint gate
    src_hash = hashlib.sha256(_THIS_FILE.read_bytes()).hexdigest()[:16]
    mkey = (eff_target, export_name, src_hash, json.dumps(fkw, sort_keys=True))
    with _CTL_PTX_LOCK:
        cached = _CTL_PTX_MEMO.get(mkey)
        if cached is not None:
            return cached

    ckey = hashlib.sha256("|".join(str(x) for x in mkey).encode("utf-8")).hexdigest()[:20]
    ctl_cache = default_aot_cache_dir() / eff_target / f"{export_name}_ctl_{ckey}.ptx"
    if ctl_cache.is_file():
        txt = ctl_cache.read_text(encoding="utf-8", errors="replace")
        with _CTL_PTX_LOCK:
            _CTL_PTX_MEMO[mkey] = txt
        return txt

    stage = Path(tempfile.mkdtemp(prefix=f"sleek_ctl_{export_name}_"))
    try:
        _compile_cute_factory_via_worker(
            _THIS_MOD,
            "make_fp8_attn_sm12x_kernel",
            factory_kwargs=fkw,
            target=eff_target,
            out_dir=stage,
            export_name=export_name,
            control=True,
            mod_file=str(_THIS_FILE),
        )
        ptx_dir = stage / f"{export_name}.ctl.ptx"
        files = sorted(ptx_dir.glob("*.ptx"))
        if not files:
            raise RuntimeError(f"control build produced no PTX for {export_name} ({eff_target})")
        txt = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
        ctl_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = ctl_cache.with_suffix(f".ptx.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(txt, encoding="utf-8")
            tmp.replace(ctl_cache)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        with _CTL_PTX_LOCK:
            _CTL_PTX_MEMO[mkey] = txt
        return txt
    finally:
        shutil.rmtree(stage, ignore_errors=True)
