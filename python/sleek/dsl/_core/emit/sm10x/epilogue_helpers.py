# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Epilogue codegen helpers for the SM100/SM103 ``tcgen05`` / TMEM GEMM emitter."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ... import expr as _expr
from ...base import EmitError
from ..sm12x.gemm import _W as W
from ...graph.nodes import GatherOp, GraphValue, QuantiseOp, ReduceOp, StoreOp, TapOp
from ...graph.program import ProgramGraph
from ..sinks._base import EpiL
from ..sinks._quant import QFmt


@dataclass(frozen=True)
class _EpiNode:
    """Graph-backed epilogue view for ``EpiL``."""

    root: Any
    extra_inputs: dict[str, GraphValue]
    where: Any
    name: str = ""


@dataclass(frozen=True)
class _Tcgen05EpiCtx:
    """Explicit parameter bundle for tcgen05 GEMM epilogue code generation."""

    g: ProgramGraph
    epi_role: Any
    c_t: GraphValue | None
    store: StoreOp | None
    extra_stores: list[StoreOp]
    extra_tma_stores: list[tuple[StoreOp, GraphValue]]
    extra_direct_stores: list[tuple[StoreOp, GraphValue]]
    pair_stores: list[StoreOp]
    use_tma_store: bool
    use_expand_pair_tma: bool
    use_compact_pair_tma: bool
    use_col_smem_bf16: bool
    epi_2d_tensors: list[tuple[str, GraphValue]]
    tma_epi_tensors: list[tuple[str, GraphValue]]
    tma_epi_names: set[str]
    scalar_epi_tensors: list[tuple[str, GraphValue]]
    epi_paired_inputs: list[tuple[str, GraphValue]]
    epi_1d_tensors: list[tuple[str, GraphValue]]
    epi_1d_row_tensors: list[tuple[str, GraphValue]]
    epi_1d_col_smem_tensors: list[tuple[str, GraphValue]]
    epi_1d_col_direct_tensors: list[tuple[str, GraphValue]]
    taps: list[tuple[TapOp, Any]]
    quants: list[QuantiseOp]
    quant_specs: list[tuple[QuantiseOp, GraphValue, GraphValue, QFmt]]
    tma_quant_specs: list[tuple[QuantiseOp, GraphValue, GraphValue, QFmt]]
    tma_quant_names: set[str]
    compact_quant_specs: list[tuple[QuantiseOp, GraphValue, GraphValue, QFmt]]
    all_blockreds: list[ReduceOp]
    post_blockreds: list[ReduceOp]
    bcolsum_ops: list[ReduceOp]
    piggyback_bcolsum: bool
    picks: list[GatherOp]
    pre_items: list[dict[str, Any]]
    needed_vids: list[str]
    epi_ls: dict[str, EpiL]
    slot_names: list[str]
    needs_neg_epi: bool
    needs_row_e: bool
    cta_n: int
    blk_run: int
    partial_tiles: bool
    early_acc_rel: bool
    epi_elect: bool
    epi_1bar: bool
    epi_stages: int
    has_pairs: bool
    fuse_epi_in_fence: bool
    fuse_tma_q_with_c: bool
    hoist_row_quant: bool
    is_multicast: bool = False
    is_split_k: bool = False
    split_k_static: int | None = None
    dscalar_names: tuple[str, ...] = ()
    host_scalar_names: tuple[str, ...] = ()
    dscalar_vars: dict[str, str] = field(default_factory=dict)
    host_scalar_vars: dict[str, str] = field(default_factory=dict)


def _fp8x2_ptx_tag(elem: str) -> str | None:
    """Return the PTX ``cvt.rn.satfinite.<tag>.f32`` suffix for supported 8-bit FP formats."""
    if elem == "Float8E4M3FN":
        return "e4m3x2"
    if elem == "Float8E5M2":
        return "e5m2x2"
    return None


def _ptx_bf16x4_to_fp8x4_scalar(fp8_tag: str) -> str:
    """Fused PTX: unpack 2 packed bf16x2 u32s -> mul.rn.f32x2 by scalar rescale -> packed fp8x4 u32."""
    return (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs2; .reg .b16 h0, h1; "
        "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
        "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
        "mov.b64 rs2, {{$r2}, {$r2}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs2; mul.rn.f32x2 p1, p1, rs2; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fp8_tag}.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fp8_tag}.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def _ptx_bf16x4_to_fp8x4_vec(fp8_tag: str) -> str:
    """Fused PTX: unpack 2 packed bf16x2 u32s -> mul.rn.f32x2 by 4 column rescales -> packed fp8x4 u32."""
    return (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs01, rs23; .reg .b16 h0, h1; "
        "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
        "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
        "mov.b64 rs01, {{$r2}, {$r3}}; mov.b64 rs23, {{$r4}, {$r5}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs01; mul.rn.f32x2 p1, p1, rs23; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fp8_tag}.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fp8_tag}.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def _emit_tcgen05_quant_sink(
    w: W,
    q: QuantiseOp,
    codes_gv: GraphValue,
    scales_gv: GraphValue,
    fmt: QFmt,
    src_rmem: str,
    is_batched: bool,
    *,
    use_tma_q: bool = False,
    src_is_bf16: bool = False,
    use_col_smem_bf16: bool = False,
    cta_n: int = 128,
    hoisted_q: bool = False,
    pack_sfd32: bool = False,
    sn_expr: str = "sn",
) -> None:
    """Emit register-resident block-scaled quantisation inside the tcgen05 (128, 32) epilogue subtile loop.

    Each epilogue thread ``tidx`` in ``0..127`` holds row ``m_cta * 128 + tidx`` and 32 contiguous columns
    ``col0 .. col0 + 31`` (``col0 = n_t * CTA_TILE_MNK[1] + sn * 32``).
    """
    oc = q.out_codes
    os_ = q.out_scales
    mQ = f"mQ_{oc}"
    mSFD = f"mSFD_{os_}"
    is_row = (scales_gv.along == codes_gv.vtype.shape[1])
    row_major = (codes_gv.vtype.major == codes_gv.vtype.shape[1])
    vec = fmt.vec
    divby = min(vec, 128 // fmt.bits)
    fp8_tag = _fp8x2_ptx_tag(fmt.elem)

    def _emit_row_sfd_store() -> None:
        if pack_sfd32 and hoisted_q and (cta_n % 128 == 0):
            w(f"if cutlass.const_expr(({sn_expr}) % 4 == 0):")
            with w.block():
                w(f"sfd_w_{oc} = b")
            w("else:")
            with w.block():
                w(f"sfd_w_{oc} = sfd_w_{oc} | (b << cutlass.Uint32((({sn_expr}) % 4) * 8))")
            w(f"if q_col_tile + (({sn_expr}) // 4) * 128 + 128 <= n_dim:")
            with w.block():
                w(f"if cutlass.const_expr(({sn_expr}) % 4 == 3):")
                with w.block():
                    w(f"if q_row_{oc} < m_dim:")
                    with w.block():
                        w(f"sfd32_{oc}[q_row_sfd_base32 + (({sn_expr}) // 4) * 128] = sfd_w_{oc}")
            w("else:")
            with w.block():
                w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
                with w.block():
                    w(f"{mSFD}[q_row_sfd_base + (({sn_expr}) // 4) * 512 + (({sn_expr}) % 4)] = cutlass.Uint8(b)")
        else:
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
            with w.block():
                if hoisted_q and (cta_n % 128 == 0):
                    w(f"sfd_idx_{oc} = q_row_sfd_base + (({sn_expr}) // 4) * 512 + (({sn_expr}) % 4)")
                else:
                    w(f"blk_n_{oc} = n_t * (CTA_TILE_MNK[1] // 32) + ({sn_expr})")
                    b_pfx = "l_t * ((m_dim + 127) // 128) * ((n_dim + 127) // 128) * 512 + " if is_batched else ""
                    w(f"sfd_idx_{oc} = {b_pfx}(m_cta * ((n_dim + 127) // 128) + (blk_n_{oc} // 4)) * 512 + (tidx % 32) * 16 + (tidx // 32) * 4 + (blk_n_{oc} % 4)")
                w(f"{mSFD}[sfd_idx_{oc}] = cutlass.Uint8(b)")

    w(f"# fused quantize sink: {q.source} -> ({oc}, {os_}) [{'row' if is_row else 'col'} vec={vec}]")
    if is_row and vec == 32 and src_is_bf16 and fmt.nan:
        if hoisted_q:
            w(f"q_row_{oc} = q_row_t")
            w(f"q_col0_{oc} = q_col_tile + ({sn_expr}) * 32")
        else:
            w(f"q_row_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + tidx")
            w(f"q_col0_{oc} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32")
        w(f"ru_{oc} = cute.recast_tensor({src_rmem}, cutlass.Uint32)")
        w(f"rm_{oc} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Uint32)")
        w("for _e in cutlass.range_constexpr(16):")
        with w.block():
            w(f"rm_{oc}[_e] = ru_{oc}[_e] & cutlass.Uint32(0x7FFF7FFF)")
        for _n in (8, 4, 2):
            w(f"for _e in cutlass.range_constexpr({_n}):")
            with w.block():
                w(f"rm_{oc}[_e] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[rm_{oc}[2 * _e], rm_{oc}[2 * _e + 1]])")
        w(f"m1_{oc} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[rm_{oc}[0], rm_{oc}[1]])")
        w(f"a_lo_{oc} = (m1_{oc} << cutlass.Uint32(16)).bitcast(cutlass.Float32)")
        w(f"a_hi_{oc} = (m1_{oc} & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)")
        w(f"a = cute.arch.fmax(a_lo_{oc}, a_hi_{oc}, nan=True)")
        fmt.scale_and_rescale(w)
        w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{fmt.elem})")
        if fp8_tag is not None:
            ptx_sc = _ptx_bf16x4_to_fp8x4_scalar(fp8_tag)
            w(f"rqu_{oc} = cute.recast_tensor(rq_{oc}, cutlass.Uint32)")
            w("for _k in cutlass.range_constexpr(8):")
            with w.block():
                w(f"rqu_{oc}[_k] = cute.arch.inline_ptx({ptx_sc!r}, write_only_types=[cutlass.Uint32], read_only_args=[ru_{oc}[2 * _k], ru_{oc}[2 * _k + 1], rescale])")
        else:
            w(f"rq_{oc}.store(({src_rmem}.load().to(cutlass.Float32) * rescale).to(cutlass.{fmt.elem}))")
        if use_tma_q:
            w(f"sQ_2d_{oc} = cute.coalesce(sQ_{oc}[(None, None, q_stage_idx)], target_profile=(1, 1))")
            w(f"cute.autovec_copy(rq_{oc}, cute.local_tile(sQ_2d_{oc}, (1, 32), (tidx, 0)))")
        else:
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
            with w.block():
                if row_major:
                    off = (
                        f"q_dst_row_base + ({sn_expr}) * 32"
                        if hoisted_q else
                        (f"(l_t * m_dim + q_row_{oc}) * n_dim + q_col0_{oc}" if is_batched else f"q_row_{oc} * n_dim + q_col0_{oc}")
                    )
                    w(f"dst_{oc} = cute.make_tensor({mQ}.iterator + cute.assume({off}, divby={divby}), cute.make_layout(32))")
                    w(f"cute.autovec_copy(rq_{oc}, dst_{oc})")
                else:
                    w("for _e in cutlass.range_constexpr(32):")
                    with w.block():
                        w(f"{mQ}[(q_row_{oc}, q_col0_{oc} + _e, l_t)] = rq_{oc}[_e]")
        _emit_row_sfd_store()
    elif (not is_row) and vec == 32 and src_is_bf16 and fmt.nan and use_tma_q and use_col_smem_bf16:
        # Intra-warp swizzled BF16 SMEM staging (128-bit Uint32 STS.128/LDS.128) + 8-lane-group bf16x2 reduction
        # (12 SHFLs vs 160) + packed ue8m0x2 + fused mul.rn.f32x2 + cvt.rn.satfinite.e4m3x2.f32
        if hoisted_q:
            w(f"q_row0_{oc} = q_row0_w")
            w(f"q_lane_{oc} = q_lane_h")
            w(f"q_col0_{oc} = q_col_tile + ({sn_expr}) * 32")
            w(f"swz_w_{oc} = q_swz_w_h")
        else:
            w(f"q_row0_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + warp_id * 32")
            w(f"q_lane_{oc} = tidx % 32")
            w(f"q_col0_{oc} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32")
            w(f"swz_w_{oc} = (q_lane_{oc} >> 1) & 3")
        w(f"ru_in_{oc} = cute.recast_tensor({src_rmem}, cutlass.Uint32)")
        w("for _g in cutlass.range_constexpr(4):")
        with w.block():
            w(f"r_st_{oc} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)")
            w("for _j in cutlass.range_constexpr(4):")
            with w.block():
                w(f"r_st_{oc}[_j] = ru_in_{oc}[_g * 4 + _j]")
            w(f"cute.autovec_copy(r_st_{oc}, cute.zipped_divide(sQColTmp_u32[(tidx, None)], (4,))[(None, _g ^ swz_w_{oc})])")
        w("cute.arch.sync_warp()")
        if hoisted_q:
            w(f"g_col_{oc} = q_g_col_h")
            w(f"q_row_i_{oc} = q_row_i_h")
            w(f"swz_r_{oc} = q_swz_r_h")
            w(f"q_wrow_{oc} = q_wrow_h")
        else:
            w(f"g_col_{oc} = q_lane_{oc} >> 3")
            w(f"q_row_i_{oc} = q_lane_{oc} & 7")
            w(f"swz_r_{oc} = g_col_{oc} ^ ((q_row_i_{oc} >> 1) & 3)")
            w(f"q_wrow_{oc} = warp_id * 32 + q_row_i_{oc}")
        for _k in range(4):
            w(f"u{_k}_{oc} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)")
            w(f"cute.autovec_copy(cute.zipped_divide(sQColTmp_u32[(q_wrow_{oc} + {_k * 8}, None)], (4,))[(None, swz_r_{oc})], u{_k}_{oc})")
        w(f"mp_{oc} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)")
        w("for _j in cutlass.range_constexpr(4):")
        with w.block():
            for _k in range(4):
                w(f"x{_k}_{oc} = u{_k}_{oc}[_j] & cutlass.Uint32(0x7FFF7FFF)")
            w(f"m01_{oc} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[x0_{oc}, x1_{oc}])")
            w(f"m23_{oc} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[x2_{oc}, x3_{oc}])")
            w(f"mp_{oc}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[m01_{oc}, m23_{oc}])")
        for _sh in (4, 2, 1):
            w("for _j in cutlass.range_constexpr(4):")
            with w.block():
                w(f"other_{oc} = cute.arch.shuffle_sync_bfly(mp_{oc}[_j], offset={_sh})")
                w(f"mp_{oc}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[mp_{oc}[_j], other_{oc}])")
        w(f"rs_vec_{oc} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
        w(f"b_my_{oc} = cutlass.Uint32(0)")
        w("for _j in cutlass.range_constexpr(4):")
        with w.block():
            w(f"am_lo_{oc} = (mp_{oc}[_j] << cutlass.Uint32(16)).bitcast(cutlass.Float32)")
            w(f"am_hi_{oc} = (mp_{oc}[_j] & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)")
            w(f"s_lo_{oc} = am_lo_{oc} * {fmt.rcp}")
            w(f"s_hi_{oc} = am_hi_{oc} * {fmt.rcp}")
            w(f"bp_{oc} = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint16], read_only_args=[s_hi_{oc}, s_lo_{oc}])")
            w(f"b_lo_{oc} = cutlass.Uint32(bp_{oc}) & cutlass.Uint32(0xFF)")
            w(f"b_hi_{oc} = cutlass.Uint32(bp_{oc}) >> cutlass.Uint32(8)")
            w(f"rs_vec_{oc}[2 * _j] = cutlass.select_(b_lo_{oc} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - b_lo_{oc}) << 23).bitcast(cutlass.Float32)")
            w(f"rs_vec_{oc}[2 * _j + 1] = cutlass.select_(b_hi_{oc} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - b_hi_{oc}) << 23).bitcast(cutlass.Float32)")
            w(f"b_my_{oc} = cutlass.select_(q_row_i_{oc} == cutlass.Int32(2 * _j), b_lo_{oc}, b_my_{oc})")
            w(f"b_my_{oc} = cutlass.select_(q_row_i_{oc} == cutlass.Int32(2 * _j + 1), b_hi_{oc}, b_my_{oc})")
        w(f"col_g_{oc} = q_col0_{oc} + q_lane_{oc}")
        w(f"if q_row0_{oc} < m_dim and col_g_{oc} < n_dim:")
        with w.block():
            if hoisted_q and (cta_n % 128 == 0):
                w(f"sfd_idx_{oc} = q_col_sfd_base + (({sn_expr}) // 4) * q_m_tiles_sf * 512 + (({sn_expr}) % 4) * 4")
            else:
                b_pfx = "l_t * ((n_dim + 127) // 128) * ((m_dim + 127) // 128) * 512 + " if is_batched else ""
                w(f"sfd_idx_{oc} = {b_pfx}((col_g_{oc} // 128) * ((m_dim + 127) // 128) + m_cta) * 512 + (col_g_{oc} % 32) * 16 + ((col_g_{oc} % 128) // 32) * 4 + warp_id")
            w(f"{mSFD}[sfd_idx_{oc}] = cutlass.Uint8(b_my_{oc})")
        w(f"sQ_2d_{oc} = cute.coalesce(sQ_{oc}[(None, None, q_stage_idx)], target_profile=(1, 1))")
        if fp8_tag is not None:
            ptx_vec = _ptx_bf16x4_to_fp8x4_vec(fp8_tag)
            for _k in range(4):
                w(f"rq{_k}_{oc} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{fmt.elem})")
                w(f"rqu{_k}_{oc} = cute.recast_tensor(rq{_k}_{oc}, cutlass.Uint32)")
                w(f"rqu{_k}_{oc}[0] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], read_only_args=[u{_k}_{oc}[0], u{_k}_{oc}[1], rs_vec_{oc}[0], rs_vec_{oc}[1], rs_vec_{oc}[2], rs_vec_{oc}[3]])")
                w(f"rqu{_k}_{oc}[1] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], read_only_args=[u{_k}_{oc}[2], u{_k}_{oc}[3], rs_vec_{oc}[4], rs_vec_{oc}[5], rs_vec_{oc}[6], rs_vec_{oc}[7]])")
                w(f"cute.autovec_copy(rq{_k}_{oc}, cute.local_tile(sQ_2d_{oc}, (1, 8), (q_wrow_{oc} + {_k * 8}, g_col_{oc})))")
        else:
            w(f"rs_ld_{oc} = rs_vec_{oc}.load()")
            for _k in range(4):
                w(f"rc{_k}_{oc} = cute.recast_tensor(u{_k}_{oc}, cutlass.BFloat16)")
                w(f"rq{_k}_{oc} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{fmt.elem})")
                w(f"rq{_k}_{oc}.store((rc{_k}_{oc}.load().to(cutlass.Float32) * rs_ld_{oc}).to(cutlass.{fmt.elem}))")
                w(f"cute.autovec_copy(rq{_k}_{oc}, cute.local_tile(sQ_2d_{oc}, (1, 8), (q_wrow_{oc} + {_k * 8}, g_col_{oc})))")
    elif is_row and vec == 32:
        if hoisted_q:
            w(f"q_row_{oc} = q_row_t")
            w(f"q_col0_{oc} = q_col_tile + ({sn_expr}) * 32")
        else:
            w(f"q_row_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + tidx")
            w(f"q_col0_{oc} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32")
        w(f"rf_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Float32)")
        w("for _e in cutlass.range_constexpr(32):")
        with w.block():
            w(f"rf_{oc}[_e] = {src_rmem}[_e]")
        w("a = cutlass.Float32(0.0)")
        w("for _e in cutlass.range_constexpr(32):")
        with w.block():
            w(f"a = cute.arch.fmax(a, rf_{oc}[_e], abs=True{fmt.max_kw})")
        w(f"a = cute.arch.fmax(a, -a{fmt.max_kw})")
        fmt.scale_and_rescale(w)
        w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{fmt.elem})")
        fmt.codes(w, f"rf_{oc}", f"rq_{oc}", 32)
        if use_tma_q:
            w(f"sQ_2d_{oc} = cute.coalesce(sQ_{oc}[(None, None, q_stage_idx)], target_profile=(1, 1))")
            w(f"cute.autovec_copy(rq_{oc}, cute.local_tile(sQ_2d_{oc}, (1, 32), (tidx, 0)))")
        else:
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
            with w.block():
                if row_major:
                    off = (
                        f"q_dst_row_base + ({sn_expr}) * 32"
                        if hoisted_q else
                        (f"(l_t * m_dim + q_row_{oc}) * n_dim + q_col0_{oc}" if is_batched else f"q_row_{oc} * n_dim + q_col0_{oc}")
                    )
                    w(f"dst_{oc} = cute.make_tensor({mQ}.iterator + cute.assume({off}, divby={divby}), cute.make_layout(32))")
                    w(f"cute.autovec_copy(rq_{oc}, dst_{oc})")
                else:
                    w("for _e in cutlass.range_constexpr(32):")
                    with w.block():
                        w(f"{mQ}[(q_row_{oc}, q_col0_{oc} + _e, l_t)] = rq_{oc}[_e]")
        _emit_row_sfd_store()
    elif is_row and vec == 16:
        w(f"q_row_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + tidx")
        w("for _sub in cutlass.range_constexpr(2):")
        with w.block():
            w(f"rf_{oc} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
            w("for _e in cutlass.range_constexpr(16):")
            with w.block():
                w(f"rf_{oc}[_e] = {src_rmem}[16 * _sub + _e]")
            w("a = cutlass.Float32(0.0)")
            w("for _e in cutlass.range_constexpr(16):")
            with w.block():
                w(f"a = cute.arch.fmax(a, rf_{oc}[_e], abs=True{fmt.max_kw})")
            w(f"a = cute.arch.fmax(a, -a{fmt.max_kw})")
            fmt.scale_and_rescale(w)
            w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.{fmt.elem})")
            fmt.codes(w, f"rf_{oc}", f"rq_{oc}", 16)
            w(f"q_col0_{oc} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32 + 16 * _sub")
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
            with w.block():
                if row_major:
                    off = f"(l_t * m_dim + q_row_{oc}) * n_dim + q_col0_{oc}" if is_batched else f"q_row_{oc} * n_dim + q_col0_{oc}"
                    w(f"dst_{oc} = cute.make_tensor({mQ}.iterator + cute.assume({off}, divby={divby}), cute.make_layout(16))")
                    w(f"cute.autovec_copy(rq_{oc}, dst_{oc})")
                else:
                    w("for _e in cutlass.range_constexpr(16):")
                    with w.block():
                        w(f"{mQ}[(q_row_{oc}, q_col0_{oc} + _e, l_t)] = rq_{oc}[_e]")
                w(f"blk_n_{oc} = n_t * (CTA_TILE_MNK[1] // 16) + ({sn_expr}) * 2 + _sub")
                b_pfx = "l_t * ((m_dim + 127) // 128) * ((n_dim + 63) // 64) * 512 + " if is_batched else ""
                w(f"sfd_idx_{oc} = {b_pfx}(m_cta * ((n_dim + 63) // 64) + (blk_n_{oc} // 4)) * 512 + (tidx % 32) * 16 + (tidx // 32) * 4 + (blk_n_{oc} % 4)")
                w(f"{mSFD}[sfd_idx_{oc}] = cutlass.Uint8(b)")
    elif (not is_row) and vec == 32:
        w(f"q_row_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + tidx")
        w(f"q_row0_{oc} = m_cta * CTA_TILE_MNK[0] + sm * 128 + warp_id * 32")
        w(f"q_lane_{oc} = tidx % 32")
        w(f"q_col0_{oc} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32")
        w(f"rf_sc_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Float32)")
        if use_tma_q:
            w(f"b_my_{oc} = cutlass.Uint32(0)")
        w("for _c in cutlass.range_constexpr(32):")
        with w.block():
            w(f"v_col = {src_rmem}[_c]")
            w(f"a = cute.arch.fmax(cutlass.Float32(0.0), v_col, abs=True{fmt.max_kw})")
            for sh in (16, 8, 4, 2, 1):
                w(f"a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset={sh}), abs=True{fmt.max_kw})")
            w(f"a = cute.arch.fmax(a, -a{fmt.max_kw})")
            fmt.scale_and_rescale(w)
            if fmt.nan or fmt.is_e5m2:
                w(f"rf_sc_{oc}[_c] = v_col * rescale")
            elif fmt.is_nvfp4:
                w(f"rf_sc_{oc}[_c] = cutlass.select_(bad_or_zero, cutlass.Float32(0.0), v_col * rescale)")
            else:
                w(f"rf_sc_{oc}[_c] = cutlass.select_(b == cutlass.Uint32(255), cutlass.Float32(0.0), v_col * rescale)")
            if use_tma_q:
                w(f"b_my_{oc} = cutlass.select_(q_lane_{oc} == cutlass.Int32(_c), b, b_my_{oc})")
            else:
                w(f"if q_lane_{oc} == 0 and q_row0_{oc} < m_dim and q_col0_{oc} + _c < n_dim:")
                with w.block():
                    w(f"col_g_{oc} = q_col0_{oc} + _c")
                    b_pfx = "l_t * ((n_dim + 127) // 128) * ((m_dim + 127) // 128) * 512 + " if is_batched else ""
                    w(f"sfd_idx_{oc} = {b_pfx}((col_g_{oc} // 128) * ((m_dim + 127) // 128) + m_cta) * 512 + (col_g_{oc} % 32) * 16 + ((col_g_{oc} % 128) // 32) * 4 + warp_id")
                    w(f"{mSFD}[sfd_idx_{oc}] = cutlass.Uint8(b)")
        if use_tma_q:
            w(f"col_g_{oc} = q_col0_{oc} + q_lane_{oc}")
            w(f"if q_row0_{oc} < m_dim and col_g_{oc} < n_dim:")
            with w.block():
                b_pfx = "l_t * ((n_dim + 127) // 128) * ((m_dim + 127) // 128) * 512 + " if is_batched else ""
                w(f"sfd_idx_{oc} = {b_pfx}((col_g_{oc} // 128) * ((m_dim + 127) // 128) + m_cta) * 512 + (col_g_{oc} % 32) * 16 + ((col_g_{oc} % 128) // 32) * 4 + warp_id")
                w(f"{mSFD}[sfd_idx_{oc}] = cutlass.Uint8(b_my_{oc})")
        w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{fmt.elem})")
        w(f"rq_{oc}.store(rf_sc_{oc}.load().to(cutlass.{fmt.elem}))")
        if use_tma_q:
            w(f"sQ_2d_{oc} = cute.coalesce(sQ_{oc}[(None, None, q_stage_idx)], target_profile=(1, 1))")
            w(f"cute.autovec_copy(rq_{oc}, cute.local_tile(sQ_2d_{oc}, (1, 32), (tidx, 0)))")
        elif row_major:
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} + 32 <= n_dim:")
            with w.block():
                off = f"(l_t * m_dim + q_row_{oc}) * n_dim + q_col0_{oc}" if is_batched else f"q_row_{oc} * n_dim + q_col0_{oc}"
                w(f"dst_{oc} = cute.make_tensor({mQ}.iterator + cute.assume({off}, divby={divby}), cute.make_layout(32))")
                w(f"cute.autovec_copy(rq_{oc}, dst_{oc})")
            w("else:")
            with w.block():
                w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
                with w.block():
                    w("for _c in cutlass.range_constexpr(32):")
                    with w.block():
                        w(f"if q_col0_{oc} + _c < n_dim:")
                        with w.block():
                            w(f"{mQ}[(q_row_{oc}, q_col0_{oc} + _c, l_t)] = rq_{oc}[_c]")
        else:
            w(f"if q_row_{oc} < m_dim and q_col0_{oc} < n_dim:")
            with w.block():
                w("for _c in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"if q_col0_{oc} + _c < n_dim:")
                    with w.block():
                        w(f"{mQ}[(q_row_{oc}, q_col0_{oc} + _c, l_t)] = rq_{oc}[_c]")
    else:
        if vec == 16 and not is_row:
            raise EmitError(
                "E-QUANT-VIA",
                f"tcgen05 quantize sink {oc!r}: 4-bit vec=16 column-blocked quantisation is not supported",
                None,
                "declare blocks along the row-major column dimension",
            )
        raise EmitError(
            "E-TARGET",
            f"tcgen05 quantize sink {oc!r}: unsupported orientation/vec (row={is_row}, vec={vec})",
            None,
            "use row-blocked vec=16/32 or column-blocked vec=32 outputs",
        )


def _tcgen05_warp_run_offsets(blk_run: int) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Return ``(w, q, (off0, off1, off2, off3))`` in exact SM120 ``warp_runs(2, blk_run)`` order within a 32-col subtile."""
    out: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for w_i in (0, 1):
        for q_i in (0, 1, 2, 3):
            if blk_run == 16:
                b = 16 * w_i
                offs = (b + 2 * q_i, b + 2 * q_i + 1, b + 8 + 2 * q_i, b + 8 + 2 * q_i + 1)
            else:
                b = 8 * w_i
                offs = (b + 2 * q_i, b + 2 * q_i + 1, b + 16 + 2 * q_i, b + 16 + 2 * q_i + 1)
            out.append((w_i, q_i, offs))
    return out


def _emit_tcgen05_lse_merge_fn(w: W) -> None:
    """Emit module-level ``_tcgen05_lse_merge`` matching SM120 ``BlocksLSEBody.merge`` operation-for-operation."""
    w("@cute.jit")
    w("def _tcgen05_lse_merge(m, s, om, os):")
    with w.block():
        w('"""Merge two online LSE (max, sum) partials, guarding against an empty -inf slot."""')
        w("m_new = cute.arch.fmax(m, om)")
        w('m_sub = cutlass.Float32(cutlass.select_(m_new == cutlass.Float32(float("-inf")), cutlass.Float32(0.0), m_new))')
        w("s_new = s * cute.math.exp(m - m_sub, fastmath=True) + os * cute.math.exp(om - m_sub, fastmath=True)")
        w("return m_new, s_new")
    w("")


def _emit_tcgen05_blockred_init(w: W, b: ReduceOp) -> None:
    """Initialize per-thread scalar accumulators for a block reduction."""
    o = b.out
    if b.reduce_op == "lse":
        w(f"br_{o}_m = NEG_EPI")
        w(f"br_{o}_s = cutlass.Float32(0.0)")
    elif b.reduce_op == "max":
        for w_i in (0, 1):
            for q_i in (0, 1, 2, 3):
                w(f"br_{o}_w{w_i}_q{q_i} = NEG_EPI")
    else:
        for w_i in (0, 1):
            for q_i in (0, 1, 2, 3):
                w(f"br_{o}_w{w_i}_q{q_i} = cutlass.Float32(0.0)")


def _emit_tcgen05_blockred_subtile(
    w: W,
    b: ReduceOp,
    src_rmem: str,
    blk_run: int,
    *,
    sn_expr: str = "sn",
    subs_per_blk: int = 4,
) -> None:
    """Fold one 32-column subtile into per-thread block-reduction accumulators."""
    o = b.out
    rop = b.reduce_op
    w(f"# blockred subtile fold: {rop}({b.source}) -> {o}")
    if rop == "lse":
        # Single-accumulator online LSE per 128-col block (32 MUFU.EX2 on first subtile,
        # 33 MUFU.EX2 on subsequent subtiles, 0 finish merges; 2 live FP32 regs vs 16).
        w(f"lm_{o} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
        w("for _e in cutlass.range_constexpr(16):")
        with w.block():
            w(f"lm_{o}[_e] = cute.arch.fmax({src_rmem}[2 * _e], {src_rmem}[2 * _e + 1])")
        for _n in (8, 4, 2):
            w(f"for _e in cutlass.range_constexpr({_n}):")
            with w.block():
                w(f"lm_{o}[_e] = cute.arch.fmax(lm_{o}[2 * _e], lm_{o}[2 * _e + 1])")
        w(f"vmax_br = cute.arch.fmax(lm_{o}[0], lm_{o}[1])")
        w(f"if cutlass.const_expr(({sn_expr}) % {subs_per_blk} == 0):")
        with w.block():
            w("m_new_br = vmax_br")
            w("m_sub_br = cutlass.Float32(cutlass.select_(m_new_br == NEG_EPI, cutlass.Float32(0.0), m_new_br))")
            for _a in range(4):
                w(f"ls_{_a} = cute.math.exp({src_rmem}[{_a}] - m_sub_br, fastmath=True)")
            for _k in range(1, 8):
                for _a in range(4):
                    w(f"ls_{_a} = ls_{_a} + cute.math.exp({src_rmem}[{4 * _k + _a}] - m_sub_br, fastmath=True)")
            w(f"br_{o}_s = (ls_0 + ls_1) + (ls_2 + ls_3)")
            w(f"br_{o}_m = m_new_br")
        w("else:")
        with w.block():
            w(f"m_new_br = cute.arch.fmax(br_{o}_m, vmax_br)")
            w("m_sub_br = cutlass.Float32(cutlass.select_(m_new_br == NEG_EPI, cutlass.Float32(0.0), m_new_br))")
            w(f"br_{o}_s = br_{o}_s * cute.math.exp(br_{o}_m - m_sub_br, fastmath=True)")
            for _a in range(4):
                w(f"ls_{_a} = cute.math.exp({src_rmem}[{_a}] - m_sub_br, fastmath=True)")
            for _k in range(1, 8):
                for _a in range(4):
                    w(f"ls_{_a} = ls_{_a} + cute.math.exp({src_rmem}[{4 * _k + _a}] - m_sub_br, fastmath=True)")
            w(f"br_{o}_s = br_{o}_s + ((ls_0 + ls_1) + (ls_2 + ls_3))")
            w(f"br_{o}_m = m_new_br")
        return
    for w_i, q_i, offs in _tcgen05_warp_run_offsets(blk_run):
        if rop == "sum":
            acc = f"br_{o}_w{w_i}_q{q_i}"
            for off in offs:
                w(f"{acc} = {acc} + {src_rmem}[{off}]")
        elif rop == "max":
            acc = f"br_{o}_w{w_i}_q{q_i}"
            for off in offs:
                w(f"{acc} = cute.arch.fmax({acc}, {src_rmem}[{off}])")
        elif rop == "rstd":
            acc = f"br_{o}_w{w_i}_q{q_i}"
            w("part_br = cutlass.Float32(0.0)")
            for off in offs:
                w(f"part_br = part_br + {src_rmem}[{off}]")
            w(f"{acc} = {acc} + part_br")
        else:
            raise EmitError("E-TARGET", f"tcgen05 unsupported blockred op {rop!r} on {o}", None, "use sm_120a")


def _emit_tcgen05_blockred_finish(w: W, b: ReduceOp, per: int, blk_idx_expr: str) -> None:
    """Finish butterfly + warp merge and store FP32 result to ``mR_{o}``."""
    o = b.out
    rop = b.reduce_op
    w(f"# blockred finish & store: {rop} -> {o}")
    if rop == "sum":
        w(f"br_{o}_w0 = (br_{o}_w0_q0 + br_{o}_w0_q2) + (br_{o}_w0_q1 + br_{o}_w0_q3)")
        w(f"br_{o}_w1 = (br_{o}_w1_q0 + br_{o}_w1_q2) + (br_{o}_w1_q1 + br_{o}_w1_q3)")
        w(f"br_{o}_res = br_{o}_w0 + br_{o}_w1")
    elif rop == "max":
        w(f"br_{o}_w0 = cute.arch.fmax(cute.arch.fmax(br_{o}_w0_q0, br_{o}_w0_q2), cute.arch.fmax(br_{o}_w0_q1, br_{o}_w0_q3))")
        w(f"br_{o}_w1 = cute.arch.fmax(cute.arch.fmax(br_{o}_w1_q0, br_{o}_w1_q2), cute.arch.fmax(br_{o}_w1_q1, br_{o}_w1_q3))")
        w(f"br_{o}_res = cute.arch.fmax(br_{o}_w0, br_{o}_w1)")
    elif rop == "rstd":
        w(f"br_{o}_w0 = (br_{o}_w0_q0 + br_{o}_w0_q2) + (br_{o}_w0_q1 + br_{o}_w0_q3)")
        w(f"br_{o}_w1 = (br_{o}_w1_q0 + br_{o}_w1_q2) + (br_{o}_w1_q1 + br_{o}_w1_q3)")
        w(f"br_{o}_tot = br_{o}_w0 + br_{o}_w1")
        w(f"br_{o}_res = cute.math.rsqrt(br_{o}_tot * cutlass.Float32(1.0 / {per}) + cutlass.Float32({b.eps!r}), fastmath=True)")
    elif rop == "lse":
        w(f"br_{o}_res = cute.math.log(br_{o}_s, fastmath=True) + br_{o}_m")
    w(f"blk_idx_{o} = {blk_idx_expr}")
    w(f"if row_e < m_dim and blk_idx_{o} < nblk_dim_{o}:")
    with w.block():
        w(f"mR_{o}[(row_e, blk_idx_{o}, l_t)] = br_{o}_res")


def _emit_epi_smem_fields(w: W, ctx: _Tcgen05EpiCtx) -> None:
    """Emit epilogue ``SmemLayout`` struct fields (``sC``, ``sEpiIn``, ``sQ``, ``sQColTmp``, ``sColVec``, ``sColRed``)."""
    if ctx.use_tma_store:
        w("sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, cute.cosize(c_smem_staged.outer)], 128]")
    for en, eg in ctx.tma_epi_tensors:
        w(f"epi_in_mbar_{en}: cute.struct.MemRange[cutlass.Int64, 4]")
        w(f"sEpiIn_{en}: cute.struct.Align[cute.struct.MemRange[cutlass.{eg.vtype.dtype.cutlass}, cute.cosize(r_smem_staged_{en}.outer)], 128]")
    for q, _cgv, _sgv, qfmt in ctx.tma_quant_specs:
        oc = q.out_codes
        w(f"sQ_{oc}: cute.struct.Align[cute.struct.MemRange[cutlass.{qfmt.elem}, cute.cosize(q_smem_staged_{oc}.outer)], 128]")
    if ctx.use_col_smem_bf16:
        w("sQColTmp: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 4096], 128]")
    if ctx.use_expand_pair_tma:
        for en, eg in ctx.epi_paired_inputs:
            w(f"ep_in_mbar_{en}: cute.struct.MemRange[cutlass.Int64, 4]")
            w(f"sEpIn_{en}: cute.struct.Align[cute.struct.MemRange[cutlass.{eg.vtype.dtype.cutlass}, cute.cosize(ep_in_smem_staged_{en}.outer)], 128]")
        for ps in ctx.pair_stores:
            pdt = ctx.g.values[ps.dest].vtype.dtype.cutlass
            w(f"sEpOut_{ps.dest}: cute.struct.Align[cute.struct.MemRange[cutlass.{pdt}, cute.cosize(ep_out_smem_staged_{ps.dest}.outer)], 128]")
    if ctx.use_compact_pair_tma:
        for ps in ctx.pair_stores:
            pdt = ctx.g.values[ps.dest].vtype.dtype.cutlass
            w(f"sCp_{ps.dest}: cute.struct.Align[cute.struct.MemRange[cutlass.{pdt}, cute.cosize(cp_smem_staged_{ps.dest}.outer)], 128]")
        for cq, _cgv, _sgv, qfmt in ctx.compact_quant_specs:
            oc = cq.out_codes
            w(f"sCq_{oc}: cute.struct.Align[cute.struct.MemRange[cutlass.{qfmt.elem}, cute.cosize(cq_smem_staged_{oc}.outer)], 128]")
    for en, _eg in ctx.epi_1d_col_smem_tensors:
        w(f"sColVec_{en}: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, CTA_TILE_MNK[1]], 16]")
    for cb in ctx.bcolsum_ops:
        w(f"sColRed_{cb.out}: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 128], 16]")


def _emit_epi_smem_tensors(w: W, ctx: _Tcgen05EpiCtx) -> None:
    """Emit epilogue shared-memory tensor bindings from ``storage``."""
    if ctx.use_tma_store:
        w("sC = storage.sC.get_tensor(c_smem_staged.outer, swizzle=c_smem_staged.inner)")
    for en, _eg in ctx.tma_epi_tensors:
        w(f"sEpiIn_{en} = storage.sEpiIn_{en}.get_tensor(r_smem_staged_{en}.outer, swizzle=r_smem_staged_{en}.inner)")
    for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
        oc = q.out_codes
        w(f"sQ_{oc} = storage.sQ_{oc}.get_tensor(q_smem_staged_{oc}.outer, swizzle=q_smem_staged_{oc}.inner)")
    if ctx.use_col_smem_bf16:
        w("sQColTmp = storage.sQColTmp.get_tensor(cute.make_layout((128, 32), stride=(32, 1)))")
        w("sQColTmp_u32 = cute.recast_tensor(sQColTmp, cutlass.Uint32)")
    if ctx.use_expand_pair_tma:
        for en, _eg in ctx.epi_paired_inputs:
            w(f"sEpIn_{en} = storage.sEpIn_{en}.get_tensor(ep_in_smem_staged_{en}.outer, swizzle=ep_in_smem_staged_{en}.inner)")
        for ps in ctx.pair_stores:
            w(f"sEpOut_{ps.dest} = storage.sEpOut_{ps.dest}.get_tensor(ep_out_smem_staged_{ps.dest}.outer, swizzle=ep_out_smem_staged_{ps.dest}.inner)")
    if ctx.use_compact_pair_tma:
        for ps in ctx.pair_stores:
            w(f"sCp_{ps.dest} = storage.sCp_{ps.dest}.get_tensor(cp_smem_staged_{ps.dest}.outer, swizzle=cp_smem_staged_{ps.dest}.inner)")
        for cq, _cgv, _sgv, _qfmt in ctx.compact_quant_specs:
            oc = cq.out_codes
            w(f"sCq_{oc} = storage.sCq_{oc}.get_tensor(cq_smem_staged_{oc}.outer, swizzle=cq_smem_staged_{oc}.inner)")
    for en, _eg in ctx.epi_1d_col_smem_tensors:
        w(f"sColVec_{en} = storage.sColVec_{en}.get_tensor(cute.make_layout(CTA_TILE_MNK[1]))")
    for cb in ctx.bcolsum_ops:
        w(f"sColRed_{cb.out} = storage.sColRed_{cb.out}.get_tensor(cute.make_layout((4, 32), stride=(32, 1)))")


def _emit_bcolsum_reduce_scatter_from_16(w: W, cb: ReduceOp) -> None:
    """Emit remaining 15 butterfly shuffles (8->4->2->1) from pre-folded 16-elem ``rC16_{cb.out}``."""
    w("for _k in cutlass.range_constexpr(8):")
    with w.block():
        w(f"v_lo = rC16_{cb.out}[_k]")
        w(f"v_hi = rC16_{cb.out}[_k + 8]")
        w(f"s_8 = cutlass.select_((lane_cb_{cb.out} & 8) == 0, v_hi, v_lo)")
        w(f"k_8 = cutlass.select_((lane_cb_{cb.out} & 8) == 0, v_lo, v_hi)")
        w(f"rC16_{cb.out}[_k] = k_8 + cute.arch.shuffle_sync_bfly(s_8, offset=8)")
    w("for _k in cutlass.range_constexpr(4):")
    with w.block():
        w(f"v_lo = rC16_{cb.out}[_k]")
        w(f"v_hi = rC16_{cb.out}[_k + 4]")
        w(f"s_4 = cutlass.select_((lane_cb_{cb.out} & 4) == 0, v_hi, v_lo)")
        w(f"k_4 = cutlass.select_((lane_cb_{cb.out} & 4) == 0, v_lo, v_hi)")
        w(f"rC16_{cb.out}[_k] = k_4 + cute.arch.shuffle_sync_bfly(s_4, offset=4)")
    w("for _k in cutlass.range_constexpr(2):")
    with w.block():
        w(f"v_lo = rC16_{cb.out}[_k]")
        w(f"v_hi = rC16_{cb.out}[_k + 2]")
        w(f"s_2 = cutlass.select_((lane_cb_{cb.out} & 2) == 0, v_hi, v_lo)")
        w(f"k_2 = cutlass.select_((lane_cb_{cb.out} & 2) == 0, v_lo, v_hi)")
        w(f"rC16_{cb.out}[_k] = k_2 + cute.arch.shuffle_sync_bfly(s_2, offset=2)")
    w(f"s_1 = cutlass.select_((lane_cb_{cb.out} & 1) == 0, rC16_{cb.out}[1], rC16_{cb.out}[0])")
    w(f"k_1 = cutlass.select_((lane_cb_{cb.out} & 1) == 0, rC16_{cb.out}[0], rC16_{cb.out}[1])")
    w(f"vc_{cb.out} = k_1 + cute.arch.shuffle_sync_bfly(s_1, offset=1)")
    w(f"sColRed_{cb.out}[(warp_id, lane_cb_{cb.out})] = vc_{cb.out}")


def _emit_bcolsum_reduce_scatter(w: W, cb: ReduceOp, y_src_var: str) -> None:
    """Emit 31-shuffle in-place butterfly reduce-scatter (16->8->4->2->1) into ``sColRed``."""
    w(f"rCsum_{cb.out} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
    w(f"rCsum_{cb.out}.store({y_src_var}.to(cutlass.Float32))")
    w(f"lane_cb_{cb.out} = tidx % 32")
    w(f"in_m_cb_{cb.out} = row_e < m_dim")
    w(f"rC16_{cb.out} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
    w("for _k in cutlass.range_constexpr(16):")
    with w.block():
        w(f"v_lo = cutlass.select_(in_m_cb_{cb.out}, rCsum_{cb.out}[_k], cutlass.Float32(0.0))")
        w(f"v_hi = cutlass.select_(in_m_cb_{cb.out}, rCsum_{cb.out}[_k + 16], cutlass.Float32(0.0))")
        w(f"s_16 = cutlass.select_((lane_cb_{cb.out} & 16) == 0, v_hi, v_lo)")
        w(f"k_16 = cutlass.select_((lane_cb_{cb.out} & 16) == 0, v_lo, v_hi)")
        w(f"rC16_{cb.out}[_k] = k_16 + cute.arch.shuffle_sync_bfly(s_16, offset=16)")
    _emit_bcolsum_reduce_scatter_from_16(w, cb)


def _emit_bcolsum_write(w: W, ctx: _Tcgen05EpiCtx, cb: ReduceOp, sn_expr: str, writer_warp: int) -> None:
    """Emit warp-level ``sColRed`` sum & global store for a block column-sum sink."""
    w(f"if warp_id == {writer_warp}:")
    with w.block():
        w("if m_cta * CTA_TILE_MNK[0] < m_dim:")
        with w.block():
            w(f"col_base_{cb.out} = n_t * CTA_TILE_MNK[1] + ({sn_expr}) * 32")
            w(f"stride_m_{cb.out} = mCR_{cb.out}.stride[0]")
            if ctx.g.batch:
                w(f"stride_l_{cb.out} = mCR_{cb.out}.stride[2]")
                w(f"if col_base_{cb.out} + 32 <= n_dim and (stride_m_{cb.out} & 3) == 0 and (stride_l_{cb.out} & 3) == 0:")
            else:
                w(f"if col_base_{cb.out} + 32 <= n_dim and (stride_m_{cb.out} & 3) == 0:")
            with w.block():
                w(f"if lane_cb_{cb.out} < 8:")
                with w.block():
                    for _wi in range(4):
                        w(f"rCw{_wi}_{cb.out} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                        w(f"cute.autovec_copy(cute.local_tile(sColRed_{cb.out}[({_wi}, None)], (4,), (lane_cb_{cb.out},)), rCw{_wi}_{cb.out})")
                    w(f"rCs4_{cb.out} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                    w(f"rCs4_{cb.out}.store((rCw0_{cb.out}.load() + rCw1_{cb.out}.load()) + (rCw2_{cb.out}.load() + rCw3_{cb.out}.load()))")
                    off_expr = (
                        f"m_cta * stride_m_{cb.out} + col_base_{cb.out} + lane_cb_{cb.out} * 4 + l_t * stride_l_{cb.out}"
                        if ctx.g.batch else
                        f"m_cta * stride_m_{cb.out} + col_base_{cb.out} + lane_cb_{cb.out} * 4"
                    )
                    w(f"dst_cs4_{cb.out} = cute.make_tensor(mCR_{cb.out}.iterator + cute.assume({off_expr}, divby=4), cute.make_layout(4))")
                    w(f"cute.autovec_copy(rCs4_{cb.out}, dst_cs4_{cb.out})")
            w("else:")
            with w.block():
                w(f"col_out_{cb.out} = col_base_{cb.out} + lane_cb_{cb.out}")
                w(f"if col_out_{cb.out} < n_dim:")
                with w.block():
                    w(f"cs_tot = (sColRed_{cb.out}[(0, lane_cb_{cb.out})] + sColRed_{cb.out}[(1, lane_cb_{cb.out})]) + (sColRed_{cb.out}[(2, lane_cb_{cb.out})] + sColRed_{cb.out}[(3, lane_cb_{cb.out})])")
                    w(f"mCR_{cb.out}[(m_cta, col_out_{cb.out}, l_t)] = cs_tot")


def _emit_epi_2d_load(
    w: W,
    ctx: _Tcgen05EpiCtx,
    en: str,
    eg: GraphValue,
    sn_expr: str,
    *,
    keep_narrow: bool = False,
    defer_release: bool = False,
) -> None:
    """Emit TMA or scalar 2D epilogue input load into ``rEpi_{en}`` (and ``v_{en}`` unless ``keep_narrow``)."""
    w(f"rEpi_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.{eg.vtype.dtype.cutlass})")
    if en in ctx.tma_epi_names:
        w(f"cute.arch.mbarrier_wait(epi_in_full_ptr_{en} + epi_in_cons_{en}.index, epi_in_cons_{en}.phase)")
        w(f"cute.autovec_copy(tTR_sEpiIn_{en}[(None, None, None, epi_in_cons_{en}.index)], rEpi_{en})")
        if not defer_release:
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_proxy('async.shared', space='cta')")
                w("cute.arch.sync_warp()")
            w(f"cute.arch.mbarrier_arrive(epi_in_empty_ptr_{en} + epi_in_cons_{en}.index)")
            w(f"epi_in_cons_{en}.advance()")
    else:
        w(f"tTR_gSub_{en} = tTR_gEpi_all_{en}[(None, None, None, sm, {sn_expr}, m_cta, n_t, l_t)]")
        w(f"tTR_cSub = tTR_cMN_all[(None, None, None, sm, {sn_expr}, m_cta, n_t)]")
        w(f"for _i in cutlass.range_constexpr(cute.size(rEpi_{en})):")
        with w.block():
            if ctx.partial_tiles:
                w(f"rEpi_{en}[_i] = cutlass.{eg.vtype.dtype.cutlass}(0)")
                w("if cute.elem_less(tTR_cSub[_i], (m_dim, n_dim)):")
                with w.block():
                    w(f"rEpi_{en}[_i] = tTR_gSub_{en}[_i]")
            else:
                w(f"rEpi_{en}[_i] = tTR_gSub_{en}[_i] if cute.elem_less(tTR_cSub[_i], (m_dim, n_dim)) else cutlass.{eg.vtype.dtype.cutlass}(0)")
    if not keep_narrow:
        w(f"v_{en} = rEpi_{en}.load().to(cutlass.Float32)")


def _emit_epi_1d_row_load(w: W, en: str, eg: GraphValue) -> None:
    """Broadcast a 1D row vector scalar ``row_val_{en}`` across the 32-element subtile fragment."""
    w(f"rEpi_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.{eg.vtype.dtype.cutlass})")
    w("for _i in cutlass.range_constexpr(32):")
    with w.block():
        w(f"rEpi_{en}[_i] = row_val_{en}")
    w(f"v_{en} = rEpi_{en}.load()")


def _emit_epi_1d_col_direct_load(w: W, en: str, eg: GraphValue) -> None:
    """Load a 32-element slice of a 1D column epilogue vector directly from global memory."""
    dt_c = eg.vtype.dtype.cutlass
    w(f"rEpi_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.{dt_c})")
    w(f"if col0_e + 32 <= ext_{en}:")
    with w.block():
        w("for _i in cutlass.range_constexpr(32):")
        with w.block():
            w(f"rEpi_{en}[_i] = {en}[(col0_e + _i, l_t)]")
    w("else:")
    with w.block():
        w("for _i in cutlass.range_constexpr(32):")
        with w.block():
            w(f"rEpi_{en}[_i] = cutlass.{dt_c}(0)")
            w(f"if col0_e + _i < ext_{en}:")
            with w.block():
                w(f"rEpi_{en}[_i] = {en}[(col0_e + _i, l_t)]")
    w(f"v_{en} = rEpi_{en}.load()")


def _emit_epi_1d_col_smem_load(w: W, en: str, sn_expr: str) -> None:
    """Load a 32-element slice of a 1D column epilogue vector from ``sColVec_{en}``."""
    w(f"rEpi_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
    w("for _ci in cutlass.range_constexpr(32):")
    with w.block():
        w(f"rEpi_{en}[_ci] = sColVec_{en}[({sn_expr}) * 32 + _ci]")
    w(f"v_{en} = rEpi_{en}.load()")


def _emit_chunk8_args(w: W, ctx: _Tcgen05EpiCtx, el: EpiL, ck_var: str, sn_expr: str) -> list[str]:
    """Emit 8-element streaming chunk loads and return the argument list for ``el.fn``."""
    w("rAcc_ck = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
    w("for _j in cutlass.range_constexpr(8):")
    with w.block():
        w(f"rAcc_ck[_j] = tTR_rAcc[{ck_var} * 8 + _j]")
    c_args = ["rAcc_ck.load()"]
    for en, eg in el.inputs:
        if any(en == x for x, _ in ctx.epi_2d_tensors):
            w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{eg.vtype.dtype.cutlass})")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w(f"rIn_ck_{en}[_j] = rEpi_{en}[{ck_var} * 8 + _j]")
            c_args.append(f"rIn_ck_{en}.load()")
        elif any(en == x for x, _ in ctx.epi_1d_row_tensors):
            w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{eg.vtype.dtype.cutlass})")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w(f"rIn_ck_{en}[_j] = row_val_{en}")
            c_args.append(f"rIn_ck_{en}.load()")
        elif any(en == x for x, _ in ctx.epi_1d_col_smem_tensors):
            w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w(f"rIn_ck_{en}[_j] = sColVec_{en}[({sn_expr}) * 32 + {ck_var} * 8 + _j]")
            c_args.append(f"rIn_ck_{en}.load()")
        else:
            w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{eg.vtype.dtype.cutlass})")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w(f"rIn_ck_{en}[_j] = rEpi_{en}[{ck_var} * 8 + _j]")
            c_args.append(f"rIn_ck_{en}.load()")
    c_args.extend([
        ctx.dscalar_vars.get(sn, f"s_dv_{sn}") if sn in ctx.dscalar_names else ctx.host_scalar_vars.get(sn, f"s_sc_{sn}")
        for sn in ctx.slot_names if sn in el.scalars
    ])
    return c_args


def _use_pack_sfd32(ctx: _Tcgen05EpiCtx, q: QuantiseOp, cgv: GraphValue, sgv: GraphValue, qfmt: QFmt) -> bool:
    is_row = (sgv.along == cgv.vtype.shape[1])
    is_tma_q = q.out_codes in ctx.tma_quant_names
    return bool(
        is_row
        and qfmt.vec == 32
        and (ctx.cta_n % 128 == 0)
        and ((not is_tma_q) or ctx.use_tma_store)
    )


