# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Dual-orientation MXFP8 (E4M3 + E8M0 ``rceil_cvt_nan``) producers.

Two emitters share the exact 128-thread ``32 x 128`` ``DualTile`` schedule (8 KiB BF16 smem transpose
+ 2 KiB FP32 warp-max smem, zero global workspace, zero atomics, zero reference):
  - ``emit_map_dual``: single 2-D matrix ``{"qr": MX8.along(K)(x), "qc": MX8.along(M)(x)}`` with dynamic
    ``(M, K)`` and strided source rows (``stride(0) % 8 == 0``).
  - ``emit_batched_dual_quantize``: flat multi-region arenas ``(x, qr, qc, sf)`` driven by O(1) per-tile
    ``tile_map[bid]`` + 8-int region descriptor ``meta[8*ri + 0..7]`` (``off, rows, cols, sr0, sc0,
    col_kmajor, tile_start, col_tiles``), supporting mixed ``col_kmajor=0/1`` regions in one launch."""

from __future__ import annotations

from ... import expr as _expr
from ...base import dt
from .common import (
    _args,
    _check_unhandled_aux_2d,
    _graph_stores,
    _is_row_broadcast_2d,
    _leaf_names,
    _params,
    _row_read_expr,
    _size_hints_map,
)
from .registry import FamilySpec, register
from ...lfam.dual_quantize import BATCHED_DUAL_QUANTIZE_DECL


def _ptx_bf16x4_scalar(fmt: str) -> str:
    return (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs2; .reg .b16 h0, h1; "
        "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
        "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
        "mov.b64 rs2, {{$r2}, {$r2}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs2; mul.rn.f32x2 p1, p1, rs2; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def _ptx_bf16x4_vec(fmt: str) -> str:
    return (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs01, rs23; .reg .b16 h0, h1; "
        "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
        "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
        "mov.b64 rs01, {{$r2}, {$r3}}; mov.b64 rs23, {{$r4}, {$r5}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs01; mul.rn.f32x2 p1, p1, rs23; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def _ptx_f16x4_scalar(fmt: str) -> str:
    return (
        "{ .reg .f32 f0, f1, f2, f3; .reg .b64 p0, p1, rs2; .reg .b16 a0, a1, a2, a3, h0, h1; "
        "mov.b32 {a0, a1}, {$r0}; mov.b32 {a2, a3}, {$r1}; "
        "cvt.f32.f16 f0, a0; cvt.f32.f16 f1, a1; "
        "cvt.f32.f16 f2, a2; cvt.f32.f16 f3, a3; "
        "mov.b64 rs2, {{$r2}, {$r2}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs2; mul.rn.f32x2 p1, p1, rs2; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def _ptx_f16x4_vec(fmt: str) -> str:
    return (
        "{ .reg .f32 f0, f1, f2, f3; .reg .b64 p0, p1, rs01, rs23; .reg .b16 a0, a1, a2, a3, h0, h1; "
        "mov.b32 {a0, a1}, {$r0}; mov.b32 {a2, a3}, {$r1}; "
        "cvt.f32.f16 f0, a0; cvt.f32.f16 f1, a1; "
        "cvt.f32.f16 f2, a2; cvt.f32.f16 f3, a3; "
        "mov.b64 rs01, {{$r2}, {$r3}}; mov.b64 rs23, {{$r4}, {$r5}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs01; mul.rn.f32x2 p1, p1, rs23; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


_PTX_F16X2_LO_TO_F32 = "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; }"
_PTX_F16X2_HI_TO_F32 = "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h1; }"


def _lowp_lo_f32(var: str, *, is_f16: bool) -> str:
    if is_f16:
        return f"cute.arch.inline_ptx({_PTX_F16X2_LO_TO_F32!r}, write_only_types=[cutlass.Float32], read_only_args=[{var}])"
    return f"({var} << cutlass.Uint32(16)).bitcast(cutlass.Float32)"


def _lowp_hi_f32(var: str, *, is_f16: bool) -> str:
    if is_f16:
        return f"cute.arch.inline_ptx({_PTX_F16X2_HI_TO_F32!r}, write_only_types=[cutlass.Float32], read_only_args=[{var}])"
    return f"({var} & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)"


def _emit_rescale_stmt(w, b_var: str, sc_var: str, *, is_e5m2: bool):
    if is_e5m2:
        w(f"{sc_var}_u8 = cutlass.Uint8((cutlass.Uint32(254) - {b_var}) & cutlass.Uint32(0xFF))")
        w(f"{sc_var}_e8 = cute.make_rmem_tensor((1,), cutlass.Uint8)")
        w(f"{sc_var}_e8[0] = {sc_var}_u8")
        w(f"{sc_var} = cute.arch.fmin(cute.recast_tensor({sc_var}_e8, cutlass.Float8E8M0FNU)[0].to(cutlass.Float32), cutlass.Float32(3.4028234663852886e+38))")
    else:
        w(f"{sc_var} = cutlass.select_({b_var} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - {b_var}) << 23).bitcast(cutlass.Float32)")


def _emit_prmt_4x4(w, q_prefix: str, q_base: int, c_prefix: str, suffix: str):
    """Transpose 4x4 packed FP8 bytes (4 Uint32 rows -> 4 Uint32 cols) via PTX prmt.b32."""
    w(f"_t0_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x5140;', write_only_types=[cutlass.Uint32], read_only_args=[{q_prefix}[{q_base}], {q_prefix}[{q_base + 1}]])")
    w(f"_t1_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x5140;', write_only_types=[cutlass.Uint32], read_only_args=[{q_prefix}[{q_base + 2}], {q_prefix}[{q_base + 3}]])")
    w(f"{c_prefix}0_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x5410;', write_only_types=[cutlass.Uint32], read_only_args=[_t0_{suffix}, _t1_{suffix}])")
    w(f"{c_prefix}1_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x7632;', write_only_types=[cutlass.Uint32], read_only_args=[_t0_{suffix}, _t1_{suffix}])")
    w(f"_t2_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x7362;', write_only_types=[cutlass.Uint32], read_only_args=[{q_prefix}[{q_base}], {q_prefix}[{q_base + 1}]])")
    w(f"_t3_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x7362;', write_only_types=[cutlass.Uint32], read_only_args=[{q_prefix}[{q_base + 2}], {q_prefix}[{q_base + 3}]])")
    w(f"{c_prefix}2_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x5410;', write_only_types=[cutlass.Uint32], read_only_args=[_t2_{suffix}, _t3_{suffix}])")
    w(f"{c_prefix}3_{suffix} = cute.arch.inline_ptx('prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, 0x7632;', write_only_types=[cutlass.Uint32], read_only_args=[_t2_{suffix}, _t3_{suffix}])")


def _emit_col_phase(
    w,
    *,
    qc_r: str,
    qc_k: str | None,
    sc_name: str,
    rcp_name: str,
    q_ct: str,
    is_e5m2: bool,
    is_f16: bool = False,
    cs_name: str | None = None,
    ssum_name: str = "sSum",
):
    """Emit the vectorized 4-contiguous-cols-per-lane column quantization phase (0 bank conflicts, STG.128)."""
    fmt = "e5m2" if is_e5m2 else "e4m3"
    in_ct = "cutlass.Float16" if is_f16 else "cutlass.BFloat16"
    in_x2 = "f16x2" if is_f16 else "bf16x2"
    max_ptx = f"max.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};" if is_e5m2 else f"max.NaN.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};"
    zmax_ptx = f"{{ .reg .b32 z; mov.b32 z, 0; max.{in_x2} {{$w0}}, z, {{$r0}}; }}"
    ptx_vec = _ptx_f16x4_vec(fmt) if is_f16 else _ptx_bf16x4_vec(fmt)

    w("yc_u = cute.make_rmem_tensor((16,), cutlass.Uint32)")
    w("am01 = cutlass.Uint32(0)")
    w("am23 = cutlass.Uint32(0)")
    if cs_name is not None:
        w("cs0 = cutlass.Float32(0.0)")
        w("cs1 = cutlass.Float32(0.0)")
        w("cs2 = cutlass.Float32(0.0)")
        w("cs3 = cutlass.Float32(0.0)")
    w("c_base = c0 + lane * cutlass.Int32(4)")
    w("c4_sw = lane ^ ((lane >> 2) & 4)")
    w("if c_base < cols:")
    with w.block():
        w("for k in cutlass.range_constexpr(8):")
        with w.block():
            w(f"rb4 = cute.make_rmem_tensor((4,), {in_ct})")
            w("cute.autovec_copy(cute.zipped_divide(sX[warp * 8 + k, None], (4,))[None, c4_sw], rb4)")
            w("ru4 = cute.recast_tensor(rb4, cutlass.Uint32)")
            w("v0 = ru4[0]")
            w("v1 = ru4[1]")
            w("yc_u[k * 2] = v0")
            w("yc_u[k * 2 + 1] = v1")
            if cs_name is not None:
                w(f"cs0 = cs0 + {_lowp_lo_f32('v0', is_f16=is_f16)}")
                w(f"cs1 = cs1 + {_lowp_hi_f32('v0', is_f16=is_f16)}")
                w(f"cs2 = cs2 + {_lowp_lo_f32('v1', is_f16=is_f16)}")
                w(f"cs3 = cs3 + {_lowp_hi_f32('v1', is_f16=is_f16)}")
            w("a0 = v0 & cutlass.Uint32(0x7FFF7FFF)")
            w("a1 = v1 & cutlass.Uint32(0x7FFF7FFF)")
            w("if k == 0:")
            with w.block():
                if is_e5m2:
                    w(f"am01 = cute.arch.inline_ptx({zmax_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[a0])")
                    w(f"am23 = cute.arch.inline_ptx({zmax_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[a1])")
                else:
                    w("am01 = a0")
                    w("am23 = a1")
            w("else:")
            with w.block():
                w(f"am01 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am01, a0])")
                w(f"am23 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am23, a1])")
    w("smax_v = cute.make_rmem_tensor((2,), cutlass.Uint32)")
    w("smax_v[0] = am01")
    w("smax_v[1] = am23")
    w(f"cute.autovec_copy(cute.recast_tensor(smax_v, {in_ct}), cute.zipped_divide(sMax[warp, None], (4,))[None, lane])")
    if cs_name is not None:
        w("cs_v = cute.make_rmem_tensor((4,), cutlass.Float32)")
        w("cs_v[0] = cs0")
        w("cs_v[1] = cs1")
        w("cs_v[2] = cs2")
        w("cs_v[3] = cs3")
        w(f"cute.autovec_copy(cs_v, cute.zipped_divide({ssum_name}[warp, None], (4,))[None, lane])")
    w("cute.arch.sync_threads()")
    w(f"am_r = cute.make_rmem_tensor((4,), {in_ct})")
    w("cute.autovec_copy(cute.zipped_divide(sMax[0, None], (4,))[None, lane], am_r)")
    w("am_u = cute.recast_tensor(am_r, cutlass.Uint32)")
    w("am01 = am_u[0]")
    w("am23 = am_u[1]")
    w("for wi in cutlass.range_constexpr(1, 4):")
    with w.block():
        w("cute.autovec_copy(cute.zipped_divide(sMax[wi, None], (4,))[None, lane], am_r)")
        w(f"am01 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am01, am_u[0]])")
        w(f"am23 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am23, am_u[1]])")
    w("col_rk = ((rows >> 5) + cutlass.Int32(3)) >> 2")
    w(f"sQ = cute.make_tensor(cute.recast_ptr(sX.iterator, dtype={q_ct}), cute.make_layout((32, 128), stride=(144, 1)))")
    w("sQu = cute.make_tensor(cute.recast_ptr(sX.iterator, dtype=cutlass.Uint32), cute.make_layout((32, 32), stride=(36, 1)))")
    w("if c_base < cols:")
    with w.block():
        w(f"s0 = {_lowp_lo_f32('am01', is_f16=is_f16)} * {rcp_name}")
        w(f"s1 = {_lowp_hi_f32('am01', is_f16=is_f16)} * {rcp_name}")
        w("bp01 = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Uint16], read_only_args=[s1, s0])")
        w("b0 = cutlass.Uint32(bp01) & cutlass.Uint32(0xFF)")
        w("b1 = cutlass.Uint32(bp01) >> cutlass.Uint32(8)")
        w(f"s2 = {_lowp_lo_f32('am23', is_f16=is_f16)} * {rcp_name}")
        w(f"s3 = {_lowp_hi_f32('am23', is_f16=is_f16)} * {rcp_name}")
        w("bp23 = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Uint16], read_only_args=[s3, s2])")
        w("b2 = cutlass.Uint32(bp23) & cutlass.Uint32(0xFF)")
        w("b3 = cutlass.Uint32(bp23) >> cutlass.Uint32(8)")
        _emit_rescale_stmt(w, "b0", "sc0", is_e5m2=is_e5m2)
        _emit_rescale_stmt(w, "b1", "sc1", is_e5m2=is_e5m2)
        _emit_rescale_stmt(w, "b2", "sc2", is_e5m2=is_e5m2)
        _emit_rescale_stmt(w, "b3", "sc3", is_e5m2=is_e5m2)
        w("if warp == 0:")
        with w.block():
            w("sc_off0 = _sf_off(c_base, r0 >> 5, col_rk)")
            w(f"{sc_name}[sc_off0] = b0.to(cutlass.Uint8)")
            w(f"{sc_name}[sc_off0 + cutlass.Int32(16)] = b1.to(cutlass.Uint8)")
            w(f"{sc_name}[sc_off0 + cutlass.Int32(32)] = b2.to(cutlass.Uint8)")
            w(f"{sc_name}[sc_off0 + cutlass.Int32(48)] = b3.to(cutlass.Uint8)")
            if cs_name is not None:
                w("cs_acc = cute.make_rmem_tensor((4,), cutlass.Float32)")
                w(f"cute.autovec_copy(cute.zipped_divide({ssum_name}[0, None], (4,))[None, lane], cs_acc)")
                w("cs_tmp = cute.make_rmem_tensor((4,), cutlass.Float32)")
                w("for wi in cutlass.range_constexpr(1, 4):")
                with w.block():
                    w(f"cute.autovec_copy(cute.zipped_divide({ssum_name}[wi, None], (4,))[None, lane], cs_tmp)")
                    w("for ci in cutlass.range_constexpr(4):")
                    with w.block():
                        w("cs_acc[ci] = cs_acc[ci] + cs_tmp[ci]")
                w(f"cute.autovec_copy(cs_acc, cute.zipped_divide({cs_name}[r0 >> 5, None], (4,))[None, (c0 >> 2) + lane])")
        if qc_k is not None:
            w("if col_kmajor != cutlass.Int32(0):")
            with w.block():
                w("qk = cute.make_rmem_tensor((8,), cutlass.Uint32)")
                w("for k in cutlass.range_constexpr(8):")
                with w.block():
                    w(f"qk[k] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], read_only_args=[yc_u[k * 2], yc_u[k * 2 + 1], sc0, sc1, sc2, sc3])")
                _emit_prmt_4x4(w, "qk", 0, "ck", "lo")
                _emit_prmt_4x4(w, "qk", 4, "ck", "hi")
                for d in range(4):
                    w(f"qc8_{d} = cute.make_rmem_tensor((2,), cutlass.Uint32)")
                    w(f"qc8_{d}[0] = ck{d}_lo")
                    w(f"qc8_{d}[1] = ck{d}_hi")
                    w(f"gC_{d} = cute.zipped_divide({qc_k}[None, c_base + cutlass.Int32({d})], (8,))")
                    w(f"cute.autovec_copy(cute.recast_tensor(qc8_{d}, {q_ct}), gC_{d}[None, (r0 >> 3) + warp])")
            w("else:")
            with w.block():
                w("for k in cutlass.range_constexpr(8):")
                with w.block():
                    w(f"sQu[warp * 8 + k, lane] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], read_only_args=[yc_u[k * 2], yc_u[k * 2 + 1], sc0, sc1, sc2, sc3])")
        else:
            w("for k in cutlass.range_constexpr(8):")
            with w.block():
                w(f"sQu[warp * 8 + k, lane] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], read_only_args=[yc_u[k * 2], yc_u[k * 2 + 1], sc0, sc1, sc2, sc3])")
    if qc_k is not None:
        w("if col_kmajor == cutlass.Int32(0):")
        out_ctx = w.block()
    else:
        from .common import _Same
        out_ctx = _Same()
    with out_ctx:
        w("cute.arch.sync_warp()")
        w("c16 = lane & 7")
        w("r_sub = lane >> 3")
        w("if c0 + c16 * cutlass.Int32(16) < cols:")
        with w.block():
            w("for rp in cutlass.range_constexpr(2):")
            with w.block():
                w("rl = warp * 8 + rp * 4 + r_sub")
                w(f"q_out = cute.make_rmem_tensor((16,), {q_ct})")
                w("cute.autovec_copy(cute.zipped_divide(sQ[rl, None], (16,))[None, c16], q_out)")
                w(f"cute.autovec_copy(q_out, cute.zipped_divide({qc_r}[r0 + rl, None], (16,))[None, (c0 >> 4) + c16])")


def _emit_scale_offset_helper(w):
    w("@cute.jit")
    w("def _sf_off(mn, k, rk):")
    with w.block():
        w("return ((mn // cutlass.Int32(128)) * rk + k // cutlass.Int32(4)) * cutlass.Int32(512) + (mn % cutlass.Int32(32)) * cutlass.Int32(16) + ((mn // cutlass.Int32(32)) % cutlass.Int32(4)) * cutlass.Int32(4) + (k % cutlass.Int32(4))")
    w("")


def _emit_dual_tile_helper(w, *, dynamic_kmajor: bool, is_e5m2: bool = False, is_f16: bool = False, has_colsum: bool = False):
    """Emit ``@cute.jit def _dual_tile(...)`` implementing the exact 128-thread 32x128 DualTile schedule."""
    rcp_nm = "RCP57344" if is_e5m2 else "RCP448"
    q_ct = "cutlass.Float8E5M2" if is_e5m2 else "cutlass.Float8E4M3FN"
    in_ct = "cutlass.Float16" if is_f16 else "cutlass.BFloat16"
    in_x2 = "f16x2" if is_f16 else "bf16x2"
    nan_s = "False" if is_e5m2 else "True"
    fmt = "e5m2" if is_e5m2 else "e4m3"
    max_ptx = f"max.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};" if is_e5m2 else f"max.NaN.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};"
    zmax_ptx = f"{{ .reg .b32 z; mov.b32 z, 0; max.{in_x2} {{$w0}}, z, {{$r0}}; }}"
    ptx_scalar = _ptx_f16x4_scalar(fmt) if is_f16 else _ptx_bf16x4_scalar(fmt)

    _emit_scale_offset_helper(w)
    w("@cute.jit")
    if dynamic_kmajor:
        w("def _dual_tile(mX, mRow, mCol_k, mCol_r, mSR, mSC, sX, sMax, rows, cols, col_tiles, col_kmajor, idx):")
    elif has_colsum:
        w("def _dual_tile(mX, mRow, mCol, mSR, mSC, mCS, sX, sMax, sSum, rows, cols, col_tiles, idx):")
    else:
        w("def _dual_tile(mX, mRow, mCol, mSR, mSC, sX, sMax, rows, cols, col_tiles, idx):")
    with w.block():
        w("tidx, _, _ = cute.arch.thread_idx()")
        w("warp = tidx >> 5")
        w("lane = tidx & 31")
        w("r0 = (idx // col_tiles) * cutlass.Int32(32)")
        w("c0 = (idx % col_tiles) * cutlass.Int32(128)")
        w("row = r0 + (tidx >> 2)")
        w("chunk = tidx & 3")
        w("col = c0 + chunk * cutlass.Int32(32)")
        w("row_rk = ((cols >> 5) + cutlass.Int32(3)) >> 2")
        w("b_r = cutlass.Uint32(0)")
        w("if col < cols:")
        with w.block():
            w("gX = cute.zipped_divide(mX[row, None], (8,))")
            w("gR = cute.zipped_divide(mRow[row, None], (16,))")
            w("gS = cute.zipped_divide(sX[tidx >> 2, None], (8,))")
            w("y_u = cute.make_rmem_tensor((16,), cutlass.Uint32)")
            w("am_p = cutlass.Uint32(0)")
            w("for j in cutlass.range_constexpr(4):")
            with w.block():
                w(f"rx = cute.make_rmem_tensor((8,), {in_ct})")
                w("cute.autovec_copy(gX[None, (col >> 3) + j], rx)")
                w("c8 = chunk * 4 + j")
                w("cute.autovec_copy(rx, gS[None, c8 ^ ((c8 >> 2) & 2)])")
                w("ru = cute.recast_tensor(rx, cutlass.Uint32)")
                w("y_u[j * 4] = ru[0]")
                w("y_u[j * 4 + 1] = ru[1]")
                w("y_u[j * 4 + 2] = ru[2]")
                w("y_u[j * 4 + 3] = ru[3]")
                w("u0 = ru[0] & cutlass.Uint32(0x7FFF7FFF)")
                w("u1 = ru[1] & cutlass.Uint32(0x7FFF7FFF)")
                w("u2 = ru[2] & cutlass.Uint32(0x7FFF7FFF)")
                w("u3 = ru[3] & cutlass.Uint32(0x7FFF7FFF)")
                w(f"m01 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[u0, u1])")
                w(f"m23 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[u2, u3])")
                w(f"m03 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[m01, m23])")
                w("if j == 0:")
                with w.block():
                    if is_e5m2:
                        w(f"am_p = cute.arch.inline_ptx({zmax_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[m03])")
                    else:
                        w("am_p = m03")
                w("else:")
                with w.block():
                    w(f"am_p = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am_p, m03])")
            w(f"amax = cute.arch.fmax({_lowp_lo_f32('am_p', is_f16=is_f16)}, {_lowp_hi_f32('am_p', is_f16=is_f16)}, nan={nan_s})")
            w(f"b_r = cutlass.Uint32(cutlass.Float8E8M0FNU(amax * {rcp_nm}).bitcast(cutlass.Uint8))")
            _emit_rescale_stmt(w, "b_r", "sc_r", is_e5m2=is_e5m2)
            w("for j in cutlass.range_constexpr(2):")
            with w.block():
                w(f"q = cute.make_rmem_tensor((16,), {q_ct})")
                w("qu = cute.recast_tensor(q, cutlass.Uint32)")
                w("for k in cutlass.range_constexpr(4):")
                with w.block():
                    w(f"qu[k] = cute.arch.inline_ptx({ptx_scalar!r}, write_only_types=[cutlass.Uint32], read_only_args=[y_u[j * 8 + 2 * k], y_u[j * 8 + 2 * k + 1], sc_r])")
                w("cute.autovec_copy(q, gR[None, (col >> 4) + j])")
        w("if c0 + cutlass.Int32(128) <= cols:")
        with w.block():
            w("_sr01 = b_r | (cute.arch.shuffle_sync_bfly(b_r, offset=1) << cutlass.Uint32(8))")
            w("_sr03 = _sr01 | (cute.arch.shuffle_sync_bfly(_sr01, offset=2) << cutlass.Uint32(16))")
            w("if chunk == cutlass.Int32(0):")
            with w.block():
                w("_mSR32 = cute.make_tensor(cute.recast_ptr(mSR.iterator, dtype=cutlass.Uint32), cute.make_layout(cute.size(mSR) >> 2))")
                w("_mSR32[_sf_off(row, c0 >> 5, row_rk) >> 2] = _sr03")
        w("else:")
        with w.block():
            w("if col < cols:")
            with w.block():
                w("mSR[_sf_off(row, col >> 5, row_rk)] = b_r.to(cutlass.Uint8)")
        w("cute.arch.sync_threads()")
        _emit_col_phase(
            w,
            qc_r="mCol_r" if dynamic_kmajor else "mCol",
            qc_k="mCol_k" if dynamic_kmajor else None,
            sc_name="mSC",
            rcp_name=rcp_nm,
            q_ct=q_ct,
            is_e5m2=is_e5m2,
            is_f16=is_f16,
            cs_name="mCS" if has_colsum else None,
            ssum_name="sSum",
        )
    w("")


def emit_map_dual(w, prog, plan, tensors, scalars):
    """Single-matrix dual-orientation MX8 producer (``{"qr": MX8.along(K)(y), "qc": MX8.along(M)(y)}``).

    Supports both ``bfloat16`` and ``float16`` inputs. When ``y`` is a direct 16-bit input and E4M3 with
    no extra store, emits the compact ``_dual_tile`` helper. When ``y`` is a traced 16-bit-rounded expression
    (e.g. ``DualGradient``) and/or E5M2 and/or paired with an optional 16-bit ``dz`` store of ``y``, evaluates
    ``y`` per 8-element chunk before the identical 32x128 DualTile row + smem-transposed column quantization."""
    inputs, stores, _, _ = _graph_stores(prog, plan)
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores], size_hints, prog.where)
    first = next(g for g in inputs if g.role == "input" and g.dims == ("R", "C"))
    row_st = next(st for st in stores if st.sf is not None and st.sf.along == "C")
    col_st = next(st for st in stores if st.sf is not None and st.sf.along == "R")
    qr_t, sr_t = row_st.out, row_st.sf
    qc_t, sc_t = col_st.out, col_st.sf
    dz_t = next((st.out for st in stores if st.sf is None), None)
    cs_t = next((g for g in inputs if g.kind == "col_blocks"), None)
    root = row_st.node
    in_dt = root.dtype
    is_f16 = in_dt == dt.f16
    in_ct = "cutlass.Float16" if is_f16 else "cutlass.BFloat16"
    in_x2 = "f16x2" if is_f16 else "bf16x2"
    is_e5m2 = qr_t.dtype == dt.e5m2
    fused = (root.op != "in") or is_e5m2 or (dz_t is not None)
    use_pdl = bool(plan.get("pdl", False))
    pdl_kw = ", use_pdl=True" if use_pdl else ""

    if not fused:
        w("RCP448 = cutlass.Float32(1.0 / 448.0)  # the MX8 rule: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448)))")
        w("TILE_R = 32")
        w("TILE_C = 128")
        w("")
        w("def make_kernel(*, info=None, allow_racy=False):")
        with w.block():
            _emit_dual_tile_helper(w, dynamic_kmajor=False, is_f16=is_f16, has_colsum=(cs_t is not None))
            w("@cute.kernel")
            w(f"def kernel({_params(tensors, scalars)}):")
            with w.block():
                w("idx, _, _ = cute.arch.block_idx()")
                w("smem = cutlass.memory.SmemAllocator()")
                w(f"sx = smem.allocate_tensor({in_ct}, cute.make_layout((32, 128), stride=(136, 1)), byte_alignment=16)")
                w(f"sm = smem.allocate_tensor({in_ct}, cute.make_layout((4, 128), stride=(128, 1)), byte_alignment=16)")
                if cs_t is not None:
                    w("ssum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 128), stride=(128, 1)), byte_alignment=16)")
                w(f"rows = cute.size({first.name}, mode=[0])")
                w(f"cols = cute.size({first.name}, mode=[1])")
                w("col_tiles = (cols + cutlass.Int32(127)) // cutlass.Int32(128)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                if cs_t is not None:
                    w(f"_dual_tile({first.name}, {qr_t.name}, {qc_t.name}, {sr_t.name}, {sc_t.name}, {cs_t.name}, sx, sm, ssum, rows, cols, col_tiles, idx)")
                else:
                    w(f"_dual_tile({first.name}, {qr_t.name}, {qc_t.name}, {sr_t.name}, {sc_t.name}, sx, sm, rows, cols, col_tiles, idx)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            w("")
            w("@cute.jit")
            w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
            with w.block():
                w(f"rows = cute.size({first.name}, mode=[0])")
                w(f"cols = cute.size({first.name}, mode=[1])")
                w("count = (rows // cutlass.Int32(32)) * ((cols + cutlass.Int32(127)) // cutlass.Int32(128))")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[count, 1, 1], block=[THREADS, 1, 1], stream=stream{pdl_kw})")
            w("")
            w("return host")
        w("")
        w("")
        return

    rcp_name = "RCP57344" if is_e5m2 else "RCP448"
    rcp_val = "1.0 / 57344.0" if is_e5m2 else "1.0 / 448.0"
    q_ct = "cutlass.Float8E5M2" if is_e5m2 else "cutlass.Float8E4M3FN"
    nan_flag = "False" if is_e5m2 else "True"
    fmt = "e5m2" if is_e5m2 else "e4m3"
    max_ptx = f"max.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};" if is_e5m2 else f"max.NaN.{in_x2} {{$w0}}, {{$r0}}, {{$r1}};"
    zmax_ptx = f"{{ .reg .b32 z; mov.b32 z, 0; max.{in_x2} {{$w0}}, z, {{$r0}}; }}"
    ptx_scalar = _ptx_f16x4_scalar(fmt) if is_f16 else _ptx_bf16x4_scalar(fmt)
    allnodes = _expr.nodes_of(root)
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims in (("R", "C"), ("C",))]
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints))]
    names = _leaf_names(prog, "map", lambda g: f"ld_{g.name}", inputs=inputs)
    names["%colidx"] = "colv.load()"
    for g in row_in:
        if g.dtype.name in ("int32", "int64"):
            names[g.name] = f"rv_{g.name}"
    uses_col = any(n.op == "colidx" for n in allnodes)

    w(f"{rcp_name} = cutlass.Float32({rcp_val})")
    w("TILE_R = 32")
    w("TILE_C = 128")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        _emit_scale_offset_helper(w)
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("idx, _, _ = cute.arch.block_idx()")
            w("warp = tidx >> 5")
            w("lane = tidx & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"sX = smem.allocate_tensor({in_ct}, cute.make_layout((32, 128), stride=(136, 1)), byte_alignment=16)")
            w(f"sMax = smem.allocate_tensor({in_ct}, cute.make_layout((4, 128), stride=(128, 1)), byte_alignment=16)")
            if cs_t is not None:
                w("sSum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 128), stride=(128, 1)), byte_alignment=16)")
            w(f"rows = cute.size({first.name}, mode=[0])")
            w(f"cols = cute.size({first.name}, mode=[1])")
            w("col_tiles = (cols + cutlass.Int32(127)) // cutlass.Int32(128)")
            w("r0 = (idx // col_tiles) * cutlass.Int32(32)")
            w("c0 = (idx % col_tiles) * cutlass.Int32(128)")
            w("row = r0 + (tidx >> 2)")
            w("chunk = tidx & 3")
            w("col = c0 + chunk * cutlass.Int32(32)")
            w("row_rk = ((cols >> 5) + cutlass.Int32(3)) >> 2")
            w("b_r = cutlass.Uint32(0)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("if col < cols:")
            with w.block():
                for g in scalars:
                    if g.kind == "dscalar":
                        w(f"{g.name}_dv = {g.name}[0]")
                for g in row_in:
                    re = _row_read_expr(g, size_hints)
                    if g.dtype.name in ("int32", "int64"):
                        w(f"rv_{g.name} = {re}.to(cutlass.Int32)")
                    else:
                        w(f"rv_{g.name} = {re}")
                memo = {}
                for n in allnodes:
                    if n.op == "rat" or (n.kind == "row" and n.op not in _expr.LEAVES and id(n) not in memo):
                        lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "rv", scalar_rows=True)
                        for ln in lines:
                            w(ln)
                for g in full_in:
                    src = f"{g.name}[row, None]" if g.dims == ("R", "C") else g.name
                    w(f"g_{g.name} = cute.zipped_divide({src}, (8,))")
                w(f"gR = cute.zipped_divide({qr_t.name}[row, None], (16,))")
                if dz_t is not None:
                    w(f"gDZ = cute.zipped_divide({dz_t.name}[row, None], (8,))")
                w("gS = cute.zipped_divide(sX[tidx >> 2, None], (8,))")
                w("y_u = cute.make_rmem_tensor((16,), cutlass.Uint32)")
                w("am_p = cutlass.Uint32(0)")
                w("for j in cutlass.range_constexpr(4):")
                with w.block():
                    for g in full_in:
                        w(f"rx_{g.name} = cute.make_rmem_tensor((8,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(g_{g.name}[None, (col >> 3) + j], rx_{g.name})")
                        w(f"ld_{g.name} = rx_{g.name}.load()")
                    if uses_col:
                        w("colv = cute.make_rmem_tensor((8,), cutlass.Int32)")
                        w("for k in cutlass.range_constexpr(8):")
                        with w.block():
                            w("colv[k] = col + j * cutlass.Int32(8) + cutlass.Int32(k)")
                    if root.op == "in":
                        w(f"rx = rx_{first.name}")
                    else:
                        lines, val = _expr.emit_tensorssa_lines(root, names, dict(memo), "p", scalar_rows=True)
                        for ln in lines:
                            w(ln)
                        w(f"rx = cute.make_rmem_tensor((8,), {in_ct})")
                        w(f"rx.store({val})" if root.dtype == in_dt else f"rx.store(({val}).to({in_ct}))")
                    if dz_t is not None:
                        w("cute.autovec_copy(rx, gDZ[None, (col >> 3) + j])")
                    w("c8 = chunk * 4 + j")
                    w("cute.autovec_copy(rx, gS[None, c8 ^ ((c8 >> 2) & 2)])")
                    w("ru = cute.recast_tensor(rx, cutlass.Uint32)")
                    w("y_u[j * 4] = ru[0]")
                    w("y_u[j * 4 + 1] = ru[1]")
                    w("y_u[j * 4 + 2] = ru[2]")
                    w("y_u[j * 4 + 3] = ru[3]")
                    w("u0 = ru[0] & cutlass.Uint32(0x7FFF7FFF)")
                    w("u1 = ru[1] & cutlass.Uint32(0x7FFF7FFF)")
                    w("u2 = ru[2] & cutlass.Uint32(0x7FFF7FFF)")
                    w("u3 = ru[3] & cutlass.Uint32(0x7FFF7FFF)")
                    w(f"m01 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[u0, u1])")
                    w(f"m23 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[u2, u3])")
                    w(f"m03 = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[m01, m23])")
                    w("if j == 0:")
                    with w.block():
                        if is_e5m2:
                            w(f"am_p = cute.arch.inline_ptx({zmax_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[m03])")
                        else:
                            w("am_p = m03")
                    w("else:")
                    with w.block():
                        w(f"am_p = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am_p, m03])")
                w(f"amax = cute.arch.fmax({_lowp_lo_f32('am_p', is_f16=is_f16)}, {_lowp_hi_f32('am_p', is_f16=is_f16)}, nan={nan_flag})")
                w(f"b_r = cutlass.Uint32(cutlass.Float8E8M0FNU(amax * {rcp_name}).bitcast(cutlass.Uint8))")
                _emit_rescale_stmt(w, "b_r", "sc_r", is_e5m2=is_e5m2)
                w("for j in cutlass.range_constexpr(2):")
                with w.block():
                    w(f"q = cute.make_rmem_tensor((16,), {q_ct})")
                    w("qu = cute.recast_tensor(q, cutlass.Uint32)")
                    w("for k in cutlass.range_constexpr(4):")
                    with w.block():
                        w(f"qu[k] = cute.arch.inline_ptx({ptx_scalar!r}, write_only_types=[cutlass.Uint32], read_only_args=[y_u[j * 8 + 2 * k], y_u[j * 8 + 2 * k + 1], sc_r])")
                    w("cute.autovec_copy(q, gR[None, (col >> 4) + j])")
            w("if c0 + cutlass.Int32(128) <= cols:")
            with w.block():
                w("_sr01 = b_r | (cute.arch.shuffle_sync_bfly(b_r, offset=1) << cutlass.Uint32(8))")
                w("_sr03 = _sr01 | (cute.arch.shuffle_sync_bfly(_sr01, offset=2) << cutlass.Uint32(16))")
                w("if chunk == cutlass.Int32(0):")
                with w.block():
                    w(f"_mSR32 = cute.make_tensor(cute.recast_ptr({sr_t.name}.iterator, dtype=cutlass.Uint32), cute.make_layout(cute.size({sr_t.name}) >> 2))")
                    w("_mSR32[_sf_off(row, c0 >> 5, row_rk) >> 2] = _sr03")
            w("else:")
            with w.block():
                w("if col < cols:")
                with w.block():
                    w(f"{sr_t.name}[_sf_off(row, col >> 5, row_rk)] = b_r.to(cutlass.Uint8)")
            w("cute.arch.sync_threads()")
            _emit_col_phase(
                w,
                qc_r=qc_t.name,
                qc_k=None,
                sc_name=sc_t.name,
                rcp_name=rcp_name,
                q_ct=q_ct,
                is_e5m2=is_e5m2,
                is_f16=is_f16,
                cs_name=cs_t.name if cs_t is not None else None,
                ssum_name="sSum",
            )
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"rows = cute.size({first.name}, mode=[0])")
            w(f"cols = cute.size({first.name}, mode=[1])")
            w("count = (rows // cutlass.Int32(32)) * ((cols + cutlass.Int32(127)) // cutlass.Int32(128))")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[count, 1, 1], block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")


def _verify_shapes_batched_dual(prog, plan):
    # (1, N) — free.py constructs multi-region arenas for each size
    return [(1, 32 * 96 + 64 * 128 + 32 * 160), (1, 128 * 256 + 64 * 384)]


def emit_batched_dual_quantize(w, prog, plan, tensors, scalars):
    """Multi-region flat-arena dual-orientation MX8 (E4M3 or E5M2) producer."""
    inputs, stores, _, _ = _graph_stores(prog, plan)
    x_t = next(g for g in inputs if g.role == "input" and g.dims == ("R", "C"))
    qr_t = next(st.out for st in stores if st.node.op == "batched_dual_quantize")
    qc_t = next(st.out for st in stores if st.node.op == "out_slot" and st.node.attr == "qc")
    is_f16 = x_t.dtype == dt.f16
    in_ct = "cutlass.Float16" if is_f16 else "cutlass.BFloat16"
    is_e5m2 = qr_t.dtype == dt.e5m2
    q_ct = "cutlass.Float8E5M2" if is_e5m2 else "cutlass.Float8E4M3FN"
    use_pdl = bool(plan.get("pdl", False))
    pdl_kw = ", use_pdl=True" if use_pdl else ""

    if is_e5m2:
        w("RCP57344 = cutlass.Float32(1.0 / 57344.0)  # MX8-E5M2: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/57344)))")
    else:
        w("RCP448 = cutlass.Float32(1.0 / 448.0)  # the MX8 rule: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448)))")
    w("TILE_R = 32")
    w("TILE_C = 128")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        _emit_dual_tile_helper(w, dynamic_kmajor=True, is_e5m2=is_e5m2, is_f16=is_f16)
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("bid, _, _ = cute.arch.block_idx()")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"sx = smem.allocate_tensor({in_ct}, cute.make_layout((32, 128), stride=(136, 1)), byte_alignment=16)")
            w(f"sm = smem.allocate_tensor({in_ct}, cute.make_layout((4, 128), stride=(128, 1)), byte_alignment=16)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("ri = tile_map[bid]")
            w("mb = ri * cutlass.Int32(8)")
            w("off = cute.assume(meta[mb + cutlass.Int32(0)], divby=16)")
            w("rows = cute.assume(meta[mb + cutlass.Int32(1)], divby=32)")
            w("cols = cute.assume(meta[mb + cutlass.Int32(2)], divby=32)")
            w("sr0 = cute.assume(meta[mb + cutlass.Int32(3)], divby=4)")
            w("sc0 = meta[mb + cutlass.Int32(4)]")
            w("col_kmajor = meta[mb + cutlass.Int32(5)]")
            w("tile_start = meta[mb + cutlass.Int32(6)]")
            w("col_tiles = meta[mb + cutlass.Int32(7)]")
            w("loc_idx = bid - tile_start")
            w("lay = cute.make_layout((rows, cols), stride=(cols, 1))")
            w(f"mx = cute.make_tensor(cute.make_ptr({in_ct}, ({x_t.name}.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16), lay)")
            w(f"mr = cute.make_tensor(cute.make_ptr({q_ct}, ({qr_t.name}.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16), lay)")
            w("msr = cute.make_tensor(cute.make_ptr(cutlass.Uint8, (sf.iterator + sr0).toint(), cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((sf.shape[0] - sr0,), stride=(1,)))")
            w("msc = cute.make_tensor(sf.iterator + sc0, cute.make_layout((sf.shape[0] - sc0,), stride=(1,)))")
            w("clay = cute.make_layout((rows, cols), stride=(1, rows))")
            w(f"mc_ptr = cute.make_ptr({q_ct}, ({qc_t.name}.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16)")
            w("mc_k = cute.make_tensor(mc_ptr, clay)")
            w("mc_r = cute.make_tensor(mc_ptr, lay)")
            w("_dual_tile(mx, mr, mc_k, mc_r, msr, msc, sx, sm, rows, cols, col_tiles, col_kmajor, loc_idx)")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("ntiles = tile_map.shape[0]")
            w("if ntiles > cutlass.Int32(0):")
            with w.block():
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[ntiles, 1, 1], block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")
BATCHED_DUAL_QUANTIZE_SPEC = register(FamilySpec(
    decl=BATCHED_DUAL_QUANTIZE_DECL,
    emit_fn=emit_batched_dual_quantize,
    explain_flow_fn=lambda plan: (
        "one 128-thread CTA per 32x128 tile across batched regions (O(1) tile_map[bid] + 8-int meta[8*ri]); "
        "single BF16 load -> 8 KiB smem transpose + 2 KiB FP32 warp-max -> E4M3/E8M0 rceil_cvt_nan row & column images "
        "(with per-region col_kmajor=0/1)"
    ),
    explain_launch_fn=lambda plan: ", tile = 32x128, threads = 128",
    verify_shapes_fn=_verify_shapes_batched_dual,
    zero_fill_outputs=True,
    example_ext_fn=lambda ir, plan: '{"R": rows, "C": cols, "D": 8, "T": 1, "S": 1024}',
))
