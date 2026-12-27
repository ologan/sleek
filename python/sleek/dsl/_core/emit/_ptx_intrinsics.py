# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-Python codegen printers for Blackwell CuTe DSL hardware intrinsics.

Layer 5 of ``sleek.dsl._core``: standard library only (zero ``cutlass``, ``cuda``, ``numpy``,
or ``torch`` imports). Each printer emits ``@cute.jit`` helpers through a writer ``w`` (where
``w(line)`` emits one line and ``with w.block():`` indents one level).

Pure arithmetic, conversion, and dequantization ``inline_ptx`` helpers always emit
``has_side_effects=False`` so LLVM/ptxas can schedule, hoist, and CSE freely. Memory, async,
synchronization, atomic, and TMA helpers omit ``has_side_effects=False`` (default side-effecting).
"""
from __future__ import annotations

__all__ = [
    "supports_hw_rs_arch",
    "emit_memory_async_helpers",
    "emit_packed_quant_sr_helpers",
    "emit_warp_sync_atomic_helpers",
    "emit_all_ptx_intrinsics",
    # Individual printers
    "emit_ld_global_nc_v2",
    "emit_ld_global_nc_v4",
    "emit_ld_global_nc_v8",
    "emit_ld_global_nc_l1na_v4",
    "emit_ld_global_ca_u8",
    "emit_ld_global_ca_u16",
    "emit_ld_global_ca_u32",
    "emit_ld_global_v8_f32",
    "emit_st_global_v8_b32",
    "emit_st_global_v8_f32",
    "emit_cp_async_cg_zfill",
    "emit_cp_async_ca_zfill",
    "emit_tma_reduce_1d_f32",
    "emit_tma_reduce_1d_bf16",
    "emit_mul_bf16x2",
    "emit_cvt_e4m3x2_f16x2",
    "emit_cvt_f32x2_e4m3x2_sat",
    "emit_cvt_rs_bf16x2",
    "emit_cvt_rs_e2m1x4",
    "emit_cvt_rn_e2m1x2",
    "emit_lowbias32",
    "emit_sqrt_rn_f32",
    "emit_ex2_noftz_f32",
    "emit_tanh_approx_f32",
    "emit_min_nan_f32",
    "emit_max_nan_f32",
    "emit_shfl_bfly_mask",
    "emit_shfl_up_mask",
    "emit_match_any_sync",
    "emit_lanemask_lt",
    "emit_bar_sync_id",
    "emit_atom_shared_add_u64",
    "emit_atomic_add_acq_rel_gpu_u32",
    "emit_ld_acquire_gpu_u32",
    "emit_ld_global_cg_f32",
    "emit_st_global_cg_f32",
    "emit_ld_global_cg_u16",
    "emit_st_global_cg_u16",
]

_HW_RS_ARCHES = frozenset({"sm_100a", "sm_103a", "sm_107a"})


def supports_hw_rs_arch(target: str | None) -> bool:
    """Return True iff ``target`` assembles native PTX ``cvt.rs.*`` stochastic rounding."""
    return str(target or "").strip().lower() in _HW_RS_ARCHES


_SW_CVT_RS_BF16X2_PTX = (
    "{ .reg .pred p0, p1; "
    ".reg .u32 u0, u1, e0, e1, r0, r1; "
    ".reg .b16 s0, s1, n0, n1, o0, o1; "
    "mov.b32 u0, {$r0}; "
    "and.b32 e0, u0, 0x7F800000; "
    "setp.lt.u32 p0, e0, 0x7F800000; "
    "and.b32 r0, {$r2}, 0x0000FFFF; "
    "add.u32 u0, u0, r0; "
    "shr.u32 u0, u0, 16; "
    "cvt.u16.u32 s0, u0; "
    "cvt.rn.bf16.f32 n0, {$r0}; "
    "selp.b16 o0, s0, n0, p0; "
    "mov.b32 u1, {$r1}; "
    "and.b32 e1, u1, 0x7F800000; "
    "setp.lt.u32 p1, e1, 0x7F800000; "
    "shr.u32 r1, {$r2}, 16; "
    "add.u32 u1, u1, r1; "
    "shr.u32 u1, u1, 16; "
    "cvt.u16.u32 s1, u1; "
    "cvt.rn.bf16.f32 n1, {$r1}; "
    "selp.b16 o1, s1, n1, p1; "
    "mov.b32 {$w0}, {o0, o1}; }"
)

_HW_CVT_RS_BF16X2_PTX = (
    "{ .reg .b32 rb, dst; "
    "mov.b32 rb, {$r2}; "
    "cvt.rs.bf16x2.f32 dst, {$r1}, {$r0}, rb; "
    "mov.b32 {$w0}, dst; }"
)


def _build_sw_cvt_rs_e2m1x4_ptx() -> str:
    parts = [
        "{ .reg .pred p0, p1, p2; "
        ".reg .u32 acc, t, sg, k, inc, rb, nib; "
        ".reg .f32 a, g0, g1, g2, g, kf, frac, rf; "
        "mov.u32 acc, 0;"
    ]
    for i in range(4):
        src = f"{{$r{i}}}"
        parts.append(
            f"mov.b32 t, {src}; "
            "shr.u32 sg, t, 28; "
            "and.b32 sg, sg, 8; "
            f"abs.f32 a, {src}; "
            "setp.eq.f32 p0, a, a; "
            "selp.f32 a, a, 0f00000000, p0; "
            "min.f32 a, a, 0f40C00000; "
            "setp.lt.f32 p1, a, 0f40000000; "
            "setp.lt.f32 p2, a, 0f40800000; "
            "mul.rn.f32 g0, a, 0f40000000; "
            "add.rn.f32 g1, a, 0f40000000; "
            "fma.rn.f32 g2, a, 0f3F000000, 0f40800000; "
            "selp.f32 g, g1, g2, p2; "
            "selp.f32 g, g0, g, p1; "
            "cvt.rzi.u32.f32 k, g; "
            "cvt.rn.f32.u32 kf, k; "
            "sub.rn.f32 frac, g, kf; "
            f"bfe.u32 rb, {{$r4}}, {i * 8}, 8; "
            "cvt.rn.f32.u32 rf, rb; "
            "mul.rn.f32 rf, rf, 0f3B800000; "
            "setp.lt.f32 p1, rf, frac; "
            "selp.u32 inc, 1, 0, p1; "
            "add.u32 k, k, inc; "
            "min.u32 k, k, 7; "
            "or.b32 nib, k, sg;"
            + ("" if i == 0 else f" shl.b32 nib, nib, {i * 4};")
            + " or.b32 acc, acc, nib;"
        )
    parts.append("cvt.u16.u32 {$w0}, acc; }")
    return " ".join(parts)


_SW_CVT_RS_E2M1X4_PTX = _build_sw_cvt_rs_e2m1x4_ptx()

_HW_CVT_RS_E2M1X4_PTX = (
    "{ .reg .b32 rb; .reg .b16 d; "
    "mov.b32 rb, {$r4}; "
    "cvt.rs.satfinite.e2m1x4.f32 d, { {$r3}, {$r2}, {$r1}, {$r0} }, rb; "
    "mov.b16 {$w0}, d; }"
)


# ---------------------------------------------------------------------------
# 1. Memory & Async Printers (side-effecting)
# ---------------------------------------------------------------------------


def emit_ld_global_nc_v2(w, *, fn_name: str = "_ld_global_nc_v2", float_elem: bool = False) -> None:
    ty = "cutlass.Float32" if float_elem else "cutlass.Uint32"
    sfx = "f32" if float_elem else "b32"
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            f"return cute.arch.inline_ptx('ld.global.nc.v2.{sfx} {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];', "
            f"write_only_types=[{ty}, {ty}], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_nc_v4(w, *, fn_name: str = "_ld_global_nc_v4", float_elem: bool = False) -> None:
    ty = "cutlass.Float32" if float_elem else "cutlass.Uint32"
    sfx = "f32" if float_elem else "b32"
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            f"return cute.arch.inline_ptx("
            f"'ld.global.nc.v4.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];', "
            f"write_only_types=[{ty}, {ty}, {ty}, {ty}], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_nc_v8(w, *, fn_name: str = "_ld_global_nc_v8", l2_256b: bool = True, float_elem: bool = False) -> None:
    ty = "cutlass.Float32" if float_elem else "cutlass.Uint32"
    sfx = "f32" if float_elem else "b32"
    l2 = ".L2::256B" if l2_256b else ""
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            f"return cute.arch.inline_ptx("
            f"'ld.global.nc{l2}.v8.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];', "
            f"write_only_types=[{ty}] * 8, read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_nc_l1na_v4(w, *, fn_name: str = "_ld_global_nc_l1na_v4", float_elem: bool = False) -> None:
    ty = "cutlass.Float32" if float_elem else "cutlass.Uint32"
    sfx = "f32" if float_elem else "b32"
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            f"return cute.arch.inline_ptx("
            f"'ld.global.nc.L1::no_allocate.v4.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];', "
            f"write_only_types=[{ty}, {ty}, {ty}, {ty}], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_ca_u8(w, *, fn_name: str = "_ld_global_ca_u8") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.global.ca.u8 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Uint32], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_ca_u16(w, *, fn_name: str = "_ld_global_ca_u16") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.global.ca.u16 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Uint16], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_ca_u32(w, *, fn_name: str = "_ld_global_ca_u32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.global.ca.u32 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Uint32], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_v8_f32(w, *, fn_name: str = "_ld_global_v8_f32", l2_256b: bool = False) -> None:
    l2 = ".L2::256B" if l2_256b else ""
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            f"return cute.arch.inline_ptx("
            f"'ld.global{l2}.v8.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];', "
            f"write_only_types=[cutlass.Float32] * 8, read_only_args=[ptr])"
        )
    w("")


def emit_st_global_v8_b32(w, *, fn_name: str = "_st_global_v8_b32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr, v0, v1, v2, v3, v4, v5, v6, v7):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };', "
            "read_only_args=[ptr, cutlass.Uint32(v0), cutlass.Uint32(v1), cutlass.Uint32(v2), cutlass.Uint32(v3), "
            "cutlass.Uint32(v4), cutlass.Uint32(v5), cutlass.Uint32(v6), cutlass.Uint32(v7)])"
        )
    w("")


def emit_st_global_v8_f32(w, *, fn_name: str = "_st_global_v8_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr, v0, v1, v2, v3, v4, v5, v6, v7):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'st.global.v8.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };', "
            "read_only_args=[ptr, cutlass.Float32(v0), cutlass.Float32(v1), cutlass.Float32(v2), cutlass.Float32(v3), "
            "cutlass.Float32(v4), cutlass.Float32(v5), cutlass.Float32(v6), cutlass.Float32(v7)])"
        )
    w("")


def emit_cp_async_cg_zfill(w, *, fn_name: str = "_cp_async_cg_zfill") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(smem_u32, gmem_ptr, src_size):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};', "
            "read_only_args=[cutlass.Uint32(smem_u32), gmem_ptr, cutlass.Int32(src_size)])"
        )
    w("")


def emit_cp_async_ca_zfill(w, *, fn_name: str = "_cp_async_ca_zfill", cp_size: int = 16) -> None:
    sz = int(cp_size)
    if sz not in (4, 8, 16):
        raise ValueError(f"cp_async_ca_zfill cp_size must be 4, 8, or 16, got {cp_size!r}")
    w("@cute.jit")
    w(f"def {fn_name}(smem_u32, gmem_ptr, src_size):")
    with w.block():
        w(
            f"cute.arch.inline_ptx("
            f"'cp.async.ca.shared.global [{{$r0}}], [{{$r1}}], {sz}, {{$r2}};', "
            f"read_only_args=[cutlass.Uint32(smem_u32), gmem_ptr, cutlass.Int32(src_size)])"
        )
    w("")


def emit_tma_reduce_1d_f32(w, *, fn_name: str = "_tma_reduce_1d_f32", noftz: bool = False) -> None:
    mod = ".noftz" if noftz else ""
    w("@cute.jit")
    w(f"def {fn_name}(gmem_ptr, smem_u32, nbytes):")
    with w.block():
        w(
            f"cute.arch.inline_ptx("
            f"'cp.reduce.async.bulk.global.shared::cta.bulk_group.add{mod}.f32 [{{$r0}}], [{{$r1}}], {{$r2}};', "
            f"read_only_args=[gmem_ptr, cutlass.Uint32(smem_u32), cutlass.Int32(nbytes)])"
        )
    w("")


def emit_tma_reduce_1d_bf16(w, *, fn_name: str = "_tma_reduce_1d_bf16") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(gmem_ptr, smem_u32, nbytes):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [{$r0}], [{$r1}], {$r2};', "
            "read_only_args=[gmem_ptr, cutlass.Uint32(smem_u32), cutlass.Int32(nbytes)])"
        )
    w("")


# ---------------------------------------------------------------------------
# 2. Packed Math, Quant & Stochastic Rounding Printers (has_side_effects=False)
# ---------------------------------------------------------------------------


def emit_mul_bf16x2(w, *, fn_name: str = "_mul_bf16x2") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(a: cutlass.Uint32, b: cutlass.Uint32) -> cutlass.Uint32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('mul.rn.bf16x2 {$w0}, {$r0}, {$r1};', "
            "write_only_types=[cutlass.Uint32], read_only_args=[a, b], has_side_effects=False)"
        )
    w("")


def emit_cvt_e4m3x2_f16x2(w, *, fn_name: str = "_cvt_e4m3x2_f16x2") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(packed_u16: cutlass.Uint16) -> cutlass.Uint32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('cvt.rn.f16x2.e4m3x2 {$w0}, {$r0};', "
            "write_only_types=[cutlass.Uint32], read_only_args=[packed_u16], has_side_effects=False)"
        )
    w("")


def emit_cvt_f32x2_e4m3x2_sat(w, *, fn_name: str = "_cvt_f32x2_e4m3x2_sat") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Uint16:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};', "
            "write_only_types=[cutlass.Uint16], read_only_args=[lo, hi], has_side_effects=False)"
        )
    w("")


def emit_cvt_rs_bf16x2(w, *, fn_name: str = "_cvt_rs_bf16x2", target: str | None = None, use_hw: bool | None = None) -> None:
    hw = supports_hw_rs_arch(target) if use_hw is None else bool(use_hw)
    ptx = _HW_CVT_RS_BF16X2_PTX if hw else _SW_CVT_RS_BF16X2_PTX
    w("@cute.jit")
    w(f"def {fn_name}(lo: cutlass.Float32, hi: cutlass.Float32, rand_u32: cutlass.Uint32) -> cutlass.Uint32:")
    with w.block():
        w(
            f"return cute.arch.inline_ptx({ptx!r}, "
            "write_only_types=[cutlass.Uint32], read_only_args=[lo, hi, rand_u32], has_side_effects=False)"
        )
    w("")


def emit_cvt_rs_e2m1x4(w, *, fn_name: str = "_cvt_rs_e2m1x4", target: str | None = None, use_hw: bool | None = None) -> None:
    hw = supports_hw_rs_arch(target) if use_hw is None else bool(use_hw)
    ptx = _HW_CVT_RS_E2M1X4_PTX if hw else _SW_CVT_RS_E2M1X4_PTX
    w("@cute.jit")
    w(
        f"def {fn_name}(v0: cutlass.Float32, v1: cutlass.Float32, "
        "v2: cutlass.Float32, v3: cutlass.Float32, rand_u32: cutlass.Uint32) -> cutlass.Uint16:"
    )
    with w.block():
        w(
            f"return cute.arch.inline_ptx({ptx!r}, "
            "write_only_types=[cutlass.Uint16], read_only_args=[v0, v1, v2, v3, rand_u32], has_side_effects=False)"
        )
    w("")


def emit_cvt_rn_e2m1x2(w, *, fn_name: str = "_cvt_rn_e2m1x2") -> None:
    ptx = "{ .reg .b8 d; cvt.rn.satfinite.e2m1x2.f32 d, {$r1}, {$r0}; cvt.u32.u8 {$w0}, d; }"
    w("@cute.jit")
    w(f"def {fn_name}(lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Uint32:")
    with w.block():
        w(
            f"return cute.arch.inline_ptx({ptx!r}, "
            "write_only_types=[cutlass.Uint32], read_only_args=[lo, hi], has_side_effects=False)"
        )
    w("")


def emit_lowbias32(w, *, fn_name: str = "_lowbias32") -> None:
    """Emit pure-CuTe ``Uint32`` counter PRNG matching ``lowbias32_np`` bit-for-bit (zero inline PTX)."""
    w("@cute.jit")
    w(
        f"def {fn_name}(seed: cutlass.Uint32, step: cutlass.Uint32 = cutlass.Uint32(0), "
        "param_id: cutlass.Uint32 = cutlass.Uint32(0), idx: cutlass.Uint32 = cutlass.Uint32(0), "
        "salt: cutlass.Uint32 = cutlass.Uint32(0)) -> cutlass.Uint32:"
    )
    with w.block():
        w("h = (")
        w("    cutlass.Uint32(seed)")
        w("    ^ (cutlass.Uint32(step) * cutlass.Uint32(0x9E3779B1))")
        w("    ^ (cutlass.Uint32(param_id) * cutlass.Uint32(0x85EBCA77))")
        w("    ^ (cutlass.Uint32(idx) * cutlass.Uint32(0xC2B2AE3D))")
        w("    ^ cutlass.Uint32(salt)")
        w(")")
        w("h = h ^ (h >> cutlass.Uint32(16))")
        w("h = h * cutlass.Uint32(0x7FEB352D)")
        w("h = h ^ (h >> cutlass.Uint32(15))")
        w("h = h * cutlass.Uint32(0x846CA68B)")
        w("h = h ^ (h >> cutlass.Uint32(16))")
        w("return h")
    w("")


def emit_sqrt_rn_f32(w, *, fn_name: str = "_sqrt_rn_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(x: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('sqrt.rn.f32 {$w0}, {$r0};', "
            "write_only_types=[cutlass.Float32], read_only_args=[x], has_side_effects=False)"
        )
    w("")


def emit_ex2_noftz_f32(w, *, fn_name: str = "_ex2_noftz_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(x: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ex2.approx.f32 {$w0}, {$r0};', "
            "write_only_types=[cutlass.Float32], read_only_args=[x], has_side_effects=False)"
        )
    w("")


def emit_tanh_approx_f32(w, *, fn_name: str = "_tanh_approx_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(x: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('tanh.approx.f32 {$w0}, {$r0};', "
            "write_only_types=[cutlass.Float32], read_only_args=[x], has_side_effects=False)"
        )
    w("")


def emit_min_nan_f32(w, *, fn_name: str = "_min_nan_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('min.NaN.f32 {$w0}, {$r0}, {$r1};', "
            "write_only_types=[cutlass.Float32], read_only_args=[a, b], has_side_effects=False)"
        )
    w("")


def emit_max_nan_f32(w, *, fn_name: str = "_max_nan_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(
            "return cute.arch.inline_ptx('max.NaN.f32 {$w0}, {$r0}, {$r1};', "
            "write_only_types=[cutlass.Float32], read_only_args=[a, b], has_side_effects=False)"
        )
    w("")


# ---------------------------------------------------------------------------
# 3. Warp, Sync & Atomic Printers
# ---------------------------------------------------------------------------


def emit_shfl_bfly_mask(w, *, fn_name: str = "_shfl_bfly_mask") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(val, offset, mask=0xFFFFFFFF, mask_and_clamp=31):")
    with w.block():
        w("return cute.arch.shuffle_sync_bfly(val, offset, mask=mask, mask_and_clamp=mask_and_clamp)")
    w("")


def emit_shfl_up_mask(w, *, fn_name: str = "_shfl_up_mask") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(val, offset, mask=0xFFFFFFFF, mask_and_clamp=0):")
    with w.block():
        w("return cute.arch.shuffle_sync_up(val, offset, mask=mask, mask_and_clamp=mask_and_clamp)")
    w("")


def emit_match_any_sync(w, *, fn_name: str = "_match_any_sync") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(mask, val):")
    with w.block():
        w("return cute.arch.match_sync(mask, val, kind='any')")
    w("")


def emit_lanemask_lt(w, *, fn_name: str = "_lanemask_lt") -> None:
    w("@cute.jit")
    w(f"def {fn_name}():")
    with w.block():
        w("return cute.arch.lanemask_lt()")
    w("")


def emit_bar_sync_id(w, *, fn_name: str = "_bar_sync_id") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(barrier_id, num_threads):")
    with w.block():
        w(
            "cute.arch.inline_ptx('bar.sync {$r0}, {$r1};', "
            "read_only_args=[cutlass.Int32(barrier_id), cutlass.Int32(num_threads)])"
        )
    w("")


def emit_atom_shared_add_u64(w, *, fn_name: str = "_atom_shared_add_u64") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(smem_u32, val):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('atom.shared.add.u64 {$w0}, [{$r0}], {$r1};', "
            "write_only_types=[cutlass.Uint64], read_only_args=[cutlass.Uint32(smem_u32), cutlass.Uint64(val)])"
        )
    w("")


def emit_atomic_add_acq_rel_gpu_u32(w, *, fn_name: str = "_atomic_add_acq_rel_gpu_u32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr, val):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('atom.acq_rel.gpu.global.add.u32 {$w0}, [{$r0}], {$r1};', "
            "write_only_types=[cutlass.Uint32], read_only_args=[ptr, cutlass.Uint32(val)])"
        )
    w("")


def emit_ld_acquire_gpu_u32(w, *, fn_name: str = "_ld_acquire_gpu_u32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.acquire.gpu.global.u32 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Uint32], read_only_args=[ptr])"
        )
    w("")


def emit_ld_global_cg_f32(w, *, fn_name: str = "_ld_global_cg_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.global.cg.f32 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Float32], read_only_args=[ptr])"
        )
    w("")


def emit_st_global_cg_f32(w, *, fn_name: str = "_st_global_cg_f32") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr, val):")
    with w.block():
        w(
            "cute.arch.inline_ptx('st.global.cg.f32 [{$r0}], {$r1};', "
            "read_only_args=[ptr, cutlass.Float32(val)])"
        )
    w("")


def emit_ld_global_cg_u16(w, *, fn_name: str = "_ld_global_cg_u16") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr):")
    with w.block():
        w(
            "return cute.arch.inline_ptx('ld.global.cg.u16 {$w0}, [{$r0}];', "
            "write_only_types=[cutlass.Uint16], read_only_args=[ptr])"
        )
    w("")


def emit_st_global_cg_u16(w, *, fn_name: str = "_st_global_cg_u16") -> None:
    w("@cute.jit")
    w(f"def {fn_name}(ptr, val):")
    with w.block():
        w(
            "cute.arch.inline_ptx('st.global.cg.u16 [{$r0}], {$r1};', "
            "read_only_args=[ptr, cutlass.Uint16(val)])"
        )
    w("")


# ---------------------------------------------------------------------------
# Group Convenience Printers
# ---------------------------------------------------------------------------


def emit_memory_async_helpers(w, *, l2_256b: bool = True) -> None:
    """Emit all memory and async-copy CuTe helpers."""
    emit_ld_global_nc_v2(w)
    emit_ld_global_nc_v4(w)
    emit_ld_global_nc_v8(w, l2_256b=l2_256b)
    emit_ld_global_nc_l1na_v4(w)
    emit_ld_global_ca_u8(w)
    emit_ld_global_ca_u16(w)
    emit_ld_global_ca_u32(w)
    emit_ld_global_v8_f32(w, l2_256b=l2_256b)
    emit_st_global_v8_b32(w)
    emit_st_global_v8_f32(w)
    emit_cp_async_cg_zfill(w)
    emit_cp_async_ca_zfill(w)
    emit_tma_reduce_1d_f32(w)
    emit_tma_reduce_1d_bf16(w)


def emit_packed_quant_sr_helpers(w, *, target: str | None = None, use_hw_rs: bool | None = None) -> None:
    """Emit all packed math, quantization, PRNG, and stochastic-rounding CuTe helpers."""
    emit_mul_bf16x2(w)
    emit_cvt_e4m3x2_f16x2(w)
    emit_cvt_f32x2_e4m3x2_sat(w)
    emit_cvt_rs_bf16x2(w, target=target, use_hw=use_hw_rs)
    emit_cvt_rs_e2m1x4(w, target=target, use_hw=use_hw_rs)
    emit_cvt_rn_e2m1x2(w)
    emit_lowbias32(w)
    emit_sqrt_rn_f32(w)
    emit_ex2_noftz_f32(w)
    emit_tanh_approx_f32(w)
    emit_min_nan_f32(w)
    emit_max_nan_f32(w)


def emit_warp_sync_atomic_helpers(w) -> None:
    """Emit all warp shuffle/match, named barrier, atomic, and cache-coherent global helpers."""
    emit_shfl_bfly_mask(w)
    emit_shfl_up_mask(w)
    emit_match_any_sync(w)
    emit_lanemask_lt(w)
    emit_bar_sync_id(w)
    emit_atom_shared_add_u64(w)
    emit_atomic_add_acq_rel_gpu_u32(w)
    emit_ld_acquire_gpu_u32(w)
    emit_ld_global_cg_f32(w)
    emit_st_global_cg_f32(w)
    emit_ld_global_cg_u16(w)
    emit_st_global_cg_u16(w)


def emit_all_ptx_intrinsics(w, *, target: str | None = None, l2_256b: bool = True, use_hw_rs: bool | None = None) -> None:
    """Emit the complete Blackwell CuTe intrinsic suite."""
    emit_memory_async_helpers(w, l2_256b=l2_256b)
    emit_packed_quant_sr_helpers(w, target=target, use_hw_rs=use_hw_rs)
    emit_warp_sync_atomic_helpers(w)
