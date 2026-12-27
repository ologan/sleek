# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared Layer-2 CuTe DSL 4.9 primitives and zero-alloc AOT launchers for ``sleek.quant`` and ``sleek.models``.

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 FrontendNext
    resolves lazy ``cutlass`` annotations cleanly on Python 3.14.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside functions).
  - Pure arithmetic, conversion, and dequantization ``inline_ptx`` helpers pass
    ``has_side_effects=False``.
  - Respects CuTe 4.9.0 ``_ptx_register_constraint`` widths ``{1, 16, 32, 64}`` (no ``Uint8`` regs).
  - Strictly ``CUDAGraph``-capturable (zero per-launch allocations, raises ``CaptureError`` if
    an uncached kernel is requested during capture, keeps ``_CObject`` alive during capture).
"""

import struct
import threading
from pathlib import Path
from typing import Any

from .._aot import (
    AotArtifact as AotArtifact,
    CuteAotLauncher,
    compile_cute_factory_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
    resolve_stream_handle as resolve_stream_handle,
)

QuantAotLauncher = CuteAotLauncher

_QUANT_RUNNER_CACHE_LOCK = threading.Lock()
_QUANT_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}
_OPS_CACHE = None

_NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def _f32_hex(val: float) -> str:
    return "0f" + f"{struct.unpack('>I', struct.pack('>f', float(val)))[0]:08X}"


def tensor_ptr_u64(val: Any) -> int:
    """Extract raw uint64 device address from a CUDA tensor, integer, ``('u64', x)`` tuple, or ``None``."""
    if val is None:
        return 0
    if isinstance(val, tuple) and len(val) == 2 and val[0] == "u64":
        return int(val[1])
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return int(val.data_ptr())


def get_quant_runner(
    cache_key: tuple[Any, ...],
    mod_name: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    export_name: str,
    max_regs: int | None = None,
    mod_file: str | Path | None = None,
) -> CuteAotLauncher:
    """Return a cached :class:`CuteAotLauncher`, compiling via Layer-2 CuTe AOT on miss.

    Raises :class:`CaptureError` if an uncached kernel is requested during CUDA Graph capture.
    """
    return get_cached_aot_launcher(
        cache_key,
        mod_name,
        qualname,
        factory_kwargs,
        target=target,
        export_name=export_name,
        max_regs=max_regs,
        allow_spill=False,
        mod_file=mod_file,
        cache=_QUANT_RUNNER_CACHE,
        lock=_QUANT_RUNNER_CACHE_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def clear_quant_runner_cache() -> None:
    """Clear the in-process quant CuTe AOT launcher cache (for testing)."""
    with _QUANT_RUNNER_CACHE_LOCK:
        _QUANT_RUNNER_CACHE.clear()


# ---------------------------------------------------------------------------
# Lazy CuTe DSL Primitives (ZERO top-level cutlass imports)
# ---------------------------------------------------------------------------


def _build_nf4_decode_ptx(shift_bits: int) -> str:
    """Build branchless 4-level ``selp.f32`` NF4 codebook lookup for nibble at ``shift_bits``."""
    lines = ["{", "    .reg .u32 n, t;", "    .reg .pred p0, p1, p2, p3;"]
    if shift_bits == 0:
        lines.append("    and.b32 n, {$r0}, 15;")
    else:
        lines.append(f"    shr.u32 n, {{$r0}}, {shift_bits};")
        lines.append("    and.b32 n, n, 15;")
    lines.extend(
        [
            "    and.b32 t, n, 1; setp.ne.u32 p0, t, 0;",
            "    and.b32 t, n, 2; setp.ne.u32 p1, t, 0;",
            "    and.b32 t, n, 4; setp.ne.u32 p2, t, 0;",
            "    and.b32 t, n, 8; setp.ne.u32 p3, t, 0;",
            "    .reg .f32 s0, s1, s2, s3, s4, s5, s6, s7, u0, u1, u2, u3, v0, v1;",
        ]
    )
    h = [_f32_hex(v) for v in _NF4_CODEBOOK]
    for i in range(8):
        lines.append(f"    selp.f32 s{i}, {h[2 * i + 1]}, {h[2 * i]}, p0;")
    for i in range(4):
        lines.append(f"    selp.f32 u{i}, s{2 * i + 1}, s{2 * i}, p1;")
    for i in range(2):
        lines.append(f"    selp.f32 v{i}, u{2 * i + 1}, u{2 * i}, p2;")
    lines.append("    selp.f32 {$w0}, v1, v0, p3;")
    lines.append("}")
    return "\n".join(lines)


_NF4_PAIR_PTX: tuple[str, ...] = tuple(
    "{\n"
    + "    .reg .u32 n0, n1, t;\n"
    + "    .reg .pred p0, p1, p2, p3;\n"
    + "    .reg .f32 s0, s1, s2, s3, s4, s5, s6, s7, u0, u1, u2, u3, v0, v1;\n"
    + (
        "    and.b32 n0, {$r0}, 15;\n"
        if pair_i == 0
        else f"    shr.u32 n0, {{$r0}}, {pair_i * 8};\n    and.b32 n0, n0, 15;\n"
    )
    + f"    shr.u32 n1, {{$r0}}, {pair_i * 8 + 4};\n    and.b32 n1, n1, 15;\n"
    + "".join(
        [
            "    and.b32 t, n0, 1; setp.ne.u32 p0, t, 0;\n",
            "    and.b32 t, n0, 2; setp.ne.u32 p1, t, 0;\n",
            "    and.b32 t, n0, 4; setp.ne.u32 p2, t, 0;\n",
            "    and.b32 t, n0, 8; setp.ne.u32 p3, t, 0;\n",
            *[
                f"    selp.f32 s{i}, {_f32_hex(_NF4_CODEBOOK[2 * i + 1])}, {_f32_hex(_NF4_CODEBOOK[2 * i])}, p0;\n"
                for i in range(8)
            ],
            *[f"    selp.f32 u{i}, s{2 * i + 1}, s{2 * i}, p1;\n" for i in range(4)],
            *[f"    selp.f32 v{i}, u{2 * i + 1}, u{2 * i}, p2;\n" for i in range(2)],
            "    selp.f32 {$w0}, v1, v0, p3;\n",
            "    and.b32 t, n1, 1; setp.ne.u32 p0, t, 0;\n",
            "    and.b32 t, n1, 2; setp.ne.u32 p1, t, 0;\n",
            "    and.b32 t, n1, 4; setp.ne.u32 p2, t, 0;\n",
            "    and.b32 t, n1, 8; setp.ne.u32 p3, t, 0;\n",
            *[
                f"    selp.f32 s{i}, {_f32_hex(_NF4_CODEBOOK[2 * i + 1])}, {_f32_hex(_NF4_CODEBOOK[2 * i])}, p0;\n"
                for i in range(8)
            ],
            *[f"    selp.f32 u{i}, s{2 * i + 1}, s{2 * i}, p1;\n" for i in range(4)],
            *[f"    selp.f32 v{i}, u{2 * i + 1}, u{2 * i}, p2;\n" for i in range(2)],
            "    selp.f32 {$w1}, v1, v0, p3;\n",
        ]
    )
    + "}"
    for pair_i in range(4)
)


def _ops():
    """Return cached namespace of lazy CuTe DSL ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute as cute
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

    # ---- Global memory loads/stores (side-effecting) ----

    @dsl_user_op
    def ld_g_nc_v4(addr, *, l2_256b: bool = False, loc=None, ip=None):
        if not l2_256b:
            return ao.ld_global_nc_v4(cutlass.Uint64(addr), cutlass.Uint32, loc=loc, ip=ip)
        return arch.inline_ptx(
            "ld.global.nc.L2::256B.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v4_pred_z(addr, pred_u32, *, l2_256b: bool = False, loc=None, ip=None):
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0; mov.b32 {$w3}, 0; "
            f"@p ld.global.nc{l2}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}]; }}",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v2(addr, *, l2_256b: bool = False, loc=None, ip=None):
        if not l2_256b:
            return ao.ld_global_nc_v2(cutlass.Uint64(addr), cutlass.Uint32, loc=loc, ip=ip)
        return arch.inline_ptx(
            "ld.global.nc.L2::256B.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_l1na_v4(addr, *, l2_256b: bool = False, loc=None, ip=None):
        if not l2_256b:
            return ao.ld_global_nc_l1na_v4(cutlass.Uint64(addr), cutlass.Uint32, loc=loc, ip=ip)
        return arch.inline_ptx(
            "ld.global.nc.L1::no_allocate.L2::256B.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_l1na_v4_pred_z(addr, pred_u32, *, l2_256b: bool = False, loc=None, ip=None):
        l2 = ".L2::256B" if l2_256b else ""
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0; mov.b32 {$w3}, 0; "
            f"@p ld.global.nc.L1::no_allocate{l2}.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}]; }}",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_v8(addr, *, l2_256b: bool = True, loc=None, ip=None):
        return ao.ld_global_nc_v8(cutlass.Uint64(addr), cutlass.Uint32, l2_256b=l2_256b, loc=loc, ip=ip)

    @dsl_user_op
    def ld_g_v2_b32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0; mov.b32 {$w3}, 0; "
            "@p ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}]; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_f32_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; "
            "mov.f32 {$w0}, 0f00000000; mov.f32 {$w1}, 0f00000000; "
            "@p ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}]; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.b32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_b32_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.b32 {$w0}, 0; @p ld.global.b32 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32(addr, *, nc: bool = False, loc=None, ip=None):
        op_s = "ld.global.nc.f32" if nc else "ld.global.f32"
        return arch.inline_ptx(
            f"{op_s} {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f32_pred_z(addr, pred_u32, *, nc: bool = False, loc=None, ip=None):
        op_s = "ld.global.nc.f32" if nc else "ld.global.f32"
        return arch.inline_ptx(
            f"{{ .reg .pred p; setp.ne.u32 p, {{$r1}}, 0; mov.f32 {{$w0}}, 0f00000000; @p {op_s} {{$w0}}, [{{$r0}}]; }}",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u8(addr, *, nc: bool = False, loc=None, ip=None):
        op_s = "ld.global.nc.u8" if nc else "ld.global.u8"
        return arch.inline_ptx(
            f"{op_s} {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_u8_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.u32 {$w0}, 0; @p ld.global.nc.u8 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_ca_u8_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.u32 {$w0}, 0; @p ld.global.ca.u8 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16(addr, *, nc: bool = False, loc=None, ip=None):
        op_s = "ld.global.nc.u16" if nc else "ld.global.u16"
        return arch.inline_ptx(
            f"{op_s} {{$w0}}, [{{$r0}}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_u16_pred_z(addr, pred_u32, *, nc: bool = False, loc=None, ip=None):
        op_s = "ld.global.nc.u16" if nc else "ld.global.u16"
        return arch.inline_ptx(
            f"{{ .reg .pred p; setp.ne.u32 p, {{$r1}}, 0; mov.u16 {{$w0}}, 0; @p {op_s} {{$w0}}, [{{$r0}}]; }}",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_ca_u16_pred_z(addr, pred_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.u16 {$w0}, 0; @p ld.global.ca.u16 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_u64(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.nc.u64 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint64],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_b32(addr, r0, r1, r2, r3, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint64(addr),
                cutlass.Uint32(r0),
                cutlass.Uint32(r1),
                cutlass.Uint32(r2),
                cutlass.Uint32(r3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32(addr, f0, f1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(f0), cutlass.Float32(f1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_f32_pred(addr, f0, f1, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r3}, 0; @p st.global.v2.f32 [{$r0}], { {$r1}, {$r2} }; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(f0), cutlass.Float32(f1), cutlass.Uint32(pred_u32)],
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
    def st_g_b32_pred(addr, val, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r2}, 0; @p st.global.b32 [{$r0}], {$r1}; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val), cutlass.Uint32(pred_u32)],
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
    def st_g_f32_pred(addr, val, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r2}, 0; @p st.global.f32 [{$r0}], {$r1}; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val), cutlass.Uint32(pred_u32)],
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
    def st_g_u16_pred(addr, val, pred_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r2}, 0; @p st.global.u16 [{$r0}], {$r1}; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val), cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    # ---- Shared memory loads/stores (side-effecting) ----

    @dsl_user_op
    def ld_s_v4_b32(saddr, *, imm_off: int = 0, loc=None, ip=None):
        off = int(imm_off)
        addr_s = f"[{{$r0}}+{off}]" if off else "[{$r0}]"
        return arch.inline_ptx(
            f"ld.shared.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, {addr_s};",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_f32(saddr, *, imm_off: int = 0, loc=None, ip=None):
        off = int(imm_off)
        addr_s = f"[{{$r0}}+{off}]" if off else "[{$r0}]"
        return arch.inline_ptx(
            f"ld.shared.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, {addr_s};",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v2_b32(saddr, *, imm_off: int = 0, loc=None, ip=None):
        off = int(imm_off)
        addr_s = f"[{{$r0}}+{off}]" if off else "[{$r0}]"
        return arch.inline_ptx(
            f"ld.shared.v2.b32 {{ {{$w0}}, {{$w1}} }}, {addr_s};",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sync_threads_if_lt(a, b, *, loc=None, ip=None):
        """CTA-uniform predicated ``bar.sync 0`` when ``a < b`` (skips final-iter barrier without loop peeling)."""
        arch.inline_ptx(
            "{ .reg .pred p; setp.lt.u32 p, {$r0}, {$r1}; @p bar.sync 0; }",
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def read_tid_x_volatile(*, loc=None, ip=None):
        """Read ``%tid.x`` as a side-effecting op so LLVM does not hoist derived offsets out of K-loops."""
        from cutlass._mlir.dialects import llvm

        return cutlass.Uint32(
            llvm.inline_asm(
                cutlass.Uint32.mlir_type,
                [],
                "mov.u32 $0, %tid.x;",
                "=r",
                has_side_effects=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def cp_async_ca_zfill_off(saddr, gaddr, src_bytes, *, imm_off: int = 0, cp_size: int = 16, loc=None, ip=None):
        off = int(imm_off)
        addr_s = f"[{{$r0}}+{off}]" if off else "[{$r0}]"
        arch.inline_ptx(
            f"cp.async.ca.shared.global {addr_s}, [{{$r1}}], {int(cp_size)}, {{$r2}};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint64(gaddr), cutlass.Int32(src_bytes)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v4_b32(saddr, r0, r1, r2, r3, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(saddr),
                cutlass.Uint32(r0),
                cutlass.Uint32(r1),
                cutlass.Uint32(r2),
                cutlass.Uint32(r3),
            ],
            loc=loc,
            ip=ip,
        )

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

    @dsl_user_op
    def ld_s_u16(saddr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_u16(saddr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_u32(saddr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_u32(saddr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    # ---- Pure Arithmetic, Conversions & Dequant (has_side_effects=False) ----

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
    def add_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "add.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "mul.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def max_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "max.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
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
            "{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, {$r0}; cvt.rn.f16.f32 h1, {$r1}; mov.b32 {$w0}, {h0, h1}; }",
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

    @dsl_user_op
    def ue8m0_to_f32(sc_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .u32 bits; .reg .pred pz, pn; "
            "shl.b32 bits, {$r0}, 23; "
            "setp.eq.u32 pz, {$r0}, 0; selp.b32 bits, 0x00400000, bits, pz; "
            "setp.eq.u32 pn, {$r0}, 255; selp.b32 bits, 0x7FC00000, bits, pn; "
            "mov.b32 {$w0}, bits; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(sc_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ue8m0_to_bf16x2(sc_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .u32 bits; .reg .b16 h0; .reg .pred pz, pn; "
            "shl.b32 bits, {$r0}, 7; "
            "setp.eq.u32 pz, {$r0}, 0; selp.b32 bits, 0x0040, bits, pz; "
            "setp.eq.u32 pn, {$r0}, 255; selp.b32 bits, 0x7FC0, bits, pn; "
            "cvt.u16.u32 h0, bits; mov.b32 {$w0}, {h0, h0}; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(sc_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e4m3x2_u16_to_f32x2(h16, *, loc=None, ip=None):
        fp = ao.cvt_e4m3x2_f16x2(cutlass.Uint16(h16), loc=loc, ip=ip)
        return unpack_f16x2(fp, loc=loc, ip=ip)

    @dsl_user_op
    def e4m3x2_u16_to_bf16x2_pair(h16, *, loc=None, ip=None):
        """Decode packed E4M3x2 ``Uint16`` scales into two replicated ``bf16x2`` ``Uint32`` vectors."""
        fp = ao.cvt_e4m3x2_f16x2(cutlass.Uint16(h16), loc=loc, ip=ip)
        f0, f1 = unpack_f16x2(fp, loc=loc, ip=ip)
        return pack_bf16x2(f0, f0, loc=loc, ip=ip), pack_bf16x2(f1, f1, loc=loc, ip=ip)

    @dsl_user_op
    def e4m3x4_u32_to_f32x4(w_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 p0, p1, f0, f1; .reg .b32 fp; "
            "mov.b32 {p0, p1}, {$r0}; "
            "cvt.rn.f16x2.e4m3x2 fp, p0; mov.b32 {f0, f1}, fp; "
            "cvt.f32.f16 {$w0}, f0; cvt.f32.f16 {$w1}, f1; "
            "cvt.rn.f16x2.e4m3x2 fp, p1; mov.b32 {f0, f1}, fp; "
            "cvt.f32.f16 {$w2}, f0; cvt.f32.f16 {$w3}, f1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e2m1x8_u32_to_f32x8(w_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 p0, p1, f0, f1; .reg .b8 b0, b1, b2, b3; .reg .b32 fp; "
            "mov.b32 {p0, p1}, {$r0}; mov.b16 {b0, b1}, p0; mov.b16 {b2, b3}, p1; "
            "cvt.rn.f16x2.e2m1x2 fp, b0; mov.b32 {f0, f1}, fp; cvt.f32.f16 {$w0}, f0; cvt.f32.f16 {$w1}, f1; "
            "cvt.rn.f16x2.e2m1x2 fp, b1; mov.b32 {f0, f1}, fp; cvt.f32.f16 {$w2}, f0; cvt.f32.f16 {$w3}, f1; "
            "cvt.rn.f16x2.e2m1x2 fp, b2; mov.b32 {f0, f1}, fp; cvt.f32.f16 {$w4}, f0; cvt.f32.f16 {$w5}, f1; "
            "cvt.rn.f16x2.e2m1x2 fp, b3; mov.b32 {f0, f1}, fp; cvt.f32.f16 {$w6}, f0; cvt.f32.f16 {$w7}, f1; }",
            write_only_types=[cutlass.Float32] * 8,
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e2m1x8_u32_to_f32x8_scaled(w_u32, sc_f32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 p0, p1, f0, f1; .reg .b8 b0, b1, b2, b3; .reg .b32 fp; .reg .f32 t0, t1; "
            "mov.b32 {p0, p1}, {$r0}; mov.b16 {b0, b1}, p0; mov.b16 {b2, b3}, p1; "
            "cvt.rn.f16x2.e2m1x2 fp, b0; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w0}, t0, {$r1}; mul.f32 {$w1}, t1, {$r1}; "
            "cvt.rn.f16x2.e2m1x2 fp, b1; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w2}, t0, {$r1}; mul.f32 {$w3}, t1, {$r1}; "
            "cvt.rn.f16x2.e2m1x2 fp, b2; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w4}, t0, {$r1}; mul.f32 {$w5}, t1, {$r1}; "
            "cvt.rn.f16x2.e2m1x2 fp, b3; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w6}, t0, {$r1}; mul.f32 {$w7}, t1, {$r1}; }",
            write_only_types=[cutlass.Float32] * 8,
            read_only_args=[cutlass.Uint32(w_u32), cutlass.Float32(sc_f32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e2m1x4_u32_half_to_f32x4_scaled(w_u32, sc_f32, *, high: bool = False, loc=None, ip=None):
        sel_p = "p1" if high else "p0"
        return arch.inline_ptx(
            "{ .reg .b16 p0, p1, f0, f1; .reg .b8 b0, b1; .reg .b32 fp; .reg .f32 t0, t1; "
            f"mov.b32 {{p0, p1}}, {{$r0}}; mov.b16 {{b0, b1}}, {sel_p}; "
            "cvt.rn.f16x2.e2m1x2 fp, b0; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w0}, t0, {$r1}; mul.f32 {$w1}, t1, {$r1}; "
            "cvt.rn.f16x2.e2m1x2 fp, b1; mov.b32 {f0, f1}, fp; cvt.f32.f16 t0, f0; cvt.f32.f16 t1, f1; mul.f32 {$w2}, t0, {$r1}; mul.f32 {$w3}, t1, {$r1}; }",
            write_only_types=[cutlass.Float32] * 4,
            read_only_args=[cutlass.Uint32(w_u32), cutlass.Float32(sc_f32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def e4m3x2_u32_half_to_f32x2(w_u32, *, high: bool = False, loc=None, ip=None):
        sel_p = "p1" if high else "p0"
        return arch.inline_ptx(
            "{ .reg .b16 p0, p1, f0, f1; .reg .b32 fp; "
            f"mov.b32 {{p0, p1}}, {{$r0}}; cvt.rn.f16x2.e4m3x2 fp, {sel_p}; "
            "mov.b32 {f0, f1}, fp; cvt.f32.f16 {$w0}, f0; cvt.f32.f16 {$w1}, f1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def decode_nf4_pair_u32(w_u32, *, pair_idx: int = 0, loc=None, ip=None):
        return arch.inline_ptx(
            _NF4_PAIR_PTX[int(pair_idx)],
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    # ---- Branchless direct-to-bf16x2 Tier-2 GEMM dequant (NO FP16 round-trip!) ----

    @dsl_user_op
    def _nvfp4_byte_to_raw_bf16x2(w_u32, *, byte_idx: int = 0, loc=None, ip=None):
        sh = f"shr.u32 d0, {{$r0}}, {byte_idx * 8}; " if byte_idx else "mov.b32 d0, {$r0}; "
        return arch.inline_ptx(
            "{ .reg .b32 d0, d1, d2; "
            + sh
            + "shl.b32 d1, d0, 12; "
            + "lop3.b32 d2, d0, d1, 0xFFFF0000, 0xD8; "
            + "shl.b32 d1, d2, 12; "
            + "shl.b32 d2, d2, 6; "
            + "and.b32 d1, d1, 0x80008000; "
            + "lop3.b32 {$w0}, d1, d2, 0x01C001C0, 0xF8; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def dequant_nvfp4_u32_to_bf16x2x4(w_u32, sc_bf16x2, *, loc=None, ip=None):
        """Branchless direct E2M1x8 (``Uint32``) -> 4x scaled ``bf16x2`` (``lop3`` + ``arch_ops.mul_bf16x2``)."""
        cscale = cutlass.Uint32(0x7E807E80)
        b0 = ao.mul_bf16x2(
            ao.mul_bf16x2(_nvfp4_byte_to_raw_bf16x2(w_u32, byte_idx=0, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        b1 = ao.mul_bf16x2(
            ao.mul_bf16x2(_nvfp4_byte_to_raw_bf16x2(w_u32, byte_idx=1, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        b2 = ao.mul_bf16x2(
            ao.mul_bf16x2(_nvfp4_byte_to_raw_bf16x2(w_u32, byte_idx=2, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        b3 = ao.mul_bf16x2(
            ao.mul_bf16x2(_nvfp4_byte_to_raw_bf16x2(w_u32, byte_idx=3, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        return b0, b1, b2, b3

    @dsl_user_op
    def _mxfp8_pair_to_raw_bf16x2(w_u32, *, high: bool = False, loc=None, ip=None):
        """Unpack 2 E4M3FN bytes into pre-scaled ``bf16x2`` bits (multiply by ``2^120`` to finish).

        All 254 finite E4M3FN encodings (including subnormals) decode bit-exact; ``0x7F``/``0xFF``
        NaN encodings decode as ``±480.0`` (weights produced by ``pack_mxfp8_np`` are always finite).
        """
        prmt_sel = "0x4342" if high else "0x4140"
        return arch.inline_ptx(
            "{ .reg .b32 d0, d1, d2; "
            f"prmt.b32 d0, {{$r0}}, 0, {prmt_sel}; "
            "shl.b32 d1, d0, 8; "
            "shl.b32 d2, d0, 4; "
            "and.b32 d1, d1, 0x80008000; "
            "lop3.b32 {$w0}, d1, d2, 0x07F007F0, 0xF8; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(w_u32)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def dequant_mxfp8_u32_to_bf16x2x2(w_u32, sc_bf16x2, *, loc=None, ip=None):
        """Branchless direct E4M3x4 (``Uint32``) -> 2x scaled ``bf16x2`` (``prmt`` + ``lop3`` + ``arch_ops.mul_bf16x2``)."""
        cscale = cutlass.Uint32(0x7B807B80)
        b0 = ao.mul_bf16x2(
            ao.mul_bf16x2(_mxfp8_pair_to_raw_bf16x2(w_u32, high=False, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        b1 = ao.mul_bf16x2(
            ao.mul_bf16x2(_mxfp8_pair_to_raw_bf16x2(w_u32, high=True, loc=loc, ip=ip), cscale, loc=loc, ip=ip),
            sc_bf16x2,
            loc=loc,
            ip=ip,
        )
        return b0, b1

    # ---- Warp & Sub-Warp Butterfly Reduction ----

    @dsl_user_op
    def subwarp_reduce_sum(val, *, subwarp: int = 32, loc=None, ip=None):
        acc = cutlass.Float32(val)
        offs = (16, 8, 4, 2, 1) if subwarp == 32 else ((8, 4, 2, 1) if subwarp == 16 else (4, 2, 1))
        for off in offs:
            sh = ao.shfl_bfly_mask(acc, cutlass.Int32(off), mask=0xFFFFFFFF, mask_and_clamp=31, loc=loc, ip=ip)
            acc = add_f32(acc, sh, loc=loc, ip=ip)
        return acc

    # ---- Typed scalar load/store helpers (for GEMV/GEMM bias/epilogue/out) ----

    @dsl_user_op
    def load_elem_f32(addr, *, dt: str, nc: bool = False, loc=None, ip=None):
        if dt == "float32":
            return ld_g_f32(addr, nc=nc, loc=loc, ip=ip)
        h = ld_g_u16(addr, nc=nc, loc=loc, ip=ip)
        if dt == "bfloat16":
            return cvt_bf16_u16_to_f32(h, loc=loc, ip=ip)
        return cvt_f16_u16_to_f32(h, loc=loc, ip=ip)

    @dsl_user_op
    def load_elem_f32_pred_z(addr, pred_u32, *, dt: str, nc: bool = False, loc=None, ip=None):
        if dt == "float32":
            return ld_g_f32_pred_z(addr, pred_u32, nc=nc, loc=loc, ip=ip)
        h = ld_g_u16_pred_z(addr, pred_u32, nc=nc, loc=loc, ip=ip)
        if dt == "bfloat16":
            return cvt_bf16_u16_to_f32(h, loc=loc, ip=ip)
        return cvt_f16_u16_to_f32(h, loc=loc, ip=ip)

    @dsl_user_op
    def store_elem_f32(addr, val, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            st_g_f32(addr, val, loc=loc, ip=ip)
        elif dt == "bfloat16":
            st_g_u16(addr, cvt_f32_to_bf16_u16(val, loc=loc, ip=ip), loc=loc, ip=ip)
        else:
            st_g_u16(addr, cvt_f32_to_f16_u16(val, loc=loc, ip=ip), loc=loc, ip=ip)

    @dsl_user_op
    def store_elem_f32_pred(addr, val, pred_u32, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            st_g_f32_pred(addr, val, pred_u32, loc=loc, ip=ip)
        elif dt == "bfloat16":
            st_g_u16_pred(addr, cvt_f32_to_bf16_u16(val, loc=loc, ip=ip), pred_u32, loc=loc, ip=ip)
        else:
            st_g_u16_pred(addr, cvt_f32_to_f16_u16(val, loc=loc, ip=ip), pred_u32, loc=loc, ip=ip)

    @dsl_user_op
    def load_pair_f32(addr, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            return ld_g_v2_f32(addr, loc=loc, ip=ip)
        pk = ld_g_b32(addr, loc=loc, ip=ip)
        if dt == "bfloat16":
            return unpack_bf16x2(pk, loc=loc, ip=ip)
        return unpack_f16x2(pk, loc=loc, ip=ip)

    @dsl_user_op
    def load_pair_f32_pred_z(addr, pred_u32, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            return ld_g_v2_f32_pred_z(addr, pred_u32, loc=loc, ip=ip)
        pk = ld_g_b32_pred_z(addr, pred_u32, loc=loc, ip=ip)
        if dt == "bfloat16":
            return unpack_bf16x2(pk, loc=loc, ip=ip)
        return unpack_f16x2(pk, loc=loc, ip=ip)

    @dsl_user_op
    def store_pair_f32(addr, f0, f1, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            st_g_v2_f32(addr, f0, f1, loc=loc, ip=ip)
        elif dt == "bfloat16":
            st_g_b32(addr, pack_bf16x2(f0, f1, loc=loc, ip=ip), loc=loc, ip=ip)
        else:
            st_g_b32(addr, pack_f16x2(f0, f1, loc=loc, ip=ip), loc=loc, ip=ip)

    @dsl_user_op
    def store_pair_f32_pred(addr, f0, f1, pred_u32, *, dt: str, loc=None, ip=None):
        if dt == "float32":
            st_g_v2_f32_pred(addr, f0, f1, pred_u32, loc=loc, ip=ip)
        elif dt == "bfloat16":
            st_g_b32_pred(addr, pack_bf16x2(f0, f1, loc=loc, ip=ip), pred_u32, loc=loc, ip=ip)
        else:
            st_g_b32_pred(addr, pack_f16x2(f0, f1, loc=loc, ip=ip), pred_u32, loc=loc, ip=ip)

    # ---- Shared CuTe @cute.jit Device Helper: Quantized SMEM BF16 Row Dot Product ----

    @cute.jit
    def smem_bf16_row_dot(
        row: cutlass.Uint32,
        tir: cutlass.Uint32,
        k_dim: cutlass.Uint32,
        smem_base: cutlass.Uint32,
        w_ptr: cutlass.Uint64,
        s_ptr: cutlass.Uint64,
        fmt: cutlass.Constexpr[str],
        lanes_per_row: cutlass.Constexpr[int],
        vec_width: cutlass.Constexpr[int],
        prescale_nvfp4: cutlass.Constexpr[bool],
        l2_256b: cutlass.Constexpr[bool],
    ) -> cutlass.Float32:
        """Vectorized row dot product ``W[row, :] @ s_x[:]`` shared by ``sleek.quant`` and ``sleek.models``."""
        acc = cutlass.Float32(0.0)
        if cutlass.const_expr(fmt == "bf16"):
            k_shift = cutlass.const_expr(3 if vec_width == 4 else 2)
            elems = cutlass.const_expr(8 if vec_width == 4 else 4)
            k_step = cutlass.const_expr(lanes_per_row * elems)
            byte_step = cutlass.const_expr(k_step * 2)
            kidx = tir << cutlass.Uint32(k_shift)
            if kidx < k_dim:
                wp = w_ptr + ((cutlass.Uint64(row) * cutlass.Uint64(k_dim) + cutlass.Uint64(kidx)) << cutlass.Uint64(1))
                sp = smem_base + (kidx << cutlass.Uint32(1))
                while kidx < k_dim:
                    if cutlass.const_expr(vec_width == 4):
                        w0, w1, w2, w3 = ld_g_nc_v4(wp, l2_256b=l2_256b)
                        x0, x1, x2, x3 = ld_s_v4_b32(sp)
                        for wr, xr in ((w0, x0), (w1, x1), (w2, x2), (w3, x3)):
                            wa, wb = unpack_bf16x2(wr)
                            xa, xb = unpack_bf16x2(xr)
                            acc = fma_rn_f32(xa, wa, acc)
                            acc = fma_rn_f32(xb, wb, acc)
                    else:
                        w0, w1 = ld_g_nc_v2(wp, l2_256b=l2_256b)
                        x0, x1 = ld_s_v2_b32(sp)
                        for wr, xr in ((w0, x0), (w1, x1)):
                            wa, wb = unpack_bf16x2(wr)
                            xa, xb = unpack_bf16x2(xr)
                            acc = fma_rn_f32(xa, wa, acc)
                            acc = fma_rn_f32(xb, wb, acc)
                    wp = wp + cutlass.Uint64(byte_step)
                    sp = sp + cutlass.Uint32(byte_step)
                    kidx = kidx + cutlass.Uint32(k_step)
        elif cutlass.const_expr(fmt == "mxfp8"):
            k_step = cutlass.const_expr(lanes_per_row * 16)
            w_step = cutlass.const_expr(k_step)
            sc_step = cutlass.const_expr(lanes_per_row // 2)
            s_step = cutlass.const_expr(k_step * 2)
            kidx = tir << cutlass.Uint32(4)
            if kidx < k_dim:
                wp = w_ptr + cutlass.Uint64(row) * cutlass.Uint64(k_dim) + cutlass.Uint64(kidx)
                ngrp = k_dim >> cutlass.Uint32(5)
                scp = s_ptr + cutlass.Uint64(row) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(5))
                sp = smem_base + (kidx << cutlass.Uint32(1))
                while kidx < k_dim:
                    w0, w1, w2, w3 = ld_g_nc_v4(wp, l2_256b=l2_256b)
                    sc_u8 = ld_g_u8(scp, nc=True)
                    f_sc = ue8m0_to_f32(sc_u8)
                    f_ld = cutlass.Float32(0.0)
                    for hi in cutlass.range_constexpr(2):
                        wa_r = w0 if hi == 0 else w2
                        wb_r = w1 if hi == 0 else w3
                        x0, x1, x2, x3 = ld_s_v4_b32(sp + cutlass.Uint32(hi * 16))
                        fw0, fw1, fw2, fw3 = e4m3x4_u32_to_f32x4(wa_r)
                        xa, xb = unpack_bf16x2(x0)
                        f_ld = fma_rn_f32(xa, fw0, f_ld)
                        f_ld = fma_rn_f32(xb, fw1, f_ld)
                        xa, xb = unpack_bf16x2(x1)
                        f_ld = fma_rn_f32(xa, fw2, f_ld)
                        f_ld = fma_rn_f32(xb, fw3, f_ld)
                        fw4, fw5, fw6, fw7 = e4m3x4_u32_to_f32x4(wb_r)
                        xa, xb = unpack_bf16x2(x2)
                        f_ld = fma_rn_f32(xa, fw4, f_ld)
                        f_ld = fma_rn_f32(xb, fw5, f_ld)
                        xa, xb = unpack_bf16x2(x3)
                        f_ld = fma_rn_f32(xa, fw6, f_ld)
                        f_ld = fma_rn_f32(xb, fw7, f_ld)
                    acc = fma_rn_f32(f_ld, f_sc, acc)
                    wp = wp + cutlass.Uint64(w_step)
                    scp = scp + cutlass.Uint64(sc_step)
                    sp = sp + cutlass.Uint32(s_step)
                    kidx = kidx + cutlass.Uint32(k_step)
        else:
            # nvfp4: vw==4 loads 32 weights (2 groups of 16); vw==2 loads 16 weights (1 group of 16)
            k_shift = cutlass.const_expr(5 if vec_width == 4 else 4)
            elems = cutlass.const_expr(32 if vec_width == 4 else 16)
            k_step = cutlass.const_expr(lanes_per_row * elems)
            w_step = cutlass.const_expr(k_step // 2)
            sc_step = cutlass.const_expr(k_step // 16)
            s_step = cutlass.const_expr(k_step * 2)
            kidx = tir << cutlass.Uint32(k_shift)
            if kidx < k_dim:
                half_k = k_dim >> cutlass.Uint32(1)
                ngrp = k_dim >> cutlass.Uint32(4)
                wp = w_ptr + cutlass.Uint64(row) * cutlass.Uint64(half_k) + cutlass.Uint64(kidx >> cutlass.Uint32(1))
                scp = s_ptr + cutlass.Uint64(row) * cutlass.Uint64(ngrp) + cutlass.Uint64(kidx >> cutlass.Uint32(4))
                sp = smem_base + (kidx << cutlass.Uint32(1))
                while kidx < k_dim:
                    if cutlass.const_expr(vec_width == 4):
                        w0, w1, w2, w3 = ld_g_nc_v4(wp, l2_256b=l2_256b)
                        h_sc = ld_g_u16(scp, nc=True)
                        f_sc0, f_sc1 = e4m3x2_u16_to_f32x2(h_sc)
                        for gi in cutlass.range_constexpr(2):
                            ga = w0 if gi == 0 else w2
                            gb = w1 if gi == 0 else w3
                            f_sc = f_sc0 if gi == 0 else f_sc1
                            if cutlass.const_expr(prescale_nvfp4):
                                for hi in cutlass.range_constexpr(2):
                                    wreg = ga if hi == 0 else gb
                                    x0, x1, x2, x3 = ld_s_v4_b32(sp + cutlass.Uint32((gi * 2 + hi) * 16))
                                    fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = e2m1x8_u32_to_f32x8_scaled(wreg, f_sc)
                                    xa, xb = unpack_bf16x2(x0)
                                    acc = fma_rn_f32(xa, fw0, acc)
                                    acc = fma_rn_f32(xb, fw1, acc)
                                    xa, xb = unpack_bf16x2(x1)
                                    acc = fma_rn_f32(xa, fw2, acc)
                                    acc = fma_rn_f32(xb, fw3, acc)
                                    xa, xb = unpack_bf16x2(x2)
                                    acc = fma_rn_f32(xa, fw4, acc)
                                    acc = fma_rn_f32(xb, fw5, acc)
                                    xa, xb = unpack_bf16x2(x3)
                                    acc = fma_rn_f32(xa, fw6, acc)
                                    acc = fma_rn_f32(xb, fw7, acc)
                            else:
                                f_ld = cutlass.Float32(0.0)
                                for hi in cutlass.range_constexpr(2):
                                    wreg = ga if hi == 0 else gb
                                    x0, x1, x2, x3 = ld_s_v4_b32(sp + cutlass.Uint32((gi * 2 + hi) * 16))
                                    fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = e2m1x8_u32_to_f32x8(wreg)
                                    xa, xb = unpack_bf16x2(x0)
                                    f_ld = fma_rn_f32(xa, fw0, f_ld)
                                    f_ld = fma_rn_f32(xb, fw1, f_ld)
                                    xa, xb = unpack_bf16x2(x1)
                                    f_ld = fma_rn_f32(xa, fw2, f_ld)
                                    f_ld = fma_rn_f32(xb, fw3, f_ld)
                                    xa, xb = unpack_bf16x2(x2)
                                    f_ld = fma_rn_f32(xa, fw4, f_ld)
                                    f_ld = fma_rn_f32(xb, fw5, f_ld)
                                    xa, xb = unpack_bf16x2(x3)
                                    f_ld = fma_rn_f32(xa, fw6, f_ld)
                                    f_ld = fma_rn_f32(xb, fw7, f_ld)
                                acc = fma_rn_f32(f_ld, f_sc, acc)
                    else:
                        w0, w1 = ld_g_nc_v2(wp, l2_256b=l2_256b)
                        sc_u32 = ld_g_u8(scp, nc=True)
                        f_sc0, _ = e4m3x2_u16_to_f32x2(cutlass.Uint16(sc_u32))
                        if cutlass.const_expr(prescale_nvfp4):
                            for hi in cutlass.range_constexpr(2):
                                wreg = w0 if hi == 0 else w1
                                x0, x1, x2, x3 = ld_s_v4_b32(sp + cutlass.Uint32(hi * 16))
                                fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = e2m1x8_u32_to_f32x8_scaled(wreg, f_sc0)
                                xa, xb = unpack_bf16x2(x0)
                                acc = fma_rn_f32(xa, fw0, acc)
                                acc = fma_rn_f32(xb, fw1, acc)
                                xa, xb = unpack_bf16x2(x1)
                                acc = fma_rn_f32(xa, fw2, acc)
                                acc = fma_rn_f32(xb, fw3, acc)
                                xa, xb = unpack_bf16x2(x2)
                                acc = fma_rn_f32(xa, fw4, acc)
                                acc = fma_rn_f32(xb, fw5, acc)
                                xa, xb = unpack_bf16x2(x3)
                                acc = fma_rn_f32(xa, fw6, acc)
                                acc = fma_rn_f32(xb, fw7, acc)
                        else:
                            f_ld = cutlass.Float32(0.0)
                            for hi in cutlass.range_constexpr(2):
                                wreg = w0 if hi == 0 else w1
                                x0, x1, x2, x3 = ld_s_v4_b32(sp + cutlass.Uint32(hi * 16))
                                fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7 = e2m1x8_u32_to_f32x8(wreg)
                                xa, xb = unpack_bf16x2(x0)
                                f_ld = fma_rn_f32(xa, fw0, f_ld)
                                f_ld = fma_rn_f32(xb, fw1, f_ld)
                                xa, xb = unpack_bf16x2(x1)
                                f_ld = fma_rn_f32(xa, fw2, f_ld)
                                f_ld = fma_rn_f32(xb, fw3, f_ld)
                                xa, xb = unpack_bf16x2(x2)
                                f_ld = fma_rn_f32(xa, fw4, f_ld)
                                f_ld = fma_rn_f32(xb, fw5, f_ld)
                                xa, xb = unpack_bf16x2(x3)
                                f_ld = fma_rn_f32(xa, fw6, f_ld)
                                f_ld = fma_rn_f32(xb, fw7, f_ld)
                            acc = fma_rn_f32(f_ld, f_sc0, acc)
                    wp = wp + cutlass.Uint64(w_step)
                    scp = scp + cutlass.Uint64(sc_step)
                    sp = sp + cutlass.Uint32(s_step)
                    kidx = kidx + cutlass.Uint32(k_step)
        return acc

    for name, fn in list(locals().items()):
        if not name.startswith("_") and callable(fn):
            setattr(ns, name, fn)

    _OPS_CACHE = ns
    return ns
