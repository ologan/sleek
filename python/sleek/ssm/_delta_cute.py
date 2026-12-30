# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Kernels for Gated DeltaNet & Gated DeltaProduct.

GDN is literally GDP with ``n_h = 1, gqa = 1`` (plus an explicit ``pad_resets_state`` toggle
when ``has_doc_id=True`` so GDN ``doc_id < 0`` resets state while GDP ``doc_id < 0`` leaves
state untouched). All kernels compile via Layer-2 ``compile_cute_factory_aot`` with:
  - ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``,
    and ``sm_107f``
  - ``0`` floating-point atomics (deterministic ascending reductions; CUDAGraph-safe monotonic
    integer ticket barrier with L1-bypass ``.cg`` loads/stores for GQA ``gated_norm``)
  - Native Blackwell Programmatic Dependent Launch (PDL) with ``pdl=False`` opt-out
  - ``<= 34 KiB`` static shared memory

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_OPS_CACHE = None
_CHUNK_JIT_CACHE = None

_VALID_IO_DTYPES = ("bfloat16", "float16")
_VALID_SCALAR_DTYPES = ("float32", "bfloat16", "float16")
_VALID_DK = (32, 64, 128)
_VALID_DV = (16, 32, 64, 128)
_VALID_NH = (1, 2, 3, 4)
_VALID_CHUNK_SIZES = (32, 64)
_VALID_STATE_REC_BV_TILES = (16, 32)


def _norm_io_dtype(dt: str, fn: str) -> str:
    s = str(dt).strip().lower()
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    if s in ("f16", "fp16", "float16"):
        return "float16"
    raise ValueError(f"{fn}: io_dtype must be 'bfloat16' or 'float16', got {dt!r}")


def _norm_scalar_dtype(dt: str, name: str, fn: str) -> str:
    s = str(dt).strip().lower()
    if s in ("f32", "fp32", "float32"):
        return "float32"
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    if s in ("f16", "fp16", "float16"):
        return "float16"
    raise ValueError(f"{fn}: {name} must be float32, bfloat16, or float16, got {dt!r}")


def _delta_step_k_slices(d_k: int, d_v: int) -> int:
    """Return ``k_slices`` ensuring ``k_slices * d_v >= d_k`` and ``d_k // k_slices <= 32``."""
    if d_v == 16:
        return 8 if d_k == 128 else 4
    if d_v == 32:
        return 2 if d_k == 32 else 4
    return 4 if d_k == 128 else 2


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
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    # --- Global loads / stores (side-effecting; never mark has_side_effects=False) ---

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
    def ld_g_nc_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.nc.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_bf16_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.global.u16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_bf16_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.global.nc.u16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_f16_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.global.u16 h, [{$r0}]; cvt.f32.f16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_nc_f16_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.global.nc.u16 h, [{$r0}]; cvt.f32.f16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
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
    def ld_g_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.b32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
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
    def ld_g_v4_f32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v2_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_v4_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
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
    def st_g_bf16_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.global.u16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f16_f32(addr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.global.u16 [{$r0}], h; }",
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
    def st_g_v2_f32(addr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(v0), cutlass.Float32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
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
    def copy_g_u16(src_addr, dst_addr, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h; ld.global.u16 h, [{$r0}]; st.global.u16 [{$r1}], h; }",
            read_only_args=[cutlass.Uint64(src_addr), cutlass.Uint64(dst_addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def copy_g_b32(src_addr, dst_addr, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b32 v; ld.global.b32 v, [{$r0}]; st.global.b32 [{$r1}], v; }",
            read_only_args=[cutlass.Uint64(src_addr), cutlass.Uint64(dst_addr)],
            loc=loc,
            ip=ip,
        )

    # --- Shared memory loads / stores (side-effecting) ---

    @dsl_user_op
    def ld_s_f32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_s32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_s32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.s32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Int32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_u32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_u32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v4_b32(saddr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(saddr),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v2_b32(saddr, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_u16_lo_hi(saddr0, saddr1, packed_b32, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r2}; st.shared.u16 [{$r0}], h0; st.shared.u16 [{$r1}], h1; }",
            read_only_args=[cutlass.Uint32(saddr0), cutlass.Uint32(saddr1), cutlass.Uint32(packed_b32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_bf16_f32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.shared.u16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f16_f32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.shared.u16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    # --- Pure arithmetic & conversion intrinsics (ALWAYS has_side_effects=False) ---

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
    def lg2_approx_f32(x, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "lg2.approx.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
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

    @dsl_user_op
    def round_bf16_f32(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r0}; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def round_f16_f32(val, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r0}; cvt.f32.f16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(val)],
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
    def pack_f16x2(lo, hi, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2(packed, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 lo, hi; shl.b32 lo, {$r0}, 16; and.b32 hi, {$r0}, 0xFFFF0000; mov.b32 {$w0}, lo; mov.b32 {$w1}, hi; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(packed)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(packed, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(packed)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_down_f32(val, offset, *, loc=None, ip=None):
        return _arch.shuffle_sync_down(
            cutlass.Float32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31, loc=loc, ip=ip
        )

    @dsl_user_op
    def shfl_down_s32(val, offset, *, loc=None, ip=None):
        return _arch.shuffle_sync_down(
            cutlass.Int32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31, loc=loc, ip=ip
        )

    @dsl_user_op
    def shfl_up_f32(val, offset, *, loc=None, ip=None):
        return _arch.shuffle_sync_up(
            cutlass.Float32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=0, loc=loc, ip=ip
        )

    @dsl_user_op
    def shfl_up_s32(val, offset, *, loc=None, ip=None):
        return _arch.shuffle_sync_up(
            cutlass.Int32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=0, loc=loc, ip=ip
        )

    # --- Composite FP32 math helpers (exact parity with GDP/GDN specs) ---

    def ld_scalar(addr, dt: str, nc: bool = False):
        if dt == "float32":
            return ld_g_nc_f32(addr) if nc else ld_g_f32(addr)
        if dt == "bfloat16":
            return ld_g_nc_bf16_f32(addr) if nc else ld_g_bf16_f32(addr)
        return ld_g_nc_f16_f32(addr) if nc else ld_g_f16_f32(addr)

    def st_scalar(addr, val, dt: str):
        if dt == "float32":
            st_g_f32(addr, val)
        elif dt == "bfloat16":
            st_g_bf16_f32(addr, val)
        else:
            st_g_f16_f32(addr, val)

    def round_io(val, dt: str):
        return round_bf16_f32(val) if dt == "bfloat16" else round_f16_f32(val)

    def pack_io2(lo, hi, dt: str):
        return pack_bf16x2(lo, hi) if dt == "bfloat16" else pack_f16x2(lo, hi)

    def unpack_io2(packed, dt: str):
        return unpack_bf16x2(packed) if dt == "bfloat16" else unpack_f16x2(packed)

    def st_s_io(saddr, val, dt: str):
        if dt == "bfloat16":
            st_s_bf16_f32(saddr, val)
        else:
            st_s_f16_f32(saddr, val)

    def ld_g_f32_off(addr, byte_off: int):
        imm = int(byte_off)
        asm = f"ld.global.f32 {{$w0}}, [{{$r0}}+{imm}];" if imm else "ld.global.f32 {$w0}, [{$r0}];"

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def st_g_f32_off(addr, byte_off: int, val):
        imm = int(byte_off)
        asm = f"st.global.f32 [{{$r0}}+{imm}], {{$r1}};" if imm else "st.global.f32 [{$r0}], {$r1};"

        @dsl_user_op
        def _op(a, v, *, loc=None, ip=None):
            _arch.inline_ptx(
                asm,
                read_only_args=[cutlass.Uint64(a), cutlass.Float32(v)],
                loc=loc,
                ip=ip,
            )

        _op(addr, val)

    def ld_g_bf16_f32_off(addr, byte_off: int):
        imm = int(byte_off)

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            if imm:
                return _arch.inline_ptx(
                    f"{{ .reg .b16 h; ld.global.u16 h, [{{$r0}}+{imm}]; cvt.f32.bf16 {{$w0}}, h; }}",
                    write_only_types=[cutlass.Float32],
                    read_only_args=[cutlass.Uint64(a)],
                    loc=loc,
                    ip=ip,
                )
            return _arch.inline_ptx(
                "{ .reg .b16 h; ld.global.u16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def st_g_bf16_f32_off(addr, byte_off: int, val):
        imm = int(byte_off)

        @dsl_user_op
        def _op(a, v, *, loc=None, ip=None):
            if imm:
                _arch.inline_ptx(
                    f"{{ .reg .b16 h; cvt.rn.bf16.f32 h, {{$r1}}; st.global.u16 [{{$r0}}+{imm}], h; }}",
                    read_only_args=[cutlass.Uint64(a), cutlass.Float32(v)],
                    loc=loc,
                    ip=ip,
                )
            else:
                _arch.inline_ptx(
                    "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.global.u16 [{$r0}], h; }",
                    read_only_args=[cutlass.Uint64(a), cutlass.Float32(v)],
                    loc=loc,
                    ip=ip,
                )

        _op(addr, val)

    def ld_s_f32_off(saddr, byte_off: int):
        imm = int(byte_off)
        asm = f"ld.shared.f32 {{$w0}}, [{{$r0}}+{imm}];" if imm else "ld.shared.f32 {$w0}, [{$r0}];"

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32],
                read_only_args=[cutlass.Uint32(a)],
                loc=loc,
                ip=ip,
            )

        return _op(saddr)

    def safe_exp_f32(x, mask=None):
        v = cutlass.select_(mask, x, cutlass.Float32(0.0)) if mask is not None else x
        c = ao.min_nan_f32(v, cutlass.Float32(80.0))
        res = ex2_ftz_f32(c * cutlass.Float32(1.4426950408889634))
        return cutlass.select_(mask, res, cutlass.Float32(0.0)) if mask is not None else res

    def gdp_softplus_f32(x):
        xc = max_f32(x, cutlass.Float32(-60.0))
        e = ao.ex2_noftz_f32(xc * cutlass.Float32(1.4426950408889634))
        sp = lg2_approx_f32(e + cutlass.Float32(1.0)) * cutlass.Float32(0.6931471805599453)
        return cutlass.select_(x > cutlass.Float32(20.0), x, sp)

    def gdp_sigmoid_f32(x):
        nx = max_f32(min_f32(cutlass.Float32(0.0) - x, cutlass.Float32(60.0)), cutlass.Float32(-60.0))
        e = ao.ex2_noftz_f32(nx * cutlass.Float32(1.4426950408889634))
        return rcp_rn_f32(e + cutlass.Float32(1.0))

    @dsl_user_op
    def _mask_neginf_zero_f32(x, y, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p_ninf; setp.eq.f32 p_ninf, {$r0}, 0fFF800000; selp.f32 {$w0}, 0f00000000, {$r1}, p_ninf; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x), cutlass.Float32(y)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    def gdp_silu_f32(x):
        return _mask_neginf_zero_f32(x, x * gdp_sigmoid_f32(x))

    def gdp_exp_alog_f32(a_log):
        c = min_f32(a_log, cutlass.Float32(80.0))
        return ao.ex2_noftz_f32(c * cutlass.Float32(1.4426950408889634))

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_nc_f32 = ld_g_nc_f32
    ns.ld_g_bf16_f32 = ld_g_bf16_f32
    ns.ld_g_nc_bf16_f32 = ld_g_nc_bf16_f32
    ns.ld_g_f16_f32 = ld_g_f16_f32
    ns.ld_g_nc_f16_f32 = ld_g_nc_f16_f32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_b32 = ld_g_b32
    ns.ld_g_v2_f32 = ld_g_v2_f32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.ld_g_v4_b32 = ld_g_v4_b32
    ns.st_g_f32 = st_g_f32
    ns.st_g_bf16_f32 = st_g_bf16_f32
    ns.st_g_f16_f32 = st_g_f16_f32
    ns.st_g_b32 = st_g_b32
    ns.st_g_v2_f32 = st_g_v2_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.copy_g_u16 = copy_g_u16
    ns.copy_g_b32 = copy_g_b32
    ns.ld_s_f32 = ld_s_f32
    ns.st_s_f32 = st_s_f32
    ns.ld_s_s32 = ld_s_s32
    ns.st_s_s32 = st_s_s32
    ns.ld_s_u32 = ld_s_u32
    ns.st_s_u32 = st_s_u32
    ns.st_s_v4_b32 = st_s_v4_b32
    ns.st_s_v2_b32 = st_s_v2_b32
    ns.st_s_u16_lo_hi = st_s_u16_lo_hi
    ns.st_s_bf16_f32 = st_s_bf16_f32
    ns.st_s_f16_f32 = st_s_f16_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.rcp_rn_f32 = rcp_rn_f32
    ns.lg2_approx_f32 = lg2_approx_f32
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.min_f32 = min_f32
    ns.max_f32 = max_f32
    ns.round_bf16_f32 = round_bf16_f32
    ns.round_f16_f32 = round_f16_f32
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.shfl_down_f32 = shfl_down_f32
    ns.shfl_down_s32 = shfl_down_s32
    ns.shfl_up_f32 = shfl_up_f32
    ns.shfl_up_s32 = shfl_up_s32
    ns.ld_scalar = ld_scalar
    ns.st_scalar = st_scalar
    ns.round_io = round_io
    ns.pack_io2 = pack_io2
    ns.unpack_io2 = unpack_io2
    ns.st_s_io = st_s_io
    ns.ld_g_f32_off = ld_g_f32_off
    ns.st_g_f32_off = st_g_f32_off
    ns.ld_g_bf16_f32_off = ld_g_bf16_f32_off
    ns.st_g_bf16_f32_off = st_g_bf16_f32_off
    ns.ld_s_f32_off = ld_s_f32_off
    ns.safe_exp_f32 = safe_exp_f32
    ns.gdp_softplus_f32 = gdp_softplus_f32
    ns.gdp_sigmoid_f32 = gdp_sigmoid_f32
    ns.gdp_silu_f32 = gdp_silu_f32
    ns.gdp_exp_alog_f32 = gdp_exp_alog_f32

    _add_chunk_ops(ns, cutlass, _arch, dsl_user_op, ao)

    _OPS_CACHE = ns
    _chunk_jit_helpers()
    return ns


# ---------------------------------------------------------------------------
# 1. Unified O(1) Decode Kernel: delta_step (GDN step + GDP step + fused_gates + gated_norm)
# ---------------------------------------------------------------------------


def make_delta_step_kernel(
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    g_dtype: str = "float32",
    beta_dtype: str = "float32",
    commit_state: bool = True,
    fused_gates: bool = False,
    gate_param_dtype: str = "float32",
    gated_norm: bool = False,
    norm_before_gate: bool = False,
    norm_w_dtype: str = "bfloat16",
    pdl: bool = True,
    has_slot_ids: bool = False,
    state_dtype: str = "float32",
):
    """Build ``@cute.jit`` factory for unified O(1) HBM-SOL GDN/GDP single-token decode step.

    Loads ``state[num_slots, Hv, DK, DV]`` (FP32 or opt-in BF16 via ``state_dtype="bfloat16"``)
    ONCE into compile-time-unrolled scalar FP32 SSA registers
    (``cutlass.range_constexpr(rows_per_thr)`` -> 0 B stack spills), runs all ``n_h`` Householder
    steps in-register with fused ``v_hat[j+1]`` / ``o_part``, optionally commits updated state,
    optionally fuses gate projections (``fused_gates=True``), optionally fuses CUDAGraph-safe
    deterministic Gated Group RMSNorm across GQA heads (``gated_norm=True``), and optionally
    indexes ``state`` indirectly via ``slot_ids: int32[B]`` (``has_slot_ids=True``, skipping
    state I/O, zeroing ``out[b]``, and uniformly skipping ``bar_slots`` across all ``Hv`` CTAs
    for masked/OOB slots while still flowing through ``griddepcontrol_launch_dependents()``).
    """
    fn = "make_delta_step_kernel"
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in _VALID_DV:
        raise ValueError(f"{fn}: d_v must be in {_VALID_DV}, got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    g_norm = _norm_scalar_dtype(g_dtype, "g_dtype", fn)
    b_norm = _norm_scalar_dtype(beta_dtype, "beta_dtype", fn)
    gp_norm = _norm_scalar_dtype(gate_param_dtype, "gate_param_dtype", fn)
    nw_norm = _norm_scalar_dtype(norm_w_dtype, "norm_w_dtype", fn)
    st_norm = _norm_scalar_dtype(state_dtype, "state_dtype", fn)
    if st_norm not in ("float32", "bfloat16"):
        raise ValueError(f"{fn}: state_dtype must be 'float32' or 'bfloat16', got {state_dtype!r}")
    commit_f = bool(commit_state)
    fused_f = bool(fused_gates)
    gnorm_f = bool(gated_norm)
    nbg_f = bool(norm_before_gate)
    use_pdl = bool(pdl)
    slots_f = bool(has_slot_ids)
    st_bf16 = st_norm == "bfloat16"
    st_shift = 1 if st_bf16 else 2
    st_row_bytes = DV * (2 if st_bf16 else 4)

    k_slices = _delta_step_k_slices(DK, DV)
    threads = k_slices * DV
    rows_per_thr = DK // k_slices
    dv_mask = DV - 1
    dv_shift = {16: 4, 32: 5, 64: 6, 128: 7}[DV]
    g_shift = 2 if g_norm == "float32" else 1
    b_shift = 2 if b_norm == "float32" else 1
    gp_shift = 2 if gp_norm == "float32" else 1
    nw_shift = 2 if nw_norm == "float32" else 1
    ss_slots = 16 if DV == 16 else (2 if DV == 64 else (4 if DV == 128 else 1))

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.jit
    def _emit_step_compute(
        q_ptr,
        k_ptr,
        v_ptr,
        g_or_a_ptr,
        beta_or_b_ptr,
        alog_ptr,
        dtbias_ptr,
        state_ptr,
        out_ptr,
        z_ptr,
        norm_w_ptr,
        part_ss_ptr,
        bar_slots_ptr,
        scale_f,
        beta_scale_f,
        eps_f,
        Hk,
        Hv,
        gqa,
        bhv,
        b_idx,
        hv_idx,
        hk_idx,
        bhk,
        slot_u,
        tid,
        j_col,
        ks_idx,
        sq_base,
        sk_base,
        sv_base,
        sbeta_base,
        sred_base,
        sred_out_base,
        srstd_base,
        sss_base,
    ):
        # Cooperative load of pre-scaled sQ[0..DK-1] and sK[0..nh*DK-1]
        if tid < cutlass.Uint32(DK):
            q_addr = q_ptr + ((cutlass.Uint64(bhk) * cutlass.Uint64(DK) + cutlass.Uint64(tid)) << cutlass.Uint64(1))
            q_val = op.ld_scalar(q_addr, io_norm) * scale_f
            op.st_s_f32(sq_base + (tid << cutlass.Uint32(2)), q_val)
            for hh in cutlass.range_constexpr(nh):
                k_row = cutlass.Uint64(b_idx * cutlass.Uint32(nh) + cutlass.Uint32(hh)) * cutlass.Uint64(Hk) + cutlass.Uint64(hk_idx)
                k_addr = k_ptr + ((k_row * cutlass.Uint64(DK) + cutlass.Uint64(tid)) << cutlass.Uint64(1))
                k_val = op.ld_scalar(k_addr, io_norm)
                op.st_s_f32(sk_base + cutlass.Uint32(hh * DK * 4) + (tid << cutlass.Uint32(2)), k_val)

        # Cooperative load of sV[0..nh*DV-1] (ks_idx == 0) and sBeta[0..nh-1] (tid < nh)
        if ks_idx == cutlass.Uint32(0):
            for hh in cutlass.range_constexpr(nh):
                bv_row = cutlass.Uint64(b_idx * cutlass.Uint32(nh) + cutlass.Uint32(hh)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv_idx)
                v_addr = v_ptr + ((bv_row * cutlass.Uint64(DV) + cutlass.Uint64(j_col)) << cutlass.Uint64(1))
                op.st_s_f32(sv_base + cutlass.Uint32(hh * DV * 4) + (j_col << cutlass.Uint32(2)), op.ld_scalar(v_addr, io_norm))
        if tid < cutlass.Uint32(nh):
            bv_row = cutlass.Uint64(b_idx * cutlass.Uint32(nh) + tid) * cutlass.Uint64(Hv) + cutlass.Uint64(hv_idx)
            b_raw = op.ld_scalar(beta_or_b_ptr + (bv_row << cutlass.Uint64(b_shift)), b_norm)
            if cutlass.const_expr(fused_f):
                b_val = op.gdp_sigmoid_f32(b_raw) * beta_scale_f
            else:
                b_val = b_raw
            op.st_s_f32(sbeta_base + (tid << cutlass.Uint32(2)), b_val)

        # Gate prologue: fused in-register computation or load precomputed g -> alpha
        if cutlass.const_expr(fused_f):
            a_addr = g_or_a_ptr + (cutlass.Uint64(bhv) << cutlass.Uint64(g_shift))
            a_val = op.ld_scalar(a_addr, g_norm)
            p_off = cutlass.Uint64(hv_idx) << cutlass.Uint64(gp_shift)
            al_val = op.ld_scalar(alog_ptr + p_off, gp_norm, nc=True)
            dt_val = op.ld_scalar(dtbias_ptr + p_off, gp_norm, nc=True)
            sp_val = op.gdp_softplus_f32(a_val + dt_val)
            g_val = cutlass.Float32(0.0) - (op.gdp_exp_alog_f32(al_val) * sp_val)
            alpha = op.safe_exp_f32(g_val)
        else:
            g_addr = g_or_a_ptr + (cutlass.Uint64(bhv) << cutlass.Uint64(g_shift))
            g_val = op.ld_scalar(g_addr, g_norm)
            alpha = op.safe_exp_f32(g_val)

        # Thread's base pointers into state[slot_u, hv_idx, ks*rows_per_thr, j_col], sK, sQ, sV
        st_bhv = cutlass.Uint64(slot_u) * cutlass.Uint64(Hv) + cutlass.Uint64(hv_idx)
        st_elem = (
            st_bhv * cutlass.Uint64(DK * DV)
            + cutlass.Uint64(ks_idx * cutlass.Uint32(rows_per_thr * DV) + j_col)
        )
        st_base = state_ptr + (st_elem << cutlass.Uint64(st_shift))
        sk_half = sk_base + ks_idx * cutlass.Uint32(rows_per_thr * 4)
        sq_half = sq_base + ks_idx * cutlass.Uint32(rows_per_thr * 4)
        sv_j = sv_base + (j_col << cutlass.Uint32(2))

        cute.arch.barrier()

        # Pass 0: Load state ONCE into unrolled FP32 SSA registers, decay by alpha, fuse step-0 v_hat
        h_regs = []
        vhat = cutlass.Float32(0.0)
        for r in cutlass.range_constexpr(rows_per_thr):
            if cutlass.const_expr(st_bf16):
                h_r = op.ld_g_bf16_f32_off(st_base, r * st_row_bytes) * alpha
            else:
                h_r = op.ld_g_f32_off(st_base, r * st_row_bytes) * alpha
            k_r = op.ld_s_f32_off(sk_half, r * 4)
            vhat = op.fma_rn_f32(k_r, h_r, vhat)
            h_regs.append(h_r)

        # Unrolled Householder steps 0..nh-1 purely in registers
        opart = cutlass.Float32(0.0)
        for hh in cutlass.range_constexpr(nh):
            op.st_s_f32(sred_base + (tid << cutlass.Uint32(2)), vhat)
            cute.arch.barrier()

            sred_j = sred_base + (j_col << cutlass.Uint32(2))
            vhat_sum = op.ld_s_f32_off(sred_j, 0)
            for s in cutlass.range_constexpr(1, k_slices):
                vhat_sum = vhat_sum + op.ld_s_f32_off(sred_j, s * DV * 4)
            beta_hh = op.ld_s_f32_off(sbeta_base, hh * 4)
            v_hh = op.ld_s_f32_off(sv_j, hh * DV * 4)
            delta = beta_hh * (v_hh - vhat_sum)

            if cutlass.const_expr(hh < nh - 1):
                vhat = cutlass.Float32(0.0)
                for r in cutlass.range_constexpr(rows_per_thr):
                    k_cur = op.ld_s_f32_off(sk_half, hh * DK * 4 + r * 4)
                    k_nxt = op.ld_s_f32_off(sk_half, (hh + 1) * DK * 4 + r * 4)
                    h_new = op.fma_rn_f32(k_cur, delta, h_regs[r])
                    h_regs[r] = h_new
                    vhat = op.fma_rn_f32(k_nxt, h_new, vhat)
                cute.arch.barrier()
            else:
                opart = cutlass.Float32(0.0)
                for r in cutlass.range_constexpr(rows_per_thr):
                    k_cur = op.ld_s_f32_off(sk_half, hh * DK * 4 + r * 4)
                    q_cur = op.ld_s_f32_off(sq_half, r * 4)
                    h_new = op.fma_rn_f32(k_cur, delta, h_regs[r])
                    if cutlass.const_expr(commit_f):
                        if cutlass.const_expr(st_bf16):
                            op.st_g_bf16_f32_off(st_base, r * st_row_bytes, h_new)
                        else:
                            op.st_g_f32_off(st_base, r * st_row_bytes, h_new)
                    opart = op.fma_rn_f32(q_cur, h_new, opart)

        # Final output reduction & optional fused Gated Group RMSNorm epilogue
        op.st_s_f32(sred_out_base + (tid << cutlass.Uint32(2)), opart)
        cute.arch.barrier()

        if cutlass.const_expr(not gnorm_f):
            if ks_idx == cutlass.Uint32(0):
                sred_j = sred_out_base + (j_col << cutlass.Uint32(2))
                o_val = op.ld_s_f32_off(sred_j, 0)
                for s in cutlass.range_constexpr(1, k_slices):
                    o_val = o_val + op.ld_s_f32_off(sred_j, s * DV * 4)
                out_addr = out_ptr + ((cutlass.Uint64(bhv) * cutlass.Uint64(DV) + cutlass.Uint64(j_col)) << cutlass.Uint64(1))
                op.st_scalar(out_addr, o_val, io_norm)
        else:
            col_byte = (cutlass.Uint64(bhv) * cutlass.Uint64(DV) + cutlass.Uint64(j_col)) << cutlass.Uint64(1)
            o_val = cutlass.Float32(0.0)
            nw_val = cutlass.Float32(0.0)
            z_pref = cutlass.Float32(0.0)
            ss_val = cutlass.Float32(0.0)

            if ks_idx == cutlass.Uint32(0):
                nw_addr = norm_w_ptr + ((cutlass.Uint64(hv_idx) * cutlass.Uint64(DV) + cutlass.Uint64(j_col)) << cutlass.Uint64(nw_shift))
                nw_val = op.ld_scalar(nw_addr, nw_norm, nc=True)
                z_pref = op.ld_scalar(z_ptr + col_byte, io_norm)
                sred_j = sred_out_base + (j_col << cutlass.Uint32(2))
                o_val = op.ld_s_f32_off(sred_j, 0)
                for s in cutlass.range_constexpr(1, k_slices):
                    o_val = o_val + op.ld_s_f32_off(sred_j, s * DV * 4)
                o_val = op.round_io(o_val, io_norm)
                if cutlass.const_expr(not nbg_f):
                    o_val = o_val * op.gdp_silu_f32(z_pref)
                ss_val = o_val * o_val

                if cutlass.const_expr(DV == 32):
                    for off in cutlass.range_constexpr(5):
                        ss_val = ss_val + ao.shfl_bfly_mask(ss_val, 16 >> off)
                elif cutlass.const_expr(DV == 16):
                    op.st_s_f32(sss_base + (j_col << cutlass.Uint32(2)), ss_val)
                else:
                    for off in cutlass.range_constexpr(5):
                        ss_val = ss_val + ao.shfl_bfly_mask(ss_val, 16 >> off)
                    if (tid & cutlass.Uint32(31)) == cutlass.Uint32(0):
                        op.st_s_f32(sss_base + ((tid >> cutlass.Uint32(5)) << cutlass.Uint32(2)), ss_val)

            if cutlass.const_expr(DV != 32):
                cute.arch.barrier()

            if tid == cutlass.Uint32(0):
                if cutlass.const_expr(DV == 16):
                    ss_val = op.ld_s_f32(sss_base)
                    for idx in cutlass.range_constexpr(1, 16):
                        ss_val = ss_val + op.ld_s_f32(sss_base + cutlass.Uint32(idx * 4))
                elif cutlass.const_expr(DV == 64):
                    ss_val = op.ld_s_f32(sss_base) + op.ld_s_f32(sss_base + cutlass.Uint32(4))
                elif cutlass.const_expr(DV == 128):
                    ss_val = op.ld_s_f32(sss_base)
                    for idx in cutlass.range_constexpr(1, 4):
                        ss_val = ss_val + op.ld_s_f32(sss_base + cutlass.Uint32(idx * 4))

                if gqa > cutlass.Uint32(1):
                    ao.st_global_cg_f32(part_ss_ptr + (cutlass.Uint64(bhv) << cutlass.Uint64(2)), ss_val)
                    bar_addr = bar_slots_ptr + (cutlass.Uint64(bhk) << cutlass.Uint64(2))
                    old_cnt = ao.atomic_add_acq_rel_gpu_u32(bar_addr, cutlass.Uint32(1))
                    tgt_cnt = ((old_cnt // gqa) + cutlass.Uint32(1)) * gqa
                    cur_cnt = old_cnt + cutlass.Uint32(1)
                    while cutlass.Int32(cur_cnt - tgt_cnt) < cutlass.Int32(0):
                        cur_cnt = ao.ld_acquire_gpu_u32(bar_addr)
                    p_cur = part_ss_ptr + (cutlass.Uint64(bhk * gqa) << cutlass.Uint64(2))
                    ss_val = cutlass.Float32(0.0)
                    m_idx = cutlass.Uint32(0)
                    while m_idx < gqa:
                        ss_val = ss_val + ao.ld_global_cg_f32(p_cur)
                        p_cur = p_cur + cutlass.Uint64(4)
                        m_idx = m_idx + cutlass.Uint32(1)

                inv_n = op.rcp_rn_f32(cutlass.Float32(gqa * cutlass.Uint32(DV)))
                mean_ss = op.fma_rn_f32(ss_val, inv_n, eps_f)
                rstd = op.rcp_rn_f32(ao.sqrt_rn_f32(mean_ss))
                op.st_s_f32(srstd_base, rstd)

            cute.arch.barrier()

            if ks_idx == cutlass.Uint32(0):
                rstd_val = op.ld_s_f32(srstd_base)
                o_out = (o_val * rstd_val) * nw_val
                if cutlass.const_expr(nbg_f):
                    o_out = o_out * op.gdp_silu_f32(z_pref)
                op.st_scalar(out_ptr + col_byte, o_out, io_norm)

    min_ctas = 2 if threads == 512 else 0

    if not slots_f:
        @cute.kernel
        def _step_kernel(
            q_ptr: cutlass.Uint64,
            k_ptr: cutlass.Uint64,
            v_ptr: cutlass.Uint64,
            g_or_a_ptr: cutlass.Uint64,
            beta_or_b_ptr: cutlass.Uint64,
            alog_ptr: cutlass.Uint64,
            dtbias_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            z_ptr: cutlass.Uint64,
            norm_w_ptr: cutlass.Uint64,
            part_ss_ptr: cutlass.Uint64,
            bar_slots_ptr: cutlass.Uint64,
            scale_f: cutlass.Float32,
            beta_scale_f: cutlass.Float32,
            eps_f: cutlass.Float32,
            Hk: cutlass.Uint32,
            Hv: cutlass.Uint32,
            gqa: cutlass.Uint32,
        ):
            sQ_ptr = cute.arch.alloc_smem(cutlass.Float32, DK, alignment=16)
            sK_ptr = cute.arch.alloc_smem(cutlass.Float32, nh * DK, alignment=16)
            sV_ptr = cute.arch.alloc_smem(cutlass.Float32, nh * DV, alignment=16)
            sBeta_ptr = cute.arch.alloc_smem(cutlass.Float32, 4, alignment=16)
            sRed_ptr = cute.arch.alloc_smem(cutlass.Float32, threads, alignment=16)
            sRedOut_ptr = cute.arch.alloc_smem(cutlass.Float32, threads, alignment=16)
            srstd_base = cutlass.Uint32(0)
            sss_base = cutlass.Uint32(0)
            if cutlass.const_expr(gnorm_f):
                sRstd_ptr = cute.arch.alloc_smem(cutlass.Float32, 1, alignment=16)
                srstd_base = op.smem_ptr_u32(sRstd_ptr)
                if cutlass.const_expr(DV != 32):
                    sSS_ptr = cute.arch.alloc_smem(cutlass.Float32, ss_slots, alignment=16)
                    sss_base = op.smem_ptr_u32(sSS_ptr)

            bid_x, _, _ = cute.arch.block_idx()
            tid_x, _, _ = cute.arch.thread_idx()
            bhv = cutlass.Uint32(bid_x)
            tid = cutlass.Uint32(tid_x)
            j_col = tid & cutlass.Uint32(dv_mask)
            ks_idx = tid >> cutlass.Uint32(dv_shift)

            b_idx = bhv // Hv
            hv_idx = bhv % Hv
            hk_idx = hv_idx // gqa
            bhk = b_idx * Hk + hk_idx

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            _emit_step_compute(
                q_ptr, k_ptr, v_ptr, g_or_a_ptr, beta_or_b_ptr, alog_ptr, dtbias_ptr,
                state_ptr, out_ptr, z_ptr, norm_w_ptr, part_ss_ptr, bar_slots_ptr,
                scale_f, beta_scale_f, eps_f, Hk, Hv, gqa,
                bhv, b_idx, hv_idx, hk_idx, bhk, b_idx,
                tid, j_col, ks_idx,
                op.smem_ptr_u32(sQ_ptr),
                op.smem_ptr_u32(sK_ptr),
                op.smem_ptr_u32(sV_ptr),
                op.smem_ptr_u32(sBeta_ptr),
                op.smem_ptr_u32(sRed_ptr),
                op.smem_ptr_u32(sRedOut_ptr),
                srstd_base, sss_base,
            )

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launcher(
            q_ptr: cutlass.Uint64,
            k_ptr: cutlass.Uint64,
            v_ptr: cutlass.Uint64,
            g_or_a_ptr: cutlass.Uint64,
            beta_or_b_ptr: cutlass.Uint64,
            alog_ptr: cutlass.Uint64,
            dtbias_ptr: cutlass.Uint64,
            state_ptr: cutlass.Uint64,
            out_ptr: cutlass.Uint64,
            z_ptr: cutlass.Uint64,
            norm_w_ptr: cutlass.Uint64,
            part_ss_ptr: cutlass.Uint64,
            bar_slots_ptr: cutlass.Uint64,
            scale_f: cutlass.Float32,
            beta_scale_f: cutlass.Float32,
            eps_f: cutlass.Float32,
            Hk: cutlass.Uint32,
            Hv: cutlass.Uint32,
            gqa: cutlass.Uint32,
            grid_x: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _step_kernel(
                q_ptr, k_ptr, v_ptr, g_or_a_ptr, beta_or_b_ptr, alog_ptr, dtbias_ptr,
                state_ptr, out_ptr, z_ptr, norm_w_ptr, part_ss_ptr, bar_slots_ptr,
                scale_f, beta_scale_f, eps_f, Hk, Hv, gqa,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(threads, 1, 1),
                min_blocks_per_mp=min_ctas,
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Float32(1.0), cutlass.Float32(2.0), cutlass.Float32(1e-5),
            cutlass.Uint32(1), cutlass.Uint32(1), cutlass.Uint32(1), cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launcher, fake_args

    @cute.kernel
    def _step_kernel_slots(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        g_or_a_ptr: cutlass.Uint64,
        beta_or_b_ptr: cutlass.Uint64,
        alog_ptr: cutlass.Uint64,
        dtbias_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        norm_w_ptr: cutlass.Uint64,
        part_ss_ptr: cutlass.Uint64,
        bar_slots_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        beta_scale_f: cutlass.Float32,
        eps_f: cutlass.Float32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
    ):
        sQ_ptr = cute.arch.alloc_smem(cutlass.Float32, DK, alignment=16)
        sK_ptr = cute.arch.alloc_smem(cutlass.Float32, nh * DK, alignment=16)
        sV_ptr = cute.arch.alloc_smem(cutlass.Float32, nh * DV, alignment=16)
        sBeta_ptr = cute.arch.alloc_smem(cutlass.Float32, 4, alignment=16)
        sRed_ptr = cute.arch.alloc_smem(cutlass.Float32, threads, alignment=16)
        sRedOut_ptr = cute.arch.alloc_smem(cutlass.Float32, threads, alignment=16)
        srstd_base = cutlass.Uint32(0)
        sss_base = cutlass.Uint32(0)
        if cutlass.const_expr(gnorm_f):
            sRstd_ptr = cute.arch.alloc_smem(cutlass.Float32, 1, alignment=16)
            srstd_base = op.smem_ptr_u32(sRstd_ptr)
            if cutlass.const_expr(DV != 32):
                sSS_ptr = cute.arch.alloc_smem(cutlass.Float32, ss_slots, alignment=16)
                sss_base = op.smem_ptr_u32(sSS_ptr)

        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        bhv = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_x)
        j_col = tid & cutlass.Uint32(dv_mask)
        ks_idx = tid >> cutlass.Uint32(dv_shift)

        b_idx = bhv // Hv
        hv_idx = bhv % Hv
        hk_idx = hv_idx // gqa
        bhk = b_idx * Hk + hk_idx

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        # CTA-uniform slot lookup: all Hv CTAs for row b_idx see the exact same slot_raw,
        # so masked/OOB rows uniformly skip state I/O and bar_slots, zero out[b_idx], and still
        # flow through griddepcontrol_launch_dependents() (zero early return).
        slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b_idx) << cutlass.Uint64(2)))
        slot_valid = (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots)
        if slot_valid:
            slot_u = cutlass.Uint32(slot_raw)
            _emit_step_compute(
                q_ptr, k_ptr, v_ptr, g_or_a_ptr, beta_or_b_ptr, alog_ptr, dtbias_ptr,
                state_ptr, out_ptr, z_ptr, norm_w_ptr, part_ss_ptr, bar_slots_ptr,
                scale_f, beta_scale_f, eps_f, Hk, Hv, gqa,
                bhv, b_idx, hv_idx, hk_idx, bhk, slot_u,
                tid, j_col, ks_idx,
                op.smem_ptr_u32(sQ_ptr),
                op.smem_ptr_u32(sK_ptr),
                op.smem_ptr_u32(sV_ptr),
                op.smem_ptr_u32(sBeta_ptr),
                op.smem_ptr_u32(sRed_ptr),
                op.smem_ptr_u32(sRedOut_ptr),
                srstd_base, sss_base,
            )
        else:
            if ks_idx == cutlass.Uint32(0):
                out_addr = out_ptr + ((cutlass.Uint64(bhv) * cutlass.Uint64(DV) + cutlass.Uint64(j_col)) << cutlass.Uint64(1))
                op.st_scalar(out_addr, cutlass.Float32(0.0), io_norm)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher_slots(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        g_or_a_ptr: cutlass.Uint64,
        beta_or_b_ptr: cutlass.Uint64,
        alog_ptr: cutlass.Uint64,
        dtbias_ptr: cutlass.Uint64,
        state_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        z_ptr: cutlass.Uint64,
        norm_w_ptr: cutlass.Uint64,
        part_ss_ptr: cutlass.Uint64,
        bar_slots_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        beta_scale_f: cutlass.Float32,
        eps_f: cutlass.Float32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _step_kernel_slots(
            q_ptr, k_ptr, v_ptr, g_or_a_ptr, beta_or_b_ptr, alog_ptr, dtbias_ptr,
            state_ptr, out_ptr, z_ptr, norm_w_ptr, part_ss_ptr, bar_slots_ptr,
            scale_f, beta_scale_f, eps_f, Hk, Hv, gqa,
            slot_ids_ptr, num_slots,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(threads, 1, 1),
            min_blocks_per_mp=min_ctas,
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args_slots = (
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0), cutlass.Float32(2.0), cutlass.Float32(1e-5),
        cutlass.Uint32(1), cutlass.Uint32(1), cutlass.Uint32(1), cutlass.Uint32(1),
        cutlass.Uint64(0), cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher_slots, fake_args_slots


# ---------------------------------------------------------------------------
# 2. Fused Gate Projection Epilogue: gdp_gates
# ---------------------------------------------------------------------------


def make_gdp_gates_kernel(
    io_dtype: str = "bfloat16",
    param_dtype: str = "bfloat16",
    out_dtype: str = "float32",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for fused ``g[M, Hv]`` and ``beta[M, n_h, Hv]`` projection."""
    fn = "make_gdp_gates_kernel"
    in_norm = _norm_scalar_dtype(io_dtype, "io_dtype", fn)
    p_norm = _norm_scalar_dtype(param_dtype, "param_dtype", fn)
    out_norm = _norm_scalar_dtype(out_dtype, "out_dtype", fn)
    use_pdl = bool(pdl)

    in_sh = 2 if in_norm == "float32" else 1
    p_sh = 2 if p_norm == "float32" else 1
    out_sh = 2 if out_norm == "float32" else 1

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _gates_kernel(
        a_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        alog_ptr: cutlass.Uint64,
        dtbias_ptr: cutlass.Uint64,
        g_out_ptr: cutlass.Uint64,
        beta_out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nh: cutlass.Uint32,
        beta_scale_f: cutlass.Float32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        m_idx = cutlass.Uint32(bx)
        h_idx = cutlass.Uint32(by) * cutlass.Uint32(128) + cutlass.Uint32(tx)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (m_idx < M) & (h_idx < Hv):
            mh = cutlass.Uint64(m_idx) * cutlass.Uint64(Hv) + cutlass.Uint64(h_idx)
            a_val = op.ld_scalar(a_ptr + (mh << cutlass.Uint64(in_sh)), in_norm)
            p_off = cutlass.Uint64(h_idx) << cutlass.Uint64(p_sh)
            al_val = op.ld_scalar(alog_ptr + p_off, p_norm)
            dt_val = op.ld_scalar(dtbias_ptr + p_off, p_norm)
            sp_val = op.gdp_softplus_f32(a_val + dt_val)
            g_val = cutlass.Float32(0.0) - (op.gdp_exp_alog_f32(al_val) * sp_val)
            op.st_scalar(g_out_ptr + (mh << cutlass.Uint64(out_sh)), g_val, out_norm)

            j_idx = cutlass.Uint32(0)
            while j_idx < nh:
                idx = (cutlass.Uint64(m_idx) * cutlass.Uint64(nh) + cutlass.Uint64(j_idx)) * cutlass.Uint64(Hv) + cutlass.Uint64(h_idx)
                b_val = op.ld_scalar(b_ptr + (idx << cutlass.Uint64(in_sh)), in_norm)
                be_val = op.gdp_sigmoid_f32(b_val) * beta_scale_f
                op.st_scalar(beta_out_ptr + (idx << cutlass.Uint64(out_sh)), be_val, out_norm)
                j_idx = j_idx + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        a_ptr: cutlass.Uint64,
        b_ptr: cutlass.Uint64,
        alog_ptr: cutlass.Uint64,
        dtbias_ptr: cutlass.Uint64,
        g_out_ptr: cutlass.Uint64,
        beta_out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nh: cutlass.Uint32,
        beta_scale_f: cutlass.Float32,
        grid_x: cutlass.Uint32,
        grid_y: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _gates_kernel(
            a_ptr,
            b_ptr,
            alog_ptr,
            dtbias_ptr,
            g_out_ptr,
            beta_out_ptr,
            M,
            Hv,
            nh,
            beta_scale_f,
        ).launch(grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Float32(2.0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 3. 3-Way Last-Dim Pack for SSM Conv1d: pack_vkq
# ---------------------------------------------------------------------------


def make_pack_vkq_kernel(
    dtype: str = "bfloat16",
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for 3-way last-dim concat ``[M, d0]+[M, d1]+[M, d2] -> [M, tot]``."""
    fn = "make_pack_vkq_kernel"
    dt = _norm_scalar_dtype(dtype, "dtype", fn)
    use_pdl = bool(pdl)
    sh = 2 if dt == "float32" else 1

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _pack_kernel(
        v_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        vdim: cutlass.Uint32,
        kdim: cutlass.Uint32,
        qdim: cutlass.Uint32,
    ):
        bx, by, _ = cute.arch.block_idx()
        tx, _, _ = cute.arch.thread_idx()
        m_idx = cutlass.Uint32(bx)
        c_idx = cutlass.Uint32(by) * cutlass.Uint32(256) + cutlass.Uint32(tx)
        vkd = vdim + kdim
        tot = vkd + qdim

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if (m_idx < M) & (c_idx < tot):
            dst_addr = out_ptr + ((cutlass.Uint64(m_idx) * cutlass.Uint64(tot) + cutlass.Uint64(c_idx)) << cutlass.Uint64(sh))
            src_addr = cutlass.Uint64(0)
            if c_idx < vdim:
                src_addr = v_ptr + ((cutlass.Uint64(m_idx) * cutlass.Uint64(vdim) + cutlass.Uint64(c_idx)) << cutlass.Uint64(sh))
            elif c_idx < vkd:
                loc = c_idx - vdim
                src_addr = k_ptr + ((cutlass.Uint64(m_idx) * cutlass.Uint64(kdim) + cutlass.Uint64(loc)) << cutlass.Uint64(sh))
            else:
                loc = c_idx - vkd
                src_addr = q_ptr + ((cutlass.Uint64(m_idx) * cutlass.Uint64(qdim) + cutlass.Uint64(loc)) << cutlass.Uint64(sh))
            if cutlass.const_expr(dt == "float32"):
                op.copy_g_b32(src_addr, dst_addr)
            else:
                op.copy_g_u16(src_addr, dst_addr)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        v_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        q_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        M: cutlass.Uint32,
        vdim: cutlass.Uint32,
        kdim: cutlass.Uint32,
        qdim: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        grid_y: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _pack_kernel(v_ptr, k_ptr, q_ptr, out_ptr, M, vdim, kdim, qdim).launch(
            grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args



def _add_chunk_ops(ns, cutlass, _arch, dsl_user_op, ao):
    """Attach chunkwise SMEM, shuffle, vote, and immediate-offset ops onto `_ops()` namespace."""

    @dsl_user_op
    def mul_hi_u32(a, b, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "mul.hi.u32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_idx_s32(val, src_lane, *, loc=None, ip=None):
        return _arch.shuffle_sync(
            cutlass.Int32(val), cutlass.Int32(src_lane), mask=0xFFFFFFFF, mask_and_clamp=31, loc=loc, ip=ip
        )

    @dsl_user_op
    def vote_all_u32(pred_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p0, p1; setp.ne.u32 p0, {$r0}, 0; vote.sync.all.pred p1, p0, 0xFFFFFFFF; selp.u32 {$w0}, 1, 0, p1; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(pred_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_b32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.b32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_b32(saddr, val, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.b32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v2_f32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v2.f32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_f32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v4_f32(saddr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(saddr),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_u16_bf16_f32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.shared.u16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_u16_f16_f32(saddr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b16 h; ld.shared.u16 h, [{$r0}]; cvt.f32.f16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    def ld_s_io(saddr, dt: str):
        return ld_s_u16_bf16_f32(saddr) if dt == "bfloat16" else ld_s_u16_f16_f32(saddr)

    def ld_s_v2_f32_off(saddr, byte_off: int):
        imm = int(byte_off)
        asm = f"ld.shared.v2.f32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}+{imm}];" if imm else "ld.shared.v2.f32 { {$w0}, {$w1} }, [{$r0}];"

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint32(a)],
                loc=loc,
                ip=ip,
            )

        return _op(saddr)

    def ld_s_v4_f32_off(saddr, byte_off: int):
        imm = int(byte_off)
        asm = (
            f"ld.shared.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}+{imm}];"
            if imm
            else "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];"
        )

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint32(a)],
                loc=loc,
                ip=ip,
            )

        return _op(saddr)

    def st_s_f32_off(saddr, byte_off: int, val):
        imm = int(byte_off)
        asm = f"st.shared.f32 [{{$r0}}+{imm}], {{$r1}};" if imm else "st.shared.f32 [{$r0}], {$r1};"

        @dsl_user_op
        def _op(a, v, *, loc=None, ip=None):
            _arch.inline_ptx(asm, read_only_args=[cutlass.Uint32(a), cutlass.Float32(v)], loc=loc, ip=ip)

        _op(saddr, val)

    def st_s_v4_f32_off(saddr, byte_off: int, v0, v1, v2, v3):
        imm = int(byte_off)
        asm = (
            f"st.shared.v4.f32 [{{$r0}}+{imm}], {{ {{$r1}}, {{$r2}}, {{$r3}}, {{$r4}} }};"
            if imm
            else "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };"
        )

        @dsl_user_op
        def _op(a, x0, x1, x2, x3, *, loc=None, ip=None):
            _arch.inline_ptx(
                asm,
                read_only_args=[
                    cutlass.Uint32(a),
                    cutlass.Float32(x0),
                    cutlass.Float32(x1),
                    cutlass.Float32(x2),
                    cutlass.Float32(x3),
                ],
                loc=loc,
                ip=ip,
            )

        _op(saddr, v0, v1, v2, v3)

    def ld_g_v4_f32_off(addr, byte_off: int):
        imm = int(byte_off)
        asm = (
            f"ld.global.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}+{imm}];"
            if imm
            else "ld.global.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];"
        )

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def st_g_v4_f32_off(addr, byte_off: int, v0, v1, v2, v3):
        imm = int(byte_off)
        asm = (
            f"st.global.v4.f32 [{{$r0}}+{imm}], {{ {{$r1}}, {{$r2}}, {{$r3}}, {{$r4}} }};"
            if imm
            else "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };"
        )

        @dsl_user_op
        def _op(a, x0, x1, x2, x3, *, loc=None, ip=None):
            _arch.inline_ptx(
                asm,
                read_only_args=[
                    cutlass.Uint64(a),
                    cutlass.Float32(x0),
                    cutlass.Float32(x1),
                    cutlass.Float32(x2),
                    cutlass.Float32(x3),
                ],
                loc=loc,
                ip=ip,
            )

        _op(addr, v0, v1, v2, v3)

    def ld_g_v2_f32_off(addr, byte_off: int):
        imm = int(byte_off)
        asm = (
            f"ld.global.v2.f32 {{ {{$w0}}, {{$w1}} }}, [{{$r0}}+{imm}];"
            if imm
            else "ld.global.v2.f32 { {$w0}, {$w1} }, [{$r0}];"
        )

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Float32, cutlass.Float32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def st_g_v2_f32_off(addr, byte_off: int, v0, v1):
        imm = int(byte_off)
        asm = (
            f"st.global.v2.f32 [{{$r0}}+{imm}], {{ {{$r1}}, {{$r2}} }};"
            if imm
            else "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };"
        )

        @dsl_user_op
        def _op(a, x0, x1, *, loc=None, ip=None):
            _arch.inline_ptx(
                asm,
                read_only_args=[cutlass.Uint64(a), cutlass.Float32(x0), cutlass.Float32(x1)],
                loc=loc,
                ip=ip,
            )

        _op(addr, v0, v1)

    def ld_g_b32_off(addr, byte_off: int):
        imm = int(byte_off)
        asm = f"ld.global.b32 {{$w0}}, [{{$r0}}+{imm}];" if imm else "ld.global.b32 {$w0}, [{$r0}];"

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Uint32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def st_g_b32_off(addr, byte_off: int, val):
        imm = int(byte_off)
        asm = f"st.global.b32 [{{$r0}}+{imm}], {{$r1}};" if imm else "st.global.b32 [{$r0}], {$r1};"

        @dsl_user_op
        def _op(a, v, *, loc=None, ip=None):
            _arch.inline_ptx(
                asm,
                read_only_args=[cutlass.Uint64(a), cutlass.Uint32(v)],
                loc=loc,
                ip=ip,
            )

        _op(addr, val)

    def ld_g_v4_b32_off(addr, byte_off: int):
        imm = int(byte_off)
        asm = (
            f"ld.global.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}+{imm}];"
            if imm
            else "ld.global.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];"
        )

        @dsl_user_op
        def _op(a, *, loc=None, ip=None):
            return _arch.inline_ptx(
                asm,
                write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
                read_only_args=[cutlass.Uint64(a)],
                loc=loc,
                ip=ip,
            )

        return _op(addr)

    def divmod_nh(s_u32, nh: int):
        if nh == 1:
            return s_u32, cutlass.Uint32(0)
        if nh == 2:
            return s_u32 >> cutlass.Uint32(1), s_u32 & cutlass.Uint32(1)
        if nh == 4:
            return s_u32 >> cutlass.Uint32(2), s_u32 & cutlass.Uint32(3)
        # nh == 3: exact division-free floor(s / 3) for all u32 via magic reciprocal ceil(2^33 / 3)
        t_u = mul_hi_u32(s_u32, cutlass.Uint32(0xAAAAAAAB)) >> cutlass.Uint32(1)
        j_u = s_u32 - t_u * cutlass.Uint32(3)
        return t_u, j_u

    def swz_v4_off(r_u32, chunk_u32, K_dim: int):
        if K_dim == 64:
            return (r_u32 << cutlass.Uint32(7)) + ((chunk_u32 ^ (r_u32 & cutlass.Uint32(7))) << cutlass.Uint32(4))
        return (r_u32 << cutlass.Uint32(6)) + ((chunk_u32 ^ (r_u32 & cutlass.Uint32(3))) << cutlass.Uint32(4))

    def swz_byte_off(r_u32, c_elem_u32, K_dim: int):
        chunk = c_elem_u32 >> cutlass.Uint32(3)
        rem = c_elem_u32 & cutlass.Uint32(7)
        if K_dim == 64:
            return (
                (r_u32 << cutlass.Uint32(7))
                + ((chunk ^ (r_u32 & cutlass.Uint32(7))) << cutlass.Uint32(4))
                + (rem << cutlass.Uint32(1))
            )
        return (
            (r_u32 << cutlass.Uint32(6))
            + ((chunk ^ (r_u32 & cutlass.Uint32(3))) << cutlass.Uint32(4))
            + (rem << cutlass.Uint32(1))
        )

    ns.mul_hi_u32 = mul_hi_u32
    ns.shfl_idx_s32 = shfl_idx_s32
    ns.vote_all_u32 = vote_all_u32
    ns.ld_s_b32 = ld_s_b32
    ns.st_s_b32 = st_s_b32
    ns.ld_s_v2_f32 = ld_s_v2_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.ld_s_io = ld_s_io
    ns.ld_s_v2_f32_off = ld_s_v2_f32_off
    ns.ld_s_v4_f32_off = ld_s_v4_f32_off
    ns.st_s_f32_off = st_s_f32_off
    ns.st_s_v4_f32_off = st_s_v4_f32_off
    ns.ld_g_v4_f32_off = ld_g_v4_f32_off
    ns.st_g_v4_f32_off = st_g_v4_f32_off
    ns.ld_g_v2_f32_off = ld_g_v2_f32_off
    ns.st_g_v2_f32_off = st_g_v2_f32_off
    ns.ld_g_b32_off = ld_g_b32_off
    ns.st_g_b32_off = st_g_b32_off
    ns.ld_g_v4_b32_off = ld_g_v4_b32_off
    ns.divmod_nh = divmod_nh
    ns.swz_v4_off = swz_v4_off
    ns.swz_byte_off = swz_byte_off


# ---------------------------------------------------------------------------
# Shared CuTe MMA, Swizzled SMEM Loader, Doc-ID, and Row-Dot Helpers
# ---------------------------------------------------------------------------


def _make_swz_layout(cute, rows: int, K_dim: int):
    if K_dim == 64:
        return cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, cute.make_layout((rows, 64), stride=(64, 1)))
    return cute.make_composed_layout(cute.make_swizzle(2, 3, 2), 0, cute.make_layout((rows, 32), stride=(32, 1)))


def _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i, n_tile: int = 32):
    mma_op = warp.MmaF16BF16Op(ab_dt, cutlass.Float32, (16, 8, 16))
    perm_n = 16 if n_tile == 16 else 32
    num_b = 2 if n_tile == 16 else 4
    tiled_mma = cute.make_tiled_mma(mma_op, cute.make_layout((2, 2, 1)), permutation_mnk=(32, perm_n, 16))
    thr_mma = tiled_mma.get_slice(tid_i)
    atom_a = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), ab_dt)
    copy_a = cute.make_tiled_copy_A(atom_a, tiled_mma)
    thr_a = copy_a.get_slice(tid_i)
    atom_b = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, num_b), ab_dt)
    copy_b = cute.make_tiled_copy_B(atom_b, tiled_mma)
    thr_b = copy_b.get_slice(tid_i)
    return tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b


def _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA, sB, tCrC, M: int, N: int, K: int):
    tCsA = thr_a.partition_S(sA)
    tCsB = thr_b.partition_S(sB)
    tCrA_1 = cute.make_rmem_tensor(thr_mma.partition_shape_A((32, 16)), ab_dt)
    tCrB_k = cute.make_rmem_tensor(thr_mma.partition_shape_B((N, 16)), ab_dt)
    tCrA_1v = thr_a.retile(tCrA_1)
    tCrB_kv = thr_b.retile(tCrB_k)
    M_rep = M // 32
    N_rep = N // 16
    c_mi_layout = cute.make_layout(((2, 2), 1, N_rep), stride=((1, 2), 0, 4 * M_rep))
    for ks in cutlass.range_constexpr(K // 16):
        cute.copy(copy_b, tCsB[None, None, ks], tCrB_kv[None, None, 0])
        for mi in cutlass.range_constexpr(M_rep):
            cute.copy(copy_a, tCsA[None, mi, ks], tCrA_1v[None, 0, 0])
            tCrC_mi = cute.make_tensor(tCrC[None, mi, None].iterator, c_mi_layout)
            cute.gemm(tiled_mma, tCrC_mi, tCrA_1[None, None, 0], tCrB_k[None, None, 0], tCrC_mi)


def _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, sc, io_norm: str, negate: bool = False):
    out = []
    for v in (v0, v1, v2, v3):
        f0, f1 = op.unpack_io2(v, io_norm)
        if sc is not None:
            f0 = f0 * sc
            f1 = f1 * sc
        if negate:
            f0 = cutlass.Float32(0.0) - f0
            f1 = cutlass.Float32(0.0) - f1
        out.append(op.pack_io2(f0, f1, io_norm))
    return out[0], out[1], out[2], out[3]


def _chunk_jit_helpers():
    """Return cached namespace of lazy ``@cute.jit`` helpers with staged runtime control flow."""
    global _CHUNK_JIT_CACHE
    if _CHUNK_JIT_CACHE is not None:
        return _CHUNK_JIT_CACHE

    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    class _H:
        pass

    h = _H()

    @cute.jit
    def load_io_rowmajor_swz(
        tid: cutlass.Uint32,
        s_base: cutlass.Uint32,
        g_base: cutlass.Uint64,
        g_tstr: cutlass.Uint64,
        s0: cutlass.Uint32,
        S_len: cutlass.Uint32,
        sval_base: cutlass.Uint32,
        row_scale_base: cutlass.Uint32,
        C: cutlass.Constexpr,
        cols: cutlass.Constexpr,
        io_norm: cutlass.Constexpr,
        nh: cutlass.Constexpr,
        has_doc_id: cutlass.Constexpr,
        has_row_scale: cutlass.Constexpr,
        negate: cutlass.Constexpr,
        from_chunk_buf: cutlass.Constexpr,
        chunk_row_bytes: cutlass.Constexpr,
        j_last_only: cutlass.Constexpr,
    ):
        if cutlass.const_expr(cols == 64):
            r_tid = tid >> cutlass.Uint32(3)
            chunk = tid & cutlass.Uint32(7)
            rows_per_it = 16
        else:
            r_tid = tid >> cutlass.Uint32(2)
            chunk = tid & cutlass.Uint32(3)
            rows_per_it = 32
        n_iters = C // rows_per_it
        c_byte = cutlass.Uint64(chunk << cutlass.Uint32(4))

        if cutlass.const_expr(from_chunk_buf):
            g_row0 = g_base + cutlass.Uint64(r_tid * cutlass.Uint32(chunk_row_bytes)) + c_byte
            for it in cutlass.range_constexpr(n_iters):
                row = r_tid + cutlass.Uint32(it * rows_per_it)
                v0, v1, v2, v3 = op.ld_g_v4_b32_off(g_row0, it * rows_per_it * chunk_row_bytes)
                if cutlass.const_expr(has_row_scale):
                    sc = op.ld_s_f32(row_scale_base + (row << cutlass.Uint32(2)))
                    v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, sc, io_norm, negate=negate)
                elif cutlass.const_expr(negate):
                    v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, None, io_norm, negate=True)
                op.st_s_v4_b32(s_base + op.swz_v4_off(row, chunk, cols), v0, v1, v2, v3)
        else:
            for it in cutlass.range_constexpr(n_iters):
                row = r_tid + cutlass.Uint32(it * rows_per_it)
                v0 = cutlass.Uint32(0)
                v1 = cutlass.Uint32(0)
                v2 = cutlass.Uint32(0)
                v3 = cutlass.Uint32(0)
                s_loc = s0 + row
                inb = s_loc < S_len
                if cutlass.const_expr(has_doc_id):
                    inb = inb & (op.ld_s_u32(sval_base + (row << cutlass.Uint32(2))) != cutlass.Uint32(0))
                if cutlass.const_expr(j_last_only and nh > 1):
                    t_loc, j_loc = op.divmod_nh(s_loc, nh)
                    inb = inb & (j_loc == cutlass.Uint32(nh - 1))
                    row_idx = t_loc
                else:
                    row_idx = s_loc
                if inb:
                    g_addr = g_base + cutlass.Uint64(row_idx) * g_tstr + c_byte
                    v0, v1, v2, v3 = op.ld_g_v4_b32(g_addr)
                    if cutlass.const_expr(has_row_scale):
                        sc = op.ld_s_f32(row_scale_base + (row << cutlass.Uint32(2)))
                        v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, sc, io_norm, negate=negate)
                    elif cutlass.const_expr(negate):
                        v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, None, io_norm, negate=True)
                op.st_s_v4_b32(s_base + op.swz_v4_off(row, chunk, cols), v0, v1, v2, v3)

    @cute.jit
    def load_io_transposed_swz(
        tid: cutlass.Uint32,
        s_base: cutlass.Uint32,
        g_base: cutlass.Uint64,
        g_tstr: cutlass.Uint64,
        s0: cutlass.Uint32,
        S_len: cutlass.Uint32,
        sval_base: cutlass.Uint32,
        row_scale_base: cutlass.Uint32,
        C: cutlass.Constexpr,
        cols: cutlass.Constexpr,
        io_norm: cutlass.Constexpr,
        nh: cutlass.Constexpr,
        has_doc_id: cutlass.Constexpr,
        has_row_scale: cutlass.Constexpr,
        negate: cutlass.Constexpr,
        from_chunk_buf: cutlass.Constexpr,
        chunk_row_bytes: cutlass.Constexpr,
        j_last_only: cutlass.Constexpr,
    ):
        if cutlass.const_expr(cols == 64):
            r_tid = tid >> cutlass.Uint32(3)
            chunk = tid & cutlass.Uint32(7)
            rows_per_it = 16
        else:
            r_tid = tid >> cutlass.Uint32(2)
            chunk = tid & cutlass.Uint32(3)
            rows_per_it = 32
        n_iters = C // rows_per_it
        col_base = chunk << cutlass.Uint32(3)
        c_byte = cutlass.Uint64(chunk << cutlass.Uint32(4))

        if cutlass.const_expr(from_chunk_buf):
            g_row0 = g_base + cutlass.Uint64(r_tid * cutlass.Uint32(chunk_row_bytes)) + c_byte
            for it in cutlass.range_constexpr(n_iters):
                row = r_tid + cutlass.Uint32(it * rows_per_it)
                v0, v1, v2, v3 = op.ld_g_v4_b32_off(g_row0, it * rows_per_it * chunk_row_bytes)
                if cutlass.const_expr(has_row_scale):
                    sc = op.ld_s_f32(row_scale_base + (row << cutlass.Uint32(2)))
                    v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, sc, io_norm, negate=negate)
                elif cutlass.const_expr(negate):
                    v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, None, io_norm, negate=True)
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base, row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(1), row, C),
                    v0,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(2), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(3), row, C),
                    v1,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(4), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(5), row, C),
                    v2,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(6), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(7), row, C),
                    v3,
                )
        else:
            for it in cutlass.range_constexpr(n_iters):
                row = r_tid + cutlass.Uint32(it * rows_per_it)
                v0 = cutlass.Uint32(0)
                v1 = cutlass.Uint32(0)
                v2 = cutlass.Uint32(0)
                v3 = cutlass.Uint32(0)
                s_loc = s0 + row
                inb = s_loc < S_len
                if cutlass.const_expr(has_doc_id):
                    inb = inb & (op.ld_s_u32(sval_base + (row << cutlass.Uint32(2))) != cutlass.Uint32(0))
                if cutlass.const_expr(j_last_only and nh > 1):
                    t_loc, j_loc = op.divmod_nh(s_loc, nh)
                    inb = inb & (j_loc == cutlass.Uint32(nh - 1))
                    row_idx = t_loc
                else:
                    row_idx = s_loc
                if inb:
                    g_addr = g_base + cutlass.Uint64(row_idx) * g_tstr + c_byte
                    v0, v1, v2, v3 = op.ld_g_v4_b32(g_addr)
                    if cutlass.const_expr(has_row_scale):
                        sc = op.ld_s_f32(row_scale_base + (row << cutlass.Uint32(2)))
                        v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, sc, io_norm, negate=negate)
                    elif cutlass.const_expr(negate):
                        v0, v1, v2, v3 = _scale_pack_v4_b32(op, cutlass, v0, v1, v2, v3, None, io_norm, negate=True)
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base, row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(1), row, C),
                    v0,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(2), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(3), row, C),
                    v1,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(4), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(5), row, C),
                    v2,
                )
                op.st_s_u16_lo_hi(
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(6), row, C),
                    s_base + op.swz_byte_off(col_base + cutlass.Uint32(7), row, C),
                    v3,
                )

    @cute.jit
    def build_sseg_svalid(
        tid: cutlass.Uint32,
        sseg_base: cutlass.Uint32,
        sval_base: cutlass.Uint32,
        doc_ptr: cutlass.Uint64,
        b_idx: cutlass.Uint32,
        T: cutlass.Uint32,
        S_len: cutlass.Uint32,
        s0: cutlass.Uint32,
        C: cutlass.Constexpr,
        nh: cutlass.Constexpr,
        pad_resets_state: cutlass.Constexpr,
    ):
        lane = tid & cutlass.Uint32(31)
        if cutlass.const_expr(pad_resets_state):
            seg_id = cutlass.Int32(0)
            doc_cur = cutlass.Int32(-1)
            valid_u = cutlass.Uint32(0)
            if tid < cutlass.Uint32(C):
                t_loc = s0 + tid
                t_clamped = cutlass.select_(t_loc < T, t_loc, T - cutlass.Uint32(1))
                doc_cur = op.ld_g_s32(doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_clamped)) << cutlass.Uint64(2)))
                valid_u = cutlass.select_((t_loc < T) & (doc_cur >= cutlass.Int32(0)), cutlass.Uint32(1), cutlass.Uint32(0))
                if cutlass.const_expr(C == 64):
                    if tid == cutlass.Uint32(31):
                        op.st_s_s32(sseg_base + cutlass.Uint32(256), doc_cur)
            if cutlass.const_expr(C == 64):
                cute.arch.barrier()
            if tid < cutlass.Uint32(C):
                doc_prev = op.shfl_up_s32(doc_cur, 1)
                if lane == cutlass.Uint32(0):
                    if cutlass.const_expr(C == 64):
                        if tid == cutlass.Uint32(32):
                            doc_prev = op.ld_s_s32(sseg_base + cutlass.Uint32(256))
                        else:
                            doc_prev = doc_cur
                    else:
                        doc_prev = doc_cur
                seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    if tid == cutlass.Uint32(31):
                        op.st_s_s32(sseg_base + cutlass.Uint32(260), seg_id)
            if cutlass.const_expr(C == 64):
                cute.arch.barrier()
            if tid < cutlass.Uint32(C):
                if cutlass.const_expr(C == 64):
                    if tid >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_base + cutlass.Uint32(260))
                seg_id = cutlass.select_(doc_cur < cutlass.Int32(0), cutlass.Int32(-1), seg_id)
                op.st_s_s32(sseg_base + (tid << cutlass.Uint32(2)), seg_id)
                op.st_s_u32(sval_base + (tid << cutlass.Uint32(2)), valid_u)
            cute.arch.barrier()
        else:
            seg_id = cutlass.Int32(0)
            valid_u = cutlass.Uint32(0)
            if tid < cutlass.Uint32(C):
                s_loc = s0 + tid
                reset_u = cutlass.Uint32(0)
                if s_loc < S_len:
                    t_loc, j_loc = op.divmod_nh(s_loc, nh)
                    d_addr = doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) << cutlass.Uint64(2))
                    doc_cur = op.ld_g_s32(d_addr)
                    if doc_cur >= cutlass.Int32(0):
                        valid_u = cutlass.Uint32(1)
                        if (j_loc == cutlass.Uint32(0)) & (t_loc > cutlass.Uint32(0)):
                            doc_prev = op.ld_g_s32(d_addr - cutlass.Uint64(4))
                            reset_u = cutlass.select_(doc_cur != doc_prev, cutlass.Uint32(1), cutlass.Uint32(0))
                seg_id = cutlass.select_(tid > cutlass.Uint32(0), cutlass.Int32(reset_u), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    if tid == cutlass.Uint32(31):
                        op.st_s_s32(sseg_base + cutlass.Uint32(256), seg_id)
            if cutlass.const_expr(C == 64):
                cute.arch.barrier()
            if tid < cutlass.Uint32(C):
                if cutlass.const_expr(C == 64):
                    if tid >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_base + cutlass.Uint32(256))
                op.st_s_s32(sseg_base + (tid << cutlass.Uint32(2)), seg_id)
                op.st_s_u32(sval_base + (tid << cutlass.Uint32(2)), valid_u)
            cute.arch.barrier()

    @cute.jit
    def fill_chunk_doc_flags_tile(
        tid: cutlass.Uint32,
        scfl_base: cutlass.Uint32,
        c_tile_base: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        doc_b_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        S_len: cutlass.Uint32,
        C: cutlass.Constexpr,
        nh: cutlass.Constexpr,
        pad_resets_state: cutlass.Constexpr,
    ):
        q_shift = 5 if C == 32 else 6
        if cutlass.const_expr(pad_resets_state):
            warp_id = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            tm1 = T - cutlass.Uint32(1)
            tlen = nchunks - c_tile_base
            tlen = cutlass.select_(tlen < cutlass.Uint32(128), tlen, cutlass.Uint32(128))
            cloc = warp_id
            while cloc < tlen:
                cfill = c_tile_base + cloc
                dt0 = cfill << cutlass.Uint32(q_shift)
                tc0 = dt0 + lane
                tc0 = cutlass.select_(tc0 < tm1, tc0, tm1)
                dl = op.ld_g_s32(doc_b_ptr + (cutlass.Uint64(tc0) << cutlass.Uint64(2)))
                d0 = op.shfl_idx_s32(dl, 0)
                deq = (d0 >= cutlass.Int32(0)) & (dl == d0)
                if cutlass.const_expr(C == 64):
                    tc1 = dt0 + lane + cutlass.Uint32(32)
                    tc1 = cutlass.select_(tc1 < tm1, tc1, tm1)
                    dl2 = op.ld_g_s32(doc_b_ptr + (cutlass.Uint64(tc1) << cutlass.Uint64(2)))
                    deq = deq & (dl2 == d0)
                span_u = op.vote_all_u32(cutlass.select_(deq, cutlass.Uint32(1), cutlass.Uint32(0)))
                if lane == cutlass.Uint32(0):
                    entry_ok = d0 >= cutlass.Int32(0)
                    if cfill > cutlass.Uint32(0):
                        d_prev = op.ld_g_s32(doc_b_ptr + (cutlass.Uint64(dt0 - cutlass.Uint32(1)) << cutlass.Uint64(2)))
                        entry_ok = entry_ok & (d_prev == d0)
                    fl = cutlass.select_(entry_ok, cutlass.Uint32(1), cutlass.Uint32(0)) | (span_u << cutlass.Uint32(1))
                    op.st_s_u32(scfl_base + (cloc << cutlass.Uint32(2)), fl)
                cloc = cloc + cutlass.Uint32(4)
            cute.arch.barrier()
        else:
            tc = c_tile_base + tid
            fl = cutlass.Uint32(3)
            if tc < nchunks:
                s_loc = tc << cutlass.Uint32(q_shift)
                t_loc, j_loc = op.divmod_nh(s_loc, nh)
                if (tc > cutlass.Uint32(0)) & (j_loc == cutlass.Uint32(0)):
                    d_ptr = doc_b_ptr + (cutlass.Uint64(t_loc) << cutlass.Uint64(2))
                    dc = op.ld_g_s32(d_ptr)
                    dp = op.ld_g_s32(d_ptr - cutlass.Uint64(4))
                    if (dc >= cutlass.Int32(0)) & (dc != dp):
                        fl = fl & cutlass.Uint32(2)
                s_end = s_loc + cutlass.Uint32(C)
                s_end = cutlass.select_(s_end < S_len, s_end, S_len) - cutlass.Uint32(1)
                t_end, _ = op.divmod_nh(s_end, nh)
                t_cur = t_loc + cutlass.Uint32(1)
                if t_cur <= t_end:
                    d_ptr = doc_b_ptr + (cutlass.Uint64(t_cur) << cutlass.Uint64(2))
                    dp = op.ld_g_s32(d_ptr - cutlass.Uint64(4))
                    while t_cur <= t_end:
                        dc = op.ld_g_s32(d_ptr)
                        if (dc >= cutlass.Int32(0)) & (dc != dp):
                            fl = fl & cutlass.Uint32(1)
                        dp = dc
                        d_ptr = d_ptr + cutlass.Uint64(4)
                        t_cur = t_cur + cutlass.Uint32(1)
            op.st_s_u32(scfl_base + (tid << cutlass.Uint32(2)), fl)
            cute.arch.barrier()

    @cute.jit
    def row_dot_reduce_store(
        tid: cutlass.Uint32,
        tCrC,
        tCcC,
        sred_base: cutlass.Uint32,
        part_ptr: cutlass.Uint64,
        bch_idx: cutlass.Uint32,
        tile_idx: cutlass.Uint32,
        s0: cutlass.Uint32,
        S_len: cutlass.Uint32,
        sval_base: cutlass.Uint32,
        g_vec_base: cutlass.Uint64,
        g_vec_tstr: cutlass.Uint64,
        svec_base: cutlass.Uint32,
        C: cutlass.Constexpr,
        N_tile: cutlass.Constexpr,
        n_tiles: cutlass.Constexpr,
        vec_mode: cutlass.Constexpr,
        io_norm: cutlass.Constexpr,
        nh: cutlass.Constexpr,
        has_doc_id: cutlass.Constexpr,
        svec_k_dim: cutlass.Constexpr,
        j_last_only: cutlass.Constexpr,
    ):
        M_rep = C // 32
        N_rep = N_tile // 16
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        wn = warp_id >> cutlass.Uint32(1)
        tig = lane & cutlass.Uint32(3)
        q_shift = 5 if C == 32 else 6

        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            d0 = cutlass.Float32(0.0)
            d1 = cutlass.Float32(0.0)
            if cutlass.const_expr(vec_mode == "global_io"):
                s_r0 = s0 + r0
                s_r1 = s0 + r1
                p0 = s_r0 < S_len
                p1 = s_r1 < S_len
                if cutlass.const_expr(has_doc_id):
                    p0 = p0 & (op.ld_s_u32(sval_base + (r0 << cutlass.Uint32(2))) != cutlass.Uint32(0))
                    p1 = p1 & (op.ld_s_u32(sval_base + (r1 << cutlass.Uint32(2))) != cutlass.Uint32(0))
                if cutlass.const_expr(j_last_only and nh > 1):
                    t_r0, j_r0 = op.divmod_nh(s_r0, nh)
                    t_r1, j_r1 = op.divmod_nh(s_r1, nh)
                    p0 = p0 & (j_r0 == cutlass.Uint32(nh - 1))
                    p1 = p1 & (j_r1 == cutlass.Uint32(nh - 1))
                    idx0 = t_r0
                    idx1 = t_r1
                else:
                    idx0 = s_r0
                    idx1 = s_r1
                c_base = cutlass.Uint32(tCcC[(0, 0), 0, 0][1])
                g0 = g_vec_base + cutlass.Uint64(idx0) * g_vec_tstr + (cutlass.Uint64(c_base) << cutlass.Uint64(1))
                g1 = g_vec_base + cutlass.Uint64(idx1) * g_vec_tstr + (cutlass.Uint64(c_base) << cutlass.Uint64(1))
                if p0:
                    for nj in cutlass.range_constexpr(N_rep):
                        pk0 = op.ld_g_b32_off(g0, nj * 32)
                        f0, f1 = op.unpack_io2(pk0, io_norm)
                        d0 = op.fma_rn_f32(tCrC[(0, 0), mi, nj], f0, d0)
                        d0 = op.fma_rn_f32(tCrC[(1, 0), mi, nj], f1, d0)
                if p1:
                    for nj in cutlass.range_constexpr(N_rep):
                        pk1 = op.ld_g_b32_off(g1, nj * 32)
                        f0, f1 = op.unpack_io2(pk1, io_norm)
                        d1 = op.fma_rn_f32(tCrC[(0, 1), mi, nj], f0, d1)
                        d1 = op.fma_rn_f32(tCrC[(1, 1), mi, nj], f1, d1)
            else:
                for nj in cutlass.range_constexpr(N_rep):
                    c0 = cutlass.Uint32(tCcC[(0, 0), 0, nj][1])
                    c1 = c0 + cutlass.Uint32(1)
                    f00 = op.ld_s_io(svec_base + op.swz_byte_off(c0, r0, svec_k_dim), io_norm)
                    f01 = op.ld_s_io(svec_base + op.swz_byte_off(c1, r0, svec_k_dim), io_norm)
                    d0 = op.fma_rn_f32(tCrC[(0, 0), mi, nj], f00, d0)
                    d0 = op.fma_rn_f32(tCrC[(1, 0), mi, nj], f01, d0)
                    f10 = op.ld_s_io(svec_base + op.swz_byte_off(c0, r1, svec_k_dim), io_norm)
                    f11 = op.ld_s_io(svec_base + op.swz_byte_off(c1, r1, svec_k_dim), io_norm)
                    d1 = op.fma_rn_f32(tCrC[(0, 1), mi, nj], f10, d1)
                    d1 = op.fma_rn_f32(tCrC[(1, 1), mi, nj], f11, d1)

            d0 = d0 + ao.shfl_bfly_mask(d0, 1)
            d0 = d0 + ao.shfl_bfly_mask(d0, 2)
            d1 = d1 + ao.shfl_bfly_mask(d1, 1)
            d1 = d1 + ao.shfl_bfly_mask(d1, 2)
            if tig == cutlass.Uint32(0):
                w_off = wn << cutlass.Uint32(q_shift)
                op.st_s_f32(sred_base + ((w_off + r0) << cutlass.Uint32(2)), d0)
                op.st_s_f32(sred_base + ((w_off + r1) << cutlass.Uint32(2)), d1)

        cute.arch.barrier()
        if tid < cutlass.Uint32(C):
            s_sum = op.ld_s_f32(sred_base + (tid << cutlass.Uint32(2))) + op.ld_s_f32(
                sred_base + ((tid + cutlass.Uint32(C)) << cutlass.Uint32(2))
            )
            if cutlass.const_expr(n_tiles == 1):
                p_off = ((cutlass.Uint64(bch_idx) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            else:
                p_off = (
                    ((cutlass.Uint64(bch_idx) * cutlass.Uint64(n_tiles) + cutlass.Uint64(tile_idx)) << cutlass.Uint64(q_shift))
                    + cutlass.Uint64(tid)
                ) << cutlass.Uint64(2)
            op.st_g_f32(part_ptr + p_off, s_sum)

    h.load_io_rowmajor_swz = load_io_rowmajor_swz
    h.load_io_transposed_swz = load_io_transposed_swz
    h.build_sseg_svalid = build_sseg_svalid
    h.fill_chunk_doc_flags_tile = fill_chunk_doc_flags_tile
    h.row_dot_reduce_store = row_dot_reduce_store
    _CHUNK_JIT_CACHE = h
    return h


def _load_io_rowmajor_swz(
    op,
    cutlass,
    *,
    tid,
    s_base,
    g_base,
    g_tstr,
    s0,
    S_len,
    C: int,
    cols: int,
    io_norm: str,
    nh: int = 1,
    has_doc_id: bool = False,
    sval_base=None,
    row_scale_base=None,
    negate: bool = False,
    from_chunk_buf: bool = False,
    chunk_row_bytes: int = 0,
    j_last_only: bool = False,
):
    """Cooperatively load ``[C, cols]`` (``cols in {32, 64}``) io_dtype into XOR-swizzled SMEM."""
    _chunk_jit_helpers().load_io_rowmajor_swz(
        tid,
        s_base,
        g_base,
        g_tstr,
        s0,
        S_len,
        sval_base if sval_base is not None else cutlass.Uint32(0),
        row_scale_base if row_scale_base is not None else cutlass.Uint32(0),
        C,
        cols,
        io_norm,
        nh,
        has_doc_id,
        row_scale_base is not None,
        negate,
        from_chunk_buf,
        chunk_row_bytes,
        j_last_only,
    )


def _load_io_transposed_swz(
    op,
    cutlass,
    *,
    tid,
    s_base,
    g_base,
    g_tstr,
    s0,
    S_len,
    C: int,
    cols: int,
    io_norm: str,
    nh: int = 1,
    has_doc_id: bool = False,
    sval_base=None,
    row_scale_base=None,
    negate: bool = False,
    from_chunk_buf: bool = False,
    chunk_row_bytes: int = 0,
    j_last_only: bool = False,
):
    """Cooperatively load ``[C, cols]`` io_dtype and store TRANSPOSED as ``[cols, C]`` into XOR-swizzled SMEM."""
    _chunk_jit_helpers().load_io_transposed_swz(
        tid,
        s_base,
        g_base,
        g_tstr,
        s0,
        S_len,
        sval_base if sval_base is not None else cutlass.Uint32(0),
        row_scale_base if row_scale_base is not None else cutlass.Uint32(0),
        C,
        cols,
        io_norm,
        nh,
        has_doc_id,
        row_scale_base is not None,
        negate,
        from_chunk_buf,
        chunk_row_bytes,
        j_last_only,
    )


def _load_f32_cc_swz(op, cutlass, *, tid, s_base, g_base, C: int, io_norm: str, transpose: bool = False, row_scale_base=None):
    """Load ``[C, C]`` FP32 matrix into XOR-swizzled ``[C, C]`` io_dtype SMEM (normal or transposed)."""
    if C == 64:
        r_tid = tid >> cutlass.Uint32(5)
        c_pair = tid & cutlass.Uint32(31)
        rows_per_it = 4
    else:
        r_tid = tid >> cutlass.Uint32(4)
        c_pair = tid & cutlass.Uint32(15)
        rows_per_it = 8
    n_iters = C // rows_per_it
    c0 = c_pair << cutlass.Uint32(1)
    c1 = c0 + cutlass.Uint32(1)
    g_row0 = g_base + (cutlass.Uint64(r_tid * cutlass.Uint32(C) + c0) << cutlass.Uint64(2))

    for it in cutlass.range_constexpr(n_iters):
        row = r_tid + cutlass.Uint32(it * rows_per_it)
        f0, f1 = op.ld_g_v2_f32_off(g_row0, it * rows_per_it * C * 4)
        if cutlass.const_expr(row_scale_base is not None):
            sc = op.ld_s_f32(row_scale_base + (row << cutlass.Uint32(2)))
            f0 = f0 * sc
            f1 = f1 * sc
        packed = op.pack_io2(f0, f1, io_norm)
        if cutlass.const_expr(not transpose):
            op.st_s_b32(s_base + op.swz_byte_off(row, c0, C), packed)
        else:
            op.st_s_u16_lo_hi(
                s_base + op.swz_byte_off(c0, row, C),
                s_base + op.swz_byte_off(c1, row, C),
                packed,
            )


def _load_f32_state_tile_swz(
    op, cutlass, *, tid, s_base, g_base, rows: int, cols: int, g_row_stride_elems: int, io_norm: str, transpose: bool = False
):
    """Load ``[rows, cols]`` (in ``{32, 64}``) FP32 state tile into XOR-swizzled SMEM (normal or transposed)."""
    if cols == 64:
        r_tid = tid >> cutlass.Uint32(5)
        c_pair = tid & cutlass.Uint32(31)
        rows_per_it = 4
    else:
        r_tid = tid >> cutlass.Uint32(4)
        c_pair = tid & cutlass.Uint32(15)
        rows_per_it = 8
    n_iters = rows // rows_per_it
    c0 = c_pair << cutlass.Uint32(1)
    c1 = c0 + cutlass.Uint32(1)
    g_row0 = g_base + (cutlass.Uint64(r_tid * cutlass.Uint32(g_row_stride_elems) + c0) << cutlass.Uint64(2))

    for it in cutlass.range_constexpr(n_iters):
        row = r_tid + cutlass.Uint32(it * rows_per_it)
        f0, f1 = op.ld_g_v2_f32_off(g_row0, it * rows_per_it * g_row_stride_elems * 4)
        packed = op.pack_io2(f0, f1, io_norm)
        if cutlass.const_expr(not transpose):
            op.st_s_b32(s_base + op.swz_byte_off(row, c0, cols), packed)
        else:
            op.st_s_u16_lo_hi(
                s_base + op.swz_byte_off(c0, row, rows),
                s_base + op.swz_byte_off(c1, row, rows),
                packed,
            )


def _build_sseg_svalid(
    op, cute, cutlass, *, tid, sseg_base, sval_base, doc_ptr, b_idx, T, S_len, s0, C: int, nh: int, pad_resets_state: bool
):
    """Populate ``sSeg[0..C-1]`` (Int32) and ``sValid[0..C-1]`` (Uint32) across a 128-thread CTA."""
    _chunk_jit_helpers().build_sseg_svalid(
        tid, sseg_base, sval_base, doc_ptr, b_idx, T, S_len, s0, C, nh, pad_resets_state
    )


def _fill_chunk_doc_flags_tile(
    op, cute, cutlass, *, tid, scfl_base, c_tile_base, nchunks, doc_b_ptr, T, S_len, C: int, nh: int, pad_resets_state: bool
):
    """Fill 128-chunk tile ``s_cfl[0..127]`` (bit 0 = carry_in, bit 1 = same_span) in parallel."""
    _chunk_jit_helpers().fill_chunk_doc_flags_tile(
        tid, scfl_base, c_tile_base, nchunks, doc_b_ptr, T, S_len, C, nh, pad_resets_state
    )


def _row_dot_reduce_store(
    op,
    ao,
    cute,
    cutlass,
    *,
    tid,
    tCrC,
    tCcC,
    C: int,
    N_tile: int,
    sred_base,
    part_ptr,
    bch_idx,
    tile_idx,
    n_tiles: int,
    vec_mode: str,
    io_norm: str,
    s0=None,
    S_len=None,
    nh: int = 1,
    has_doc_id: bool = False,
    sval_base=None,
    g_vec_base=None,
    g_vec_tstr=None,
    svec_base=None,
    svec_k_dim: int = 0,
    j_last_only: bool = False,
):
    """Deterministic zero-atomic per-row dot product ``<tCrC[row, :], vec[row, :]> -> part_ptr``."""
    _chunk_jit_helpers().row_dot_reduce_store(
        tid,
        tCrC,
        tCcC,
        sred_base,
        part_ptr,
        bch_idx,
        tile_idx,
        s0 if s0 is not None else cutlass.Uint32(0),
        S_len if S_len is not None else cutlass.Uint32(0),
        sval_base if sval_base is not None else cutlass.Uint32(0),
        g_vec_base if g_vec_base is not None else cutlass.Uint64(0),
        g_vec_tstr if g_vec_tstr is not None else cutlass.Uint64(0),
        svec_base if svec_base is not None else cutlass.Uint32(0),
        C,
        N_tile,
        n_tiles,
        vec_mode,
        io_norm,
        nh,
        has_doc_id,
        svec_k_dim,
        j_last_only,
    )


# ---------------------------------------------------------------------------
# 4. Forward Kernel 1: Unified chunk_cumsum (GDN + GDP)
# ---------------------------------------------------------------------------


def make_delta_chunk_cumsum_kernel(
    chunk_size: int = 64,
    n_h: int = 1,
    g_dtype: str = "float32",
    beta_dtype: str = "float32",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
    keep_start_gate: bool = False,
):
    """Unified segment-local log-decay cumsum ``g_cumsum`` + masked ``beta_eff``."""
    fn = "make_delta_chunk_cumsum_kernel"
    C = int(chunk_size)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    g_norm = _norm_scalar_dtype(g_dtype, "g_dtype", fn)
    b_norm = _norm_scalar_dtype(beta_dtype, "beta_dtype", fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    ksg = bool(keep_start_gate)
    if ksg and pad_rst:
        raise ValueError(f"{fn}: keep_start_gate=True is incompatible with pad_resets_state=True")
    ksg_eff = ksg and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    g_sh = 2 if g_norm == "float32" else 1
    b_sh = 2 if b_norm == "float32" else 1

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _cumsum_kernel(
        g_ptr: cutlass.Uint64,
        beta_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        smem = SmemAllocator()
        if cutlass.const_expr(C == 64):
            s_w0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), 16)
            if cutlass.const_expr(doc_f):
                s_seg = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3,)), 16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        idx = cutlass.Uint32(bid_x)
        l_idx = cutlass.Uint32(tid_x)
        lane = l_idx & cutlass.Uint32(31)

        S_len = T * cutlass.Uint32(nh)
        hv = idx % Hv
        bc = idx // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        s0 = c_idx << cutlass.Uint32(q_shift)
        s_loc = s0 + l_idx
        t_loc, j_loc = op.divmod_nh(s_loc, nh)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        g_val = cutlass.Float32(0.0)
        beta_val = cutlass.Float32(0.0)
        seg_id = cutlass.Int32(0)
        doc_cur = cutlass.Int32(0)

        if cutlass.const_expr(doc_f):
            if cutlass.const_expr(pad_rst):
                # GDN doc_id semantics (nh == 1): doc_id < 0 resets state & zeroes g/beta
                t_clamped = cutlass.select_(s_loc < T, s_loc, T - cutlass.Uint32(1))
                doc_cur = op.ld_g_s32(doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_clamped)) << cutlass.Uint64(2)))
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b, doc_cur)
                    cute.arch.barrier()
                doc_prev = op.shfl_up_s32(doc_cur, 1)
                if lane == cutlass.Uint32(0):
                    if cutlass.const_expr(C == 64):
                        if l_idx == cutlass.Uint32(32):
                            doc_prev = op.ld_s_s32(op.smem_ptr_u32(s_seg.iterator))
                        else:
                            doc_prev = doc_cur
                    else:
                        doc_prev = doc_cur
                seg_id = cutlass.select_(doc_cur != doc_prev, cutlass.Int32(1), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b + cutlass.Uint32(4), seg_id)
                    cute.arch.barrier()
                    if l_idx >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_b + cutlass.Uint32(4))
                seg_id = cutlass.select_(doc_cur < cutlass.Int32(0), cutlass.Int32(-1), seg_id)

                if (s_loc < T) & (doc_cur >= cutlass.Int32(0)):
                    bth = (cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(s_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                    g_val = op.ld_scalar(g_ptr + (bth << cutlass.Uint64(g_sh)), g_norm)
                    beta_val = op.ld_scalar(beta_ptr + (bth << cutlass.Uint64(b_sh)), b_norm)
                    if s_loc > cutlass.Uint32(0):
                        dp = op.ld_g_s32(doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(s_loc - cutlass.Uint32(1))) << cutlass.Uint64(2)))
                        g_val = cutlass.select_(doc_cur == dp, g_val, cutlass.Float32(0.0))
            else:
                # GDP doc_id semantics: doc_id < 0 leaves state untouched; g only at j == 0 and !reset
                valid_u = cutlass.Uint32(0)
                reset_u = cutlass.Uint32(0)
                if s_loc < S_len:
                    d_addr = doc_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) << cutlass.Uint64(2))
                    doc_cur = op.ld_g_s32(d_addr)
                    if doc_cur >= cutlass.Int32(0):
                        valid_u = cutlass.Uint32(1)
                        if (j_loc == cutlass.Uint32(0)) & (t_loc > cutlass.Uint32(0)):
                            dp = op.ld_g_s32(d_addr - cutlass.Uint64(4))
                            reset_u = cutlass.select_(doc_cur != dp, cutlass.Uint32(1), cutlass.Uint32(0))
                seg_id = cutlass.select_(l_idx > cutlass.Uint32(0), cutlass.Int32(reset_u), cutlass.Int32(0))
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    shf = op.shfl_up_s32(seg_id, off)
                    seg_id = cutlass.select_(lane >= cutlass.Uint32(off), seg_id + shf, seg_id)
                if cutlass.const_expr(C == 64):
                    sseg_b = op.smem_ptr_u32(s_seg.iterator)
                    if l_idx == cutlass.Uint32(31):
                        op.st_s_s32(sseg_b, seg_id)
                    cute.arch.barrier()
                    if l_idx >= cutlass.Uint32(32):
                        seg_id = seg_id + op.ld_s_s32(sseg_b)
                if valid_u != cutlass.Uint32(0):
                    bsh = (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) + cutlass.Uint64(s_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                    beta_val = op.ld_scalar(beta_ptr + (bsh << cutlass.Uint64(b_sh)), b_norm)
                    if cutlass.const_expr(ksg_eff):
                        load_g = (j_loc == cutlass.Uint32(0)) & (
                            (reset_u == cutlass.Uint32(0)) | (l_idx == cutlass.Uint32(0))
                        )
                    else:
                        load_g = (j_loc == cutlass.Uint32(0)) & (reset_u == cutlass.Uint32(0))
                    if load_g:
                        bth = (cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                        g_val = op.ld_scalar(g_ptr + (bth << cutlass.Uint64(g_sh)), g_norm)
        else:
            if s_loc < S_len:
                bsh = (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) + cutlass.Uint64(s_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                beta_val = op.ld_scalar(beta_ptr + (bsh << cutlass.Uint64(b_sh)), b_norm)
                if j_loc == cutlass.Uint32(0):
                    bth = (cutlass.Uint64(b_idx) * cutlass.Uint64(T) + cutlass.Uint64(t_loc)) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
                    g_val = op.ld_scalar(g_ptr + (bth << cutlass.Uint64(g_sh)), g_norm)

        out_off = ((cutlass.Uint64(idx) << cutlass.Uint64(q_shift)) + cutlass.Uint64(l_idx)) << cutlass.Uint64(2)
        op.st_g_f32(beta_eff_ptr + out_off, beta_val)

        # Inclusive (segmented when doc_f) prefix sum of g_val across C threads
        if cutlass.const_expr(doc_f):
            for sh_i in cutlass.range_constexpr(5):
                off = 1 << sh_i
                g_shf = op.shfl_up_f32(g_val, off)
                s_shf = op.shfl_up_s32(seg_id, off)
                ok = (lane >= cutlass.Uint32(off)) & (seg_id == s_shf)
                g_val = cutlass.select_(ok, g_val + g_shf, g_val)
            if cutlass.const_expr(C == 64):
                sw0_b = op.smem_ptr_u32(s_w0.iterator)
                sseg_b = op.smem_ptr_u32(s_seg.iterator)
                cute.arch.barrier()
                if l_idx == cutlass.Uint32(31):
                    op.st_s_f32(sw0_b, g_val)
                    op.st_s_s32(sseg_b + cutlass.Uint32(8), seg_id)
                cute.arch.barrier()
                if l_idx >= cutlass.Uint32(32):
                    s_shf = op.ld_s_s32(sseg_b + cutlass.Uint32(8))
                    g_shf = op.ld_s_f32(sw0_b)
                    g_val = cutlass.select_(seg_id == s_shf, g_val + g_shf, g_val)
            if cutlass.const_expr(pad_rst):
                g_val = cutlass.select_(doc_cur >= cutlass.Int32(0), g_val, cutlass.Float32(0.0))
        else:
            for sh_i in cutlass.range_constexpr(5):
                off = 1 << sh_i
                g_shf = op.shfl_up_f32(g_val, off)
                g_val = cutlass.select_(lane >= cutlass.Uint32(off), g_val + g_shf, g_val)
            if cutlass.const_expr(C == 64):
                sw0_b = op.smem_ptr_u32(s_w0.iterator)
                if l_idx == cutlass.Uint32(31):
                    op.st_s_f32(sw0_b, g_val)
                cute.arch.barrier()
                if l_idx >= cutlass.Uint32(32):
                    g_val = g_val + op.ld_s_f32(sw0_b)

        op.st_g_f32(g_cs_ptr + out_off, g_val)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        g_ptr: cutlass.Uint64,
        beta_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hv: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _cumsum_kernel(g_ptr, beta_ptr, g_cs_ptr, beta_eff_ptr, doc_ptr, T, Hv, nchunks).launch(
            grid=(grid_x, 1, 1), block=(C, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 5. Forward Kernel 2: Unified chunk_a (Strictly Lower-Triangular WY Matrix A)
# ---------------------------------------------------------------------------


def make_delta_chunk_a_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified Tensor Core strictly lower-triangular WY matrix ``A`` kernel (GDN + GDP GQA)."""
    fn = "make_delta_chunk_a_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    K_tile = 32 if DK == 32 else 64
    K_iters = DK // K_tile
    M_rep = C // 32
    N_rep = C // 16

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _chunk_a_kernel(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        a_mat_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sK_ptr = cute.arch.alloc_smem(ab_dt, C * K_tile, alignment=128)
        sK = cute.make_tensor(sK_ptr, _make_swz_layout(cute, C, K_tile))
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sBeta_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        bch = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sk_base = op.smem_ptr_u32(sK_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sb_base = op.smem_ptr_u32(sBeta_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            off_gb = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_cs_ptr + off_gb))
            op.st_s_f32(sb_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(beta_eff_ptr + off_gb))

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, C)), cutlass.Float32)
        tCrC.fill(0.0)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((C, C)))

        k_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        k_base = k_ptr + (
            (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk))
            * cutlass.Uint64(DK * 2)
        )

        for kb in cutlass.range_constexpr(K_iters):
            if cutlass.const_expr(kb > 0):
                cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sk_base,
                g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=k_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sK, sK, tCrC, C, C, K_tile)

        a_out = a_mat_ptr + (cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4))
        for mi in cutlass.range_constexpr(M_rep):
            i0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            i1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            gi0 = op.ld_s_f32(sg_base + (i0 << cutlass.Uint32(2)))
            gi1 = op.ld_s_f32(sg_base + (i1 << cutlass.Uint32(2)))
            bi0 = op.ld_s_f32(sb_base + (i0 << cutlass.Uint32(2)))
            bi1 = op.ld_s_f32(sb_base + (i1 << cutlass.Uint32(2)))
            si0 = op.ld_s_s32(sseg_base + (i0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            si1 = op.ld_s_s32(sseg_base + (i1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            vi0 = (op.ld_s_u32(sval_base + (i0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            vi1 = (op.ld_s_u32(sval_base + (i1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)

            for nj in cutlass.range_constexpr(N_rep):
                j0 = cutlass.Uint32(tCcC[(0, 0), 0, nj][1])
                j1 = j0 + cutlass.Uint32(1)
                gj0 = op.ld_s_f32(sg_base + (j0 << cutlass.Uint32(2)))
                gj1 = op.ld_s_f32(sg_base + (j1 << cutlass.Uint32(2)))
                sj0 = op.ld_s_s32(sseg_base + (j0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                sj1 = op.ld_s_s32(sseg_base + (j1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                vj0 = (op.ld_s_u32(sval_base + (j0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
                vj1 = (op.ld_s_u32(sval_base + (j1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)

                p00 = i0 > j0
                p01 = i0 > j1
                p10 = i1 > j0
                p11 = i1 > j1
                if cutlass.const_expr(doc_f):
                    p00 = p00 & vi0 & vj0 & (si0 == sj0)
                    p01 = p01 & vi0 & vj1 & (si0 == sj1)
                    p10 = p10 & vi1 & vj0 & (si1 == sj0)
                    p11 = p11 & vi1 & vj1 & (si1 == sj1)

                v00 = cutlass.select_(p00, tCrC[(0, 0), mi, nj] * (op.safe_exp_f32(gi0 - gj0, p00) * bi0), cutlass.Float32(0.0))
                v01 = cutlass.select_(p01, tCrC[(1, 0), mi, nj] * (op.safe_exp_f32(gi0 - gj1, p01) * bi0), cutlass.Float32(0.0))
                v10 = cutlass.select_(p10, tCrC[(0, 1), mi, nj] * (op.safe_exp_f32(gi1 - gj0, p10) * bi1), cutlass.Float32(0.0))
                v11 = cutlass.select_(p11, tCrC[(1, 1), mi, nj] * (op.safe_exp_f32(gi1 - gj1, p11) * bi1), cutlass.Float32(0.0))

                op.st_g_v2_f32(a_out + (cutlass.Uint64((i0 << cutlass.Uint32(q_shift)) + j0) << cutlass.Uint64(2)), v00, v01)
                op.st_g_v2_f32(a_out + (cutlass.Uint64((i1 << cutlass.Uint32(q_shift)) + j0) << cutlass.Uint64(2)), v10, v11)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        a_mat_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_a_kernel(k_ptr, g_cs_ptr, beta_eff_ptr, a_mat_ptr, doc_ptr, T, Hk, Hv, gqa, nchunks).launch(
            grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 6. Forward Kernel 3: Unified tri_inv (16x16 Block-Triangular Schur FP32)
# ---------------------------------------------------------------------------


def make_delta_tri_inv_kernel(
    chunk_size: int = 64,
    pdl: bool = True,
):
    """Unified 16x16 block-triangular Schur FP32 ``T = (I + A)^-1`` (0 B spills at max_regs=32/48)."""
    fn = "make_delta_tri_inv_kernel"
    C = int(chunk_size)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    use_pdl = bool(pdl)

    n_threads = 2 * C
    row_bytes = C * 4
    g_mask = (C // 4) - 1
    g_shift = 3 if C == 32 else 4
    n_io_iters = C // 8
    step_bytes = 8 * row_bytes
    # 65536 / (10 * 128) = 51 -> 48 regs (C=64); 65536 / (24 * 64) = 42 -> 40 regs (100% occ on sm_120a)
    min_ctas = 24 if C == 32 else 10

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    op = _ops()
    ao = op.ao

    @cute.kernel
    def _tri_inv_kernel(t_mat_ptr: cutlass.Uint64):
        sM_ptr = cute.arch.alloc_smem(cutlass.Float32, C * C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        bch = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_x)
        warp_id = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)
        base_sm = op.smem_ptr_u32(sM_ptr)

        # Phase 0: Coalesced predicated ld.global.v4.f32 of strictly lower-triangular A into swizzled sM
        # (Compute g_io/s_io locally here and recompute in Phase 4 so they don't hold 5 live regs across Stages 1-3!)
        g_idx0 = tid & cutlass.Uint32(g_mask)
        r0_ld = tid >> cutlass.Uint32(g_shift)
        c0_ld = g_idx0 << cutlass.Uint32(2)
        row_b0 = r0_ld * cutlass.Uint32(row_bytes)
        g_io0 = t_mat_ptr + (cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)) + cutlass.Uint64(row_b0 + (g_idx0 << cutlass.Uint32(4)))
        s_io0 = base_sm + row_b0 + ((g_idx0 ^ r0_ld) << cutlass.Uint32(4))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        for it in cutlass.range_constexpr(n_io_iters):
            row_cur = r0_ld + cutlass.Uint32(it * 8)
            if row_cur > c0_ld:
                a0, a1, a2, a3 = op.ld_g_v4_f32_off(g_io0, it * step_bytes)
                op.st_s_v4_f32_off(s_io0, it * step_bytes, a0, a1, a2, a3)
        cute.arch.barrier()

        # Stage 1: Parallel 16x16 diagonal inversions T_ww in 16 unrolled scalar FP32 registers (1 warp/block)
        blk_row = base_sm + (warp_id << cutlass.Uint32(4)) * cutlass.Uint32(row_bytes)
        if cutlass.const_expr(C == 64):
            blk_row = blk_row + ((warp_id >> cutlass.Uint32(1)) << cutlass.Uint32(7))
        w_bit = (warp_id & cutlass.Uint32(1)) << cutlass.Uint32(6)
        blk0 = blk_row + w_bit
        blk1 = blk_row + (w_bit ^ cutlass.Uint32(64))

        j_col = lane & cutlass.Uint32(15)
        t_regs = [cutlass.select_(j_col == cutlass.Uint32(0), cutlass.Float32(1.0), cutlass.Float32(0.0))]
        for i in cutlass.range_constexpr(1, 16):
            blk_cur = blk0 if (i & 4) == 0 else blk1
            s2 = i & 3
            row_off = i * row_bytes
            acc = cutlass.Float32(0.0)
            for kg in cutlass.range_constexpr((i + 3) // 4):
                k_start = kg * 4
                rem = min(4, i - k_start)
                phys_off = row_off + ((kg ^ s2) * 16)
                if cutlass.const_expr(rem == 1):
                    v0 = op.ld_s_f32_off(blk_cur, phys_off)
                    acc = op.fma_rn_f32(v0, t_regs[k_start], acc)
                elif cutlass.const_expr(rem == 2):
                    v0, v1 = op.ld_s_v2_f32_off(blk_cur, phys_off)
                    acc = op.fma_rn_f32(v0, t_regs[k_start], acc)
                    acc = op.fma_rn_f32(v1, t_regs[k_start + 1], acc)
                elif cutlass.const_expr(rem == 3):
                    v0, v1, v2, _ = op.ld_s_v4_f32_off(blk_cur, phys_off)
                    acc = op.fma_rn_f32(v0, t_regs[k_start], acc)
                    acc = op.fma_rn_f32(v1, t_regs[k_start + 1], acc)
                    acc = op.fma_rn_f32(v2, t_regs[k_start + 2], acc)
                else:
                    v0, v1, v2, v3 = op.ld_s_v4_f32_off(blk_cur, phys_off)
                    acc = op.fma_rn_f32(v0, t_regs[k_start], acc)
                    acc = op.fma_rn_f32(v1, t_regs[k_start + 1], acc)
                    acc = op.fma_rn_f32(v2, t_regs[k_start + 2], acc)
                    acc = op.fma_rn_f32(v3, t_regs[k_start + 3], acc)
            ti = cutlass.Float32(0.0) - acc
            ti = cutlass.select_(j_col < cutlass.Uint32(i), ti, cutlass.Float32(0.0))
            ti = cutlass.select_(j_col == cutlass.Uint32(i), cutlass.Float32(1.0), ti)
            t_regs.append(ti)

        cute.arch.barrier()
        j_b0 = j_col << cutlass.Uint32(2)
        j_bs = (j_b0, j_b0 ^ cutlass.Uint32(16), j_b0 ^ cutlass.Uint32(32), j_b0 ^ cutlass.Uint32(48))
        if lane < cutlass.Uint32(16):
            for i in cutlass.range_constexpr(16):
                blk_cur = blk0 if (i & 4) == 0 else blk1
                op.st_s_f32_off(blk_cur + j_bs[i & 3], i * row_bytes, t_regs[i])
        cute.arch.barrier()

        # Stage 2: Parallel 16x16 off-diagonal Schur updates T_10 (and T_32 for C=64)
        rsub = lane >> cutlass.Uint32(2)
        gloc = lane & cutlass.Uint32(3)
        rsub_b = rsub << cutlass.Uint32(4)
        gloc_b = gloc << cutlass.Uint32(4)

        if cutlass.const_expr(C == 64):
            w1_s2 = warp_id >> cutlass.Uint32(1)
            w0_s2 = warp_id & cutlass.Uint32(1)
            pquad = base_sm + w1_s2 * cutlass.Uint32(8320)
            rloc = (w0_s2 << cutlass.Uint32(3)) + rsub
        else:
            pquad = base_sm
            rloc = (warp_id << cutlass.Uint32(3)) + rsub

        out_row = pquad + rloc * cutlass.Uint32(row_bytes)

        # Stage 2a: M_10 = A_10 @ T_00 -> free upper-right scratch
        fc0 = cutlass.Float32(0.0)
        fc1 = cutlass.Float32(0.0)
        fc2 = cutlass.Float32(0.0)
        fc3 = cutlass.Float32(0.0)
        for kg in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = op.ld_s_v4_f32_off(out_row + (rsub_b ^ cutlass.Uint32(kg << 4)), 16 * row_bytes)
            av = (a0, a1, a2, a3)
            for d in cutlass.range_constexpr(4):
                k = kg * 4 + d
                b0, b1, b2, b3 = op.ld_s_v4_f32_off(pquad + (gloc_b ^ cutlass.Uint32((k & 7) << 4)), k * row_bytes)
                fc0 = op.fma_rn_f32(av[d], b0, fc0)
                fc1 = op.fma_rn_f32(av[d], b1, fc1)
                fc2 = op.fma_rn_f32(av[d], b2, fc2)
                fc3 = op.fma_rn_f32(av[d], b3, fc3)
        op.st_s_v4_f32(out_row + ((gloc_b ^ rsub_b) ^ cutlass.Uint32(64)), fc0, fc1, fc2, fc3)
        cute.arch.barrier()

        # Stage 2b: T_10 = -T_11 @ M_10 -> overwrite A_10
        g_bc_b = gloc_b ^ cutlass.Uint32(64)
        fc0 = cutlass.Float32(0.0)
        fc1 = cutlass.Float32(0.0)
        fc2 = cutlass.Float32(0.0)
        fc3 = cutlass.Float32(0.0)
        for kg in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = op.ld_s_v4_f32_off(out_row + (rsub_b ^ cutlass.Uint32((4 + kg) << 4)), 16 * row_bytes)
            av = (a0, a1, a2, a3)
            for d in cutlass.range_constexpr(4):
                k = kg * 4 + d
                b0, b1, b2, b3 = op.ld_s_v4_f32_off(pquad + (g_bc_b ^ cutlass.Uint32((k & 7) << 4)), k * row_bytes)
                fc0 = op.fma_rn_f32(av[d], b0, fc0)
                fc1 = op.fma_rn_f32(av[d], b1, fc1)
                fc2 = op.fma_rn_f32(av[d], b2, fc2)
                fc3 = op.fma_rn_f32(av[d], b3, fc3)
        op.st_s_v4_f32_off(
            out_row + (gloc_b ^ rsub_b),
            16 * row_bytes,
            cutlass.Float32(0.0) - fc0,
            cutlass.Float32(0.0) - fc1,
            cutlass.Float32(0.0) - fc2,
            cutlass.Float32(0.0) - fc3,
        )
        cute.arch.barrier()

        # Stage 3 (C=64 only): Bottom-left 32x32 Schur update T_BL = -T_BR @ A_BL @ T_TL
        if cutlass.const_expr(C == 64):
            w1 = tid >> cutlass.Uint32(6)
            w0 = (tid >> cutlass.Uint32(5)) & cutlass.Uint32(1)
            rsub3 = (tid & cutlass.Uint32(31)) >> cutlass.Uint32(2)
            rsub3_b = rsub3 << cutlass.Uint32(4)
            gloc3_b = (tid & cutlass.Uint32(3)) << cutlass.Uint32(4)
            # Stage 3a: M_BL = A_BL @ T_TL -> free upper-right 32x32 scratch B[0..1, 2..3]
            fc0 = cutlass.Float32(0.0)
            fc1 = cutlass.Float32(0.0)
            fc2 = cutlass.Float32(0.0)
            fc3 = cutlass.Float32(0.0)
            fc1_0 = cutlass.Float32(0.0)
            fc1_1 = cutlass.Float32(0.0)
            fc1_2 = cutlass.Float32(0.0)
            fc1_3 = cutlass.Float32(0.0)
            a_r3 = base_sm + cutlass.Uint32(8192) + (w0 << cutlass.Uint32(12)) + (rsub3 << cutlass.Uint32(8))
            gbc3 = gloc3_b ^ (w1 << cutlass.Uint32(6))
            for kg in cutlass.range_constexpr(4):
                ap = a_r3 + (rsub3_b ^ cutlass.Uint32((4 + kg) << 4))
                for h2 in cutlass.range_constexpr(2):
                    a0, a1 = op.ld_s_v2_f32_off(ap, h2 * 8)
                    a10, a11 = op.ld_s_v2_f32_off(ap, 2048 + h2 * 8)
                    av0_a = (a0, a1)
                    av1_a = (a10, a11)
                    for d in cutlass.range_constexpr(2):
                        k_cur = kg * 4 + h2 * 2 + d
                        b0, b1, b2, b3 = op.ld_s_v4_f32_off(base_sm + (gbc3 ^ cutlass.Uint32((k_cur & 7) << 4)), 4096 + k_cur * 256)
                        fc0 = op.fma_rn_f32(av0_a[d], b0, fc0)
                        fc1 = op.fma_rn_f32(av0_a[d], b1, fc1)
                        fc2 = op.fma_rn_f32(av0_a[d], b2, fc2)
                        fc3 = op.fma_rn_f32(av0_a[d], b3, fc3)
                        fc1_0 = op.fma_rn_f32(av1_a[d], b0, fc1_0)
                        fc1_1 = op.fma_rn_f32(av1_a[d], b1, fc1_1)
                        fc1_2 = op.fma_rn_f32(av1_a[d], b2, fc1_2)
                        fc1_3 = op.fma_rn_f32(av1_a[d], b3, fc1_3)
            if w1 == cutlass.Uint32(0):
                for kg1 in cutlass.range_constexpr(4):
                    ap1 = a_r3 + (rsub3_b ^ cutlass.Uint32(kg1 << 4))
                    for h2b in cutlass.range_constexpr(2):
                        a0, a1 = op.ld_s_v2_f32_off(ap1, h2b * 8)
                        a10, a11 = op.ld_s_v2_f32_off(ap1, 2048 + h2b * 8)
                        av0_b = (a0, a1)
                        av1_b = (a10, a11)
                        for d1 in cutlass.range_constexpr(2):
                            k1 = kg1 * 4 + h2b * 2 + d1
                            b0, b1, b2, b3 = op.ld_s_v4_f32_off(base_sm + (gloc3_b ^ cutlass.Uint32((k1 & 7) << 4)), k1 * 256)
                            fc0 = op.fma_rn_f32(av0_b[d1], b0, fc0)
                            fc1 = op.fma_rn_f32(av0_b[d1], b1, fc1)
                            fc2 = op.fma_rn_f32(av0_b[d1], b2, fc2)
                            fc3 = op.fma_rn_f32(av0_b[d1], b3, fc3)
                            fc1_0 = op.fma_rn_f32(av1_b[d1], b0, fc1_0)
                            fc1_1 = op.fma_rn_f32(av1_b[d1], b1, fc1_1)
                            fc1_2 = op.fma_rn_f32(av1_b[d1], b2, fc1_2)
                            fc1_3 = op.fma_rn_f32(av1_b[d1], b3, fc1_3)
            op3a = (a_r3 - cutlass.Uint32(8064)) + (gbc3 ^ rsub3_b)
            op.st_s_v4_f32(op3a, fc0, fc1, fc2, fc3)
            op.st_s_v4_f32_off(op3a, 2048, fc1_0, fc1_1, fc1_2, fc1_3)
            cute.arch.barrier()

            # Stage 3b: T_BL = -T_BR @ M_BL -> overwrite A_BL in B[2..3, 0..1]
            fc0 = cutlass.Float32(0.0)
            fc1 = cutlass.Float32(0.0)
            fc2 = cutlass.Float32(0.0)
            fc3 = cutlass.Float32(0.0)
            fc1_0 = cutlass.Float32(0.0)
            fc1_1 = cutlass.Float32(0.0)
            fc1_2 = cutlass.Float32(0.0)
            fc1_3 = cutlass.Float32(0.0)
            a_r3b = base_sm + cutlass.Uint32(8320) + (w1 << cutlass.Uint32(12)) + (rsub3 << cutlass.Uint32(8))
            gbc3b = gloc3_b ^ (w0 << cutlass.Uint32(6))
            for kg2 in cutlass.range_constexpr(4):
                ap2 = a_r3b + (rsub3_b ^ cutlass.Uint32(kg2 << 4))
                for h2c in cutlass.range_constexpr(2):
                    a0, a1 = op.ld_s_v2_f32_off(ap2, h2c * 8)
                    a10, a11 = op.ld_s_v2_f32_off(ap2, 2048 + h2c * 8)
                    av0_c = (a0, a1)
                    av1_c = (a10, a11)
                    for d2 in cutlass.range_constexpr(2):
                        k2 = kg2 * 4 + h2c * 2 + d2
                        b0, b1, b2, b3 = op.ld_s_v4_f32_off(base_sm + (gbc3b ^ cutlass.Uint32((k2 & 7) << 4)), 128 + k2 * 256)
                        fc0 = op.fma_rn_f32(av0_c[d2], b0, fc0)
                        fc1 = op.fma_rn_f32(av0_c[d2], b1, fc1)
                        fc2 = op.fma_rn_f32(av0_c[d2], b2, fc2)
                        fc3 = op.fma_rn_f32(av0_c[d2], b3, fc3)
                        fc1_0 = op.fma_rn_f32(av1_c[d2], b0, fc1_0)
                        fc1_1 = op.fma_rn_f32(av1_c[d2], b1, fc1_1)
                        fc1_2 = op.fma_rn_f32(av1_c[d2], b2, fc1_2)
                        fc1_3 = op.fma_rn_f32(av1_c[d2], b3, fc1_3)
            if w1 != cutlass.Uint32(0):
                for kg3 in cutlass.range_constexpr(4):
                    ap3 = a_r3b + (rsub3_b ^ cutlass.Uint32((4 + kg3) << 4))
                    for h2d in cutlass.range_constexpr(2):
                        a0, a1 = op.ld_s_v2_f32_off(ap3, h2d * 8)
                        a10, a11 = op.ld_s_v2_f32_off(ap3, 2048 + h2d * 8)
                        av0_d = (a0, a1)
                        av1_d = (a10, a11)
                        for d3 in cutlass.range_constexpr(2):
                            k3 = kg3 * 4 + h2d * 2 + d3
                            b0, b1, b2, b3 = op.ld_s_v4_f32_off(base_sm + (gbc3b ^ cutlass.Uint32((k3 & 7) << 4)), 4224 + k3 * 256)
                            fc0 = op.fma_rn_f32(av0_d[d3], b0, fc0)
                            fc1 = op.fma_rn_f32(av0_d[d3], b1, fc1)
                            fc2 = op.fma_rn_f32(av0_d[d3], b2, fc2)
                            fc3 = op.fma_rn_f32(av0_d[d3], b3, fc3)
                            fc1_0 = op.fma_rn_f32(av1_d[d3], b0, fc1_0)
                            fc1_1 = op.fma_rn_f32(av1_d[d3], b1, fc1_1)
                            fc1_2 = op.fma_rn_f32(av1_d[d3], b2, fc1_2)
                            fc1_3 = op.fma_rn_f32(av1_d[d3], b3, fc1_3)
            op3b = (a_r3b - cutlass.Uint32(128)) + (gbc3b ^ rsub3_b)
            op.st_s_v4_f32(op3b, cutlass.Float32(0.0) - fc0, cutlass.Float32(0.0) - fc1, cutlass.Float32(0.0) - fc2, cutlass.Float32(0.0) - fc3)
            op.st_s_v4_f32_off(op3b, 2048, cutlass.Float32(0.0) - fc1_0, cutlass.Float32(0.0) - fc1_1, cutlass.Float32(0.0) - fc1_2, cutlass.Float32(0.0) - fc1_3)
            cute.arch.barrier()

        # Phase 4: Coalesced st.global.v4.f32 of T (masking upper-triangle scratch to exact 0.0)
        g_idx4 = tid & cutlass.Uint32(g_mask)
        r0_st = tid >> cutlass.Uint32(g_shift)
        c0_st = g_idx4 << cutlass.Uint32(2)
        row_b4 = r0_st * cutlass.Uint32(row_bytes)
        g_io4 = t_mat_ptr + (cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)) + cutlass.Uint64(row_b4 + (g_idx4 << cutlass.Uint32(4)))
        s_io4 = base_sm + row_b4 + ((g_idx4 ^ r0_st) << cutlass.Uint32(4))
        for it in cutlass.range_constexpr(n_io_iters):
            row_cur = r0_st + cutlass.Uint32(it * 8)
            o0 = cutlass.Float32(0.0)
            o1 = cutlass.Float32(0.0)
            o2 = cutlass.Float32(0.0)
            o3 = cutlass.Float32(0.0)
            if row_cur >= c0_st:
                o0, o1, o2, o3 = op.ld_s_v4_f32_off(s_io4, it * step_bytes)
            op.st_g_v4_f32_off(g_io4, it * step_bytes, o0, o1, o2, o3)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        t_mat_ptr: cutlass.Uint64,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _tri_inv_kernel(t_mat_ptr).launch(
            grid=(grid_x, 1, 1),
            block=(n_threads, 1, 1),
            min_blocks_per_mp=min_ctas,
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (cutlass.Uint64(0), cutlass.Uint32(1), cuda_driver.CUstream(0))
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 7. Forward/Backward Kernel 4: Unified chunk_tx (W, U, and bwd R_bar + dv + dbeta_u)
# ---------------------------------------------------------------------------


def make_delta_chunk_tx_kernel(
    chunk_size: int = 64,
    dim: int = 64,
    mode: str = "w",
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified Tensor Core ``T @ X`` (``w``, ``u``) and ``T^T @ dU_corr`` (``bwd_r`` + ``dv`` + ``dbeta_u``)."""
    fn = "make_delta_chunk_tx_kernel"
    C = int(chunk_size)
    D = int(dim)
    nh = int(n_h)
    mode_s = str(mode).strip().lower()
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if D not in (32, 64, 128):
        raise ValueError(f"{fn}: dim must be in (32, 64, 128), got {D}")
    if mode_s not in ("w", "u", "bwd_r"):
        raise ValueError(f"{fn}: mode must be 'w', 'u', or 'bwd_r', got {mode!r}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    D_tile = 32 if D == 32 else 64
    D_tiles = D // D_tile  # 1 or 2
    M_rep = C // 32
    N_rep = D_tile // 16

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _chunk_tx_kernel(
        t_mat_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        dv_ptr: cutlass.Uint64,
        dbeta_u_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, C * C, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, D_tile * C, alignment=128)
        sA = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, C))
        sB = cute.make_tensor(sB_ptr, _make_swz_layout(cute, D_tile, C))
        sScale_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(mode_s == "bwd_r"):
            sRed_ptr = cute.arch.alloc_smem(cutlass.Float32, C * 2, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(D_tiles == 2):
            dt_idx = cta & cutlass.Uint32(1)
            bch = cta >> cutlass.Uint32(1)
            d0 = dt_idx << cutlass.Uint32(6)
        else:
            dt_idx = cutlass.Uint32(0)
            bch = cta
            d0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        ssc_base = op.smem_ptr_u32(sScale_ptr)
        sred_base = op.smem_ptr_u32(sRed_ptr) if mode_s == "bwd_r" else cutlass.Uint32(0)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        # Load per-row scale into sScale[0..C-1]
        if tid < cutlass.Uint32(C):
            off_gb = ((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            sc = op.ld_g_f32(beta_eff_ptr + off_gb)
            if cutlass.const_expr(mode_s == "w"):
                g_v = op.ld_g_f32(g_cs_ptr + off_gb)
                if cutlass.const_expr(doc_f):
                    m0 = (op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                        op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)
                    )
                    sc = sc * op.safe_exp_f32(g_v, m0)
                else:
                    sc = sc * op.safe_exp_f32(g_v)
            op.st_s_f32(ssc_base + (tid << cutlass.Uint32(2)), sc)
        cute.arch.barrier()

        # Load T (normal for w/u, transposed for bwd_r) into sA[C, C]
        t_c = t_mat_ptr + cutlass.Uint64(bch) * cutlass.Uint64(C * C * 4)
        _load_f32_cc_swz(op, cutlass, tid=tid, s_base=sa_base, g_base=t_c, C=C, io_norm=io_norm, transpose=(mode_s == "bwd_r"))

        # Load X into transposed sB[D_tile, C]
        if cutlass.const_expr(mode_s == "bwd_r"):
            x_base = x_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(C * D) + cutlass.Uint64(d0)) << cutlass.Uint64(1))
            _load_io_transposed_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=x_base, g_tstr=cutlass.Uint64(0),
                s0=s0, S_len=S_len, C=C, cols=D_tile, io_norm=io_norm,
                from_chunk_buf=True, chunk_row_bytes=D * 2,
            )
        else:
            x_H = Hk if mode_s == "w" else Hv
            x_h = hk if mode_s == "w" else hv
            x_tstr = cutlass.Uint64(x_H) * cutlass.Uint64(D * 2)
            x_base = x_ptr + (
                ((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(x_H) + cutlass.Uint64(x_h)) * cutlass.Uint64(D) + cutlass.Uint64(d0))
                << cutlass.Uint64(1)
            )
            _load_io_transposed_swz(
                op, cutlass, tid=tid, s_base=sb_base, g_base=x_base, g_tstr=x_tstr,
                s0=s0, S_len=S_len, C=C, cols=D_tile, io_norm=io_norm, nh=nh,
                has_doc_id=doc_f, sval_base=sval_base, row_scale_base=ssc_base,
            )

        cute.arch.barrier()

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)
        tCrC = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, D_tile)), cutlass.Float32)
        tCrC.fill(0.0)
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((C, D_tile)))

        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sA, sB, tCrC, C, D_tile, C)

        # Store out[bch, row, d0 + col]
        out_c = out_ptr + (cutlass.Uint64(bch) * cutlass.Uint64(C * D * 2))
        for mi in cutlass.range_constexpr(M_rep):
            r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
            r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
            for nj in cutlass.range_constexpr(N_rep):
                c0 = d0 + cutlass.Uint32(tCcC[(0, 0), 0, nj][1])
                op.st_g_b32(
                    out_c + (cutlass.Uint64(r0 * cutlass.Uint32(D) + c0) << cutlass.Uint64(1)),
                    op.pack_io2(tCrC[(0, 0), mi, nj], tCrC[(1, 0), mi, nj], io_norm),
                )
                op.st_g_b32(
                    out_c + (cutlass.Uint64(r1 * cutlass.Uint32(D) + c0) << cutlass.Uint64(1)),
                    op.pack_io2(tCrC[(0, 1), mi, nj], tCrC[(1, 1), mi, nj], io_norm),
                )

        if cutlass.const_expr(mode_s == "bwd_r"):
            # Store dv = beta_eff * R_bar and deterministic dbeta_u_part = <R_bar, v>
            v_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(D * 2)
            v_base = v_ptr + (
                ((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(D) + cutlass.Uint64(d0))
                << cutlass.Uint64(1)
            )
            dv_base = dv_ptr + (
                ((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(D) + cutlass.Uint64(d0))
                << cutlass.Uint64(1)
            )
            for mi in cutlass.range_constexpr(M_rep):
                r0 = cutlass.Uint32(tCcC[(0, 0), mi, 0][0])
                r1 = cutlass.Uint32(tCcC[(0, 1), mi, 0][0])
                b0 = op.ld_s_f32(ssc_base + (r0 << cutlass.Uint32(2)))
                b1 = op.ld_s_f32(ssc_base + (r1 << cutlass.Uint32(2)))
                sr0 = s0 + r0
                sr1 = s0 + r1
                p0 = sr0 < S_len
                p1 = sr1 < S_len
                g0 = dv_base + cutlass.Uint64(sr0) * v_tstr
                g1 = dv_base + cutlass.Uint64(sr1) * v_tstr
                for nj in cutlass.range_constexpr(N_rep):
                    cb = cutlass.Uint64(tCcC[(0, 0), 0, nj][1]) << cutlass.Uint64(1)
                    if p0:
                        op.st_g_b32(g0 + cb, op.pack_io2(tCrC[(0, 0), mi, nj] * b0, tCrC[(1, 0), mi, nj] * b0, io_norm))
                    if p1:
                        op.st_g_b32(g1 + cb, op.pack_io2(tCrC[(0, 1), mi, nj] * b1, tCrC[(1, 1), mi, nj] * b1, io_norm))

            _row_dot_reduce_store(
                op, ao, cute, cutlass, tid=tid, tCrC=tCrC, tCcC=tCcC, C=C, N_tile=D_tile,
                sred_base=sred_base, part_ptr=dbeta_u_part_ptr, bch_idx=bch, tile_idx=dt_idx, n_tiles=D_tiles,
                vec_mode="global_io", io_norm=io_norm, s0=s0, S_len=S_len, nh=nh,
                has_doc_id=doc_f, sval_base=sval_base, g_vec_base=v_base, g_vec_tstr=v_tstr,
            )

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        t_mat_ptr: cutlass.Uint64,
        x_ptr: cutlass.Uint64,
        beta_eff_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        v_ptr: cutlass.Uint64,
        dv_ptr: cutlass.Uint64,
        dbeta_u_part_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_tx_kernel(
            t_mat_ptr, x_ptr, beta_eff_ptr, g_cs_ptr, out_ptr, v_ptr, dv_ptr, dbeta_u_part_ptr, doc_ptr,
            T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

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
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args


# ---------------------------------------------------------------------------
# 8. Forward Kernel 5: Unified state_recurrence (BV=16/32 FP32 Reg-Resident H)
# ---------------------------------------------------------------------------


def make_delta_state_recurrence_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
    bv_tile: int = 32,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    state_dtype: str = "float32",
):
    """Unified BV=16/32 FP32 register-resident forward state recurrence (GDN + GDP GQA, arbitrary nchunks).

    Optional varlen extensions (leaving default ABI/export names untouched):
      - ``has_slot_ids=True``: per-row ``slot_ids[B]`` (when ``doc_state=False``) or per-doc
        ``slot_ids[num_docs]`` (when ``doc_state=True``) indexing ``[num_slots, Hv, DK, DV]``.
      - ``doc_state=True``: chunk-aligned packed multi-doc state pool lifecycle; computes
        ``glast`` and ``seg_end`` from the last valid slot, skips all-pad chunks without
        clobbering ``tCrH``, loads ``initial_state[slot]`` at doc-start chunks, and flushes
        ``final_state[slot]`` at doc-end chunks.
      - ``state_dtype="bfloat16"``: BF16 I/O on ``initial_state`` / ``final_state`` (internal
        ``tCrH`` and ``h_states`` remain FP32).
    """
    fn = "make_delta_state_recurrence_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    if isinstance(bv_tile, bool) or not isinstance(bv_tile, int):
        raise TypeError(
            f"{fn}: bv_tile must be an integer in {_VALID_STATE_REC_BV_TILES}, got {type(bv_tile).__name__} ({bv_tile!r})"
        )
    BV = int(bv_tile)
    if BV not in _VALID_STATE_REC_BV_TILES:
        raise ValueError(f"{fn}: bv_tile must be in {_VALID_STATE_REC_BV_TILES}, got {BV}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    slots_f = bool(has_slot_ids)
    ds_f = bool(doc_state)
    if ds_f and (not doc_f or pad_rst):
        raise ValueError(f"{fn}: doc_state=True requires has_doc_id=True and pad_resets_state=False")
    st_norm = _norm_scalar_dtype(state_dtype, "state_dtype", fn)
    if st_norm not in ("float32", "bfloat16"):
        raise ValueError(f"{fn}: state_dtype must be 'float32' or 'bfloat16', got {state_dtype!r}")
    st_bf16 = st_norm == "bfloat16"
    st_eb = 2 if st_bf16 else 4
    st_sh = 1 if st_bf16 else 2
    use_ext_abi = slots_f or ds_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    bv_shift = 4 if BV == 16 else 5
    N_v = BV // 16  # 1 or 2
    V_tiles = DV // BV  # 1, 2, 4, or 8
    v_shift = {1: 0, 2: 1, 4: 2, 8: 3}[V_tiles]
    K_tile = 32 if DK == 32 else 64
    K_iters = DK // K_tile  # 1 or 2
    M_h = DK // 32  # 1, 2, or 4
    M_u = C // 32  # 1 or 2
    min_ctas = (3 if DK == 128 else 4) if BV == 32 else (3 if DK == 128 else 5)

    # Union SMEM in ab_dt elements (each 2 bytes):
    #   Phase 1: sW[C, K_tile] + sH[BV, K_tile]
    #   Phase 2: sKt[DK, C] + sU[BV, C]
    sw_elems = C * K_tile
    sh_elems = BV * K_tile
    skt_elems = DK * C
    su_elems = BV * C
    s_main_elems = max(sw_elems + sh_elems, skt_elems + su_elems)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    if not use_ext_abi:
        @cute.kernel
        def _state_rec_kernel(
            k_ptr: cutlass.Uint64,
            g_cs_ptr: cutlass.Uint64,
            w_mat_ptr: cutlass.Uint64,
            u_corr_ptr: cutlass.Uint64,
            h_states_ptr: cutlass.Uint64,
            init_ptr: cutlass.Uint64,
            final_ptr: cutlass.Uint64,
            doc_ptr: cutlass.Uint64,
            T: cutlass.Uint32,
            Hk: cutlass.Uint32,
            Hv: cutlass.Uint32,
            gqa: cutlass.Uint32,
            nchunks: cutlass.Uint32,
        ):
            sMain_ptr = cute.arch.alloc_smem(ab_dt, s_main_elems, alignment=128)
            sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
            sGsc_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
            if cutlass.const_expr(doc_f):
                sCfl_ptr = cute.arch.alloc_smem(cutlass.Uint32, 128, alignment=16)
                sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
                sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

            bid_x, _, _ = cute.arch.block_idx()
            tid_i, _, _ = cute.arch.thread_idx()
            cta = cutlass.Uint32(bid_x)
            tid = cutlass.Uint32(tid_i)

            if cutlass.const_expr(V_tiles > 1):
                vt = cta & cutlass.Uint32(V_tiles - 1)
                bh = cta >> cutlass.Uint32(v_shift)
                v0 = vt << cutlass.Uint32(bv_shift)
            else:
                vt = cutlass.Uint32(0)
                bh = cta
                v0 = cutlass.Uint32(0)

            S_len = T * cutlass.Uint32(nh)
            hv = bh % Hv
            b_idx = bh // Hv
            hk = hv // gqa

            sW = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, C, K_tile))
            sH = cute.make_tensor(sMain_ptr + sw_elems, _make_swz_layout(cute, BV, K_tile))
            sKt = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, DK, C))
            sU = cute.make_tensor(sMain_ptr + skt_elems, _make_swz_layout(cute, BV, C))

            sw_base = op.smem_ptr_u32(sMain_ptr)
            sh_base = sw_base + cutlass.Uint32(sw_elems * 2)
            skt_base = sw_base
            su_base = sw_base + cutlass.Uint32(skt_elems * 2)
            sg_base = op.smem_ptr_u32(sG_ptr)
            sgsc_base = op.smem_ptr_u32(sGsc_ptr)
            scfl_base = op.smem_ptr_u32(sCfl_ptr) if doc_f else cutlass.Uint32(0)
            sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
            sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

            tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i, n_tile=BV)
            tCrH = cute.make_rmem_tensor(thr_mma.partition_shape_C((DK, BV)), cutlass.Float32)
            tCrH.fill(0.0)
            tCcH = thr_mma.partition_C(cute.make_identity_tensor((DK, BV)))
            tCcU = thr_mma.partition_C(cute.make_identity_tensor((C, BV)))

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            thr_r0 = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
            thr_c0 = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
            h_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(2)
            u_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(1)

            if init_ptr != cutlass.Uint64(0):
                load_init = cutlass.Boolean(True)
                if cutlass.const_expr(pad_rst):
                    doc_b0 = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                    load_init = op.ld_g_s32(doc_b0) >= cutlass.Int32(0)
                if load_init:
                    st_init_off = (
                        cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(1)
                        if st_bf16
                        else h_thr_off0
                    )
                    init_bh = init_ptr + cutlass.Uint64(bh) * cutlass.Uint64(DK * DV * st_eb) + st_init_off
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            off0 = (mi * 32 * DV + nj * 16) * st_eb
                            off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                            if cutlass.const_expr(st_bf16):
                                f0, f1 = op.unpack_io2(op.ld_g_b32_off(init_bh, off0), "bfloat16")
                                f2, f3 = op.unpack_io2(op.ld_g_b32_off(init_bh, off1), "bfloat16")
                            else:
                                f0, f1 = op.ld_g_v2_f32_off(init_bh, off0)
                                f2, f3 = op.ld_g_v2_f32_off(init_bh, off1)
                            tCrH[(0, 0), mi, nj] = f0
                            tCrH[(1, 0), mi, nj] = f1
                            tCrH[(0, 1), mi, nj] = f2
                            tCrH[(1, 1), mi, nj] = f3

            bh0 = cutlass.Uint64(b_idx) * cutlass.Uint64(nchunks) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
            h_c = h_states_ptr + bh0 * cutlass.Uint64(DK * DV * 4) + h_thr_off0
            w_c = w_mat_ptr + bh0 * cutlass.Uint64(C * DK * 2)
            u_c = u_corr_ptr + bh0 * cutlass.Uint64(C * DV * 2) + u_thr_off0
            g_c = g_cs_ptr + bh0 * cutlass.Uint64(C * 4)

            k_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
            k_base = k_ptr + (
                (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk))
                * cutlass.Uint64(DK * 2)
            )

            c_idx = cutlass.Uint32(0)
            while c_idx < nchunks:
                s0 = c_idx << cutlass.Uint32(q_shift)
                same_span = cutlass.Boolean(True)
                if cutlass.const_expr(doc_f):
                    cloc = c_idx & cutlass.Uint32(127)
                    if cloc == cutlass.Uint32(0):
                        if c_idx > cutlass.Uint32(0):
                            cute.arch.barrier()
                        doc_b_cur = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                        _fill_chunk_doc_flags_tile(
                            op, cute, cutlass, tid=tid, scfl_base=scfl_base, c_tile_base=c_idx,
                            nchunks=nchunks, doc_b_ptr=doc_b_cur, T=T, S_len=S_len, C=C, nh=nh, pad_resets_state=pad_rst,
                        )
                    fl = op.ld_s_u32(scfl_base + (cloc << cutlass.Uint32(2)))
                    carry_in = (fl & cutlass.Uint32(1)) != cutlass.Uint32(0)
                    same_span = (fl & cutlass.Uint32(2)) != cutlass.Uint32(0)
                    _build_sseg_svalid(
                        op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                        doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
                    )
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            tCrH[(0, 0), mi, nj] = cutlass.select_(carry_in, tCrH[(0, 0), mi, nj], cutlass.Float32(0.0))
                            tCrH[(1, 0), mi, nj] = cutlass.select_(carry_in, tCrH[(1, 0), mi, nj], cutlass.Float32(0.0))
                            tCrH[(0, 1), mi, nj] = cutlass.select_(carry_in, tCrH[(0, 1), mi, nj], cutlass.Float32(0.0))
                            tCrH[(1, 1), mi, nj] = cutlass.select_(carry_in, tCrH[(1, 1), mi, nj], cutlass.Float32(0.0))

                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(N_v):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        op.st_g_v2_f32_off(h_c, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                        op.st_g_v2_f32_off(h_c, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

                if tid < cutlass.Uint32(C):
                    op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_c + (cutlass.Uint64(tid) << cutlass.Uint64(2))))

                tCrU = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, BV)), cutlass.Float32)
                tCrU.fill(0.0)
                for kb in cutlass.range_constexpr(K_iters):
                    cute.arch.barrier()
                    mi_lo = kb * (K_tile // 32)
                    mi_hi = mi_lo + (K_tile // 32)
                    for mi in cutlass.range_constexpr(mi_lo, mi_hi):
                        kr0 = cutlass.Uint32(tCcH[(0, 0), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                        kr1 = cutlass.Uint32(tCcH[(0, 1), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                        for nj in cutlass.range_constexpr(N_v):
                            vc0 = cutlass.Uint32(tCcH[(0, 0), 0, nj][1])
                            vc1 = vc0 + cutlass.Uint32(1)
                            if cutlass.const_expr(BV == 16):
                                op.st_s_u16_lo_hi(
                                    sh_base + op.swz_byte_off(vc0, kr0, K_tile),
                                    sh_base + op.swz_byte_off(vc1, kr0, K_tile),
                                    op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], io_norm),
                                )
                                op.st_s_u16_lo_hi(
                                    sh_base + op.swz_byte_off(vc0, kr1, K_tile),
                                    sh_base + op.swz_byte_off(vc1, kr1, K_tile),
                                    op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], io_norm),
                                )
                            else:
                                op.st_s_io(sh_base + op.swz_byte_off(vc0, kr0, K_tile), tCrH[(0, 0), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc1, kr0, K_tile), tCrH[(1, 0), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc0, kr1, K_tile), tCrH[(0, 1), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc1, kr1, K_tile), tCrH[(1, 1), mi, nj], io_norm)
                    _load_io_rowmajor_swz(
                        op, cutlass, tid=tid, s_base=sw_base,
                        g_base=w_c + cutlass.Uint64(kb * K_tile * 2),
                        g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=K_tile,
                        io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DK * 2,
                    )
                    cute.arch.barrier()
                    _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sW, sH, tCrU, C, BV, K_tile)

                if cutlass.const_expr(BV == 16):
                    glast_p1 = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                    seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
                    if tid < cutlass.Uint32(C):
                        s_loc = s0 + tid
                        inb = s_loc < S_len
                        if cutlass.const_expr(doc_f):
                            inb = inb & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                        g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                        op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast_p1 - g_j, inb))
                    u_raw0 = []
                    u_raw1 = []
                    for mi in cutlass.range_constexpr(M_u):
                        for nj in cutlass.range_constexpr(N_v):
                            u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                            u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                    cute.arch.barrier()

                    for mi in cutlass.range_constexpr(M_u):
                        r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                        r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                        for nj in cutlass.range_constexpr(N_v):
                            idx_u = mi * N_v + nj
                            vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                            vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                            uo0 = (mi * 32 * DV + nj * 16) * 2
                            uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                            f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                            pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo0, pk0)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                            f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                            pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo1, pk1)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)
                    glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                else:
                    cute.arch.barrier()
                    u_raw0 = []
                    u_raw1 = []
                    for mi in cutlass.range_constexpr(M_u):
                        for nj in cutlass.range_constexpr(N_v):
                            u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                            u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                    for mi in cutlass.range_constexpr(M_u):
                        r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                        r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                        for nj in cutlass.range_constexpr(N_v):
                            idx_u = mi * N_v + nj
                            vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                            vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                            uo0 = (mi * 32 * DV + nj * 16) * 2
                            uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                            f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                            pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo0, pk0)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                            f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                            pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo1, pk1)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)

                    glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                    seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
                    if tid < cutlass.Uint32(C):
                        s_loc = s0 + tid
                        inb = s_loc < S_len
                        if cutlass.const_expr(doc_f):
                            inb = inb & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                        g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                        op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast - g_j, inb))
                    cute.arch.barrier()

                for kb in cutlass.range_constexpr(K_iters):
                    _load_io_transposed_swz(
                        op, cutlass, tid=tid,
                        s_base=skt_base + cutlass.Uint32(kb * K_tile * C * 2),
                        g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                        g_tstr=k_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                        io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
                        row_scale_base=sgsc_base,
                    )
                cute.arch.barrier()

                dec = op.safe_exp_f32(glast, same_span) if doc_f else op.safe_exp_f32(glast)
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(N_v):
                        if cutlass.const_expr(doc_f):
                            tCrH[(0, 0), mi, nj] = cutlass.select_(same_span, tCrH[(0, 0), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(1, 0), mi, nj] = cutlass.select_(same_span, tCrH[(1, 0), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(0, 1), mi, nj] = cutlass.select_(same_span, tCrH[(0, 1), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(1, 1), mi, nj] = cutlass.select_(same_span, tCrH[(1, 1), mi, nj] * dec, cutlass.Float32(0.0))
                        else:
                            tCrH[(0, 0), mi, nj] = tCrH[(0, 0), mi, nj] * dec
                            tCrH[(1, 0), mi, nj] = tCrH[(1, 0), mi, nj] * dec
                            tCrH[(0, 1), mi, nj] = tCrH[(0, 1), mi, nj] * dec
                            tCrH[(1, 1), mi, nj] = tCrH[(1, 1), mi, nj] * dec

                _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sKt, sU, tCrH, DK, BV, C)

                h_c = h_c + cutlass.Uint64(Hv) * cutlass.Uint64(DK * DV * 4)
                w_c = w_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * DK * 2)
                u_c = u_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * DV * 2)
                g_c = g_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * 4)
                c_idx = c_idx + cutlass.Uint32(1)

            if final_ptr != cutlass.Uint64(0):
                r_fin = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
                c_fin = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
                fin_bh = (
                    final_ptr
                    + cutlass.Uint64(bh) * cutlass.Uint64(DK * DV * st_eb)
                    + (cutlass.Uint64(r_fin * cutlass.Uint32(DV) + c_fin) << cutlass.Uint64(st_sh))
                )
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(N_v):
                        off0 = (mi * 32 * DV + nj * 16) * st_eb
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                        if cutlass.const_expr(st_bf16):
                            op.st_g_b32_off(fin_bh, off0, op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], "bfloat16"))
                            op.st_g_b32_off(fin_bh, off1, op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], "bfloat16"))
                        else:
                            op.st_g_v2_f32_off(fin_bh, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                            op.st_g_v2_f32_off(fin_bh, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launcher(
            k_ptr: cutlass.Uint64,
            g_cs_ptr: cutlass.Uint64,
            w_mat_ptr: cutlass.Uint64,
            u_corr_ptr: cutlass.Uint64,
            h_states_ptr: cutlass.Uint64,
            init_ptr: cutlass.Uint64,
            final_ptr: cutlass.Uint64,
            doc_ptr: cutlass.Uint64,
            T: cutlass.Uint32,
            Hk: cutlass.Uint32,
            Hv: cutlass.Uint32,
            gqa: cutlass.Uint32,
            nchunks: cutlass.Uint32,
            grid_x: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _state_rec_kernel(
                k_ptr, g_cs_ptr, w_mat_ptr, u_corr_ptr, h_states_ptr, init_ptr, final_ptr, doc_ptr,
                T, Hk, Hv, gqa, nchunks,
            ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), min_blocks_per_mp=min_ctas, stream=stream, use_pdl=use_pdl)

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
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launcher, fake_args

    @cute.jit
    def _emit_state_rec_body(
        k_ptr,
        g_cs_ptr,
        w_mat_ptr,
        u_corr_ptr,
        h_states_ptr,
        init_ptr,
        final_ptr,
        doc_ptr,
        T,
        Hk,
        Hv,
        gqa,
        nchunks,
        slot_ids_ptr,
        num_docs,
        num_slots,
    ):
        sMain_ptr = cute.arch.alloc_smem(ab_dt, s_main_elems, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sGsc_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(doc_f):
            if cutlass.const_expr(not ds_f):
                sCfl_ptr = cute.arch.alloc_smem(cutlass.Uint32, 128, alignment=16)
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(V_tiles > 1):
            vt = cta & cutlass.Uint32(V_tiles - 1)
            bh = cta >> cutlass.Uint32(v_shift)
            v0 = vt << cutlass.Uint32(bv_shift)
        else:
            vt = cutlass.Uint32(0)
            bh = cta
            v0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bh % Hv
        b_idx = bh // Hv
        hk = hv // gqa

        sW = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, C, K_tile))
        sH = cute.make_tensor(sMain_ptr + sw_elems, _make_swz_layout(cute, BV, K_tile))
        sKt = cute.make_tensor(sMain_ptr, _make_swz_layout(cute, DK, C))
        sU = cute.make_tensor(sMain_ptr + skt_elems, _make_swz_layout(cute, BV, C))

        sw_base = op.smem_ptr_u32(sMain_ptr)
        sh_base = sw_base + cutlass.Uint32(sw_elems * 2)
        skt_base = sw_base
        su_base = sw_base + cutlass.Uint32(skt_elems * 2)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sgsc_base = op.smem_ptr_u32(sGsc_ptr)
        scfl_base = op.smem_ptr_u32(sCfl_ptr) if (doc_f and not ds_f) else cutlass.Uint32(0)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i, n_tile=BV)
        tCrH = cute.make_rmem_tensor(thr_mma.partition_shape_C((DK, BV)), cutlass.Float32)
        tCrH.fill(0.0)
        tCcH = thr_mma.partition_C(cute.make_identity_tensor((DK, BV)))
        tCcU = thr_mma.partition_C(cute.make_identity_tensor((C, BV)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        thr_r0 = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
        thr_c0 = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
        h_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(2)
        st_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(st_sh)
        u_thr_off0 = cutlass.Uint64(thr_r0 * cutlass.Uint32(DV) + thr_c0) << cutlass.Uint64(1)

        # Pre-loop initial_state load (non-doc_state mode only)
        if cutlass.const_expr(not ds_f):
            if init_ptr != cutlass.Uint64(0):
                load_init = cutlass.Boolean(True)
                init_slot = b_idx
                if cutlass.const_expr(pad_rst):
                    doc_b0 = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                    load_init = op.ld_g_s32(doc_b0) >= cutlass.Int32(0)
                if cutlass.const_expr(slots_f):
                    rs_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b_idx) << cutlass.Uint64(2)))
                    load_init = load_init & (rs_raw >= cutlass.Int32(0)) & (cutlass.Uint32(rs_raw) < num_slots)
                    init_slot = cutlass.Uint32(rs_raw)
                if load_init:
                    init_bh = (
                        init_ptr
                        + (cutlass.Uint64(init_slot) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                        * cutlass.Uint64(DK * DV * st_eb)
                        + st_thr_off0
                    )
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            off0 = (mi * 32 * DV + nj * 16) * st_eb
                            off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                            if cutlass.const_expr(st_bf16):
                                f0, f1 = op.unpack_io2(op.ld_g_b32_off(init_bh, off0), "bfloat16")
                                f2, f3 = op.unpack_io2(op.ld_g_b32_off(init_bh, off1), "bfloat16")
                            else:
                                f0, f1 = op.ld_g_v2_f32_off(init_bh, off0)
                                f2, f3 = op.ld_g_v2_f32_off(init_bh, off1)
                            tCrH[(0, 0), mi, nj] = f0
                            tCrH[(1, 0), mi, nj] = f1
                            tCrH[(0, 1), mi, nj] = f2
                            tCrH[(1, 1), mi, nj] = f3

        bh0 = cutlass.Uint64(b_idx) * cutlass.Uint64(nchunks) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)
        h_c = h_states_ptr + bh0 * cutlass.Uint64(DK * DV * 4) + h_thr_off0
        w_c = w_mat_ptr + bh0 * cutlass.Uint64(C * DK * 2)
        u_c = u_corr_ptr + bh0 * cutlass.Uint64(C * DV * 2) + u_thr_off0
        g_c = g_cs_ptr + bh0 * cutlass.Uint64(C * 4)

        k_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        k_base = k_ptr + (
            (cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk))
            * cutlass.Uint64(DK * 2)
        )

        c_idx = cutlass.Uint32(0)
        while c_idx < nchunks:
            s0 = c_idx << cutlass.Uint32(q_shift)
            if cutlass.const_expr(ds_f):
                _build_sseg_svalid(
                    op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                    doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=False,
                )
                # Compute CTA-uniform first_v (fv) and last_v (lv) from synchronized sval_base.
                lane = tid & cutlass.Uint32(31)
                v_lo = op.ld_s_u32(sval_base + (lane << cutlass.Uint32(2)))
                lv = cutlass.select_(v_lo != cutlass.Uint32(0), cutlass.Int32(lane), cutlass.Int32(-1))
                fv = cutlass.select_(v_lo != cutlass.Uint32(0), cutlass.Int32(lane), cutlass.Int32(C))
                if cutlass.const_expr(C == 64):
                    v_hi = op.ld_s_u32(sval_base + ((lane + cutlass.Uint32(32)) << cutlass.Uint32(2)))
                    lv_hi = cutlass.select_(v_hi != cutlass.Uint32(0), cutlass.Int32(lane + cutlass.Uint32(32)), cutlass.Int32(-1))
                    fv_hi = cutlass.select_(v_hi != cutlass.Uint32(0), cutlass.Int32(lane + cutlass.Uint32(32)), cutlass.Int32(C))
                    lv = cutlass.select_(lv_hi > lv, lv_hi, lv)
                    fv = cutlass.select_(fv_hi < fv, fv_hi, fv)
                for sh_i in cutlass.range_constexpr(5):
                    off = 1 << sh_i
                    lv_o = op.shfl_down_s32(lv, off)
                    fv_o = op.shfl_down_s32(fv, off)
                    lv = cutlass.select_(lv_o > lv, lv_o, lv)
                    fv = cutlass.select_(fv_o < fv, fv_o, fv)
                lv = op.shfl_idx_s32(lv, 0)
                fv = op.shfl_idx_s32(fv, 0)
                has_valid = lv >= cutlass.Int32(0)

                if has_valid:
                    fv_u = cutlass.Uint32(fv)
                    lv_u = cutlass.Uint32(lv)
                    s_first = s0 + fv_u
                    s_last = s0 + lv_u
                    t_first, _ = op.divmod_nh(s_first, nh)
                    doc_b_cur = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                    doc_cur = op.ld_g_s32(doc_b_cur + (cutlass.Uint64(t_first) << cutlass.Uint64(2)))
                    is_start = cutlass.Boolean(True)
                    if s_first > cutlass.Uint32(0):
                        t_prev, _ = op.divmod_nh(s_first - cutlass.Uint32(1), nh)
                        is_start = op.ld_g_s32(doc_b_cur + (cutlass.Uint64(t_prev) << cutlass.Uint64(2))) != doc_cur
                    is_end = cutlass.Boolean(True)
                    if s_last + cutlass.Uint32(1) < S_len:
                        t_next, _ = op.divmod_nh(s_last + cutlass.Uint32(1), nh)
                        is_end = op.ld_g_s32(doc_b_cur + (cutlass.Uint64(t_next) << cutlass.Uint64(2))) != doc_cur

                    s_raw = doc_cur
                    if slot_ids_ptr != cutlass.Uint64(0):
                        if cutlass.Uint32(doc_cur) < num_docs:
                            s_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(doc_cur) << cutlass.Uint64(2)))
                        else:
                            s_raw = cutlass.Int32(-1)
                    s_ok = (s_raw >= cutlass.Int32(0)) and (cutlass.Uint32(s_raw) < num_slots)

                    if is_start:
                        if (init_ptr != cutlass.Uint64(0)) and s_ok:
                            init_bh = (
                                init_ptr
                                + (cutlass.Uint64(s_raw) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                                * cutlass.Uint64(DK * DV * st_eb)
                                + st_thr_off0
                            )
                            for mi in cutlass.range_constexpr(M_h):
                                for nj in cutlass.range_constexpr(N_v):
                                    off0 = (mi * 32 * DV + nj * 16) * st_eb
                                    off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                                    if cutlass.const_expr(st_bf16):
                                        f0, f1 = op.unpack_io2(op.ld_g_b32_off(init_bh, off0), "bfloat16")
                                        f2, f3 = op.unpack_io2(op.ld_g_b32_off(init_bh, off1), "bfloat16")
                                    else:
                                        f0, f1 = op.ld_g_v2_f32_off(init_bh, off0)
                                        f2, f3 = op.ld_g_v2_f32_off(init_bh, off1)
                                    tCrH[(0, 0), mi, nj] = f0
                                    tCrH[(1, 0), mi, nj] = f1
                                    tCrH[(0, 1), mi, nj] = f2
                                    tCrH[(1, 1), mi, nj] = f3
                        else:
                            tCrH.fill(0.0)

                    # Store chunk-entering FP32 state H_in -> h_states[b, c, hv]
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            off0 = (mi * 32 * DV + nj * 16) * 4
                            off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                            op.st_g_v2_f32_off(h_c, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                            op.st_g_v2_f32_off(h_c, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

                    if tid < cutlass.Uint32(C):
                        op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_c + (cutlass.Uint64(tid) << cutlass.Uint64(2))))

                    # Phase 1: tCrU = W_c @ H_in
                    tCrU = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, BV)), cutlass.Float32)
                    tCrU.fill(0.0)
                    for kb in cutlass.range_constexpr(K_iters):
                        cute.arch.barrier()
                        mi_lo = kb * (K_tile // 32)
                        mi_hi = mi_lo + (K_tile // 32)
                        for mi in cutlass.range_constexpr(mi_lo, mi_hi):
                            kr0 = cutlass.Uint32(tCcH[(0, 0), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                            kr1 = cutlass.Uint32(tCcH[(0, 1), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                            for nj in cutlass.range_constexpr(N_v):
                                vc0 = cutlass.Uint32(tCcH[(0, 0), 0, nj][1])
                                vc1 = vc0 + cutlass.Uint32(1)
                                if cutlass.const_expr(BV == 16):
                                    op.st_s_u16_lo_hi(
                                        sh_base + op.swz_byte_off(vc0, kr0, K_tile),
                                        sh_base + op.swz_byte_off(vc1, kr0, K_tile),
                                        op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], io_norm),
                                    )
                                    op.st_s_u16_lo_hi(
                                        sh_base + op.swz_byte_off(vc0, kr1, K_tile),
                                        sh_base + op.swz_byte_off(vc1, kr1, K_tile),
                                        op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], io_norm),
                                    )
                                else:
                                    op.st_s_io(sh_base + op.swz_byte_off(vc0, kr0, K_tile), tCrH[(0, 0), mi, nj], io_norm)
                                    op.st_s_io(sh_base + op.swz_byte_off(vc1, kr0, K_tile), tCrH[(1, 0), mi, nj], io_norm)
                                    op.st_s_io(sh_base + op.swz_byte_off(vc0, kr1, K_tile), tCrH[(0, 1), mi, nj], io_norm)
                                    op.st_s_io(sh_base + op.swz_byte_off(vc1, kr1, K_tile), tCrH[(1, 1), mi, nj], io_norm)
                        _load_io_rowmajor_swz(
                            op, cutlass, tid=tid, s_base=sw_base,
                            g_base=w_c + cutlass.Uint64(kb * K_tile * 2),
                            g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=K_tile,
                            io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DK * 2,
                        )
                        cute.arch.barrier()
                        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sW, sH, tCrU, C, BV, K_tile)

                    if cutlass.const_expr(BV == 16):
                        glast_p1 = op.ld_s_f32(sg_base + (lv_u << cutlass.Uint32(2)))
                        seg_end = op.ld_s_s32(sseg_base + (lv_u << cutlass.Uint32(2)))
                        if tid < cutlass.Uint32(C):
                            s_loc = s0 + tid
                            inb = (s_loc < S_len) & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                            g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                            op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast_p1 - g_j, inb))
                        u_raw0 = []
                        u_raw1 = []
                        for mi in cutlass.range_constexpr(M_u):
                            for nj in cutlass.range_constexpr(N_v):
                                u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                                u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                        cute.arch.barrier()

                        for mi in cutlass.range_constexpr(M_u):
                            r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                            r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                            for nj in cutlass.range_constexpr(N_v):
                                idx_u = mi * N_v + nj
                                vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                                vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                                uo0 = (mi * 32 * DV + nj * 16) * 2
                                uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                                f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                                pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                                op.st_g_b32_off(u_c, uo0, pk0)
                                op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                                f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                                pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                                op.st_g_b32_off(u_c, uo1, pk1)
                                op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)
                        glast = glast_p1
                    else:
                        cute.arch.barrier()
                        u_raw0 = []
                        u_raw1 = []
                        for mi in cutlass.range_constexpr(M_u):
                            for nj in cutlass.range_constexpr(N_v):
                                u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                                u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                        for mi in cutlass.range_constexpr(M_u):
                            r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                            r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                            for nj in cutlass.range_constexpr(N_v):
                                idx_u = mi * N_v + nj
                                vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                                vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                                uo0 = (mi * 32 * DV + nj * 16) * 2
                                uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                                f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                                pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                                op.st_g_b32_off(u_c, uo0, pk0)
                                op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                                f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                                pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                                op.st_g_b32_off(u_c, uo1, pk1)
                                op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)

                        glast = op.ld_s_f32(sg_base + (lv_u << cutlass.Uint32(2)))
                        seg_end = op.ld_s_s32(sseg_base + (lv_u << cutlass.Uint32(2)))
                        if tid < cutlass.Uint32(C):
                            s_loc = s0 + tid
                            inb = (s_loc < S_len) & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                            g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                            op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast - g_j, inb))
                        cute.arch.barrier()

                    for kb in cutlass.range_constexpr(K_iters):
                        _load_io_transposed_swz(
                            op, cutlass, tid=tid,
                            s_base=skt_base + cutlass.Uint32(kb * K_tile * C * 2),
                            g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                            g_tstr=k_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                            io_norm=io_norm, nh=nh, has_doc_id=True, sval_base=sval_base,
                            row_scale_base=sgsc_base,
                        )
                    cute.arch.barrier()

                    dec = op.safe_exp_f32(glast)
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            tCrH[(0, 0), mi, nj] = tCrH[(0, 0), mi, nj] * dec
                            tCrH[(1, 0), mi, nj] = tCrH[(1, 0), mi, nj] * dec
                            tCrH[(0, 1), mi, nj] = tCrH[(0, 1), mi, nj] * dec
                            tCrH[(1, 1), mi, nj] = tCrH[(1, 1), mi, nj] * dec

                    _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sKt, sU, tCrH, DK, BV, C)

                    if is_end and (final_ptr != cutlass.Uint64(0)) and s_ok:
                        fin_bh = (
                            final_ptr
                            + (cutlass.Uint64(s_raw) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                            * cutlass.Uint64(DK * DV * st_eb)
                            + st_thr_off0
                        )
                        for mi in cutlass.range_constexpr(M_h):
                            for nj in cutlass.range_constexpr(N_v):
                                off0 = (mi * 32 * DV + nj * 16) * st_eb
                                off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                                if cutlass.const_expr(st_bf16):
                                    op.st_g_b32_off(fin_bh, off0, op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], "bfloat16"))
                                    op.st_g_b32_off(fin_bh, off1, op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], "bfloat16"))
                                else:
                                    op.st_g_v2_f32_off(fin_bh, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                                    op.st_g_v2_f32_off(fin_bh, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

                # Unconditional barrier before next iteration overwrites sval/sseg/sMain.
                cute.arch.barrier()
            else:
                same_span = cutlass.Boolean(True)
                if cutlass.const_expr(doc_f):
                    cloc = c_idx & cutlass.Uint32(127)
                    if cloc == cutlass.Uint32(0):
                        if c_idx > cutlass.Uint32(0):
                            cute.arch.barrier()
                        doc_b_cur = doc_ptr + (cutlass.Uint64(b_idx) * cutlass.Uint64(T) << cutlass.Uint64(2))
                        _fill_chunk_doc_flags_tile(
                            op, cute, cutlass, tid=tid, scfl_base=scfl_base, c_tile_base=c_idx,
                            nchunks=nchunks, doc_b_ptr=doc_b_cur, T=T, S_len=S_len, C=C, nh=nh, pad_resets_state=pad_rst,
                        )
                    fl = op.ld_s_u32(scfl_base + (cloc << cutlass.Uint32(2)))
                    carry_in = (fl & cutlass.Uint32(1)) != cutlass.Uint32(0)
                    same_span = (fl & cutlass.Uint32(2)) != cutlass.Uint32(0)
                    _build_sseg_svalid(
                        op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                        doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
                    )
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            tCrH[(0, 0), mi, nj] = cutlass.select_(carry_in, tCrH[(0, 0), mi, nj], cutlass.Float32(0.0))
                            tCrH[(1, 0), mi, nj] = cutlass.select_(carry_in, tCrH[(1, 0), mi, nj], cutlass.Float32(0.0))
                            tCrH[(0, 1), mi, nj] = cutlass.select_(carry_in, tCrH[(0, 1), mi, nj], cutlass.Float32(0.0))
                            tCrH[(1, 1), mi, nj] = cutlass.select_(carry_in, tCrH[(1, 1), mi, nj], cutlass.Float32(0.0))

                # Store chunk-entering FP32 state H_in -> h_states[b, c, hv] (immediate offsets -> 0 extra addr regs!)
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(N_v):
                        off0 = (mi * 32 * DV + nj * 16) * 4
                        off1 = ((mi * 32 + 8) * DV + nj * 16) * 4
                        op.st_g_v2_f32_off(h_c, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                        op.st_g_v2_f32_off(h_c, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

                # Load sG[0..C-1]
                if tid < cutlass.Uint32(C):
                    op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), op.ld_g_f32(g_c + (cutlass.Uint64(tid) << cutlass.Uint64(2))))

                # Phase 1: tCrU = W_c @ H_in (using sW[C, K_tile] and sH[BV, K_tile])
                tCrU = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, BV)), cutlass.Float32)
                tCrU.fill(0.0)
                for kb in cutlass.range_constexpr(K_iters):
                    cute.arch.barrier()
                    mi_lo = kb * (K_tile // 32)
                    mi_hi = mi_lo + (K_tile // 32)
                    for mi in cutlass.range_constexpr(mi_lo, mi_hi):
                        kr0 = cutlass.Uint32(tCcH[(0, 0), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                        kr1 = cutlass.Uint32(tCcH[(0, 1), mi, 0][0]) - cutlass.Uint32(kb * K_tile)
                        for nj in cutlass.range_constexpr(N_v):
                            vc0 = cutlass.Uint32(tCcH[(0, 0), 0, nj][1])
                            vc1 = vc0 + cutlass.Uint32(1)
                            if cutlass.const_expr(BV == 16):
                                op.st_s_u16_lo_hi(
                                    sh_base + op.swz_byte_off(vc0, kr0, K_tile),
                                    sh_base + op.swz_byte_off(vc1, kr0, K_tile),
                                    op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], io_norm),
                                )
                                op.st_s_u16_lo_hi(
                                    sh_base + op.swz_byte_off(vc0, kr1, K_tile),
                                    sh_base + op.swz_byte_off(vc1, kr1, K_tile),
                                    op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], io_norm),
                                )
                            else:
                                op.st_s_io(sh_base + op.swz_byte_off(vc0, kr0, K_tile), tCrH[(0, 0), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc1, kr0, K_tile), tCrH[(1, 0), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc0, kr1, K_tile), tCrH[(0, 1), mi, nj], io_norm)
                                op.st_s_io(sh_base + op.swz_byte_off(vc1, kr1, K_tile), tCrH[(1, 1), mi, nj], io_norm)
                    _load_io_rowmajor_swz(
                        op, cutlass, tid=tid, s_base=sw_base,
                        g_base=w_c + cutlass.Uint64(kb * K_tile * 2),
                        g_tstr=cutlass.Uint64(0), s0=s0, S_len=S_len, C=C, cols=K_tile,
                        io_norm=io_norm, from_chunk_buf=True, chunk_row_bytes=DK * 2,
                    )
                    cute.arch.barrier()
                    _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sW, sH, tCrU, C, BV, K_tile)

                if cutlass.const_expr(BV == 16):
                    glast_p1 = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                    seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
                    if tid < cutlass.Uint32(C):
                        s_loc = s0 + tid
                        inb = s_loc < S_len
                        if cutlass.const_expr(doc_f):
                            inb = inb & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                        g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                        op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast_p1 - g_j, inb))
                    u_raw0 = []
                    u_raw1 = []
                    for mi in cutlass.range_constexpr(M_u):
                        for nj in cutlass.range_constexpr(N_v):
                            u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                            u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                    cute.arch.barrier()

                    for mi in cutlass.range_constexpr(M_u):
                        r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                        r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                        for nj in cutlass.range_constexpr(N_v):
                            idx_u = mi * N_v + nj
                            vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                            vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                            uo0 = (mi * 32 * DV + nj * 16) * 2
                            uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                            f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                            pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo0, pk0)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                            f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                            pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo1, pk1)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)
                    glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                else:
                    cute.arch.barrier()
                    u_raw0 = []
                    u_raw1 = []
                    for mi in cutlass.range_constexpr(M_u):
                        for nj in cutlass.range_constexpr(N_v):
                            u_raw0.append(op.ld_g_b32_off(u_c, (mi * 32 * DV + nj * 16) * 2))
                            u_raw1.append(op.ld_g_b32_off(u_c, ((mi * 32 + 8) * DV + nj * 16) * 2))
                    for mi in cutlass.range_constexpr(M_u):
                        r0 = cutlass.Uint32(tCcU[(0, 0), mi, 0][0])
                        r1 = cutlass.Uint32(tCcU[(0, 1), mi, 0][0])
                        for nj in cutlass.range_constexpr(N_v):
                            idx_u = mi * N_v + nj
                            vc_loc0 = cutlass.Uint32(tCcU[(0, 0), 0, nj][1])
                            vc_loc1 = vc_loc0 + cutlass.Uint32(1)
                            uo0 = (mi * 32 * DV + nj * 16) * 2
                            uo1 = ((mi * 32 + 8) * DV + nj * 16) * 2
                            f0, f1 = op.unpack_io2(u_raw0[idx_u], io_norm)
                            pk0 = op.pack_io2(f0 - tCrU[(0, 0), mi, nj], f1 - tCrU[(1, 0), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo0, pk0)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r0, C), su_base + op.swz_byte_off(vc_loc1, r0, C), pk0)

                            f2, f3 = op.unpack_io2(u_raw1[idx_u], io_norm)
                            pk1 = op.pack_io2(f2 - tCrU[(0, 1), mi, nj], f3 - tCrU[(1, 1), mi, nj], io_norm)
                            op.st_g_b32_off(u_c, uo1, pk1)
                            op.st_s_u16_lo_hi(su_base + op.swz_byte_off(vc_loc0, r1, C), su_base + op.swz_byte_off(vc_loc1, r1, C), pk1)

                    glast = op.ld_s_f32_off(sg_base, (C - 1) * 4)
                    seg_end = op.ld_s_s32(sseg_base + cutlass.Uint32((C - 1) * 4)) if doc_f else cutlass.Int32(0)
                    if tid < cutlass.Uint32(C):
                        s_loc = s0 + tid
                        inb = s_loc < S_len
                        if cutlass.const_expr(doc_f):
                            inb = inb & (op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)) & (
                                op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == seg_end
                            )
                        g_j = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
                        op.st_s_f32(sgsc_base + (tid << cutlass.Uint32(2)), op.safe_exp_f32(glast - g_j, inb))
                    cute.arch.barrier()

                for kb in cutlass.range_constexpr(K_iters):
                    _load_io_transposed_swz(
                        op, cutlass, tid=tid,
                        s_base=skt_base + cutlass.Uint32(kb * K_tile * C * 2),
                        g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                        g_tstr=k_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                        io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
                        row_scale_base=sgsc_base,
                    )
                cute.arch.barrier()

                dec = op.safe_exp_f32(glast, same_span) if doc_f else op.safe_exp_f32(glast)
                for mi in cutlass.range_constexpr(M_h):
                    for nj in cutlass.range_constexpr(N_v):
                        if cutlass.const_expr(doc_f):
                            tCrH[(0, 0), mi, nj] = cutlass.select_(same_span, tCrH[(0, 0), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(1, 0), mi, nj] = cutlass.select_(same_span, tCrH[(1, 0), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(0, 1), mi, nj] = cutlass.select_(same_span, tCrH[(0, 1), mi, nj] * dec, cutlass.Float32(0.0))
                            tCrH[(1, 1), mi, nj] = cutlass.select_(same_span, tCrH[(1, 1), mi, nj] * dec, cutlass.Float32(0.0))
                        else:
                            tCrH[(0, 0), mi, nj] = tCrH[(0, 0), mi, nj] * dec
                            tCrH[(1, 0), mi, nj] = tCrH[(1, 0), mi, nj] * dec
                            tCrH[(0, 1), mi, nj] = tCrH[(0, 1), mi, nj] * dec
                            tCrH[(1, 1), mi, nj] = tCrH[(1, 1), mi, nj] * dec

                _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sKt, sU, tCrH, DK, BV, C)

            h_c = h_c + cutlass.Uint64(Hv) * cutlass.Uint64(DK * DV * 4)
            w_c = w_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * DK * 2)
            u_c = u_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * DV * 2)
            g_c = g_c + cutlass.Uint64(Hv) * cutlass.Uint64(C * 4)
            c_idx = c_idx + cutlass.Uint32(1)

        # Post-loop final_state store (non-doc_state mode only)
        if cutlass.const_expr(not ds_f):
            if final_ptr != cutlass.Uint64(0):
                store_fin = cutlass.Boolean(True)
                fin_slot = b_idx
                if cutlass.const_expr(slots_f):
                    rf_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b_idx) << cutlass.Uint64(2)))
                    store_fin = (rf_raw >= cutlass.Int32(0)) and (cutlass.Uint32(rf_raw) < num_slots)
                    fin_slot = cutlass.Uint32(rf_raw)
                if store_fin:
                    r_fin = cutlass.Uint32(tCcH[(0, 0), 0, 0][0])
                    c_fin = v0 + cutlass.Uint32(tCcH[(0, 0), 0, 0][1])
                    fin_bh = (
                        final_ptr
                        + (cutlass.Uint64(fin_slot) * cutlass.Uint64(Hv) + cutlass.Uint64(hv))
                        * cutlass.Uint64(DK * DV * st_eb)
                        + (cutlass.Uint64(r_fin * cutlass.Uint32(DV) + c_fin) << cutlass.Uint64(st_sh))
                    )
                    for mi in cutlass.range_constexpr(M_h):
                        for nj in cutlass.range_constexpr(N_v):
                            off0 = (mi * 32 * DV + nj * 16) * st_eb
                            off1 = ((mi * 32 + 8) * DV + nj * 16) * st_eb
                            if cutlass.const_expr(st_bf16):
                                op.st_g_b32_off(fin_bh, off0, op.pack_io2(tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj], "bfloat16"))
                                op.st_g_b32_off(fin_bh, off1, op.pack_io2(tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj], "bfloat16"))
                            else:
                                op.st_g_v2_f32_off(fin_bh, off0, tCrH[(0, 0), mi, nj], tCrH[(1, 0), mi, nj])
                                op.st_g_v2_f32_off(fin_bh, off1, tCrH[(0, 1), mi, nj], tCrH[(1, 1), mi, nj])

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.kernel
    def _state_rec_varlen_kernel(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        w_mat_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        init_ptr: cutlass.Uint64,
        final_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_docs: cutlass.Uint32,
        num_slots: cutlass.Uint32,
    ):
        _emit_state_rec_body(
            k_ptr, g_cs_ptr, w_mat_ptr, u_corr_ptr, h_states_ptr, init_ptr, final_ptr, doc_ptr,
            T, Hk, Hv, gqa, nchunks, slot_ids_ptr, num_docs, num_slots,
        )

    @cute.jit
    def _launcher_varlen(
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        w_mat_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        init_ptr: cutlass.Uint64,
        final_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_docs: cutlass.Uint32,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _state_rec_varlen_kernel(
            k_ptr, g_cs_ptr, w_mat_ptr, u_corr_ptr, h_states_ptr, init_ptr, final_ptr, doc_ptr,
            T, Hk, Hv, gqa, nchunks, slot_ids_ptr, num_docs, num_slots,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), min_blocks_per_mp=min_ctas, stream=stream, use_pdl=use_pdl)

    fake_args_varlen = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint64(0),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher_varlen, fake_args_varlen


# ---------------------------------------------------------------------------
# 9. Forward Kernel 6: Unified chunk_output (On-the-fly M + Inter/Intra O)
# ---------------------------------------------------------------------------


def make_delta_chunk_output_kernel(
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    n_h: int = 1,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pad_resets_state: bool = False,
    pdl: bool = True,
):
    """Unified chunk output kernel computing ``M`` on-the-fly in XOR-swizzled SMEM (GDN + GDP GQA)."""
    fn = "make_delta_chunk_output_kernel"
    C = int(chunk_size)
    DK = int(d_k)
    DV = int(d_v)
    nh = int(n_h)
    if C not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {C}")
    if DK not in _VALID_DK:
        raise ValueError(f"{fn}: d_k must be in {_VALID_DK}, got {DK}")
    if DV not in (32, 64, 128):
        raise ValueError(f"{fn}: d_v must be in (32, 64, 128), got {DV}")
    if nh not in _VALID_NH:
        raise ValueError(f"{fn}: n_h must be in {_VALID_NH}, got {nh}")
    io_norm = _norm_io_dtype(io_dtype, fn)
    doc_f = bool(has_doc_id)
    pad_rst = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl)

    q_shift = 5 if C == 32 else 6
    K_tile = 32 if DK == 32 else 64
    K_iters = DK // K_tile
    V_tile = 32 if DV == 32 else 64
    V_tiles = DV // V_tile  # 1 or 2
    M_rep = C // 32
    N_m = C // 16
    N_o = V_tile // 16

    s_half_elems = max(C * K_tile, V_tile * K_tile, C * C, V_tile * C)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import warp

    op = _ops()
    ao = op.ao
    ab_dt = cutlass.BFloat16 if io_norm == "bfloat16" else cutlass.Float16

    @cute.kernel
    def _chunk_out_kernel(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
    ):
        sA_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sB_ptr = cute.arch.alloc_smem(ab_dt, s_half_elems, alignment=128)
        sG_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        sQsc_ptr = cute.arch.alloc_smem(cutlass.Float32, C, alignment=16)
        if cutlass.const_expr(doc_f):
            sSeg_ptr = cute.arch.alloc_smem(cutlass.Int32, C + 4, alignment=16)
            sVal_ptr = cute.arch.alloc_smem(cutlass.Uint32, C, alignment=16)

        bid_x, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        cta = cutlass.Uint32(bid_x)
        tid = cutlass.Uint32(tid_i)

        if cutlass.const_expr(V_tiles == 2):
            vt = cta & cutlass.Uint32(1)
            bch = cta >> cutlass.Uint32(1)
            v0 = vt << cutlass.Uint32(6)
        else:
            bch = cta
            v0 = cutlass.Uint32(0)

        S_len = T * cutlass.Uint32(nh)
        hv = bch % Hv
        bc = bch // Hv
        c_idx = bc % nchunks
        b_idx = bc // nchunks
        hk = hv // gqa
        s0 = c_idx << cutlass.Uint32(q_shift)

        sa_base = op.smem_ptr_u32(sA_ptr)
        sb_base = op.smem_ptr_u32(sB_ptr)
        sg_base = op.smem_ptr_u32(sG_ptr)
        sqsc_base = op.smem_ptr_u32(sQsc_ptr)
        sseg_base = op.smem_ptr_u32(sSeg_ptr) if doc_f else cutlass.Uint32(0)
        sval_base = op.smem_ptr_u32(sVal_ptr) if doc_f else cutlass.Uint32(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if cutlass.const_expr(doc_f):
            _build_sseg_svalid(
                op, cute, cutlass, tid=tid, sseg_base=sseg_base, sval_base=sval_base,
                doc_ptr=doc_ptr, b_idx=b_idx, T=T, S_len=S_len, s0=s0, C=C, nh=nh, pad_resets_state=pad_rst,
            )

        if tid < cutlass.Uint32(C):
            g_v = op.ld_g_f32(g_cs_ptr + (((cutlass.Uint64(bch) << cutlass.Uint64(q_shift)) + cutlass.Uint64(tid)) << cutlass.Uint64(2)))
            op.st_s_f32(sg_base + (tid << cutlass.Uint32(2)), g_v)

        q_tstr = cutlass.Uint64(Hk) * cutlass.Uint64(DK * 2)
        q_base = q_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK * 2))
        k_base = k_ptr + ((cutlass.Uint64(b_idx) * cutlass.Uint64(S_len) * cutlass.Uint64(Hk) + cutlass.Uint64(hk)) * cutlass.Uint64(DK * 2))

        tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b = _make_mma_objs(cute, warp, cutlass, ab_dt, tid_i)

        # Phase 1: Q @ K^T -> causal scaled M_c stored into swizzled sM[C, C] in sA_ptr
        sQ_p1 = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, K_tile))
        sK_p1 = cute.make_tensor(sB_ptr, _make_swz_layout(cute, C, K_tile))
        tCrM = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, C)), cutlass.Float32)
        tCrM.fill(0.0)
        tCcM = thr_mma.partition_C(cute.make_identity_tensor((C, C)))

        for kb in cutlass.range_constexpr(K_iters):
            if cutlass.const_expr(kb > 0):
                cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base,
                g_base=q_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=q_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base, j_last_only=True,
            )
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sb_base,
                g_base=k_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=q_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sQ_p1, sK_p1, tCrM, C, C, K_tile)

        cute.arch.barrier()
        for mi in cutlass.range_constexpr(M_rep):
            i0 = cutlass.Uint32(tCcM[(0, 0), mi, 0][0])
            i1 = cutlass.Uint32(tCcM[(0, 1), mi, 0][0])
            gi0 = op.ld_s_f32(sg_base + (i0 << cutlass.Uint32(2)))
            gi1 = op.ld_s_f32(sg_base + (i1 << cutlass.Uint32(2)))
            si0 = op.ld_s_s32(sseg_base + (i0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            si1 = op.ld_s_s32(sseg_base + (i1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
            vi0 = (op.ld_s_u32(sval_base + (i0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            vi1 = (op.ld_s_u32(sval_base + (i1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            for nj in cutlass.range_constexpr(N_m):
                j0 = cutlass.Uint32(tCcM[(0, 0), 0, nj][1])
                j1 = j0 + cutlass.Uint32(1)
                gj0 = op.ld_s_f32(sg_base + (j0 << cutlass.Uint32(2)))
                gj1 = op.ld_s_f32(sg_base + (j1 << cutlass.Uint32(2)))
                sj0 = op.ld_s_s32(sseg_base + (j0 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                sj1 = op.ld_s_s32(sseg_base + (j1 << cutlass.Uint32(2))) if doc_f else cutlass.Int32(0)
                vj0 = (op.ld_s_u32(sval_base + (j0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
                vj1 = (op.ld_s_u32(sval_base + (j1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)

                p00 = i0 >= j0
                p01 = i0 >= j1
                p10 = i1 >= j0
                p11 = i1 >= j1
                if cutlass.const_expr(doc_f):
                    p00 = p00 & vi0 & vj0 & (si0 == sj0)
                    p01 = p01 & vi0 & vj1 & (si0 == sj1)
                    p10 = p10 & vi1 & vj0 & (si1 == sj0)
                    p11 = p11 & vi1 & vj1 & (si1 == sj1)

                m00 = cutlass.select_(p00, tCrM[(0, 0), mi, nj] * (op.safe_exp_f32(gi0 - gj0, p00) * scale_f), cutlass.Float32(0.0))
                m01 = cutlass.select_(p01, tCrM[(1, 0), mi, nj] * (op.safe_exp_f32(gi0 - gj1, p01) * scale_f), cutlass.Float32(0.0))
                m10 = cutlass.select_(p10, tCrM[(0, 1), mi, nj] * (op.safe_exp_f32(gi1 - gj0, p10) * scale_f), cutlass.Float32(0.0))
                m11 = cutlass.select_(p11, tCrM[(1, 1), mi, nj] * (op.safe_exp_f32(gi1 - gj1, p11) * scale_f), cutlass.Float32(0.0))

                op.st_s_b32(sa_base + op.swz_byte_off(i0, j0, C), op.pack_io2(m00, m01, io_norm))
                op.st_s_b32(sa_base + op.swz_byte_off(i1, j0, C), op.pack_io2(m10, m11, io_norm))

        # Phase 2: tCrO = sM @ U_corr
        sM_p2 = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, C))
        sU_p2 = cute.make_tensor(sB_ptr, _make_swz_layout(cute, V_tile, C))
        u_base = u_corr_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(C * DV) + cutlass.Uint64(v0)) << cutlass.Uint64(1))
        _load_io_transposed_swz(
            op, cutlass, tid=tid, s_base=sb_base, g_base=u_base, g_tstr=cutlass.Uint64(0),
            s0=s0, S_len=S_len, C=C, cols=V_tile, io_norm=io_norm,
            from_chunk_buf=True, chunk_row_bytes=DV * 2,
        )
        cute.arch.barrier()

        tCrO = cute.make_rmem_tensor(thr_mma.partition_shape_C((C, V_tile)), cutlass.Float32)
        tCrO.fill(0.0)
        tCcO = thr_mma.partition_C(cute.make_identity_tensor((C, V_tile)))
        _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sM_p2, sU_p2, tCrO, C, V_tile, C)

        # Phase 3: tCrO += (m_0 * scale * exp(G) * Q_c) @ H_in
        if tid < cutlass.Uint32(C):
            g_v = op.ld_s_f32(sg_base + (tid << cutlass.Uint32(2)))
            if cutlass.const_expr(doc_f):
                m0 = (op.ld_s_s32(sseg_base + (tid << cutlass.Uint32(2))) == cutlass.Int32(0)) & (
                    op.ld_s_u32(sval_base + (tid << cutlass.Uint32(2))) != cutlass.Uint32(0)
                )
                qsc = op.safe_exp_f32(g_v, m0) * scale_f
            else:
                qsc = op.safe_exp_f32(g_v) * scale_f
            op.st_s_f32(sqsc_base + (tid << cutlass.Uint32(2)), qsc)

        sQ_p3 = cute.make_tensor(sA_ptr, _make_swz_layout(cute, C, K_tile))
        sH_p3 = cute.make_tensor(sB_ptr, _make_swz_layout(cute, V_tile, K_tile))
        h_base = h_states_ptr + ((cutlass.Uint64(bch) * cutlass.Uint64(DK * DV) + cutlass.Uint64(v0)) << cutlass.Uint64(2))

        for kb in cutlass.range_constexpr(K_iters):
            cute.arch.barrier()
            _load_io_rowmajor_swz(
                op, cutlass, tid=tid, s_base=sa_base,
                g_base=q_base + cutlass.Uint64(kb * K_tile * 2),
                g_tstr=q_tstr, s0=s0, S_len=S_len, C=C, cols=K_tile,
                io_norm=io_norm, nh=nh, has_doc_id=doc_f, sval_base=sval_base,
                row_scale_base=sqsc_base, j_last_only=True,
            )
            _load_f32_state_tile_swz(
                op, cutlass, tid=tid, s_base=sb_base,
                g_base=h_base + cutlass.Uint64(kb * K_tile * DV * 4),
                rows=K_tile, cols=V_tile, g_row_stride_elems=DV, io_norm=io_norm, transpose=True,
            )
            cute.arch.barrier()
            _mma_gemm_swz(cute, cutlass, ab_dt, tiled_mma, thr_mma, copy_a, thr_a, copy_b, thr_b, sQ_p3, sH_p3, tCrO, C, V_tile, K_tile)

        # Epilogue: store out[b, t, hv, v0 + col] (only at j == nh - 1 when nh > 1; 0.0 when doc_id < 0)
        o_tstr = cutlass.Uint64(Hv) * cutlass.Uint64(DV * 2)
        o_base = out_ptr + (
            ((cutlass.Uint64(b_idx) * cutlass.Uint64(T) * cutlass.Uint64(Hv) + cutlass.Uint64(hv)) * cutlass.Uint64(DV) + cutlass.Uint64(v0))
            << cutlass.Uint64(1)
        )
        for mi in cutlass.range_constexpr(M_rep):
            i0 = cutlass.Uint32(tCcO[(0, 0), mi, 0][0])
            i1 = cutlass.Uint32(tCcO[(0, 1), mi, 0][0])
            sr0 = s0 + i0
            sr1 = s0 + i1
            t0_o, j0_o = op.divmod_nh(sr0, nh)
            t1_o, j1_o = op.divmod_nh(sr1, nh)
            p0 = (sr0 < S_len) & (j0_o == cutlass.Uint32(nh - 1))
            p1 = (sr1 < S_len) & (j1_o == cutlass.Uint32(nh - 1))
            v0_ok = (op.ld_s_u32(sval_base + (i0 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            v1_ok = (op.ld_s_u32(sval_base + (i1 << cutlass.Uint32(2))) != cutlass.Uint32(0)) if doc_f else cutlass.Boolean(True)
            g0 = o_base + cutlass.Uint64(t0_o) * o_tstr
            g1 = o_base + cutlass.Uint64(t1_o) * o_tstr
            for nj in cutlass.range_constexpr(N_o):
                cb = cutlass.Uint64(tCcO[(0, 0), 0, nj][1]) << cutlass.Uint64(1)
                if p0:
                    pk0 = op.pack_io2(tCrO[(0, 0), mi, nj], tCrO[(1, 0), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk0 = cutlass.select_(v0_ok, pk0, cutlass.Uint32(0))
                    op.st_g_b32(g0 + cb, pk0)
                if p1:
                    pk1 = op.pack_io2(tCrO[(0, 1), mi, nj], tCrO[(1, 1), mi, nj], io_norm)
                    if cutlass.const_expr(doc_f):
                        pk1 = cutlass.select_(v1_ok, pk1, cutlass.Uint32(0))
                    op.st_g_b32(g1 + cb, pk1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launcher(
        q_ptr: cutlass.Uint64,
        k_ptr: cutlass.Uint64,
        g_cs_ptr: cutlass.Uint64,
        u_corr_ptr: cutlass.Uint64,
        h_states_ptr: cutlass.Uint64,
        out_ptr: cutlass.Uint64,
        doc_ptr: cutlass.Uint64,
        scale_f: cutlass.Float32,
        T: cutlass.Uint32,
        Hk: cutlass.Uint32,
        Hv: cutlass.Uint32,
        gqa: cutlass.Uint32,
        nchunks: cutlass.Uint32,
        grid_x: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _chunk_out_kernel(
            q_ptr, k_ptr, g_cs_ptr, u_corr_ptr, h_states_ptr, out_ptr, doc_ptr,
            scale_f, T, Hk, Hv, gqa, nchunks,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=use_pdl)

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Float32(1.0),
        cutlass.Uint32(64),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launcher, fake_args
