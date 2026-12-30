# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-3 CuTe DSL 4.9 (FrontendNext) Scaled Split-K Partial Reducer Factory (0 B spills).

Hosted in a dedicated module separate from ``sleek.splitk._cute`` so GEMM AOT cache keys remain
completely untouched. Compiles cleanly across ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``,
and ``sm_107f`` with vectorized ``v4.f32`` ascending reduction, fused on-device ``* (s_a[0] * s_b[0])``,
scalar fallback for unaligned buffers, Blackwell PDL, and ``0 B`` local-memory stack spills.

Hard invariants:
  - Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 FrontendNext
    resolves lazy ``cutlass`` runtime annotations cleanly on Python 3.14.
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside functions).
  - Strict Layer-3 DAG (imports only Layer 0..2 modules; never ``autograd`` or Layer-3 siblings).
"""

from pathlib import Path

SPLITK_REDUCE_VALID_OUT_DTYPES = ("float32", "bfloat16", "float16")
_MOD_NAME = "sleek.splitk._reduce_cute"
_MOD_FILE = Path(__file__).resolve()

_OPS_CACHE = None


def _ops():
    """Return cached namespace of lazy CuTe DSL ``@dsl_user_op`` primitives for scaled Split-K reduction."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    @dsl_user_op
    def ld_g_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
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
    def ld_g_u16(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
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
    def ld_g_v2_b32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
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
    def st_g_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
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

    # Pure arithmetic & conversion helpers (ALL has_side_effects=False)

    @dsl_user_op
    def add_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "add.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "mul.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def add_rn_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b64 d, s; mov.b64 d, { {$r0}, {$r1} }; mov.b64 s, { {$r2}, {$r3} }; "
            "add.rn.f32x2 d, d, s; mov.b64 { {$w0}, {$w1} }, d; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(b0), cutlass.Float32(b1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mul_rn_f32x2(a0, a1, s0, s1, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b64 d, s; mov.b64 d, { {$r0}, {$r1} }; mov.b64 s, { {$r2}, {$r3} }; "
            "mul.rn.f32x2 d, d, s; mov.b64 { {$w0}, {$w1} }, d; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Float32(a0), cutlass.Float32(a1), cutlass.Float32(s0), cutlass.Float32(s1)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2(u, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xFFFF0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(u, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_bf16(h, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_f32_f16(h, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.f32.f16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_bf16x2(lo, hi, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def pack_f16x2(lo, hi, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_rn_bf16(f, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.bf16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_rn_f16(f, *, loc=None, ip=None):
        return arch.inline_ptx(
            "cvt.rn.f16.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Float32(f)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    class _NS:
        pass

    ns = _NS()
    ns.cuda_driver = cuda_driver
    ns.cutlass = cutlass
    ns.cute = cute
    ns.arch = arch
    ns.ao = ao
    ns.ld_g_f32 = ld_g_f32
    ns.st_g_f32 = st_g_f32
    ns.ld_g_u16 = ld_g_u16
    ns.st_g_u16 = st_g_u16
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_v2_b32 = st_g_v2_b32
    ns.ld_g_v4_f32 = ld_g_v4_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.add_rn_f32 = add_rn_f32
    ns.mul_rn_f32 = mul_rn_f32
    ns.add_rn_f32x2 = add_rn_f32x2
    ns.mul_rn_f32x2 = mul_rn_f32x2
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.unpack_f16x2 = unpack_f16x2
    ns.cvt_f32_bf16 = cvt_f32_bf16
    ns.cvt_f32_f16 = cvt_f32_f16
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_f16x2 = pack_f16x2
    ns.cvt_rn_bf16 = cvt_rn_bf16
    ns.cvt_rn_f16 = cvt_rn_f16
    _OPS_CACHE = ns
    return ns


def splitk_reduce_scaled_spec(
    target: str,
    dt_out: str = "float32",
    accum: bool = False,
    pdl: bool = True,
    per_row_sa: bool = False,
):
    """Build factory kwargs and canonical export name for ``make_splitk_reduce_scaled_kernel``."""
    from sleek.ptx import supports_pdl

    dt = str(dt_out).strip().lower()
    if dt not in SPLITK_REDUCE_VALID_OUT_DTYPES:
        raise ValueError(
            f"splitk_reduce_scaled expects dt_out in {SPLITK_REDUCE_VALID_OUT_DTYPES}, got {dt_out!r}"
        )
    acc = bool(accum)
    pr = bool(per_row_sa)
    use_pdl = bool(pdl) and supports_pdl(target)
    acc_tag = "accum" if acc else "set"
    if pr:
        name = f"sleek_splitk_reduce_scaled_rowsa_{dt}_{acc_tag}{'_pdl' if use_pdl else ''}"
        return {"dt_out": dt, "accum": acc, "pdl": use_pdl, "per_row_sa": True}, name
    name = f"sleek_splitk_reduce_scaled_{dt}_{acc_tag}{'_pdl' if use_pdl else ''}"
    return {"dt_out": dt, "accum": acc, "pdl": use_pdl}, name


def make_splitk_reduce_scaled_kernel(
    dt_out: str = "float32",
    accum: bool = False,
    pdl: bool = True,
    per_row_sa: bool = False,
):
    """CuTe DSL factory for vectorized 128-bit ``v4.f32`` ascending Split-K reducer fusing ``* (sa * s_b[0])``."""
    dt = str(dt_out).strip().lower()
    if dt not in SPLITK_REDUCE_VALID_OUT_DTYPES:
        raise ValueError(
            f"make_splitk_reduce_scaled_kernel expects dt_out in {SPLITK_REDUCE_VALID_OUT_DTYPES}, got {dt_out!r}"
        )
    acc_flag = bool(accum)
    use_pdl = bool(pdl)
    pr_flag = bool(per_row_sa)
    out_align_mask = 15 if dt == "float32" else 7
    out_elem_bytes = 4 if dt == "float32" else 2

    op = _ops()
    cuda_driver = op.cuda_driver
    cutlass = op.cutlass
    cute = op.cute
    arch = op.arch
    ao = op.ao

    if pr_flag:

        @cute.kernel
        def _splitk_reduce_scaled_rowsa(
            p_part: cutlass.Uint64,
            p_out: cutlass.Uint64,
            p_sa: cutlass.Uint64,
            p_sb: cutlass.Uint64,
            split_k: cutlass.Uint32,
            numel: cutlass.Uint32,
            N: cutlass.Uint32,
        ):
            tidx, _, _ = arch.thread_idx()
            bidx, _, _ = arch.block_idx()
            tid = cutlass.Uint32(tidx)
            cta = cutlass.Uint32(bidx)
            g = cta * cutlass.Uint32(256) + tid
            idx = g << cutlass.Uint32(2)

            stride = cutlass.Uint64(numel) << cutlass.Uint64(2)
            sk4 = split_k & cutlass.Uint32(0xFFFFFFFC)
            is_v4 = (
                (p_part & cutlass.Uint64(15))
                | (p_out & cutlass.Uint64(out_align_mask))
                | cutlass.Uint64(numel & cutlass.Uint32(3))
                | cutlass.Uint64(N & cutlass.Uint32(3))
            ) == cutlass.Uint64(0)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if idx < numel:
                sb = op.ld_g_f32(p_sb)
                if is_v4:
                    row = idx // N
                    sa = op.ld_g_f32(p_sa + (cutlass.Uint64(row) << cutlass.Uint64(2)))
                    scale = op.mul_rn_f32(sa, sb)
                    ptr = p_part + (cutlass.Uint64(g) << cutlass.Uint64(4))
                    out_ptr = p_out + cutlass.Uint64(g) * cutlass.Uint64(out_elem_bytes * 4)
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    for _s4 in cutlass.range(cutlass.Int32(0), cutlass.Int32(sk4), cutlass.Int32(4), unroll=1):
                        v0_0, v0_1, v0_2, v0_3 = op.ld_g_v4_f32(ptr)
                        ptr = ptr + stride
                        v1_0, v1_1, v1_2, v1_3 = op.ld_g_v4_f32(ptr)
                        ptr = ptr + stride
                        v2_0, v2_1, v2_2, v2_3 = op.ld_g_v4_f32(ptr)
                        ptr = ptr + stride
                        v3_0, v3_1, v3_2, v3_3 = op.ld_g_v4_f32(ptr)
                        ptr = ptr + stride
                        a0, a1 = op.add_rn_f32x2(a0, a1, v0_0, v0_1)
                        a2, a3 = op.add_rn_f32x2(a2, a3, v0_2, v0_3)
                        a0, a1 = op.add_rn_f32x2(a0, a1, v1_0, v1_1)
                        a2, a3 = op.add_rn_f32x2(a2, a3, v1_2, v1_3)
                        a0, a1 = op.add_rn_f32x2(a0, a1, v2_0, v2_1)
                        a2, a3 = op.add_rn_f32x2(a2, a3, v2_2, v2_3)
                        a0, a1 = op.add_rn_f32x2(a0, a1, v3_0, v3_1)
                        a2, a3 = op.add_rn_f32x2(a2, a3, v3_2, v3_3)
                    for _s1 in cutlass.range(cutlass.Int32(sk4), cutlass.Int32(split_k), cutlass.Int32(1), unroll=1):
                        v0_0, v0_1, v0_2, v0_3 = op.ld_g_v4_f32(ptr)
                        ptr = ptr + stride
                        a0, a1 = op.add_rn_f32x2(a0, a1, v0_0, v0_1)
                        a2, a3 = op.add_rn_f32x2(a2, a3, v0_2, v0_3)
                    a0, a1 = op.mul_rn_f32x2(a0, a1, scale, scale)
                    a2, a3 = op.mul_rn_f32x2(a2, a3, scale, scale)
                    if cutlass.const_expr(acc_flag):
                        if cutlass.const_expr(dt == "float32"):
                            o0, o1, o2, o3 = op.ld_g_v4_f32(out_ptr)
                        else:
                            u0, u1 = op.ld_g_v2_b32(out_ptr)
                            if cutlass.const_expr(dt == "bfloat16"):
                                o0, o1 = op.unpack_bf16x2(u0)
                                o2, o3 = op.unpack_bf16x2(u1)
                            else:
                                o0, o1 = op.unpack_f16x2(u0)
                                o2, o3 = op.unpack_f16x2(u1)
                        a0, a1 = op.add_rn_f32x2(o0, o1, a0, a1)
                        a2, a3 = op.add_rn_f32x2(o2, o3, a2, a3)
                    if cutlass.const_expr(dt == "float32"):
                        op.st_g_v4_f32(out_ptr, a0, a1, a2, a3)
                    elif cutlass.const_expr(dt == "bfloat16"):
                        op.st_g_v2_b32(out_ptr, op.pack_bf16x2(a0, a1), op.pack_bf16x2(a2, a3))
                    else:
                        op.st_g_v2_b32(out_ptr, op.pack_f16x2(a0, a1), op.pack_f16x2(a2, a3))
                else:
                    k_end = idx + cutlass.Uint32(4)
                    if k_end > numel:
                        k_end = numel
                    k = idx
                    while k < k_end:
                        row_k = k // N
                        sa_k = op.ld_g_f32(p_sa + (cutlass.Uint64(row_k) << cutlass.Uint64(2)))
                        scale_k = op.mul_rn_f32(sa_k, sb)
                        ptr = p_part + (cutlass.Uint64(k) << cutlass.Uint64(2))
                        out_ptr = p_out + cutlass.Uint64(k) * cutlass.Uint64(out_elem_bytes)
                        sc0 = cutlass.Float32(0.0)
                        s = cutlass.Uint32(0)
                        while s < split_k:
                            sc0 = op.add_rn_f32(sc0, op.ld_g_f32(ptr))
                            ptr = ptr + stride
                            s = s + cutlass.Uint32(1)
                        sc0 = op.mul_rn_f32(sc0, scale_k)
                        if cutlass.const_expr(acc_flag):
                            if cutlass.const_expr(dt == "float32"):
                                sc0 = op.add_rn_f32(op.ld_g_f32(out_ptr), sc0)
                            elif cutlass.const_expr(dt == "bfloat16"):
                                sc0 = op.add_rn_f32(op.cvt_f32_bf16(op.ld_g_u16(out_ptr)), sc0)
                            else:
                                sc0 = op.add_rn_f32(op.cvt_f32_f16(op.ld_g_u16(out_ptr)), sc0)
                        if cutlass.const_expr(dt == "float32"):
                            op.st_g_f32(out_ptr, sc0)
                        elif cutlass.const_expr(dt == "bfloat16"):
                            op.st_g_u16(out_ptr, op.cvt_rn_bf16(sc0))
                        else:
                            op.st_g_u16(out_ptr, op.cvt_rn_f16(sc0))
                        k = k + cutlass.Uint32(1)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_rowsa(
            p_part: cutlass.Uint64,
            p_out: cutlass.Uint64,
            p_sa: cutlass.Uint64,
            p_sb: cutlass.Uint64,
            split_k: cutlass.Uint32,
            numel: cutlass.Uint32,
            N: cutlass.Uint32,
            gx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _splitk_reduce_scaled_rowsa(p_part, p_out, p_sa, p_sb, split_k, numel, N).launch(
                grid=(gx, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args_rowsa = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(4),
            cutlass.Uint32(1024),
            cutlass.Uint32(64),
            cutlass.Int32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_rowsa, fake_args_rowsa

    @cute.kernel
    def _splitk_reduce_scaled(
        p_part: cutlass.Uint64,
        p_out: cutlass.Uint64,
        p_sa: cutlass.Uint64,
        p_sb: cutlass.Uint64,
        split_k: cutlass.Uint32,
        numel: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid = cutlass.Uint32(tidx)
        cta = cutlass.Uint32(bidx)
        g = cta * cutlass.Uint32(256) + tid
        idx = g << cutlass.Uint32(2)

        stride = cutlass.Uint64(numel) << cutlass.Uint64(2)
        sk4 = split_k & cutlass.Uint32(0xFFFFFFFC)
        is_v4 = (
            (p_part & cutlass.Uint64(15))
            | (p_out & cutlass.Uint64(out_align_mask))
            | cutlass.Uint64(numel & cutlass.Uint32(3))
        ) == cutlass.Uint64(0)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if idx < numel:
            sa = op.ld_g_f32(p_sa)
            sb = op.ld_g_f32(p_sb)
            scale = op.mul_rn_f32(sa, sb)
            if is_v4:
                ptr = p_part + (cutlass.Uint64(g) << cutlass.Uint64(4))
                out_ptr = p_out + cutlass.Uint64(g) * cutlass.Uint64(out_elem_bytes * 4)
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                for _s4 in cutlass.range(cutlass.Int32(0), cutlass.Int32(sk4), cutlass.Int32(4), unroll=1):
                    v0_0, v0_1, v0_2, v0_3 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v1_0, v1_1, v1_2, v1_3 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v2_0, v2_1, v2_2, v2_3 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    v3_0, v3_1, v3_2, v3_3 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    a0, a1 = op.add_rn_f32x2(a0, a1, v0_0, v0_1)
                    a2, a3 = op.add_rn_f32x2(a2, a3, v0_2, v0_3)
                    a0, a1 = op.add_rn_f32x2(a0, a1, v1_0, v1_1)
                    a2, a3 = op.add_rn_f32x2(a2, a3, v1_2, v1_3)
                    a0, a1 = op.add_rn_f32x2(a0, a1, v2_0, v2_1)
                    a2, a3 = op.add_rn_f32x2(a2, a3, v2_2, v2_3)
                    a0, a1 = op.add_rn_f32x2(a0, a1, v3_0, v3_1)
                    a2, a3 = op.add_rn_f32x2(a2, a3, v3_2, v3_3)
                for _s1 in cutlass.range(cutlass.Int32(sk4), cutlass.Int32(split_k), cutlass.Int32(1), unroll=1):
                    v0_0, v0_1, v0_2, v0_3 = op.ld_g_v4_f32(ptr)
                    ptr = ptr + stride
                    a0, a1 = op.add_rn_f32x2(a0, a1, v0_0, v0_1)
                    a2, a3 = op.add_rn_f32x2(a2, a3, v0_2, v0_3)
                a0, a1 = op.mul_rn_f32x2(a0, a1, scale, scale)
                a2, a3 = op.mul_rn_f32x2(a2, a3, scale, scale)
                if cutlass.const_expr(acc_flag):
                    if cutlass.const_expr(dt == "float32"):
                        o0, o1, o2, o3 = op.ld_g_v4_f32(out_ptr)
                    else:
                        u0, u1 = op.ld_g_v2_b32(out_ptr)
                        if cutlass.const_expr(dt == "bfloat16"):
                            o0, o1 = op.unpack_bf16x2(u0)
                            o2, o3 = op.unpack_bf16x2(u1)
                        else:
                            o0, o1 = op.unpack_f16x2(u0)
                            o2, o3 = op.unpack_f16x2(u1)
                    a0, a1 = op.add_rn_f32x2(o0, o1, a0, a1)
                    a2, a3 = op.add_rn_f32x2(o2, o3, a2, a3)
                if cutlass.const_expr(dt == "float32"):
                    op.st_g_v4_f32(out_ptr, a0, a1, a2, a3)
                elif cutlass.const_expr(dt == "bfloat16"):
                    op.st_g_v2_b32(out_ptr, op.pack_bf16x2(a0, a1), op.pack_bf16x2(a2, a3))
                else:
                    op.st_g_v2_b32(out_ptr, op.pack_f16x2(a0, a1), op.pack_f16x2(a2, a3))
            else:
                k_end = idx + cutlass.Uint32(4)
                if k_end > numel:
                    k_end = numel
                k = idx
                while k < k_end:
                    ptr = p_part + (cutlass.Uint64(k) << cutlass.Uint64(2))
                    out_ptr = p_out + cutlass.Uint64(k) * cutlass.Uint64(out_elem_bytes)
                    sc0 = cutlass.Float32(0.0)
                    s = cutlass.Uint32(0)
                    while s < split_k:
                        sc0 = op.add_rn_f32(sc0, op.ld_g_f32(ptr))
                        ptr = ptr + stride
                        s = s + cutlass.Uint32(1)
                    sc0 = op.mul_rn_f32(sc0, scale)
                    if cutlass.const_expr(acc_flag):
                        if cutlass.const_expr(dt == "float32"):
                            sc0 = op.add_rn_f32(op.ld_g_f32(out_ptr), sc0)
                        elif cutlass.const_expr(dt == "bfloat16"):
                            sc0 = op.add_rn_f32(op.cvt_f32_bf16(op.ld_g_u16(out_ptr)), sc0)
                        else:
                            sc0 = op.add_rn_f32(op.cvt_f32_f16(op.ld_g_u16(out_ptr)), sc0)
                    if cutlass.const_expr(dt == "float32"):
                        op.st_g_f32(out_ptr, sc0)
                    elif cutlass.const_expr(dt == "bfloat16"):
                        op.st_g_u16(out_ptr, op.cvt_rn_bf16(sc0))
                    else:
                        op.st_g_u16(out_ptr, op.cvt_rn_f16(sc0))
                    k = k + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_part: cutlass.Uint64,
        p_out: cutlass.Uint64,
        p_sa: cutlass.Uint64,
        p_sb: cutlass.Uint64,
        split_k: cutlass.Uint32,
        numel: cutlass.Uint32,
        gx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _splitk_reduce_scaled(p_part, p_out, p_sa, p_sb, split_k, numel).launch(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(1024),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


make_nvfp4_splitk_reduce = make_splitk_reduce_scaled_kernel


def list_splitk_reduce_scaled_aot_specs(
    target: str,
    *,
    dt_outs=SPLITK_REDUCE_VALID_OUT_DTYPES,
    pdl: bool = True,
    include_per_row: bool = False,
    cache_dir=None,
) -> list:
    """Return Layer-2 CuTe AOT factory specs for scaled Split-K reduction."""
    tgt = str(target)
    specs = []
    pr_modes = (False, True) if include_per_row else (False,)
    for pr in pr_modes:
        for dt in dt_outs:
            for accum in (False, True):
                kw, export_name = splitk_reduce_scaled_spec(
                    tgt, dt_out=dt, accum=accum, pdl=pdl, per_row_sa=pr
                )
                sp = {
                    "mod_name": _MOD_NAME,
                    "qualname": "make_splitk_reduce_scaled_kernel",
                    "factory_kwargs": kw,
                    "target": tgt,
                    "name": export_name,
                    "allow_spill": False,
                    "mod_file": _MOD_FILE,
                    "frontend_next": True,
                }
                if cache_dir is not None:
                    sp["cache_dir"] = cache_dir
                specs.append(sp)
    return specs


__all__ = [
    "SPLITK_REDUCE_VALID_OUT_DTYPES",
    "list_splitk_reduce_scaled_aot_specs",
    "make_nvfp4_splitk_reduce",
    "make_splitk_reduce_scaled_kernel",
    "splitk_reduce_scaled_spec",
]
