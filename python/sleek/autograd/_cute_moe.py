# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL 4.9 kernel factories for zero-sync, zero-atomic, zero-spill MoE autograd.

All 14 MoE kernel entries compiled via Layer-2 ``sleek._aot.compile_cute_factory_aot`` and
loaded via ``sleek._aot.load_aot_cobject``:
  1. ``make_moe_router_topk_fwd``       (softmax/sigmoid, optional score_bias, stable tie-breaking)
  2. ``make_moe_router_topk_bwd``       (zero-atomic router top-k backward)
  3. ``make_moe_block_hist``            (single-instruction match.any.sync + lanemask_lt + popc)
  4. ``make_moe_hist_reduce_counts``    (single-CTA block histogram reduction)
  5. ``make_moe_scan_offsets``          (512-thread warp-shuffle exclusive prefix scan)
  6. ``make_moe_scatter_perm``          (zero-atomic match.any.sync stable scatter)
  7. ``make_moe_gather``                (128-bit vectorized / scalar token gather)
  8. ``make_moe_token_combine``         (shared unweighted moe_permute_bwd & weighted moe_unpermute_fwd)
  9. ``make_moe_unpermute_bwd_dy``      (128-bit vectorized scaled scatter backward)
 10. ``make_moe_unpermute_bwd_dw``      (1-warp-per-(t,k) vectorized dot product)
 11. ``make_moe_lb_row_dot``            (load-balance loss per-row probability dot product)
 12. ``make_moe_lb_reduce``             (256-thread deterministic CTA reduction)
 13. ``make_moe_lb_bwd``                (load-balance loss backward)
 14. ``make_moe_update_bias``           (DeepSeek-V3 auxiliary-loss-free bias update)

Hard invariants:
  - ZERO top-level ``cutlass``, ``cuda``, or ``torch`` imports (all lazy inside factories).
  - NO ``from __future__ import annotations`` (CuTe DSL inspects runtime annotations).
  - 0 B local-memory stack spills, 0 atomics, Blackwell PDL, #3389 clean symbols.
"""

from typing import Any

_MOE_FLOAT_DTYPES = ("float32", "bfloat16", "float16")
_MOE_ROUTINGS = ("softmax", "sigmoid")
_MAX_EXPERTS = 512
_MAX_TOP_K = 16
_LOG2E_F32 = 1.4426950408889634
_EPS_NORM_F32 = 1e-20
_NEG_INF_F32 = float("-inf")

_OPS_CACHE: dict[str, Any] | None = None


def _check_moe_dt(dt: str, name: str, op: str) -> str:
    if dt not in _MOE_FLOAT_DTYPES:
        raise TypeError(f"{op}: unsupported {name} dtype {dt!r} (expected one of {_MOE_FLOAT_DTYPES})")
    return dt


def _check_routing(routing: str, op: str) -> str:
    if routing not in _MOE_ROUTINGS:
        raise ValueError(f"{op}: unsupported routing {routing!r} (expected 'softmax' or 'sigmoid')")
    return routing


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


def _get_dsl_ops() -> dict[str, Any]:
    """Lazily import CuTe DSL & build reusable pure/vector @dsl_user_op helpers inside compile worker."""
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
    def ld_global_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_nc_u32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.nc.u32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bfind_u32(x, *, loc=None, ip=None):
        return arch.inline_ptx(
            "bfind.u32 {$w0}, {$r0};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_ld_u32(base_u32, idx_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .u32 a; mad.lo.u32 a, {$r1}, 4, {$r0}; ld.shared.u32 {$w0}, [a]; }",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(base_u32), cutlass.Uint32(idx_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_st_u32(base_u32, idx_u32, val_u32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .u32 a; mad.lo.u32 a, {$r1}, 4, {$r0}; st.shared.u32 [a], {$r2}; }",
            read_only_args=[cutlass.Uint32(base_u32), cutlass.Uint32(idx_u32), cutlass.Uint32(val_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_ld_f32(base_u32, idx_u32, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .u32 a; mad.lo.u32 a, {$r1}, 4, {$r0}; ld.shared.f32 {$w0}, [a]; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(base_u32), cutlass.Uint32(idx_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def smem_st_f32(base_u32, idx_u32, val_f32, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .u32 a; mad.lo.u32 a, {$r1}, 4, {$r0}; st.shared.f32 [a], {$r2}; }",
            read_only_args=[cutlass.Uint32(base_u32), cutlass.Uint32(idx_u32), cutlass.Float32(val_f32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.u32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_s32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u16(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u16(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.u16 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint16(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_bf16_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h; ld.global.b16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_bf16_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.global.b16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_f16_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h; ld.global.b16 h, [{$r0}]; cvt.f32.f16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_f16_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.global.b16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_v2_b32(addr, v0, v1, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint64(addr), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        arch.inline_ptx(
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
    def st_global_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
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

    @dsl_user_op
    def unpack_bf16x2(u32_val, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b32 lo, hi; shl.b32 lo, {$r0}, 16; and.b32 hi, {$r0}, 0xFFFF0000; "
            "mov.b32 {$w0}, lo; mov.b32 {$w1}, hi; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u32_val)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_f16x2(u32_val, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, {$r0}; cvt.f32.f16 {$w0}, h0; cvt.f32.f16 {$w1}, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u32_val)],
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
    def abs_f32(x, *, loc=None, ip=None):
        return arch.inline_ptx(
            "abs.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def selp_ge0_f32(x, a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .pred p; setp.ge.f32 p, {$r0}, 0f00000000; selp.f32 {$w0}, {$r1}, {$r2}, p; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x), cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def sigmoid_f32(x, *, loc=None, ip=None):
        xf = cutlass.Float32(x)
        neg_abs = cutlass.Float32(0.0) - abs_f32(xf, loc=loc, ip=ip)
        ex = ao.ex2_noftz_f32(neg_abs * cutlass.Float32(_LOG2E_F32), loc=loc, ip=ip)
        den = ex + cutlass.Float32(1.0)
        num = selp_ge0_f32(xf, cutlass.Float32(1.0), ex, loc=loc, ip=ip)
        return num / den

    @dsl_user_op
    def warp_reduce_sum_f32(val, *, loc=None, ip=None):
        acc = cutlass.Float32(val)
        for off in (16, 8, 4, 2, 1):
            sh = ao.shfl_bfly_mask(acc, cutlass.Int32(off), loc=loc, ip=ip)
            acc = acc + sh
        return acc

    @dsl_user_op
    def warp_reduce_max_f32(val, *, loc=None, ip=None):
        acc = cutlass.Float32(val)
        for off in (16, 8, 4, 2, 1):
            sh = ao.shfl_bfly_mask(acc, cutlass.Int32(off), loc=loc, ip=ip)
            acc = arch.fmax(acc, sh, loc=loc, ip=ip)
        return acc

    def ld_elem_f32(dt: str, addr):
        if dt == "float32":
            return ld_global_f32(addr)
        if dt == "bfloat16":
            return ld_global_bf16_f32(addr)
        return ld_global_f16_f32(addr)

    def st_elem_f32(dt: str, addr, val):
        if dt == "float32":
            st_global_f32(addr, val)
        elif dt == "bfloat16":
            st_global_bf16_f32(addr, val)
        else:
            st_global_f16_f32(addr, val)

    def ld_vec_f32(dt: str, vec_elems: int, addr):
        if cutlass.const_expr(vec_elems == 1):
            return (ld_elem_f32(dt, addr),)
        if vec_elems == 4:
            if dt == "float32":
                v0, v1, v2, v3 = ao.ld_global_nc_v4(addr, cutlass.Float32)
                return (v0, v1, v2, v3)
            p0, p1 = ao.ld_global_nc_v2(addr, cutlass.Uint32)
            unp = unpack_bf16x2 if dt == "bfloat16" else unpack_f16x2
            f0, f1 = unp(p0)
            f2, f3 = unp(p1)
            return (f0, f1, f2, f3)
        if vec_elems == 8:
            if dt == "float32":
                v0, v1, v2, v3 = ao.ld_global_nc_v4(addr, cutlass.Float32)
                v4, v5, v6, v7 = ao.ld_global_nc_v4(addr + cutlass.Uint64(16), cutlass.Float32)
                return (v0, v1, v2, v3, v4, v5, v6, v7)
            p0, p1, p2, p3 = ao.ld_global_nc_v4(addr, cutlass.Uint32)
            unp = unpack_bf16x2 if dt == "bfloat16" else unpack_f16x2
            f0, f1 = unp(p0)
            f2, f3 = unp(p1)
            f4, f5 = unp(p2)
            f6, f7 = unp(p3)
            return (f0, f1, f2, f3, f4, f5, f6, f7)
        raise ValueError(f"unsupported vec_elems={vec_elems}")

    def st_vec_f32(dt: str, vec_elems: int, addr, vals):
        if cutlass.const_expr(vec_elems == 1):
            st_elem_f32(dt, addr, vals[0])
            return
        if vec_elems == 4:
            if dt == "float32":
                st_global_v4_f32(addr, vals[0], vals[1], vals[2], vals[3])
                return
            pk = pack_bf16x2 if dt == "bfloat16" else pack_f16x2
            p0 = pk(vals[0], vals[1])
            p1 = pk(vals[2], vals[3])
            st_global_v2_b32(addr, p0, p1)
            return
        if vec_elems == 8:
            if dt == "float32":
                st_global_v4_f32(addr, vals[0], vals[1], vals[2], vals[3])
                st_global_v4_f32(addr + cutlass.Uint64(16), vals[4], vals[5], vals[6], vals[7])
                return
            pk = pack_bf16x2 if dt == "bfloat16" else pack_f16x2
            p0 = pk(vals[0], vals[1])
            p1 = pk(vals[2], vals[3])
            p2 = pk(vals[4], vals[5])
            p3 = pk(vals[6], vals[7])
            st_global_v4_b32(addr, p0, p1, p2, p3)
            return
        raise ValueError(f"unsupported vec_elems={vec_elems}")

    def dot_vec_f32(a_vals, b_vals, acc):
        out = acc
        for x, y in zip(a_vals, b_vals, strict=True):
            out = out + x * y
        return out

    def scale_vec_f32(vals, w):
        return tuple(x * w for x in vals)

    _OPS_CACHE = {
        "cuda_driver": cuda_driver,
        "cutlass": cutlass,
        "cute": cute,
        "arch": arch,
        "ao": ao,
        "ld_global_f32": ld_global_f32,
        "st_global_f32": st_global_f32,
        "ld_global_u32": ld_global_u32,
        "ld_global_nc_u32": ld_global_nc_u32,
        "bfind_u32": bfind_u32,
        "smem_ld_u32": smem_ld_u32,
        "smem_st_u32": smem_st_u32,
        "smem_ld_f32": smem_ld_f32,
        "smem_st_f32": smem_st_f32,
        "st_global_u32": st_global_u32,
        "ld_global_s32": ld_global_s32,
        "ld_global_u16": ld_global_u16,
        "st_global_u16": st_global_u16,
        "st_global_v2_b32": st_global_v2_b32,
        "st_global_v4_b32": st_global_v4_b32,
        "st_global_v4_f32": st_global_v4_f32,
        "sigmoid_f32": sigmoid_f32,
        "warp_reduce_sum_f32": warp_reduce_sum_f32,
        "warp_reduce_max_f32": warp_reduce_max_f32,
        "ld_elem_f32": ld_elem_f32,
        "st_elem_f32": st_elem_f32,
        "ld_vec_f32": ld_vec_f32,
        "st_vec_f32": st_vec_f32,
        "dot_vec_f32": dot_vec_f32,
        "scale_vec_f32": scale_vec_f32,
    }
    return _OPS_CACHE


# ---------------------------------------------------------------------------
# 1. moe_router_topk forward & backward
# ---------------------------------------------------------------------------


def make_moe_router_topk_fwd(
    in_dtype: str = "bfloat16",
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for ``moe_router_topk`` forward (4 warps/CTA, 1 warp/token, ``E <= 512``)."""
    _check_moe_dt(in_dtype, "logits", "moe_router_topk_fwd")
    _check_routing(routing, "moe_router_topk_fwd")
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_elem_f32 = ops["ld_elem_f32"]
    ld_global_f32 = ops["ld_global_f32"]
    st_global_f32 = ops["st_global_f32"]
    st_global_u32 = ops["st_global_u32"]
    sigmoid_f32 = ops["sigmoid_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]
    warp_reduce_max_f32 = ops["warp_reduce_max_f32"]

    in_sh = _elem_shift(in_dtype)
    is_softmax = routing == "softmax"
    use_norm = bool(norm_topk_prob)
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_router_topk_fwd(
        p_logits: cutlass.Uint64,
        p_bias: cutlass.Uint64,
        p_weights: cutlass.Uint64,
        p_ids: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        K: cutlass.Uint32,
        route_scale: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid_u = cutlass.Uint32(tidx)
        lane = tid_u & cutlass.Uint32(31)
        warp = tid_u >> cutlass.Uint32(5)
        t = cutlass.Uint32(bidx) * cutlass.Uint32(4) + warp

        sm_p_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
        sm_s_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
        sm_p = cute.make_tensor(sm_p_ptr, cute.make_layout((2048,)))
        sm_s = cute.make_tensor(sm_s_ptr, cute.make_layout((2048,)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if t < T:
            row_lg = p_logits + ((cutlass.Uint64(t) * cutlass.Uint64(E)) << cutlass.Uint64(in_sh))
            has_bias = p_bias != cutlass.Uint64(0)
            u_sel = cutlass.Float32(0.0)
            id_sel = cutlass.Uint32(0)

            if E <= cutlass.Uint32(64):
                e1 = lane + cutlass.Uint32(32)
                has_e0 = lane < E
                has_e1 = e1 < E
                p0 = cutlass.Float32(0.0)
                p1 = cutlass.Float32(0.0)
                if cutlass.const_expr(is_softmax):
                    z0 = cutlass.Float32(_NEG_INF_F32)
                    z1 = cutlass.Float32(_NEG_INF_F32)
                    if has_e0:
                        z0 = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(lane) << cutlass.Uint64(in_sh)))
                    if has_e1:
                        z1 = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e1) << cutlass.Uint64(in_sh)))
                    f_max = warp_reduce_max_f32(arch.fmax(z0, z1))
                    ex0 = (
                        ao.ex2_noftz_f32((z0 - f_max) * cutlass.Float32(_LOG2E_F32))
                        if has_e0
                        else cutlass.Float32(0.0)
                    )
                    ex1 = (
                        ao.ex2_noftz_f32((z1 - f_max) * cutlass.Float32(_LOG2E_F32))
                        if has_e1
                        else cutlass.Float32(0.0)
                    )
                    inv = cutlass.Float32(1.0) / warp_reduce_sum_f32(ex0 + ex1)
                    p0 = ex0 * inv
                    p1 = ex1 * inv
                else:
                    if has_e0:
                        p0 = sigmoid_f32(ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(lane) << cutlass.Uint64(in_sh))))
                    if has_e1:
                        p1 = sigmoid_f32(ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e1) << cutlass.Uint64(in_sh))))

                s0 = p0
                s1 = p1
                if has_bias:
                    if has_e0:
                        s0 = p0 + ld_global_f32(p_bias + (cutlass.Uint64(lane) << cutlass.Uint64(2)))
                    if has_e1:
                        s1 = p1 + ld_global_f32(p_bias + (cutlass.Uint64(e1) << cutlass.Uint64(2)))

                avail0 = has_e0
                avail1 = has_e1
                k = cutlass.Uint32(0)
                while k < K:
                    best_v = s0 if avail0 else cutlass.Float32(_NEG_INF_F32)
                    best_e = lane if avail0 else cutlass.Uint32(0x7FFFFFFF)
                    be_inf = best_e == cutlass.Uint32(0x7FFFFFFF)
                    s1_nan = s1 != s1
                    s1_ord = s1 == s1
                    bv_nan = best_v != best_v
                    take1 = avail1 & (
                        be_inf
                        | (bv_nan & s1_ord)
                        | (s1_ord & ((s1 > best_v) | ((s1 == best_v) & (e1 < best_e))))
                        | (s1_nan & bv_nan & (e1 < best_e))
                    )
                    best_v = s1 if take1 else best_v
                    best_e = e1 if take1 else best_e

                    for off in (16, 8, 4, 2, 1):
                        ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(off))
                        oe = ao.shfl_bfly_mask(best_e, cutlass.Int32(off))
                        ov_valid = oe != cutlass.Uint32(0x7FFFFFFF)
                        be_inf = best_e == cutlass.Uint32(0x7FFFFFFF)
                        ov_nan = ov != ov
                        ov_ord = ov == ov
                        bv_nan = best_v != best_v
                        gt = ov > best_v
                        tie = (ov == best_v) & (oe < best_e)
                        win = ov_valid & (
                            be_inf
                            | (bv_nan & ov_ord)
                            | (ov_ord & (gt | tie))
                            | (ov_nan & bv_nan & (oe < best_e))
                        )
                        best_v = ov if win else best_v
                        best_e = oe if win else best_e

                    u_src = p0 if best_e < cutlass.Uint32(32) else p1
                    u_win = arch.shuffle_sync(u_src, cutlass.Int32(best_e & cutlass.Uint32(31)))
                    avail0 = avail0 & (best_e != lane)
                    avail1 = avail1 & (best_e != e1)
                    is_k = lane == k
                    u_sel = u_win if is_k else u_sel
                    id_sel = best_e if is_k else id_sel
                    k = k + cutlass.Uint32(1)
            else:
                w_base = cutlass.Int32(warp * cutlass.Uint32(512))
                if cutlass.const_expr(is_softmax):
                    f_max = cutlass.Float32(_NEG_INF_F32)
                    e = lane
                    while e < E:
                        z = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(in_sh)))
                        sm_p[w_base + cutlass.Int32(e)] = z
                        f_max = arch.fmax(f_max, z)
                        e = e + cutlass.Uint32(32)
                    f_max = warp_reduce_max_f32(f_max)

                    f_sum = cutlass.Float32(0.0)
                    e = lane
                    while e < E:
                        z = sm_p[w_base + cutlass.Int32(e)]
                        ex = ao.ex2_noftz_f32((z - f_max) * cutlass.Float32(_LOG2E_F32))
                        sm_p[w_base + cutlass.Int32(e)] = ex
                        f_sum = f_sum + ex
                        e = e + cutlass.Uint32(32)
                    f_sum = warp_reduce_sum_f32(f_sum)
                    inv = cutlass.Float32(1.0) / f_sum

                    e = lane
                    while e < E:
                        idx_s = w_base + cutlass.Int32(e)
                        p = sm_p[idx_s] * inv
                        sm_p[idx_s] = p
                        s = p
                        if has_bias:
                            b = ld_global_f32(p_bias + (cutlass.Uint64(e) << cutlass.Uint64(2)))
                            s = p + b
                        sm_s[idx_s] = s
                        e = e + cutlass.Uint32(32)
                else:
                    e = lane
                    while e < E:
                        z = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(in_sh)))
                        p = sigmoid_f32(z)
                        idx_s = w_base + cutlass.Int32(e)
                        sm_p[idx_s] = p
                        s = p
                        if has_bias:
                            b = ld_global_f32(p_bias + (cutlass.Uint64(e) << cutlass.Uint64(2)))
                            s = p + b
                        sm_s[idx_s] = s
                        e = e + cutlass.Uint32(32)

                arch.sync_warp()

                picked = cutlass.Uint32(0)
                k = cutlass.Uint32(0)
                while k < K:
                    best_v = cutlass.Float32(_NEG_INF_F32)
                    best_e = cutlass.Uint32(0x7FFFFFFF)
                    e = lane
                    bit = cutlass.Uint32(1)
                    while e < E:
                        if (picked & bit) == cutlass.Uint32(0):
                            v = sm_s[w_base + cutlass.Int32(e)]
                            be_inf = best_e == cutlass.Uint32(0x7FFFFFFF)
                            v_nan = v != v
                            v_ord = v == v
                            bv_nan = best_v != best_v
                            gt = v > best_v
                            tie = (v == best_v) & (e < best_e)
                            win = (
                                be_inf
                                | (bv_nan & v_ord)
                                | (v_ord & (gt | tie))
                                | (v_nan & bv_nan & (e < best_e))
                            )
                            best_v = v if win else best_v
                            best_e = e if win else best_e
                        e = e + cutlass.Uint32(32)
                        bit = bit << cutlass.Uint32(1)

                    for off in (16, 8, 4, 2, 1):
                        ov = ao.shfl_bfly_mask(best_v, cutlass.Int32(off))
                        oe = ao.shfl_bfly_mask(best_e, cutlass.Int32(off))
                        ov_valid = oe != cutlass.Uint32(0x7FFFFFFF)
                        be_inf = best_e == cutlass.Uint32(0x7FFFFFFF)
                        ov_nan = ov != ov
                        ov_ord = ov == ov
                        bv_nan = best_v != best_v
                        gt = ov > best_v
                        tie = (ov == best_v) & (oe < best_e)
                        win = ov_valid & (
                            be_inf
                            | (bv_nan & ov_ord)
                            | (ov_ord & (gt | tie))
                            | (ov_nan & bv_nan & (oe < best_e))
                        )
                        best_v = ov if win else best_v
                        best_e = oe if win else best_e

                    if (best_e & cutlass.Uint32(31)) == lane:
                        picked = picked | (cutlass.Uint32(1) << (best_e >> cutlass.Uint32(5)))
                    if lane == k:
                        u_sel = sm_p[w_base + cutlass.Int32(best_e)]
                        id_sel = best_e
                    k = k + cutlass.Uint32(1)

            w_out = cutlass.Float32(0.0)
            if cutlass.const_expr(use_norm):
                sum_u = warp_reduce_sum_f32(u_sel) + cutlass.Float32(_EPS_NORM_F32)
                w_out = (u_sel * route_scale) / sum_u
            else:
                w_out = u_sel * route_scale

            if lane < K:
                out_off = (cutlass.Uint64(t) * cutlass.Uint64(K) + cutlass.Uint64(lane)) << cutlass.Uint64(2)
                st_global_f32(p_weights + out_off, w_out)
                st_global_u32(p_ids + out_off, id_sel)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_bias: cutlass.Uint64,
        p_weights: cutlass.Uint64,
        p_ids: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        K: cutlass.Uint32,
        route_scale: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        gx = (cutlass.Int32(T) + cutlass.Int32(3)) // cutlass.Int32(4)
        _moe_router_topk_fwd(p_logits, p_bias, p_weights, p_ids, T, E, K, route_scale).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(8),
        cutlass.Float32(1.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "routing": routing, "norm_topk_prob": use_norm, "pdl": use_pdl}


def make_moe_router_topk_bwd(
    logits_dtype: str = "bfloat16",
    dlogits_dtype: str = "bfloat16",
    routing: str = "softmax",
    norm_topk_prob: bool = True,
    pdl: bool = True,
):
    """CuTe DSL factory for ``moe_router_topk`` backward (4 warps/CTA, 1 warp/token, 0 atomics)."""
    _check_moe_dt(logits_dtype, "logits", "moe_router_topk_bwd")
    _check_moe_dt(dlogits_dtype, "d_logits", "moe_router_topk_bwd")
    _check_routing(routing, "moe_router_topk_bwd")
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_elem_f32 = ops["ld_elem_f32"]
    st_elem_f32 = ops["st_elem_f32"]
    ld_global_f32 = ops["ld_global_f32"]
    ld_global_u32 = ops["ld_global_u32"]
    sigmoid_f32 = ops["sigmoid_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]
    warp_reduce_max_f32 = ops["warp_reduce_max_f32"]

    lg_sh = _elem_shift(logits_dtype)
    dlg_sh = _elem_shift(dlogits_dtype)
    is_softmax = routing == "softmax"
    use_norm = bool(norm_topk_prob)
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_router_topk_bwd(
        p_logits: cutlass.Uint64,
        p_ids: cutlass.Uint64,
        p_dw: cutlass.Uint64,
        p_dlogits: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        K: cutlass.Uint32,
        route_scale: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid_u = cutlass.Uint32(tidx)
        lane = tid_u & cutlass.Uint32(31)
        warp = tid_u >> cutlass.Uint32(5)
        t = cutlass.Uint32(bidx) * cutlass.Uint32(4) + warp

        sm_p_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
        sm_dp_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
        sm_p = cute.make_tensor(sm_p_ptr, cute.make_layout((2048,)))
        sm_dp = cute.make_tensor(sm_dp_ptr, cute.make_layout((2048,)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if t < T:
            row_elems = cutlass.Uint64(t) * cutlass.Uint64(E)
            row_lg = p_logits + (row_elems << cutlass.Uint64(lg_sh))
            row_dlg = p_dlogits + (row_elems << cutlass.Uint64(dlg_sh))
            w_base = cutlass.Int32(warp * cutlass.Uint32(512))
            in_k = lane < K

            if E <= cutlass.Uint32(64):
                e1 = lane + cutlass.Uint32(32)
                has_e0 = lane < E
                has_e1 = e1 < E
                p0 = cutlass.Float32(0.0)
                p1 = cutlass.Float32(0.0)
                if cutlass.const_expr(is_softmax):
                    z0 = cutlass.Float32(_NEG_INF_F32)
                    z1 = cutlass.Float32(_NEG_INF_F32)
                    if has_e0:
                        z0 = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(lane) << cutlass.Uint64(lg_sh)))
                    if has_e1:
                        z1 = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e1) << cutlass.Uint64(lg_sh)))
                    f_max = warp_reduce_max_f32(arch.fmax(z0, z1))
                    ex0 = (
                        ao.ex2_noftz_f32((z0 - f_max) * cutlass.Float32(_LOG2E_F32))
                        if has_e0
                        else cutlass.Float32(0.0)
                    )
                    ex1 = (
                        ao.ex2_noftz_f32((z1 - f_max) * cutlass.Float32(_LOG2E_F32))
                        if has_e1
                        else cutlass.Float32(0.0)
                    )
                    inv = cutlass.Float32(1.0) / warp_reduce_sum_f32(ex0 + ex1)
                    p0 = ex0 * inv
                    p1 = ex1 * inv
                else:
                    if has_e0:
                        p0 = sigmoid_f32(
                            ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(lane) << cutlass.Uint64(lg_sh)))
                        )
                    if has_e1:
                        p1 = sigmoid_f32(
                            ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e1) << cutlass.Uint64(lg_sh)))
                        )

                if has_e0:
                    sm_dp[w_base + cutlass.Int32(lane)] = cutlass.Float32(0.0)
                if has_e1:
                    sm_dp[w_base + cutlass.Int32(e1)] = cutlass.Float32(0.0)

                f_g = cutlass.Float32(0.0)
                ik = cutlass.Uint32(0)
                if in_k:
                    k_off = (cutlass.Uint64(t) * cutlass.Uint64(K) + cutlass.Uint64(lane)) << cutlass.Uint64(2)
                    ik = ld_global_u32(p_ids + k_off)
                    f_g = ld_global_f32(p_dw + k_off)

                ik_lane = cutlass.Int32(ik & cutlass.Uint32(31))
                u0 = arch.shuffle_sync(p0, ik_lane)
                u1 = arch.shuffle_sync(p1, ik_lane)
                f_u = (u0 if ik < cutlass.Uint32(32) else u1) if in_k else cutlass.Float32(0.0)

                f_gp = cutlass.Float32(0.0)
                if cutlass.const_expr(use_norm):
                    s_u = warp_reduce_sum_f32(f_u) + cutlass.Float32(_EPS_NORM_F32)
                    f_w = (f_u * route_scale) / s_u
                    f_gw = warp_reduce_sum_f32(f_g * f_w)
                    f_gp_raw = (f_g * route_scale - f_gw) / s_u
                    f_gp = f_gp_raw if in_k else cutlass.Float32(0.0)
                else:
                    f_gp = (f_g * route_scale) if in_k else cutlass.Float32(0.0)

                f_dot = cutlass.Float32(0.0)
                if cutlass.const_expr(is_softmax):
                    f_dot = warp_reduce_sum_f32(f_u * f_gp)

                arch.sync_warp()
                if in_k:
                    sm_dp[w_base + cutlass.Int32(ik)] = f_gp
                arch.sync_warp()

                if has_e0:
                    dp0 = sm_dp[w_base + cutlass.Int32(lane)]
                    dz0 = p0 * (dp0 - f_dot) if cutlass.const_expr(is_softmax) else p0 * (cutlass.Float32(1.0) - p0) * dp0
                    st_elem_f32(dlogits_dtype, row_dlg + (cutlass.Uint64(lane) << cutlass.Uint64(dlg_sh)), dz0)
                if has_e1:
                    dp1 = sm_dp[w_base + cutlass.Int32(e1)]
                    dz1 = p1 * (dp1 - f_dot) if cutlass.const_expr(is_softmax) else p1 * (cutlass.Float32(1.0) - p1) * dp1
                    st_elem_f32(dlogits_dtype, row_dlg + (cutlass.Uint64(e1) << cutlass.Uint64(dlg_sh)), dz1)
            else:
                if cutlass.const_expr(is_softmax):
                    f_max = cutlass.Float32(_NEG_INF_F32)
                    e = lane
                    while e < E:
                        z = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(lg_sh)))
                        sm_p[w_base + cutlass.Int32(e)] = z
                        f_max = arch.fmax(f_max, z)
                        e = e + cutlass.Uint32(32)
                    f_max = warp_reduce_max_f32(f_max)

                    f_sum = cutlass.Float32(0.0)
                    e = lane
                    while e < E:
                        idx_s = w_base + cutlass.Int32(e)
                        z = sm_p[idx_s]
                        ex = ao.ex2_noftz_f32((z - f_max) * cutlass.Float32(_LOG2E_F32))
                        sm_p[idx_s] = ex
                        f_sum = f_sum + ex
                        e = e + cutlass.Uint32(32)
                    f_sum = warp_reduce_sum_f32(f_sum)
                    inv = cutlass.Float32(1.0) / f_sum

                    e = lane
                    while e < E:
                        idx_s = w_base + cutlass.Int32(e)
                        sm_p[idx_s] = sm_p[idx_s] * inv
                        sm_dp[idx_s] = cutlass.Float32(0.0)
                        e = e + cutlass.Uint32(32)
                else:
                    e = lane
                    while e < E:
                        z = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(lg_sh)))
                        p = sigmoid_f32(z)
                        idx_s = w_base + cutlass.Int32(e)
                        sm_p[idx_s] = p
                        sm_dp[idx_s] = cutlass.Float32(0.0)
                        e = e + cutlass.Uint32(32)

                arch.sync_warp()

                f_u = cutlass.Float32(0.0)
                f_g = cutlass.Float32(0.0)
                ik = cutlass.Uint32(0)
                if in_k:
                    k_off = (cutlass.Uint64(t) * cutlass.Uint64(K) + cutlass.Uint64(lane)) << cutlass.Uint64(2)
                    ik = ld_global_u32(p_ids + k_off)
                    f_g = ld_global_f32(p_dw + k_off)
                    f_u = sm_p[w_base + cutlass.Int32(ik)]

                f_gp = cutlass.Float32(0.0)
                if cutlass.const_expr(use_norm):
                    s_u = warp_reduce_sum_f32(f_u) + cutlass.Float32(_EPS_NORM_F32)
                    f_w = (f_u * route_scale) / s_u
                    f_gw = warp_reduce_sum_f32(f_g * f_w)
                    f_gp_raw = (f_g * route_scale - f_gw) / s_u
                    f_gp = f_gp_raw if in_k else cutlass.Float32(0.0)
                else:
                    f_gp = (f_g * route_scale) if in_k else cutlass.Float32(0.0)

                f_dot = cutlass.Float32(0.0)
                if cutlass.const_expr(is_softmax):
                    f_dot = warp_reduce_sum_f32(f_u * f_gp)

                if in_k:
                    sm_dp[w_base + cutlass.Int32(ik)] = f_gp
                arch.sync_warp()

                e = lane
                while e < E:
                    idx_s = w_base + cutlass.Int32(e)
                    p = sm_p[idx_s]
                    dp = sm_dp[idx_s]
                    dz = cutlass.Float32(0.0)
                    if cutlass.const_expr(is_softmax):
                        dz = p * (dp - f_dot)
                    else:
                        dz = p * (cutlass.Float32(1.0) - p) * dp
                    st_elem_f32(dlogits_dtype, row_dlg + (cutlass.Uint64(e) << cutlass.Uint64(dlg_sh)), dz)
                    e = e + cutlass.Uint32(32)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_ids: cutlass.Uint64,
        p_dw: cutlass.Uint64,
        p_dlogits: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        K: cutlass.Uint32,
        route_scale: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        gx = (cutlass.Int32(T) + cutlass.Int32(3)) // cutlass.Int32(4)
        _moe_router_topk_bwd(p_logits, p_ids, p_dw, p_dlogits, T, E, K, route_scale).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Uint32(8),
        cutlass.Float32(1.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "logits_dtype": logits_dtype,
        "dlogits_dtype": dlogits_dtype,
        "routing": routing,
        "norm_topk_prob": use_norm,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 2. Zero-atomic deterministic permutation: block_hist, hist_reduce, scan, scatter, gather
# ---------------------------------------------------------------------------


def make_moe_block_hist(pdl: bool = True):
    """Pass 1: single-instruction ``match.any.sync`` + ``lanemask_lt`` + ``popc`` block histogram (0 atomics)."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_s32 = ops["ld_global_s32"]
    st_global_u32 = ops["st_global_u32"]
    bfind_u32 = ops["bfind_u32"]
    smem_ld_u32 = ops["smem_ld_u32"]
    smem_st_u32 = ops["smem_st_u32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_block_hist(
        p_ids: cutlass.Uint64,
        p_block_hist: cutlass.Uint64,
        TK: cutlass.Uint32,
        E: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        gdim, _, _ = arch.grid_dim()
        lane = cutlass.Uint32(tidx)
        cta = cutlass.Uint32(bidx)
        B = cutlass.Uint32(gdim)

        s_ptr = arch.alloc_smem(cutlass.Uint32, _MAX_EXPERTS, alignment=16)
        s_base = cutlass.Uint32(s_ptr.toint())

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        e_u = lane
        while e_u < E:
            smem_st_u32(s_base, e_u, cutlass.Uint32(0))
            e_u = e_u + cutlass.Uint32(32)
        arch.sync_warp()

        num = TK + B - cutlass.Uint32(1)
        chunk = cutlass.Uint32(0)
        if (B & (B - cutlass.Uint32(1))) == cutlass.Uint32(0):
            chunk = num >> bfind_u32(B)
        else:
            chunk = num // B
        start_raw = cta * chunk
        start = start_raw if start_raw < TK else TK
        end_raw = start + chunk
        end = end_raw if end_raw < TK else TK

        lt = ao.lanemask_lt()
        base = start
        while base < end:
            idx = base + lane
            valid = idx < end
            e_val = cutlass.Int32(-1)
            if valid:
                e_val = ld_global_s32(p_ids + (cutlass.Uint64(idx) << cutlass.Uint64(2)))
            mask = ao.match_any_sync(cutlass.Uint32(0xFFFFFFFF), cutlass.Uint32(e_val))
            before = mask & lt
            lead = before == cutlass.Uint32(0)
            cnt = arch.popc(mask)
            if valid & lead:
                eu = cutlass.Uint32(e_val)
                smem_st_u32(s_base, eu, smem_ld_u32(s_base, eu) + cutlass.Uint32(cnt))
            arch.sync_warp()
            base = base + cutlass.Uint32(32)

        bh_ptr = p_block_hist + ((cutlass.Uint64(cta) * cutlass.Uint64(E) + cutlass.Uint64(lane)) << cutlass.Uint64(2))
        e_u = lane
        while e_u < E:
            st_global_u32(bh_ptr, smem_ld_u32(s_base, e_u))
            bh_ptr = bh_ptr + cutlass.Uint64(128)
            e_u = e_u + cutlass.Uint32(32)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_ids: cutlass.Uint64,
        p_block_hist: cutlass.Uint64,
        TK: cutlass.Uint32,
        E: cutlass.Uint32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _moe_block_hist(p_ids, p_block_hist, TK, E).launch(
            grid=(B, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(512),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_moe_hist_reduce_counts(pdl: bool = True):
    """Single-CTA reduction of ``block_hist[B, E]`` -> ``counts[E]`` (1 thread/expert, ``E <= 512``)."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_u32 = ops["ld_global_u32"]
    st_global_u32 = ops["st_global_u32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_hist_reduce_counts(
        p_block_hist: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        B: cutlass.Uint32,
        E: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        e = cutlass.Uint32(tidx)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if e < E:
            stride = cutlass.Uint64(E) << cutlass.Uint64(2)
            off = cutlass.Uint64(e) << cutlass.Uint64(2)
            ptr = p_block_hist + off
            acc = cutlass.Uint32(0)
            b = cutlass.Uint32(0)
            while b < B:
                acc = acc + ld_global_u32(ptr)
                ptr = ptr + stride
                b = b + cutlass.Uint32(1)
            st_global_u32(p_counts + off, acc)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_block_hist: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        B: cutlass.Uint32,
        E: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _moe_hist_reduce_counts(p_block_hist, p_counts, B, E).launch(
            grid=(1, 1, 1),
            block=(512, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(64),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_moe_scan_offsets(pdl: bool = True):
    """Pass 2: 512-thread exclusive block+expert prefix scan using ``shfl_up_mask``."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_u32 = ops["ld_global_u32"]
    st_global_u32 = ops["st_global_u32"]
    smem_ld_u32 = ops["smem_ld_u32"]
    smem_st_u32 = ops["smem_st_u32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_scan_offsets(
        p_block_hist: cutlass.Uint64,
        p_offsets: cutlass.Uint64,
        B: cutlass.Uint32,
        E: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        tid = cutlass.Uint32(tidx)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        sm_wsum_ptr = arch.alloc_smem(cutlass.Uint32, 16, alignment=16)
        s_wsum_base = cutlass.Uint32(sm_wsum_ptr.toint())

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        stride = cutlass.Uint64(E) << cutlass.Uint64(2)
        in_e = tid < E
        run = cutlass.Uint32(0)
        if in_e:
            ptr = p_block_hist + (cutlass.Uint64(tid) << cutlass.Uint64(2))
            b = cutlass.Uint32(0)
            while b < B:
                c = ld_global_u32(ptr)
                st_global_u32(ptr, run)
                run = run + c
                ptr = ptr + stride
                b = b + cutlass.Uint32(1)

        val = run
        inc = val
        for off in (1, 2, 4, 8, 16):
            sh = ao.shfl_up_mask(inc, cutlass.Int32(off))
            if lane >= cutlass.Uint32(off):
                inc = inc + sh
        exc = inc - val
        if lane == cutlass.Uint32(31):
            smem_st_u32(s_wsum_base, warp, inc)
        arch.sync_threads()

        if warp == cutlass.Uint32(0):
            wv = cutlass.Uint32(0)
            if lane < cutlass.Uint32(16):
                wv = smem_ld_u32(s_wsum_base, lane)
            winc = wv
            for off in (1, 2, 4, 8):
                sh = ao.shfl_up_mask(winc, cutlass.Int32(off))
                if lane >= cutlass.Uint32(off):
                    winc = winc + sh
            if lane < cutlass.Uint32(16):
                smem_st_u32(s_wsum_base, lane, winc - wv)
        arch.sync_threads()

        wbase = smem_ld_u32(s_wsum_base, warp)
        eoff = wbase + exc
        eend = wbase + inc

        if in_e:
            tid_off = cutlass.Uint64(tid) << cutlass.Uint64(2)
            st_global_u32(p_offsets + tid_off, eoff)
            if tid == (E - cutlass.Uint32(1)):
                st_global_u32(p_offsets + (cutlass.Uint64(E) << cutlass.Uint64(2)), eend)
            ptr = p_block_hist + tid_off
            b = cutlass.Uint32(0)
            while b < B:
                c = ld_global_u32(ptr)
                st_global_u32(ptr, c + eoff)
                ptr = ptr + stride
                b = b + cutlass.Uint32(1)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_block_hist: cutlass.Uint64,
        p_offsets: cutlass.Uint64,
        B: cutlass.Uint32,
        E: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _moe_scan_offsets(p_block_hist, p_offsets, B, E).launch(
            grid=(1, 1, 1),
            block=(512, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(4),
        cutlass.Uint32(64),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_moe_scatter_perm(pdl: bool = True):
    """Pass 3: zero-atomic stable scatter emitting ``perm[TK]`` and ``inv_perm[TK]`` via ``match.any.sync``."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_s32 = ops["ld_global_s32"]
    ld_global_u32 = ops["ld_global_u32"]
    st_global_u32 = ops["st_global_u32"]
    bfind_u32 = ops["bfind_u32"]
    smem_ld_u32 = ops["smem_ld_u32"]
    smem_st_u32 = ops["smem_st_u32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_scatter_perm(
        p_ids: cutlass.Uint64,
        p_block_hist: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        TK: cutlass.Uint32,
        E: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        gdim, _, _ = arch.grid_dim()
        lane = cutlass.Uint32(tidx)
        cta = cutlass.Uint32(bidx)
        B = cutlass.Uint32(gdim)

        s_ptr = arch.alloc_smem(cutlass.Uint32, _MAX_EXPERTS, alignment=16)
        s_base = cutlass.Uint32(s_ptr.toint())

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        bh_ptr = p_block_hist + ((cutlass.Uint64(cta) * cutlass.Uint64(E) + cutlass.Uint64(lane)) << cutlass.Uint64(2))
        e_u = lane
        while e_u < E:
            smem_st_u32(s_base, e_u, ld_global_u32(bh_ptr))
            bh_ptr = bh_ptr + cutlass.Uint64(128)
            e_u = e_u + cutlass.Uint32(32)
        arch.sync_warp()

        num = TK + B - cutlass.Uint32(1)
        chunk = cutlass.Uint32(0)
        if (B & (B - cutlass.Uint32(1))) == cutlass.Uint32(0):
            chunk = num >> bfind_u32(B)
        else:
            chunk = num // B
        start_raw = cta * chunk
        start = start_raw if start_raw < TK else TK
        end_raw = start + chunk
        end = end_raw if end_raw < TK else TK

        lt = ao.lanemask_lt()
        base = start
        while base < end:
            idx = base + lane
            valid = idx < end
            e_val = cutlass.Int32(-1)
            if valid:
                e_val = ld_global_s32(p_ids + (cutlass.Uint64(idx) << cutlass.Uint64(2)))
            mask = ao.match_any_sync(cutlass.Uint32(0xFFFFFFFF), cutlass.Uint32(e_val))
            before = mask & lt
            rank = cutlass.Uint32(arch.popc(before))
            cnt = cutlass.Uint32(arch.popc(mask))
            upd = valid & (rank == cutlass.Uint32(0))

            old = cutlass.Uint32(0)
            if valid:
                old = smem_ld_u32(s_base, cutlass.Uint32(e_val))
            arch.sync_warp()

            if upd:
                smem_st_u32(s_base, cutlass.Uint32(e_val), old + cnt)
            arch.sync_warp()

            if valid:
                slot = old + rank
                st_global_u32(p_perm + (cutlass.Uint64(slot) << cutlass.Uint64(2)), idx)
                st_global_u32(p_inv_perm + (cutlass.Uint64(idx) << cutlass.Uint64(2)), slot)
            base = base + cutlass.Uint32(32)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_ids: cutlass.Uint64,
        p_block_hist: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        TK: cutlass.Uint32,
        E: cutlass.Uint32,
        B: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _moe_scatter_perm(p_ids, p_block_hist, p_perm, p_inv_perm, TK, E).launch(
            grid=(B, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(512),
        cutlass.Uint32(64),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_moe_gather(
    dtype: str = "bfloat16",
    vec128: bool = True,
    pdl: bool = True,
):
    """Pass 4: ``x_perm[slot, d] = x[perm[slot] // K, d]`` (128-bit vectorized or scalar, dynamic CTA width)."""
    _check_moe_dt(dtype, "x", "moe_gather")
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_u32 = ops["ld_global_u32"]
    ld_global_nc_u32 = ops["ld_global_nc_u32"]
    bfind_u32 = ops["bfind_u32"]
    st_global_u32 = ops["st_global_u32"]
    ld_global_u16 = ops["ld_global_u16"]
    st_global_u16 = ops["st_global_u16"]
    st_global_v4_b32 = ops["st_global_v4_b32"]

    sh = _elem_shift(dtype)
    use_vec = bool(vec128)
    v_shift = (2 if dtype == "float32" else 3) if use_vec else 0
    is_f32 = dtype == "float32"
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_gather(
        p_x: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_out: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, bidy, _ = arch.block_idx()
        bdim, _, _ = arch.block_dim()
        slot = cutlass.Uint32(bidx)
        v = cutlass.Uint32(bidy) * cutlass.Uint32(bdim) + cutlass.Uint32(tidx)
        dlim = D >> cutlass.Uint32(v_shift) if cutlass.const_expr(v_shift > 0) else D

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if v < dlim:
            idx = ld_global_nc_u32(p_perm + (cutlass.Uint64(slot) << cutlass.Uint64(2)))
            tok = cutlass.Uint32(0)
            if (K & (K - cutlass.Uint32(1))) == cutlass.Uint32(0):
                tok = idx >> bfind_u32(K)
            else:
                tok = idx // K
            elem = (v << cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else v
            elem_u64 = cutlass.Uint64(elem)
            s_off = (cutlass.Uint64(tok) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(sh)
            d_off = (cutlass.Uint64(slot) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(sh)
            sptr = p_x + s_off
            dptr = p_out + d_off
            if cutlass.const_expr(use_vec):
                v0, v1, v2, v3 = ao.ld_global_nc_v4(sptr, cutlass.Uint32)
                st_global_v4_b32(dptr, v0, v1, v2, v3)
            elif cutlass.const_expr(is_f32):
                st_global_u32(dptr, ld_global_u32(sptr))
            else:
                st_global_u16(dptr, ld_global_u16(sptr))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_x: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_out: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        bx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _moe_gather(p_x, p_perm, p_out, D, K).launch(
            grid=(gx, gy, 1),
            block=(bx, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2048),
        cutlass.Uint32(8),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dtype": dtype, "vec128": use_vec, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 3. Token combine (moe_permute_bwd & moe_unpermute_fwd) and moe_unpermute_bwd
# ---------------------------------------------------------------------------


def make_moe_token_combine(
    weighted: bool = True,
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
    vec_elems: int = 8,
    pdl: bool = True,
):
    """Shared CuTe DSL factory for ``moe_permute_bwd`` (``weighted=False``) & ``moe_unpermute_fwd`` (``weighted=True``)."""
    op_name = "moe_unpermute_fwd" if weighted else "moe_permute_bwd"
    _check_moe_dt(in_dtype, "in", op_name)
    _check_moe_dt(out_dtype, "out", op_name)
    if vec_elems not in (1, 4, 8):
        raise ValueError(f"{op_name}: vec_elems must be 1, 4, or 8, got {vec_elems}")

    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_u32 = ops["ld_global_u32"]
    ld_global_f32 = ops["ld_global_f32"]
    smem_ld_u32 = ops["smem_ld_u32"]
    smem_st_u32 = ops["smem_st_u32"]
    smem_ld_f32 = ops["smem_ld_f32"]
    smem_st_f32 = ops["smem_st_f32"]
    ld_vec_f32 = ops["ld_vec_f32"]
    st_vec_f32 = ops["st_vec_f32"]

    in_sh = _elem_shift(in_dtype)
    out_sh = _elem_shift(out_dtype)
    v_shift = {1: 0, 4: 2, 8: 3}[vec_elems]
    is_weighted = bool(weighted)
    use_pdl = bool(pdl)

    if is_weighted:

        @cute.kernel
        def _moe_unpermute_fwd(
            p_src: cutlass.Uint64,
            p_weights: cutlass.Uint64,
            p_inv_perm: cutlass.Uint64,
            p_out: cutlass.Uint64,
            D: cutlass.Uint32,
            K: cutlass.Uint32,
        ):
            tidx, _, _ = arch.thread_idx()
            bidx, bidy, _ = arch.block_idx()
            bdim, _, _ = arch.block_dim()
            t = cutlass.Uint32(bidx)
            tid = cutlass.Uint32(tidx)
            v = cutlass.Uint32(bidy) * cutlass.Uint32(bdim) + tid

            s_slots_ptr = arch.alloc_smem(cutlass.Uint32, _MAX_TOP_K, alignment=16)
            s_w_ptr = arch.alloc_smem(cutlass.Float32, _MAX_TOP_K, alignment=16)
            s_slots_b = cutlass.Uint32(s_slots_ptr.toint())
            s_w_b = cutlass.Uint32(s_w_ptr.toint())

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if tid < K:
                meta_off = (cutlass.Uint64(t) * cutlass.Uint64(K) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
                smem_st_u32(s_slots_b, tid, ld_global_u32(p_inv_perm + meta_off))
                smem_st_f32(s_w_b, tid, ld_global_f32(p_weights + meta_off))
            arch.sync_threads()

            dlim = (D >> cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else D
            if v < dlim:
                elem = (v << cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else v
                elem_u64 = cutlass.Uint64(elem)
                p_src_col = p_src + (elem_u64 << cutlass.Uint64(in_sh))
                row_stride = cutlass.Uint64(D) << cutlass.Uint64(in_sh)
                if cutlass.const_expr(vec_elems == 1):
                    a0 = cutlass.Float32(0.0)
                    k = cutlass.Uint32(0)
                    while k < K:
                        slot = smem_ld_u32(s_slots_b, k)
                        wk = smem_ld_f32(s_w_b, k)
                        sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                        (v0,) = ld_vec_f32(in_dtype, 1, sptr)
                        a0 = a0 + v0 * wk
                        k = k + cutlass.Uint32(1)
                    dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                    st_vec_f32(out_dtype, 1, dptr, (a0,))
                elif cutlass.const_expr(vec_elems == 4):
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    k = cutlass.Uint32(0)
                    while k < K:
                        slot = smem_ld_u32(s_slots_b, k)
                        wk = smem_ld_f32(s_w_b, k)
                        sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                        v0, v1, v2, v3 = ld_vec_f32(in_dtype, 4, sptr)
                        a0 = a0 + v0 * wk
                        a1 = a1 + v1 * wk
                        a2 = a2 + v2 * wk
                        a3 = a3 + v3 * wk
                        k = k + cutlass.Uint32(1)
                    dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                    st_vec_f32(out_dtype, 4, dptr, (a0, a1, a2, a3))
                else:
                    a0 = cutlass.Float32(0.0)
                    a1 = cutlass.Float32(0.0)
                    a2 = cutlass.Float32(0.0)
                    a3 = cutlass.Float32(0.0)
                    a4 = cutlass.Float32(0.0)
                    a5 = cutlass.Float32(0.0)
                    a6 = cutlass.Float32(0.0)
                    a7 = cutlass.Float32(0.0)
                    k = cutlass.Uint32(0)
                    while k < K:
                        slot = smem_ld_u32(s_slots_b, k)
                        wk = smem_ld_f32(s_w_b, k)
                        sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                        v0, v1, v2, v3, v4, v5, v6, v7 = ld_vec_f32(in_dtype, 8, sptr)
                        a0 = a0 + v0 * wk
                        a1 = a1 + v1 * wk
                        a2 = a2 + v2 * wk
                        a3 = a3 + v3 * wk
                        a4 = a4 + v4 * wk
                        a5 = a5 + v5 * wk
                        a6 = a6 + v6 * wk
                        a7 = a7 + v7 * wk
                        k = k + cutlass.Uint32(1)
                    dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                    st_vec_f32(out_dtype, 8, dptr, (a0, a1, a2, a3, a4, a5, a6, a7))

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_w(
            p_src: cutlass.Uint64,
            p_weights: cutlass.Uint64,
            p_inv_perm: cutlass.Uint64,
            p_out: cutlass.Uint64,
            D: cutlass.Uint32,
            K: cutlass.Uint32,
            gx: cutlass.Int32,
            gy: cutlass.Int32,
            bx: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _moe_unpermute_fwd(p_src, p_weights, p_inv_perm, p_out, D, K).launch(
                grid=(gx, gy, 1),
                block=(bx, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
            )

        fake_args = (
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint64(0),
            cutlass.Uint32(2048),
            cutlass.Uint32(8),
            cutlass.Int32(64),
            cutlass.Int32(1),
            cutlass.Int32(256),
            cuda_driver.CUstream(0),
        )
        return _launch_w, fake_args, {
            "weighted": True,
            "in_dtype": in_dtype,
            "out_dtype": out_dtype,
            "vec_elems": vec_elems,
            "pdl": use_pdl,
        }

    @cute.kernel
    def _moe_permute_bwd(
        p_src: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        p_out: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, bidy, _ = arch.block_idx()
        bdim, _, _ = arch.block_dim()
        t = cutlass.Uint32(bidx)
        tid = cutlass.Uint32(tidx)
        v = cutlass.Uint32(bidy) * cutlass.Uint32(bdim) + tid

        s_slots_ptr = arch.alloc_smem(cutlass.Uint32, _MAX_TOP_K, alignment=16)
        s_slots_b = cutlass.Uint32(s_slots_ptr.toint())

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if tid < K:
            meta_off = (cutlass.Uint64(t) * cutlass.Uint64(K) + cutlass.Uint64(tid)) << cutlass.Uint64(2)
            smem_st_u32(s_slots_b, tid, ld_global_u32(p_inv_perm + meta_off))
        arch.sync_threads()

        dlim = (D >> cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else D
        if v < dlim:
            elem = (v << cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else v
            elem_u64 = cutlass.Uint64(elem)
            p_src_col = p_src + (elem_u64 << cutlass.Uint64(in_sh))
            row_stride = cutlass.Uint64(D) << cutlass.Uint64(in_sh)
            if cutlass.const_expr(vec_elems == 1):
                a0 = cutlass.Float32(0.0)
                k = cutlass.Uint32(0)
                while k < K:
                    slot = smem_ld_u32(s_slots_b, k)
                    sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                    (v0,) = ld_vec_f32(in_dtype, 1, sptr)
                    a0 = a0 + v0
                    k = k + cutlass.Uint32(1)
                dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                st_vec_f32(out_dtype, 1, dptr, (a0,))
            elif cutlass.const_expr(vec_elems == 4):
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                k = cutlass.Uint32(0)
                while k < K:
                    slot = smem_ld_u32(s_slots_b, k)
                    sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                    v0, v1, v2, v3 = ld_vec_f32(in_dtype, 4, sptr)
                    a0 = a0 + v0
                    a1 = a1 + v1
                    a2 = a2 + v2
                    a3 = a3 + v3
                    k = k + cutlass.Uint32(1)
                dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                st_vec_f32(out_dtype, 4, dptr, (a0, a1, a2, a3))
            else:
                a0 = cutlass.Float32(0.0)
                a1 = cutlass.Float32(0.0)
                a2 = cutlass.Float32(0.0)
                a3 = cutlass.Float32(0.0)
                a4 = cutlass.Float32(0.0)
                a5 = cutlass.Float32(0.0)
                a6 = cutlass.Float32(0.0)
                a7 = cutlass.Float32(0.0)
                k = cutlass.Uint32(0)
                while k < K:
                    slot = smem_ld_u32(s_slots_b, k)
                    sptr = p_src_col + cutlass.Uint64(slot) * row_stride
                    v0, v1, v2, v3, v4, v5, v6, v7 = ld_vec_f32(in_dtype, 8, sptr)
                    a0 = a0 + v0
                    a1 = a1 + v1
                    a2 = a2 + v2
                    a3 = a3 + v3
                    a4 = a4 + v4
                    a5 = a5 + v5
                    a6 = a6 + v6
                    a7 = a7 + v7
                    k = k + cutlass.Uint32(1)
                dptr = p_out + ((cutlass.Uint64(t) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
                st_vec_f32(out_dtype, 8, dptr, (a0, a1, a2, a3, a4, a5, a6, a7))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_nw(
        p_src: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        p_out: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        bx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _moe_permute_bwd(p_src, p_inv_perm, p_out, D, K).launch(
            grid=(gx, gy, 1),
            block=(bx, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2048),
        cutlass.Uint32(8),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cuda_driver.CUstream(0),
    )
    return _launch_nw, fake_args, {
        "weighted": False,
        "in_dtype": in_dtype,
        "out_dtype": out_dtype,
        "vec_elems": vec_elems,
        "pdl": use_pdl,
    }


def make_moe_unpermute_bwd_dy(
    dout_dtype: str = "bfloat16",
    dyp_dtype: str = "bfloat16",
    vec_elems: int = 8,
    pdl: bool = True,
):
    """Coalesced zero-atomic ``d_y_perm[slot, d] = w[t, k] * d_out[t, d]`` (128-bit vectorized, dynamic CTA width)."""
    _check_moe_dt(dout_dtype, "d_out", "moe_unpermute_bwd_dy")
    _check_moe_dt(dyp_dtype, "d_y_perm", "moe_unpermute_bwd_dy")
    if vec_elems not in (1, 4, 8):
        raise ValueError(f"moe_unpermute_bwd_dy: vec_elems must be 1, 4, or 8, got {vec_elems}")

    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_nc_u32 = ops["ld_global_nc_u32"]
    bfind_u32 = ops["bfind_u32"]
    ld_global_f32 = ops["ld_global_f32"]
    ld_vec_f32 = ops["ld_vec_f32"]
    st_vec_f32 = ops["st_vec_f32"]
    scale_vec_f32 = ops["scale_vec_f32"]

    in_sh = _elem_shift(dout_dtype)
    out_sh = _elem_shift(dyp_dtype)
    v_shift = {1: 0, 4: 2, 8: 3}[vec_elems]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_unpermute_bwd_dy(
        p_dout: cutlass.Uint64,
        p_weights: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_dyp: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, bidy, _ = arch.block_idx()
        bdim, _, _ = arch.block_dim()
        slot = cutlass.Uint32(bidx)
        v = cutlass.Uint32(bidy) * cutlass.Uint32(bdim) + cutlass.Uint32(tidx)
        dlim = (D >> cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else D

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if v < dlim:
            idx = ld_global_nc_u32(p_perm + (cutlass.Uint64(slot) << cutlass.Uint64(2)))
            tok = cutlass.Uint32(0)
            if (K & (K - cutlass.Uint32(1))) == cutlass.Uint32(0):
                tok = idx >> bfind_u32(K)
            else:
                tok = idx // K
            w = ld_global_f32(p_weights + (cutlass.Uint64(idx) << cutlass.Uint64(2)))
            elem = (v << cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else v
            elem_u64 = cutlass.Uint64(elem)
            sptr = p_dout + ((cutlass.Uint64(tok) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(in_sh))
            dptr = p_dyp + ((cutlass.Uint64(slot) * cutlass.Uint64(D) + elem_u64) << cutlass.Uint64(out_sh))
            vals = ld_vec_f32(dout_dtype, vec_elems, sptr)
            scaled = scale_vec_f32(vals, w)
            st_vec_f32(dyp_dtype, vec_elems, dptr, scaled)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_dout: cutlass.Uint64,
        p_weights: cutlass.Uint64,
        p_perm: cutlass.Uint64,
        p_dyp: cutlass.Uint64,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
        gx: cutlass.Int32,
        gy: cutlass.Int32,
        bx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _moe_unpermute_bwd_dy(p_dout, p_weights, p_perm, p_dyp, D, K).launch(
            grid=(gx, gy, 1),
            block=(bx, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(2048),
        cutlass.Uint32(8),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dout_dtype": dout_dtype, "dyp_dtype": dyp_dtype, "vec_elems": vec_elems, "pdl": use_pdl}


def make_moe_unpermute_bwd_dw(
    dout_dtype: str = "bfloat16",
    y_dtype: str = "bfloat16",
    vec_elems: int = 4,
    pdl: bool = True,
):
    """Zero-atomic 1-warp-per-(t,k) dot product ``d_w[t, k] = dot(d_out[t], y_perm[slot])``."""
    _check_moe_dt(dout_dtype, "d_out", "moe_unpermute_bwd_dw")
    _check_moe_dt(y_dtype, "y_perm", "moe_unpermute_bwd_dw")
    if vec_elems not in (1, 4):
        raise ValueError(f"moe_unpermute_bwd_dw: vec_elems must be 1 or 4, got {vec_elems}")

    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_nc_u32 = ops["ld_global_nc_u32"]
    bfind_u32 = ops["bfind_u32"]
    st_global_f32 = ops["st_global_f32"]
    ld_vec_f32 = ops["ld_vec_f32"]
    dot_vec_f32 = ops["dot_vec_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]

    do_sh = _elem_shift(dout_dtype)
    y_sh = _elem_shift(y_dtype)
    v_shift = 2 if vec_elems == 4 else 0
    step_do = cutlass.Uint64(32 * vec_elems) << cutlass.Uint64(do_sh)
    step_y = cutlass.Uint64(32 * vec_elems) << cutlass.Uint64(y_sh)
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_unpermute_bwd_dw(
        p_dout: cutlass.Uint64,
        p_y_perm: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        p_dw: cutlass.Uint64,
        TK: cutlass.Uint32,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid_u = cutlass.Uint32(tidx)
        lane = tid_u & cutlass.Uint32(31)
        warp = tid_u >> cutlass.Uint32(5)
        idx = cutlass.Uint32(bidx) * cutlass.Uint32(4) + warp

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if idx < TK:
            tok = cutlass.Uint32(0)
            if (K & (K - cutlass.Uint32(1))) == cutlass.Uint32(0):
                tok = idx >> bfind_u32(K)
            else:
                tok = idx // K
            slot = ld_global_nc_u32(p_inv_perm + (cutlass.Uint64(idx) << cutlass.Uint64(2)))
            init_elem = (
                cutlass.Uint64(lane << cutlass.Uint32(v_shift))
                if cutlass.const_expr(v_shift > 0)
                else cutlass.Uint64(lane)
            )
            ptr_do = p_dout + ((cutlass.Uint64(tok) * cutlass.Uint64(D) + init_elem) << cutlass.Uint64(do_sh))
            ptr_yp = p_y_perm + ((cutlass.Uint64(slot) * cutlass.Uint64(D) + init_elem) << cutlass.Uint64(y_sh))

            dlim = (D >> cutlass.Uint32(v_shift)) if cutlass.const_expr(v_shift > 0) else D
            acc = cutlass.Float32(0.0)
            v = lane
            while v < dlim:
                do_vals = ld_vec_f32(dout_dtype, vec_elems, ptr_do)
                yp_vals = ld_vec_f32(y_dtype, vec_elems, ptr_yp)
                acc = dot_vec_f32(do_vals, yp_vals, acc)
                ptr_do = ptr_do + step_do
                ptr_yp = ptr_yp + step_y
                v = v + cutlass.Uint32(32)

            acc = warp_reduce_sum_f32(acc)
            if lane == cutlass.Uint32(0):
                st_global_f32(p_dw + (cutlass.Uint64(idx) << cutlass.Uint64(2)), acc)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_dout: cutlass.Uint64,
        p_y_perm: cutlass.Uint64,
        p_inv_perm: cutlass.Uint64,
        p_dw: cutlass.Uint64,
        TK: cutlass.Uint32,
        D: cutlass.Uint32,
        K: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        gx = (cutlass.Int32(TK) + cutlass.Int32(3)) // cutlass.Int32(4)
        _moe_unpermute_bwd_dw(p_dout, p_y_perm, p_inv_perm, p_dw, TK, D, K).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(512),
        cutlass.Uint32(2048),
        cutlass.Uint32(8),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"dout_dtype": dout_dtype, "y_dtype": y_dtype, "vec_elems": vec_elems, "pdl": use_pdl}


# ---------------------------------------------------------------------------
# 4. moe_load_balance_loss forward (row_dot + reduce) & backward
# ---------------------------------------------------------------------------


def make_moe_lb_row_dot(
    in_dtype: str = "bfloat16",
    routing: str = "softmax",
    pdl: bool = True,
):
    """Per-row ``row_dot[t] = sum_e (counts[e] / TK) * p[t, e]`` (4 warps/CTA, 1 warp/token)."""
    _check_moe_dt(in_dtype, "logits", "moe_lb_row_dot")
    _check_routing(routing, "moe_lb_row_dot")
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_elem_f32 = ops["ld_elem_f32"]
    ld_global_s32 = ops["ld_global_s32"]
    st_global_f32 = ops["st_global_f32"]
    sigmoid_f32 = ops["sigmoid_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]
    warp_reduce_max_f32 = ops["warp_reduce_max_f32"]

    in_sh = _elem_shift(in_dtype)
    is_softmax = routing == "softmax"
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_lb_row_dot(
        p_logits: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        p_row_dot: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        inv_tk: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid_u = cutlass.Uint32(tidx)
        lane = tid_u & cutlass.Uint32(31)
        warp = tid_u >> cutlass.Uint32(5)
        t = cutlass.Uint32(bidx) * cutlass.Uint32(4) + warp

        if cutlass.const_expr(is_softmax):
            sm_p_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
            sm_p = cute.make_tensor(sm_p_ptr, cute.make_layout((2048,)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if t < T:
            row_lg = p_logits + ((cutlass.Uint64(t) * cutlass.Uint64(E)) << cutlass.Uint64(in_sh))
            f_dot = cutlass.Float32(0.0)
            if cutlass.const_expr(is_softmax):
                w_base = cutlass.Int32(warp * cutlass.Uint32(512))
                f_max = cutlass.Float32(_NEG_INF_F32)
                e = lane
                while e < E:
                    z = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(in_sh)))
                    sm_p[w_base + cutlass.Int32(e)] = z
                    f_max = arch.fmax(f_max, z)
                    e = e + cutlass.Uint32(32)
                f_max = warp_reduce_max_f32(f_max)

                f_sum = cutlass.Float32(0.0)
                f_dot = cutlass.Float32(0.0)
                e = lane
                while e < E:
                    z = sm_p[w_base + cutlass.Int32(e)]
                    ex = ao.ex2_noftz_f32((z - f_max) * cutlass.Float32(_LOG2E_F32))
                    f_sum = f_sum + ex
                    c = cutlass.Float32(ld_global_s32(p_counts + (cutlass.Uint64(e) << cutlass.Uint64(2))))
                    f_dot = f_dot + c * ex
                    e = e + cutlass.Uint32(32)
                f_sum = warp_reduce_sum_f32(f_sum)
                f_dot = warp_reduce_sum_f32(f_dot)
                f_dot = (f_dot * inv_tk) / f_sum
            else:
                f_dot = cutlass.Float32(0.0)
                e = lane
                while e < E:
                    z = ld_elem_f32(in_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(in_sh)))
                    p = sigmoid_f32(z)
                    c = cutlass.Float32(ld_global_s32(p_counts + (cutlass.Uint64(e) << cutlass.Uint64(2))))
                    f_dot = f_dot + c * p
                    e = e + cutlass.Uint32(32)
                f_dot = warp_reduce_sum_f32(f_dot) * inv_tk

            if lane == cutlass.Uint32(0):
                st_global_f32(p_row_dot + (cutlass.Uint64(t) << cutlass.Uint64(2)), f_dot)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        p_row_dot: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        inv_tk: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        gx = (cutlass.Int32(T) + cutlass.Int32(3)) // cutlass.Int32(4)
        _moe_lb_row_dot(p_logits, p_counts, p_row_dot, T, E, inv_tk).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Float32(0.01),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"in_dtype": in_dtype, "routing": routing, "pdl": use_pdl}


def make_moe_lb_reduce(pdl: bool = True):
    """Single-CTA deterministic 256-thread reduction ``loss[0] = scale * sum_t row_dot[t]``."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_f32 = ops["ld_global_f32"]
    st_global_f32 = ops["st_global_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_lb_reduce(
        p_row_dot: cutlass.Uint64,
        p_loss: cutlass.Uint64,
        T: cutlass.Uint32,
        scale: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()
        tid = cutlass.Uint32(tidx)
        lane = tid & cutlass.Uint32(31)
        warp = tid >> cutlass.Uint32(5)

        sm_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
        sm_red = cute.make_tensor(sm_ptr, cute.make_layout((8,)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        acc = cutlass.Float32(0.0)
        t = tid
        while t < T:
            acc = acc + ld_global_f32(p_row_dot + (cutlass.Uint64(t) << cutlass.Uint64(2)))
            t = t + cutlass.Uint32(256)

        acc = warp_reduce_sum_f32(acc)
        if lane == cutlass.Uint32(0):
            sm_red[cutlass.Int32(warp)] = acc
        arch.sync_threads()

        if warp == cutlass.Uint32(0):
            v = sm_red[cutlass.Int32(lane)] if lane < cutlass.Uint32(8) else cutlass.Float32(0.0)
            for off in (4, 2, 1):
                v = v + ao.shfl_bfly_mask(v, cutlass.Int32(off))
            if tid == cutlass.Uint32(0):
                st_global_f32(p_loss, v * scale)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_row_dot: cutlass.Uint64,
        p_loss: cutlass.Uint64,
        T: cutlass.Uint32,
        scale: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        _moe_lb_reduce(p_row_dot, p_loss, T, scale).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Float32(1.0),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


def make_moe_lb_bwd(
    logits_dtype: str = "bfloat16",
    dlogits_dtype: str = "bfloat16",
    routing: str = "softmax",
    pdl: bool = True,
):
    """Zero-atomic ``moe_load_balance_loss`` backward (4 warps/CTA, 1 warp/token)."""
    _check_moe_dt(logits_dtype, "logits", "moe_lb_bwd")
    _check_moe_dt(dlogits_dtype, "d_logits", "moe_lb_bwd")
    _check_routing(routing, "moe_lb_bwd")
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_elem_f32 = ops["ld_elem_f32"]
    st_elem_f32 = ops["st_elem_f32"]
    ld_global_f32 = ops["ld_global_f32"]
    ld_global_s32 = ops["ld_global_s32"]
    sigmoid_f32 = ops["sigmoid_f32"]
    warp_reduce_sum_f32 = ops["warp_reduce_sum_f32"]
    warp_reduce_max_f32 = ops["warp_reduce_max_f32"]

    lg_sh = _elem_shift(logits_dtype)
    dlg_sh = _elem_shift(dlogits_dtype)
    is_softmax = routing == "softmax"
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_lb_bwd(
        p_logits: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        p_dloss: cutlass.Uint64,
        p_dlogits: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        coef: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        tid_u = cutlass.Uint32(tidx)
        lane = tid_u & cutlass.Uint32(31)
        warp = tid_u >> cutlass.Uint32(5)
        t = cutlass.Uint32(bidx) * cutlass.Uint32(4) + warp

        if cutlass.const_expr(is_softmax):
            sm_p_ptr = arch.alloc_smem(cutlass.Float32, 2048, alignment=16)
            sm_p = cute.make_tensor(sm_p_ptr, cute.make_layout((2048,)))

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if t < T:
            sc = ld_global_f32(p_dloss) * coef
            row_elems = cutlass.Uint64(t) * cutlass.Uint64(E)
            row_lg = p_logits + (row_elems << cutlass.Uint64(lg_sh))
            row_dlg = p_dlogits + (row_elems << cutlass.Uint64(dlg_sh))

            if cutlass.const_expr(is_softmax):
                w_base = cutlass.Int32(warp * cutlass.Uint32(512))
                f_max = cutlass.Float32(_NEG_INF_F32)
                e = lane
                while e < E:
                    z = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(lg_sh)))
                    sm_p[w_base + cutlass.Int32(e)] = z
                    f_max = arch.fmax(f_max, z)
                    e = e + cutlass.Uint32(32)
                f_max = warp_reduce_max_f32(f_max)

                f_sum = cutlass.Float32(0.0)
                e = lane
                while e < E:
                    idx_s = w_base + cutlass.Int32(e)
                    z = sm_p[idx_s]
                    ex = ao.ex2_noftz_f32((z - f_max) * cutlass.Float32(_LOG2E_F32))
                    sm_p[idx_s] = ex
                    f_sum = f_sum + ex
                    e = e + cutlass.Uint32(32)
                f_sum = warp_reduce_sum_f32(f_sum)
                inv = cutlass.Float32(1.0) / f_sum

                f_dot = cutlass.Float32(0.0)
                e = lane
                while e < E:
                    idx_s = w_base + cutlass.Int32(e)
                    p = sm_p[idx_s] * inv
                    sm_p[idx_s] = p
                    c = cutlass.Float32(ld_global_s32(p_counts + (cutlass.Uint64(e) << cutlass.Uint64(2)))) * sc
                    f_dot = f_dot + p * c
                    e = e + cutlass.Uint32(32)
                f_dot = warp_reduce_sum_f32(f_dot)

                e = lane
                while e < E:
                    p = sm_p[w_base + cutlass.Int32(e)]
                    c = cutlass.Float32(ld_global_s32(p_counts + (cutlass.Uint64(e) << cutlass.Uint64(2)))) * sc
                    dz = p * (c - f_dot)
                    st_elem_f32(dlogits_dtype, row_dlg + (cutlass.Uint64(e) << cutlass.Uint64(dlg_sh)), dz)
                    e = e + cutlass.Uint32(32)
            else:
                e = lane
                while e < E:
                    z = ld_elem_f32(logits_dtype, row_lg + (cutlass.Uint64(e) << cutlass.Uint64(lg_sh)))
                    p = sigmoid_f32(z)
                    c = cutlass.Float32(ld_global_s32(p_counts + (cutlass.Uint64(e) << cutlass.Uint64(2)))) * sc
                    dz = p * (cutlass.Float32(1.0) - p) * c
                    st_elem_f32(dlogits_dtype, row_dlg + (cutlass.Uint64(e) << cutlass.Uint64(dlg_sh)), dz)
                    e = e + cutlass.Uint32(32)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_logits: cutlass.Uint64,
        p_counts: cutlass.Uint64,
        p_dloss: cutlass.Uint64,
        p_dlogits: cutlass.Uint64,
        T: cutlass.Uint32,
        E: cutlass.Uint32,
        coef: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        gx = (cutlass.Int32(T) + cutlass.Int32(3)) // cutlass.Int32(4)
        _moe_lb_bwd(p_logits, p_counts, p_dloss, p_dlogits, T, E, coef).launch(
            grid=(gx, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Uint32(64),
        cutlass.Uint32(64),
        cutlass.Float32(0.01),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "logits_dtype": logits_dtype,
        "dlogits_dtype": dlogits_dtype,
        "routing": routing,
        "pdl": use_pdl,
    }


# ---------------------------------------------------------------------------
# 5. DeepSeek-V3 aux-loss-free score_bias update
# ---------------------------------------------------------------------------


def make_moe_update_bias(pdl: bool = True):
    """Single-CTA DeepSeek-V3 bias update: ``bias[e] += gamma * sign(mean - count[e])`` (exact int64 compare)."""
    ops = _get_dsl_ops()
    cuda_driver = ops["cuda_driver"]
    cutlass = ops["cutlass"]
    cute = ops["cute"]
    arch = ops["arch"]
    ao = ops["ao"]
    ld_global_s32 = ops["ld_global_s32"]
    ld_global_f32 = ops["ld_global_f32"]
    st_global_f32 = ops["st_global_f32"]
    use_pdl = bool(pdl)

    @cute.kernel
    def _moe_update_bias(
        p_bias: cutlass.Uint64,
        p_offsets: cutlass.Uint64,
        E: cutlass.Int32,
        gamma: cutlass.Float32,
    ):
        tidx, _, _ = arch.thread_idx()

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        tot = cutlass.Int64(ld_global_s32(p_offsets + (cutlass.Uint64(E) << cutlass.Uint64(2))))
        e = cutlass.Int32(tidx)
        while e < E:
            e_off = cutlass.Uint64(e) << cutlass.Uint64(2)
            c0 = ld_global_s32(p_offsets + e_off)
            c1 = ld_global_s32(p_offsets + e_off + cutlass.Uint64(4))
            cnt = c1 - c0
            prod = cutlass.Int64(cnt) * cutlass.Int64(E)
            sgn = cutlass.Float32(1.0) if tot > prod else cutlass.Float32(0.0)
            sgn = cutlass.Float32(-1.0) if tot < prod else sgn
            b_ptr = p_bias + e_off
            b = ld_global_f32(b_ptr)
            st_global_f32(b_ptr, b + gamma * sgn)
            e = e + cutlass.Int32(256)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        p_bias: cutlass.Uint64,
        p_offsets: cutlass.Uint64,
        E: cutlass.Int32,
        gamma: cutlass.Float32,
        stream: cuda_driver.CUstream,
    ):
        _moe_update_bias(p_bias, p_offsets, E, gamma).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )

    fake_args = (
        cutlass.Uint64(0),
        cutlass.Uint64(0),
        cutlass.Int32(64),
        cutlass.Float32(1e-3),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"pdl": use_pdl}


__all__ = [
    "make_moe_block_hist",
    "make_moe_gather",
    "make_moe_hist_reduce_counts",
    "make_moe_lb_bwd",
    "make_moe_lb_reduce",
    "make_moe_lb_row_dot",
    "make_moe_router_topk_bwd",
    "make_moe_router_topk_fwd",
    "make_moe_scan_offsets",
    "make_moe_scatter_perm",
    "make_moe_token_combine",
    "make_moe_unpermute_bwd_dw",
    "make_moe_unpermute_bwd_dy",
    "make_moe_update_bias",
]
