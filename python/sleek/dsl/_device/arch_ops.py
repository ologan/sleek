# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Audited Blackwell hardware-lowering primitives for Sleek's CuTe DSL kernels.

Every primitive here uses CuTe DSL's official ``cutlass.cute.arch`` APIs (never
``cutlass.experimental``, never exposed in the user-facing DSL). Pure-Python planner rules live
in ``sleek.dsl._core.arch_ops``, and pure-Python codegen printers live in
``sleek.dsl._core.emit._ptx_intrinsics``.

Every pure arithmetic, conversion, and dequantization ``inline_ptx`` call passes
``has_side_effects=False`` so LLVM/ptxas can schedule, hoist, and CSE freely. Memory, async,
synchronization, atomic, and TMA ops retain ``has_side_effects=True`` (default).
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute.arch as _arch
from cutlass import dsl_user_op

from .._core.arch_ops import (
    CARD_L2_BYTES,
    L2AccessPlan,
    plan_l2_access,
    plan_l2_pingpong,
    plan_pdl,
    plan_warp_redux,
)
from .._core.emit._ptx_intrinsics import (
    _HW_CVT_RS_BF16X2_PTX,
    _HW_CVT_RS_E2M1X4_PTX,
    _SW_CVT_RS_BF16X2_PTX,
    _SW_CVT_RS_E2M1X4_PTX,
    supports_hw_rs_arch,
)

__all__ = [
    "CARD_L2_BYTES",
    "L2AccessPlan",
    "plan_l2_access",
    "plan_l2_pingpong",
    "plan_pdl",
    "plan_warp_redux",
    "l2_policy_frac",
    "l2_policy_range",
    "ld_global_l2",
    "st_global_l2",
    "ld_global_v4_l2",
    "st_global_v4_l2",
    "prefetch_global_l2",
    "cp_async_bulk_g2s",
    "cp_async_bulk_s2g",
    "ptr_to_i64",
    "warp_match_bits",
    "warp_redux_int",
    # PDL
    "griddepcontrol_wait",
    "griddepcontrol_launch_dependents",
    # Memory & Async
    "ld_global_nc_v2",
    "ld_global_nc_v4",
    "ld_global_nc_v8",
    "ld_global_nc_l1na_v4",
    "ld_global_ca_u8",
    "ld_global_ca_u16",
    "ld_global_ca_u32",
    "ld_global_v8_f32",
    "st_global_v8_b32",
    "st_global_v8_f32",
    "cp_async_cg_zfill",
    "cp_async_ca_zfill",
    "tma_reduce_1d_f32",
    "tma_reduce_1d_bf16",
    # Packed Math, Quant & SR
    "mul_bf16x2",
    "cvt_e4m3x2_f16x2",
    "cvt_f32x2_e4m3x2_sat",
    "cvt_rs_bf16x2",
    "cvt_rs_e2m1x4",
    "cvt_rn_e2m1x2",
    "lowbias32",
    "sqrt_rn_f32",
    "ex2_noftz_f32",
    "tanh_approx_f32",
    "min_nan_f32",
    "max_nan_f32",
    # Warp, Sync & Atomics
    "shfl_bfly_mask",
    "shfl_up_mask",
    "match_any_sync",
    "lanemask_lt",
    "bar_sync_id",
    "atom_shared_add_u64",
    "atomic_add_acq_rel_gpu_u32",
    "ld_acquire_gpu_u32",
    "ld_global_cg_f32",
    "st_global_cg_f32",
    "ld_global_cg_u16",
    "st_global_cg_u16",
]

_L2_KINDS = ("evict_first", "evict_last", "evict_normal", "evict_unchanged")
_L2_SECONDARY = ("evict_first", "evict_unchanged")


def _active_arch_str() -> str:
    """Resolve active CuTe DSL compile arch string (e.g. ``sm_100a``, ``sm_120a``)."""
    try:
        from cutlass.cutlass_dsl import CuTeDSL

        envar = getattr(CuTeDSL._get_dsl(), "envar", None)
        if envar is not None and getattr(envar, "arch", None):
            return str(envar.arch)
    except Exception:
        pass
    return str(os.environ.get("CUTE_DSL_ARCH", "")).strip()


def _smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
    """Accept either a CuTe shared-memory pointer or an existing ``Uint32``/``Int32`` SMEM address."""
    if isinstance(smem_ptr, (cutlass.Uint32, cutlass.Int32, int)):
        return cutlass.Uint32(smem_ptr)
    from cutlass._mlir.dialects import llvm as _llvm

    sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
    return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))


def _match_ptx(bits: int) -> str:
    body = [".reg .pred p;", ".reg .b32 t, m;"]
    for b in range(bits):
        body.append(f"and.b32 t, {{$r0}}, {1 << b};")
        body.append("setp.ne.u32 p, t, 0;")
        body.append("vote.ballot.sync.b32 m, p, 0xffffffff;")
        body.append("@!p not.b32 m, m;")
        body.append("mov.b32 {$w0}, m;" if b == 0 else "and.b32 {$w0}, {$w0}, m;")
    return "{\n" + "\n".join(body) + "\n}"


# ---------------------------------------------------------------------------
# L2 Policy & Bulk TMA Helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def l2_policy_frac(kind: str = "evict_first", fraction: float = 1.0, *, loc=None, ip=None):
    assert kind in _L2_KINDS, kind
    assert 0.0 < fraction <= 1.0, fraction
    q = "evict_unchanged" if kind == "evict_normal" else kind
    return _arch.inline_ptx(
        f"createpolicy.fractional.L2::{q}.b64 {{$w0}}, {float(fraction)};",
        write_only_types=[cutlass.Int64],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def l2_policy_range(
    base_ptr,
    primary_bytes,
    total_bytes,
    kind: str = "evict_normal",
    secondary: str = "evict_first",
    *,
    loc=None,
    ip=None,
):
    assert kind in _L2_KINDS and secondary in _L2_SECONDARY, (kind, secondary)
    return _arch.inline_ptx(
        f"createpolicy.range.global.L2::{kind}.L2::{secondary}.b64 {{$w0}}, [{{$r0}}], {{$r1}}, {{$r2}};",
        write_only_types=[cutlass.Int64],
        read_only_args=[base_ptr, cutlass.Int32(primary_bytes), cutlass.Int32(total_bytes)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_l2(ptr, dtype, policy, *, nc: bool = True, l1_no_alloc: bool = False, loc=None, ip=None):
    qual = (".nc" if nc else "") + (".L1::no_allocate" if l1_no_alloc else "")
    if dtype is cutlass.Float32:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.f32 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[cutlass.Float32],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    if dtype is cutlass.Float64:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.f64 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[cutlass.Float64],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    if dtype.width == 64:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.b64 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[dtype],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    assert dtype.width == 32, f"ld_global_l2 supports 32/64-bit dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global{qual}.L2::cache_hint.b32 {{$w0}}, [{{$r0}}], {{$r1}};",
        write_only_types=[dtype],
        read_only_args=[ptr, cutlass.Int64(policy)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_v4_l2(ptr, dtype, policy, *, nc: bool = True, l1_no_alloc: bool = False, loc=None, ip=None):
    """128-bit vectorized global load with explicit L2 cache-policy descriptor and optional L1 bypass."""
    qual = (".nc" if nc else "") + (".L1::no_allocate" if l1_no_alloc else "")
    if dtype is cutlass.Float32:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.v4.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}], {{$r1}};",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    assert dtype.width == 32, f"ld_global_v4_l2 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global{qual}.L2::cache_hint.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}], {{$r1}};",
        write_only_types=[dtype, dtype, dtype, dtype],
        read_only_args=[ptr, cutlass.Int64(policy)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4_l2(ptr, v0, v1, v2, v3, policy, *, loc=None, ip=None):
    """128-bit vectorized global store with explicit L2 cache-policy descriptor."""
    cls = v0.__class__
    if cls is cutlass.Float32:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} }, {$r5};",
            read_only_args=[ptr, v0, v1, v2, v3, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    else:
        assert cls.width == 32, f"st_global_v4_l2 supports 32-bit element dtypes, got {cls}"
        _arch.inline_ptx(
            "st.global.L2::cache_hint.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} }, {$r5};",
            read_only_args=[ptr, v0, v1, v2, v3, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def prefetch_global_l2(ptr, *, loc=None, ip=None):
    """Prefetch cache line at ``ptr`` into L2 ahead of streaming/tile consumer."""
    _arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[ptr], loc=loc, ip=ip)


@dsl_user_op
def warp_redux_int(val, op: str = "add", *, loc=None, ip=None):
    """Audited Blackwell hardware ``redux.sync`` warp reduction for ``Int32`` / ``Uint32`` (``add``, ``min``, ``max``)."""
    cls = val.__class__
    assert op in ("add", "min", "max"), op
    if cls is cutlass.Uint32:
        kind = "add" if op == "add" else f"u{op}"
        return cutlass.Uint32(_arch.warp_redux_sync(val, kind=kind, loc=loc, ip=ip))
    assert cls is cutlass.Int32, f"warp_redux_int supports Int32/Uint32, got {cls}"
    return cutlass.Int32(_arch.warp_redux_sync(val, kind=op, loc=loc, ip=ip))


@dsl_user_op
def st_global_l2(ptr, val, policy, *, loc=None, ip=None):
    cls = val.__class__
    if cls is cutlass.Float32:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.f32 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    elif cls is cutlass.Float64:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.f64 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    elif cls.width == 64:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.b64 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )
    else:
        assert cls.width == 32, f"st_global_l2 supports 32/64-bit dtypes, got {cls}"
        _arch.inline_ptx(
            "st.global.L2::cache_hint.b32 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def ptr_to_i64(ptr, *, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm as _llvm

    lp = ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr.llvm_ptr
    return cutlass.Int64(_llvm.ptrtoint(cutlass.Int64.mlir_type, lp, loc=loc, ip=ip))


@dsl_user_op
def cp_async_bulk_g2s(smem_ptr, gmem_ptr, nbytes, mbar_ptr, *, loc=None, ip=None):
    """1-D bulk TMA global->shared copy completing on ``mbar_ptr`` transaction count."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    m_u32 = _smem_ptr_u32(mbar_ptr, loc=loc, ip=ip)
    _arch.inline_ptx(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[s_u32, gmem_ptr, cutlass.Int32(nbytes), m_u32],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_bulk_s2g(gmem_ptr, smem_ptr, nbytes, *, loc=None, ip=None):
    """1-D bulk TMA shared->global store committed into the active bulk group."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    _arch.inline_ptx(
        "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
        read_only_args=[gmem_ptr, s_u32, cutlass.Int32(nbytes)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def warp_match_bits(label, bits: int = 8, *, loc=None, ip=None):
    return _arch.inline_ptx(
        _match_ptx(bits),
        write_only_types=[cutlass.Int32],
        read_only_args=[cutlass.Int32(label)],
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# PDL (Programmatic Dependent Launch)
# ---------------------------------------------------------------------------


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None):
    """Emit ``griddepcontrol.wait`` before first global memory read of dependent work."""
    _arch.griddepcontrol_wait(loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None):
    """Emit ``griddepcontrol.launch_dependents`` once primary outputs are ready."""
    _arch.griddepcontrol_launch_dependents(loc=loc, ip=ip)


# ---------------------------------------------------------------------------
# 1. Memory & Async Primitives (side-effecting)
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_global_nc_v2(ptr, dtype=cutlass.Uint32, *, loc=None, ip=None):
    """64-bit non-coherent global load ``ld.global.nc.v2.{b32,f32}``."""
    sfx = "f32" if dtype is cutlass.Float32 else "b32"
    assert dtype.width == 32, f"ld_global_nc_v2 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global.nc.v2.{sfx} {{ {{$w0}}, {{$w1}} }}, [{{$r0}}];",
        write_only_types=[dtype, dtype],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_v4(ptr, dtype=cutlass.Uint32, *, loc=None, ip=None):
    """128-bit non-coherent global load ``ld.global.nc.v4.{b32,f32}``."""
    sfx = "f32" if dtype is cutlass.Float32 else "b32"
    assert dtype.width == 32, f"ld_global_nc_v4 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global.nc.v4.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
        write_only_types=[dtype, dtype, dtype, dtype],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_v8(ptr, dtype=cutlass.Uint32, *, l2_256b: bool = True, loc=None, ip=None):
    """256-bit non-coherent global load ``ld.global.nc{.L2::256B}.v8.{b32,f32}``."""
    sfx = "f32" if dtype is cutlass.Float32 else "b32"
    l2 = ".L2::256B" if l2_256b else ""
    assert dtype.width == 32, f"ld_global_nc_v8 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global.nc{l2}.v8.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];",
        write_only_types=[dtype] * 8,
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_l1na_v4(ptr, dtype=cutlass.Uint32, *, loc=None, ip=None):
    """128-bit L1-bypassing non-coherent global load ``ld.global.nc.L1::no_allocate.v4.{b32,f32}``."""
    sfx = "f32" if dtype is cutlass.Float32 else "b32"
    assert dtype.width == 32, f"ld_global_nc_l1na_v4 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global.nc.L1::no_allocate.v4.{sfx} {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}];",
        write_only_types=[dtype, dtype, dtype, dtype],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_ca_u8(ptr, *, loc=None, ip=None):
    """Cache-at-all-levels 8-bit global load ``ld.global.ca.u8`` zero-extended to ``Uint32``."""
    return _arch.inline_ptx(
        "ld.global.ca.u8 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Uint32],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_ca_u16(ptr, *, loc=None, ip=None):
    """Cache-at-all-levels 16-bit global load ``ld.global.ca.u16``."""
    return _arch.inline_ptx(
        "ld.global.ca.u16 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Uint16],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_ca_u32(ptr, *, loc=None, ip=None):
    """Cache-at-all-levels 32-bit global load ``ld.global.ca.u32``."""
    return _arch.inline_ptx(
        "ld.global.ca.u32 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Uint32],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_v8_f32(ptr, *, l2_256b: bool = False, loc=None, ip=None):
    """256-bit global FP32 vector load ``ld.global{.L2::256B}.v8.f32``."""
    l2 = ".L2::256B" if l2_256b else ""
    return _arch.inline_ptx(
        f"ld.global{l2}.v8.f32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}}, {{$w4}}, {{$w5}}, {{$w6}}, {{$w7}} }}, [{{$r0}}];",
        write_only_types=[cutlass.Float32] * 8,
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v8_b32(ptr, v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """256-bit global 8x32-bit vector store ``st.global.v8.b32``."""
    _arch.inline_ptx(
        "st.global.v8.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
        read_only_args=[
            ptr,
            cutlass.Uint32(v0),
            cutlass.Uint32(v1),
            cutlass.Uint32(v2),
            cutlass.Uint32(v3),
            cutlass.Uint32(v4),
            cutlass.Uint32(v5),
            cutlass.Uint32(v6),
            cutlass.Uint32(v7),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v8_f32(ptr, v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """256-bit global FP32 vector store ``st.global.v8.f32``."""
    _arch.inline_ptx(
        "st.global.v8.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8} };",
        read_only_args=[
            ptr,
            cutlass.Float32(v0),
            cutlass.Float32(v1),
            cutlass.Float32(v2),
            cutlass.Float32(v3),
            cutlass.Float32(v4),
            cutlass.Float32(v5),
            cutlass.Float32(v6),
            cutlass.Float32(v7),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_cg_zfill(smem_ptr, gmem_ptr, src_size, *, loc=None, ip=None):
    """16-byte ``cp.async.cg.shared.global`` with 4th-operand hardware ``src-size`` zero-fill."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    _arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
        read_only_args=[s_u32, gmem_ptr, cutlass.Int32(src_size)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_zfill(smem_ptr, gmem_ptr, src_size, *, cp_size: int = 16, loc=None, ip=None):
    """4/8/16-byte ``cp.async.ca.shared.global`` with 4th-operand hardware ``src-size`` zero-fill."""
    sz = int(cp_size)
    assert sz in (4, 8, 16), f"cp_async_ca_zfill cp_size must be 4, 8, or 16, got {cp_size!r}"
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    _arch.inline_ptx(
        f"cp.async.ca.shared.global [{{$r0}}], [{{$r1}}], {sz}, {{$r2}};",
        read_only_args=[s_u32, gmem_ptr, cutlass.Int32(src_size)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tma_reduce_1d_f32(gmem_ptr, smem_ptr, nbytes, *, noftz: bool = False, loc=None, ip=None):
    """1-D bulk TMA atomic FP32 add ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add{.noftz}.f32``."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    mod = ".noftz" if noftz else ""
    _arch.inline_ptx(
        f"cp.reduce.async.bulk.global.shared::cta.bulk_group.add{mod}.f32 [{{$r0}}], [{{$r1}}], {{$r2}};",
        read_only_args=[gmem_ptr, s_u32, cutlass.Int32(nbytes)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tma_reduce_1d_bf16(gmem_ptr, smem_ptr, nbytes, *, loc=None, ip=None):
    """1-D bulk TMA atomic BF16 add ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16``."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    _arch.inline_ptx(
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [{$r0}], [{$r1}], {$r2};",
        read_only_args=[gmem_ptr, s_u32, cutlass.Int32(nbytes)],
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 2. Packed Math, Quantization & Stochastic Rounding (has_side_effects=False)
# ---------------------------------------------------------------------------


@dsl_user_op
def mul_bf16x2(a, b, *, loc=None, ip=None):
    """Packed BF16x2 multiply ``mul.rn.bf16x2`` on two ``Uint32`` bit-packed pairs."""
    return _arch.inline_ptx(
        "mul.rn.bf16x2 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[cutlass.Uint32(a), cutlass.Uint32(b)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_e4m3x2_f16x2(packed_u16, *, loc=None, ip=None):
    """Unpack two FP8 E4M3 values (``Uint16``) into packed FP16x2 (``Uint32``) via ``cvt.rn.f16x2.e4m3x2``."""
    return _arch.inline_ptx(
        "cvt.rn.f16x2.e4m3x2 {$w0}, {$r0};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[cutlass.Uint16(packed_u16)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_f32x2_e4m3x2_sat(lo, hi, *, loc=None, ip=None):
    """Pack ``(lo, hi)`` FP32 values into saturating FP8 E4M3x2 ``Uint16`` (``lo`` in low byte, ``hi`` in high byte)."""
    return _arch.inline_ptx(
        "cvt.rn.satfinite.e4m3x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[cutlass.Uint16],
        read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_rs_bf16x2(lo, hi, rand_u32, *, use_hw: bool | None = None, loc=None, ip=None):
    """Stochastically quantize ``(lo, hi)`` FP32 -> packed BF16x2 ``Uint32`` (``lo`` low 16b, ``hi`` high 16b).

    Uses hardware ``cvt.rs.bf16x2.f32`` on ``sm_100a``/``sm_103a``/``sm_107a`` and exact IEEE
    software bit-add stochastic rounding on ``sm_120a``/``sm_100f``/``sm_103f``/``sm_107f``.
    """
    hw = supports_hw_rs_arch(_active_arch_str()) if use_hw is None else bool(use_hw)
    ptx = _HW_CVT_RS_BF16X2_PTX if hw else _SW_CVT_RS_BF16X2_PTX
    return _arch.inline_ptx(
        ptx,
        write_only_types=[cutlass.Uint32],
        read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi), cutlass.Uint32(rand_u32)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_rs_e2m1x4(v0, v1, v2, v3, rand_u32, *, use_hw: bool | None = None, loc=None, ip=None):
    """Stochastically quantize four FP32 values -> packed 16-bit E2M1x4 ``Uint16`` (``v0`` in low nibble .. ``v3`` high).

    Uses hardware ``cvt.rs.satfinite.e2m1x4.f32`` on ``sm_100a``/``sm_103a``/``sm_107a`` and exact
    branchless IEEE software SR on ``sm_120a``/``sm_100f``/``sm_103f``/``sm_107f``.
    """
    hw = supports_hw_rs_arch(_active_arch_str()) if use_hw is None else bool(use_hw)
    ptx = _HW_CVT_RS_E2M1X4_PTX if hw else _SW_CVT_RS_E2M1X4_PTX
    return _arch.inline_ptx(
        ptx,
        write_only_types=[cutlass.Uint16],
        read_only_args=[
            cutlass.Float32(v0),
            cutlass.Float32(v1),
            cutlass.Float32(v2),
            cutlass.Float32(v3),
            cutlass.Uint32(rand_u32),
        ],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_rn_e2m1x2(lo, hi, *, loc=None, ip=None):
    """Round-to-nearest-even saturating ``(lo, hi)`` FP32 -> E2M1x2 in low 8 bits of ``Uint32``."""
    return _arch.inline_ptx(
        "{ .reg .b8 d; cvt.rn.satfinite.e2m1x2.f32 d, {$r1}, {$r0}; cvt.u32.u8 {$w0}, d; }",
        write_only_types=[cutlass.Uint32],
        read_only_args=[cutlass.Float32(lo), cutlass.Float32(hi)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lowbias32(seed, step=0, param_id=0, idx=0, salt=0, *, loc=None, ip=None):
    """Pure-CuTe bijective 32-bit counter PRNG (``Uint32`` arithmetic, zero inline PTX)."""
    h = (
        cutlass.Uint32(seed)
        ^ (cutlass.Uint32(step) * cutlass.Uint32(0x9E3779B1))
        ^ (cutlass.Uint32(param_id) * cutlass.Uint32(0x85EBCA77))
        ^ (cutlass.Uint32(idx) * cutlass.Uint32(0xC2B2AE3D))
        ^ cutlass.Uint32(salt)
    )
    h = h ^ (h >> cutlass.Uint32(16))
    h = h * cutlass.Uint32(0x7FEB352D)
    h = h ^ (h >> cutlass.Uint32(15))
    h = h * cutlass.Uint32(0x846CA68B)
    h = h ^ (h >> cutlass.Uint32(16))
    return h


@dsl_user_op
def sqrt_rn_f32(x, *, loc=None, ip=None):
    """IEEE round-to-nearest-even FP32 square root ``sqrt.rn.f32``."""
    return _arch.inline_ptx(
        "sqrt.rn.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Float32],
        read_only_args=[cutlass.Float32(x)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ex2_noftz_f32(x, *, loc=None, ip=None):
    """Non-FTZ base-2 exponential approximation ``ex2.approx.f32``."""
    return _arch.inline_ptx(
        "ex2.approx.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Float32],
        read_only_args=[cutlass.Float32(x)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tanh_approx_f32(x, *, loc=None, ip=None):
    """Hardware MUFU hyperbolic tangent approximation ``tanh.approx.f32``."""
    return _arch.inline_ptx(
        "tanh.approx.f32 {$w0}, {$r0};",
        write_only_types=[cutlass.Float32],
        read_only_args=[cutlass.Float32(x)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def min_nan_f32(a, b, *, loc=None, ip=None):
    """NaN-propagating FP32 minimum ``min.NaN.f32``."""
    return _arch.inline_ptx(
        "min.NaN.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Float32],
        read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def max_nan_f32(a, b, *, loc=None, ip=None):
    """NaN-propagating FP32 maximum ``max.NaN.f32``."""
    return _arch.inline_ptx(
        "max.NaN.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Float32],
        read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 3. Warp, Sync & Atomic Primitives
# ---------------------------------------------------------------------------


@dsl_user_op
def shfl_bfly_mask(val, offset, mask=0xFFFFFFFF, mask_and_clamp=31, *, loc=None, ip=None):
    """Butterfly warp shuffle ``shfl.sync.bfly``."""
    return _arch.shuffle_sync_bfly(val, offset, mask=mask, mask_and_clamp=mask_and_clamp, loc=loc, ip=ip)


@dsl_user_op
def shfl_up_mask(val, offset, mask=0xFFFFFFFF, mask_and_clamp=0, *, loc=None, ip=None):
    """Upward warp shuffle ``shfl.sync.up``."""
    return _arch.shuffle_sync_up(val, offset, mask=mask, mask_and_clamp=mask_and_clamp, loc=loc, ip=ip)


@dsl_user_op
def match_any_sync(mask, val, *, loc=None, ip=None):
    """Warp lane match ``match.any.sync`` returning matching-lane bitmask ``Uint32``."""
    return _arch.match_sync(mask, val, kind="any", loc=loc, ip=ip)


@dsl_user_op
def lanemask_lt(*, loc=None, ip=None):
    """Return ``%lanemask_lt`` (bitmask of lanes strictly below current lane) as ``Uint32``."""
    return _arch.lanemask_lt(loc=loc, ip=ip)


@dsl_user_op
def bar_sync_id(barrier_id, num_threads, *, loc=None, ip=None):
    """Dynamic named CTA barrier ``bar.sync {$r0}, {$r1};``."""
    _arch.inline_ptx(
        "bar.sync {$r0}, {$r1};",
        read_only_args=[cutlass.Int32(barrier_id), cutlass.Int32(num_threads)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_shared_add_u64(smem_ptr, val, *, loc=None, ip=None):
    """64-bit shared-memory atomic add ``atom.shared.add.u64`` returning old ``Uint64``."""
    s_u32 = _smem_ptr_u32(smem_ptr, loc=loc, ip=ip)
    return _arch.inline_ptx(
        "atom.shared.add.u64 {$w0}, [{$r0}], {$r1};",
        write_only_types=[cutlass.Uint64],
        read_only_args=[s_u32, cutlass.Uint64(val)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atomic_add_acq_rel_gpu_u32(ptr, val, *, loc=None, ip=None):
    """GPU-scope acquire-release global atomic add ``atom.acq_rel.gpu.global.add.u32``."""
    return _arch.inline_ptx(
        "atom.acq_rel.gpu.global.add.u32 {$w0}, [{$r0}], {$r1};",
        write_only_types=[cutlass.Uint32],
        read_only_args=[ptr, cutlass.Uint32(val)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire_gpu_u32(ptr, *, loc=None, ip=None):
    """GPU-scope acquire global load ``ld.acquire.gpu.global.u32``."""
    return _arch.inline_ptx(
        "ld.acquire.gpu.global.u32 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Uint32],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cg_f32(ptr, *, loc=None, ip=None):
    """L2-cached (bypass L1) global FP32 load ``ld.global.cg.f32``."""
    return _arch.inline_ptx(
        "ld.global.cg.f32 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Float32],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_f32(ptr, val, *, loc=None, ip=None):
    """L2-cached (bypass L1) global FP32 store ``st.global.cg.f32``."""
    _arch.inline_ptx(
        "st.global.cg.f32 [{$r0}], {$r1};",
        read_only_args=[ptr, cutlass.Float32(val)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cg_u16(ptr, *, loc=None, ip=None):
    """L2-cached (bypass L1) global 16-bit load ``ld.global.cg.u16``."""
    return _arch.inline_ptx(
        "ld.global.cg.u16 {$w0}, [{$r0}];",
        write_only_types=[cutlass.Uint16],
        read_only_args=[ptr],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_u16(ptr, val, *, loc=None, ip=None):
    """L2-cached (bypass L1) global 16-bit store ``st.global.cg.u16``."""
    _arch.inline_ptx(
        "st.global.cg.u16 [{$r0}], {$r1};",
        read_only_args=[ptr, cutlass.Uint16(val)],
        loc=loc,
        ip=ip,
    )
