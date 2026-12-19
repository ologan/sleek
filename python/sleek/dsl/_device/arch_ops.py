# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Audited SM120+ hardware-lowering scaffolding for Sleek's backend emitters.

Every primitive here uses CuTe DSL's official ``cutlass.cute.arch.inline_ptx`` API (never
``cutlass.experimental``, never exposed in the user-facing DSL).  Pure-Python planner rules live
in ``sleek.dsl._core.arch_ops``.
"""
from __future__ import annotations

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
]

_L2_KINDS = ("evict_first", "evict_last", "evict_normal", "evict_unchanged")
_L2_SECONDARY = ("evict_first", "evict_unchanged")


def _match_ptx(bits: int) -> str:
    body = [".reg .pred p;", ".reg .b32 t, m;"]
    for b in range(bits):
        body.append(f"and.b32 t, {{$r0}}, {1 << b};")
        body.append("setp.ne.u32 p, t, 0;")
        body.append("vote.ballot.sync.b32 m, p, 0xffffffff;")
        body.append("@!p not.b32 m, m;")
        body.append("mov.b32 {$w0}, m;" if b == 0 else "and.b32 {$w0}, {$w0}, m;")
    return "{\n" + "\n".join(body) + "\n}"


@dsl_user_op
def l2_policy_frac(kind: str = "evict_first", fraction: float = 1.0, *, loc=None, ip=None):
    assert kind in _L2_KINDS, kind
    assert 0.0 < fraction <= 1.0, fraction
    q = "evict_unchanged" if kind == "evict_normal" else kind
    return _arch.inline_ptx(
        f"createpolicy.fractional.L2::{q}.b64 {{$w0}}, {float(fraction)};",
        write_only_types=[cutlass.Int64],
        loc=loc, ip=ip,
    )


@dsl_user_op
def l2_policy_range(base_ptr, primary_bytes, total_bytes,
                    kind: str = "evict_normal", secondary: str = "evict_first", *, loc=None, ip=None):
    assert kind in _L2_KINDS and secondary in _L2_SECONDARY, (kind, secondary)
    return _arch.inline_ptx(
        f"createpolicy.range.global.L2::{kind}.L2::{secondary}.b64 {{$w0}}, [{{$r0}}], {{$r1}}, {{$r2}};",
        write_only_types=[cutlass.Int64],
        read_only_args=[base_ptr, cutlass.Int32(primary_bytes), cutlass.Int32(total_bytes)],
        loc=loc, ip=ip,
    )


@dsl_user_op
def ld_global_l2(ptr, dtype, policy, *, nc: bool = True, l1_no_alloc: bool = False, loc=None, ip=None):
    qual = (".nc" if nc else "") + (".L1::no_allocate" if l1_no_alloc else "")
    if dtype is cutlass.Float32:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.f32 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[cutlass.Float32],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    if dtype is cutlass.Float64:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.f64 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[cutlass.Float64],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    if dtype.width == 64:
        return _arch.inline_ptx(
            f"ld.global{qual}.L2::cache_hint.b64 {{$w0}}, [{{$r0}}], {{$r1}};",
            write_only_types=[dtype],
            read_only_args=[ptr, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    assert dtype.width == 32, f"ld_global_l2 supports 32/64-bit dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global{qual}.L2::cache_hint.b32 {{$w0}}, [{{$r0}}], {{$r1}};",
        write_only_types=[dtype],
        read_only_args=[ptr, cutlass.Int64(policy)],
        loc=loc, ip=ip,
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
            loc=loc, ip=ip,
        )
    assert dtype.width == 32, f"ld_global_v4_l2 supports 32-bit element dtypes, got {dtype}"
    return _arch.inline_ptx(
        f"ld.global{qual}.L2::cache_hint.v4.b32 {{ {{$w0}}, {{$w1}}, {{$w2}}, {{$w3}} }}, [{{$r0}}], {{$r1}};",
        write_only_types=[dtype, dtype, dtype, dtype],
        read_only_args=[ptr, cutlass.Int64(policy)],
        loc=loc, ip=ip,
    )


@dsl_user_op
def st_global_v4_l2(ptr, v0, v1, v2, v3, policy, *, loc=None, ip=None):
    """128-bit vectorized global store with explicit L2 cache-policy descriptor."""
    cls = v0.__class__
    if cls is cutlass.Float32:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} }, {$r5};",
            read_only_args=[ptr, v0, v1, v2, v3, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    else:
        assert cls.width == 32, f"st_global_v4_l2 supports 32-bit element dtypes, got {cls}"
        _arch.inline_ptx(
            "st.global.L2::cache_hint.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} }, {$r5};",
            read_only_args=[ptr, v0, v1, v2, v3, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )


@dsl_user_op
def prefetch_global_l2(ptr, *, loc=None, ip=None):
    """Prefetch cache line at ``ptr`` into L2 ahead of streaming/tile consumer."""
    _arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[ptr], loc=loc, ip=ip)


@dsl_user_op
def warp_redux_int(val, op: str = "add", *, loc=None, ip=None):
    """Audited SM120 hardware ``redux.sync`` warp reduction for ``Int32`` / ``Uint32`` (``add``, ``min``, ``max``)."""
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
            loc=loc, ip=ip,
        )
    elif cls is cutlass.Float64:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.f64 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    elif cls.width == 64:
        _arch.inline_ptx(
            "st.global.L2::cache_hint.b64 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )
    else:
        assert cls.width == 32, f"st_global_l2 supports 32/64-bit dtypes, got {cls}"
        _arch.inline_ptx(
            "st.global.L2::cache_hint.b32 [{$r0}], {$r1}, {$r2};",
            read_only_args=[ptr, val, cutlass.Int64(policy)],
            loc=loc, ip=ip,
        )


@dsl_user_op
def ptr_to_i64(ptr, *, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm as _llvm
    lp = ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(ptr, "to_llvm_ptr") else ptr.llvm_ptr
    return cutlass.Int64(_llvm.ptrtoint(cutlass.Int64.mlir_type, lp, loc=loc, ip=ip))


@dsl_user_op
def cp_async_bulk_g2s(smem_ptr, gmem_ptr, nbytes, mbar_ptr, *, loc=None, ip=None):
    """SM120 1-D bulk TMA global->shared copy completing on ``mbar_ptr`` transaction count."""
    from cutlass._mlir.dialects import llvm as _llvm
    sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
    mp = mbar_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(mbar_ptr, "to_llvm_ptr") else mbar_ptr.llvm_ptr
    s_u32 = cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))
    m_u32 = cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, mp, loc=loc, ip=ip))
    _arch.inline_ptx(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[s_u32, gmem_ptr, cutlass.Int32(nbytes), m_u32],
        loc=loc, ip=ip,
    )


@dsl_user_op
def cp_async_bulk_s2g(gmem_ptr, smem_ptr, nbytes, *, loc=None, ip=None):
    """SM120 1-D bulk TMA shared->global store committed into the active bulk group."""
    from cutlass._mlir.dialects import llvm as _llvm
    sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
    s_u32 = cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))
    _arch.inline_ptx(
        "cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
        read_only_args=[gmem_ptr, s_u32, cutlass.Int32(nbytes)],
        loc=loc, ip=ip,
    )


@dsl_user_op
def warp_match_bits(label, bits: int = 8, *, loc=None, ip=None):
    return _arch.inline_ptx(
        _match_ptx(bits),
        write_only_types=[cutlass.Int32],
        read_only_args=[cutlass.Int32(label)],
        loc=loc, ip=ip,
    )
