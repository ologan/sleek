# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL factory for SM10x datacenter 1-CTA ``tcgen05`` FP8 (E4M3) Attention Forward.

Driven by the Peled-POR schedule specification in ``sleek.dsl._core.ws.tcgen05_attn_fp8``:
  - 6-warp (192-thread) warp-specialized ``cta_group=1`` ``tcgen05.MmaF8F6F4Op`` pipeline
    (``BM=128``, ``BS=128``, ``D in {64, 128}``, configurable ``kv_stages in 2..8``).
  - ``tP`` (32 TMEM cols of packed E4M3) aliases upper 32 cols of ``tS`` via ``OperandSource.TMEM``.
  - ``TmemAllocator(..., arch=target.rstrip("af"))`` supporting ``sm_100a``/``sm_100f``/``sm_103f``/
    ``sm_107f``/``sm_107a`` with ``0 B`` stack spills and ``sleek_ptx.fence_lint == "pass"``.
  - Supports 4-D and 3-D layouts, GQA/MQA/MHA, causal/bidirectional, all four ``v_scale``
    granularities, optional ``bf16_diagonal_band=True``, and ``allow_racy=True`` negative control.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext`` resolves
lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level third-party imports.
"""

import hashlib
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from .._core.base import TARGETS, EmitError, Where
from .._core.softmax_order import FP8_P_BIAS_LOG2, LN2_F32, LOG2_E_F32
from .._core.ws.tcgen05_attn_fp8 import build_tcgen05_attn_fp8_spec

__all__ = [
    "fp8_attn_tcgen05_aot_ptx",
    "fp8_attn_tcgen05_export_name",
    "make_fp8_attn_tcgen05_kernel",
]

_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")
_THIS_MOD = "sleek.dsl._device._fp8_attn_sm10x_cute"
_THIS_FILE = Path(__file__).resolve()

_OPS_CACHE = None
_CTL_PTX_LOCK = threading.Lock()
_CTL_PTX_MEMO: dict[tuple[Any, ...], str] = {}


_VGRAN_SHORT = {
    "per_channel": "ch",
    "per_head": "hd",
    "per_tensor": "tn",
    "per_block": "bk",
}


def fp8_attn_tcgen05_export_name(
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    bd = int(head_dim)
    stages = int(kv_stages)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_tcgen05_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if stages < 2 or stages > 8:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} must be in 2..8",
            Where.here(),
            "choose kv_stages in 2..8 fitting target SMEM",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "c" if causal else "f"
    tag_b = "4" if batched else "3"
    tag_v = _VGRAN_SHORT[v_scale_granularity]
    tag_d = "_dg" if use_diag else ""
    tag_r = "_rc" if allow_racy else ""
    return f"slk_fa8_{tag_c}{tag_b}_d{bd}_s{stages}_{tag_v}{tag_d}{tag_r}"


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell SM10x primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as _arch
    from cutlass import dsl_user_op

    class _NS:
        pass

    ns = _NS()

    @dsl_user_op
    def tmem_fence_after_sync(*, loc=None, ip=None):
        _arch.inline_ptx("tcgen05.fence::after_thread_sync;", loc=loc, ip=ip)

    @dsl_user_op
    def tmem_fence_before_sync(*, loc=None, ip=None):
        _arch.inline_ptx("tcgen05.fence::before_thread_sync;", loc=loc, ip=ip)

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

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
    def ld_g_v2_b32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.v2.b32 { {$w0}, {$w1} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint64(addr)],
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
    def st_s_v2_b32(sptr_u32, v0, v1, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v2.b32 [{$r0}], { {$r1}, {$r2} };",
            read_only_args=[cutlass.Uint32(sptr_u32), cutlass.Uint32(v0), cutlass.Uint32(v1)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_u16(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.u16 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint16],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_b32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.b32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Uint32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cvt_bf16_u16_to_f32(h, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "cvt.f32.bf16 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint16(h)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def unpack_bf16x2(u, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .b32 t0, t1; shl.b32 t0, {$r0}, 16; and.b32 t1, {$r0}, 0xffff0000; mov.b32 {$w0}, t0; mov.b32 {$w1}, t1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(u)],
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

    ns.tmem_fence_after_sync = tmem_fence_after_sync
    ns.tmem_fence_before_sync = tmem_fence_before_sync
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_v2_b32 = ld_g_v2_b32
    ns.st_g_b32 = st_g_b32
    ns.st_g_f32 = st_g_f32
    ns.st_s_v2_b32 = st_s_v2_b32
    ns.ld_s_u16 = ld_s_u16
    ns.ld_s_b32 = ld_s_b32
    ns.cvt_bf16_u16_to_f32 = cvt_bf16_u16_to_f32
    ns.unpack_bf16x2 = unpack_bf16x2
    ns.pack_bf16x2 = pack_bf16x2
    ns.pack_e4m3x4 = pack_e4m3x4
    ns.ex2_ftz_f32 = ex2_ftz_f32
    ns.lg2_ftz_f32 = lg2_ftz_f32
    ns.max_f32 = max_f32
    ns.fma_rn_f32 = fma_rn_f32
    ns.div_rn_f32 = div_rn_f32
    _OPS_CACHE = ns
    return ns


def make_fp8_attn_tcgen05_kernel(
    *,
    target: str = "sm_100f",
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
):
    """Build Peled-POR-driven CuTe DSL SM10x 1-CTA ``tcgen05`` FP8 attention forward kernel."""
    bd = int(head_dim)
    stages = int(kv_stages)
    tgt_str = str(target).strip().lower()
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_tcgen05_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if stages < 2 or stages > 8:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} must be in 2..8",
            Where.here(),
            "choose kv_stages in 2..8 fitting target SMEM",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"fp8_attn_tcgen05_ptx requires sm_100*/sm_103*/sm_107*, got {target!r}",
            Where.here(),
            "target sm_100a/f, sm_103a/f, or sm_107a/f",
        )

    is_causal = bool(causal)
    is_batched = bool(batched)
    v_gran = str(v_scale_granularity)
    use_diag = bool(bf16_diagonal_band and is_causal)
    two_o_buf = (v_gran == "per_block") or use_diag
    is_racy = bool(allow_racy)

    # Validate SMEM budget & derive TMEM/barrier layout from Peled-POR Tcgen05Spec
    spec = build_tcgen05_attn_fp8_spec(
        head_dim=bd,
        block_kv=128,
        cta_group=1,
        kv_stages=stages,
        target=tgt_str,
        bf16_diagonal_band=use_diag,
        two_o_buf=two_o_buf,
    )
    tgt_obj = TARGETS.get(tgt_str)
    smem_cap = max(tgt_obj.smem_capacity, tgt_obj.max_cluster_smem_cap) if tgt_obj is not None else 232448
    if spec.smem_bytes > smem_cap:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} requires {spec.smem_bytes} B SMEM > {smem_cap} B on {tgt_str}",
            Where.here(),
            "reduce kv_stages or target a higher-SMEM architecture (e.g. sm_107f)",
        )

    rmap = {r.name: r for r in spec.tmem_residents}
    s_col = int(rmap["tS"].col_start)
    p_col = int(rmap["tP"].col_start)
    o_col = int(rmap["tO"].col_start)
    o_acc_col = int(rmap["tO_acc"].col_start) if two_o_buf else o_col
    tmem_cols = int(spec.tmem_cols)
    tmem_bar_id = int(spec.named_barriers[0].barrier_id)
    tmem_bar_thr = int(spec.named_barriers[0].threads)
    diag_bar_id = int(spec.named_barriers[1].barrier_id) if use_diag else 3
    diag_bar_thr = int(spec.named_barriers[1].threads) if use_diag else 128
    arch_base = tgt_str.rstrip("af")
    o_chunks = bd // 32
    neg_inf = float("-inf")

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as bh
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.memory import SmemAllocator, TmemAllocator

    op = _ops()

    @cute.kernel
    def _fp8_attn_tcgen05_kernel(
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        tma_q: cute.CopyAtom,
        mQ_tma: cute.Tensor,
        tma_k: cute.CopyAtom,
        mK_tma: cute.Tensor,
        tma_v: cute.CopyAtom,
        mV_tma: cute.Tensor,
        lay_q: cute.ComposedLayout,
        lay_k: cute.ComposedLayout,
        lay_v: cute.ComposedLayout,
        tx_q: cutlass.Constexpr,
        tx_k: cutlass.Constexpr,
        tx_v: cutlass.Constexpr,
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
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        hkv = hq // gqa_group
        bh_q = b * Hq + hq
        bh_kv = b * Hkv + hkv
        q_start = q_tile << cutlass.Int32(7)
        q_start_pos = q_start + q_offset

        n_kv_blk = (TKV + cutlass.Int32(127)) >> cutlass.Int32(7)
        n_it = n_kv_blk
        if cutlass.const_expr(is_causal):
            t_last = (T if T > cutlass.Int32(1) else cutlass.Int32(1)) - cutlass.Int32(1)
            q_end = q_start + cutlass.Int32(127)
            if q_end > t_last:
                q_end = t_last
            max_qpos = q_end + q_offset
            if (max_qpos < cutlass.Int32(0)) or (TKV == cutlass.Int32(0)):
                n_it = cutlass.Int32(0)
            else:
                lim = (max_qpos + cutlass.Int32(128)) >> cutlass.Int32(7)
                n_it = n_kv_blk if n_kv_blk < lim else lim

        @cute.struct
        class SharedStorage:
            q_bars: cute.struct.MemRange[cutlass.Int64, 2]
            k_bars: cute.struct.MemRange[cutlass.Int64, stages * 2]
            v_bars: cute.struct.MemRange[cutlass.Int64, stages * 2]
            s_bars: cute.struct.MemRange[cutlass.Int64, 2]
            p_bars: cute.struct.MemRange[cutlass.Int64, 2]
            o_bars: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_buf: cutlass.Int32

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ = smem.allocate_tensor(cutlass.Float8E4M3FN, lay_q.outer, 128, swizzle=lay_q.inner)
        sK = smem.allocate_tensor(cutlass.Float8E4M3FN, lay_k.outer, 128, swizzle=lay_k.inner)
        sV = smem.allocate_tensor(cutlass.Float8E4M3FN, lay_v.outer, 128, swizzle=lay_v.inner)
        if cutlass.const_expr(use_diag):
            sPdiag = smem.allocate_tensor(cutlass.Uint16, cute.make_layout((128, 128), stride=(128, 1)), 128)
            sVdiag = smem.allocate_tensor(cutlass.Uint16, cute.make_layout((16, 32), stride=(32, 1)), 128)

        cta_lay = cute.make_layout((1, 1, 1, 1))
        q_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.q_bars.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_q,
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )
        k_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.k_bars.data_ptr(),
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_k,
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )
        v_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.v_bars.data_ptr(),
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_v,
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )
        s_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.s_bars.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )
        p_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.p_bars.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )
        o_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.o_bars.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cta_lay,
            defer_sync=True,
        )

        if cutlass.const_expr(not is_racy):
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem_bar = pipeline.NamedBarrier(barrier_id=tmem_bar_id, num_threads=tmem_bar_thr)
        tmem = TmemAllocator(
            storage.tmem_buf,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=4,
            arch=arch_base,
        )
        tmem.allocate(tmem_cols)
        tmem.relinquish_alloc_permit()
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)

        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)
        tStS = cute.make_tensor(tmem_ptr + s_col, mma_qk.make_fragment_C(mma_qk.partition_shape_C((128, 128))).layout)
        tPtP = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + p_col, dtype=cutlass.Float8E4M3FN),
            mma_pv.make_fragment_A(mma_pv.partition_shape_A((128, 128))).layout,
        )
        tOtO = cute.make_tensor(tmem_ptr + o_col, mma_pv.make_fragment_C(mma_pv.partition_shape_C((128, bd))).layout)
        tOacc = cute.make_tensor(tmem_ptr + o_acc_col, mma_pv.make_fragment_C(mma_pv.partition_shape_C((128, bd))).layout)

        # ---- Role 2: 3-D TMA Producer (Warp 5) ----
        if warp_idx == cutlass.Int32(5):
            if n_it > cutlass.Int32(0):
                gQ = cute.local_tile(mQ_tma, (128, bd), (None, None, None))
                gK = cute.local_tile(mK_tma, (128, bd), (None, None, None))
                gV = cute.local_tile(mV_tma, (bd, 128), (None, None, None))
                tQs, tQg = cpasync.tma_partition(
                    tma_q,
                    cutlass.Int32(0),
                    cute.make_layout(1),
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(thr_qk.partition_A(gQ), 0, 3),
                )
                tKs, tKg = cpasync.tma_partition(
                    tma_k,
                    cutlass.Int32(0),
                    cute.make_layout(1),
                    cute.group_modes(sK, 0, 3),
                    cute.group_modes(thr_qk.partition_B(gK), 0, 3),
                )
                tVs, tVg = cpasync.tma_partition(
                    tma_v,
                    cutlass.Int32(0),
                    cute.make_layout(1),
                    cute.group_modes(sV, 0, 3),
                    cute.group_modes(thr_pv.partition_B(gV), 0, 3),
                )
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, stages)
                v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, stages)

                q_head_idx = bh_q if cutlass.const_expr(is_batched) else hq
                kv_head_idx = bh_kv if cutlass.const_expr(is_batched) else hkv

                q_pipe.producer_acquire(q_prod)
                cute.copy(
                    tma_q,
                    tQg[(None, q_tile, 0, q_head_idx)],
                    tQs[(None, q_prod.index)],
                    tma_bar_ptr=q_pipe.producer_get_barrier(q_prod),
                )
                q_pipe.producer_commit(q_prod)
                q_prod.advance()

                for step in range(n_it):
                    k_pipe.producer_acquire(k_prod)
                    cute.copy(
                        tma_k,
                        tKg[(None, step, 0, kv_head_idx)],
                        tKs[(None, k_prod.index)],
                        tma_bar_ptr=k_pipe.producer_get_barrier(k_prod),
                    )
                    k_pipe.producer_commit(k_prod)
                    k_prod.advance()

                    v_pipe.producer_acquire(v_prod)
                    cute.copy(
                        tma_v,
                        tVg[(None, 0, step, kv_head_idx)],
                        tVs[(None, v_prod.index)],
                        tma_bar_ptr=v_pipe.producer_get_barrier(v_prod),
                    )
                    v_pipe.producer_commit(v_prod)
                    v_prod.advance()

                # Drain final UMMA commits before CTA exit barrier & TMEM dealloc
                q_pipe.producer_tail(q_prod)
                k_pipe.producer_tail(k_prod)
                v_pipe.producer_tail(v_prod)

        # ---- Role 1: tcgen05.mma QK (SS) & PV (TS) Issuer (Warp 4) ----
        elif warp_idx == cutlass.Int32(4):
            if n_it > cutlass.Int32(0):
                tSrQ = thr_qk.make_fragment_A(sQ)
                tSrK = thr_qk.make_fragment_B(sK)
                tOrV = thr_pv.make_fragment_B(sV)

                q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, stages)
                v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, stages)
                s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                o_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)

                q_pipe.consumer_wait(q_cons)
                for step in range(n_it):
                    k_pipe.consumer_wait(k_cons)
                    s_pipe.producer_acquire(s_prod)
                    op.tmem_fence_after_sync()

                    mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
                        cute.gemm(mma_qk, tStS, tSrQ[None, None, kb, q_cons.index], tSrK[None, None, kb, k_cons.index], tStS)
                        mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                    s_pipe.producer_commit(s_prod)
                    s_prod.advance()
                    k_pipe.consumer_release(k_cons)
                    k_cons.advance()

                    v_pipe.consumer_wait(v_cons)
                    p_pipe.consumer_wait(p_cons)
                    o_pipe.producer_acquire(o_prod)
                    op.tmem_fence_after_sync()

                    skip_pv = cutlass.Boolean(False)
                    if cutlass.const_expr(use_diag):
                        skip_pv = ((step << cutlass.Int32(7)) + cutlass.Int32(128)) > q_start_pos

                    if not skip_pv:
                        if cutlass.const_expr(two_o_buf):
                            mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                            for kb in cutlass.range_constexpr(4):
                                cute.gemm(mma_pv, tOtO, tPtP[None, None, kb], tOrV[None, None, kb, v_cons.index], tOtO)
                                mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        else:
                            if step == cutlass.Int32(0):
                                mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                            else:
                                mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                            for kb in cutlass.range_constexpr(4):
                                cute.gemm(mma_pv, tOtO, tPtP[None, None, kb], tOrV[None, None, kb, v_cons.index], tOtO)
                                mma_pv.set(tcgen05.Field.ACCUMULATE, True)

                    o_pipe.producer_commit(o_prod)
                    o_prod.advance()
                    p_pipe.consumer_release(p_cons)
                    p_cons.advance()
                    v_pipe.consumer_release(v_cons)
                    v_cons.advance()

                q_pipe.consumer_release(q_cons)
                q_cons.advance()
                s_pipe.producer_tail(s_prod)
                o_pipe.producer_tail(o_prod)

        # ---- Role 0: Softmax + 2^8 E4M3 tP Pack + Online tO Rescale + Epilogue (Warps 0..3) ----
        elif warp_idx < cutlass.Int32(4):
            qi = q_start + tid
            q_pos = qi + q_offset
            q_oob = qi >= T

            if cutlass.const_expr(is_batched):
                row_lin = cutlass.Int64(bh_q) * cutlass.Int64(T) + cutlass.Int64(qi)
            else:
                row_lin = cutlass.Int64(qi) * cutlass.Int64(Hq) + cutlass.Int64(hq)
            o_row_ptr = cutlass.Uint64(o_ptr) + cutlass.Uint64(row_lin) * cutlass.Uint64(bd * 2)
            lse_row_ptr = cutlass.Uint64(lse_ptr) + cutlass.Uint64(row_lin) * cutlass.Uint64(4)

            if n_it == cutlass.Int32(0):
                for p_i in cutlass.range_constexpr(bd // 2):
                    if not q_oob:
                        op.st_g_b32(o_row_ptr + cutlass.Uint64(p_i * 4), cutlass.Uint32(0))
                if (lse_ptr != cutlass.Int64(0)) and (not q_oob):
                    op.st_g_f32(lse_row_ptr, cutlass.Float32(neg_inf))
            else:
                qs_val = cutlass.Float32(1.0)
                if q_scale_ptr != cutlass.Int64(0):
                    qs_idx = cutlass.Uint64(b) * cutlass.Uint64(qs_bs) + cutlass.Uint64(hq) * cutlass.Uint64(qs_hs)
                    qs_val = op.ld_g_f32(cutlass.Uint64(q_scale_ptr) + qs_idx * cutlass.Uint64(4))
                ks_val = cutlass.Float32(1.0)
                if k_scale_ptr != cutlass.Int64(0):
                    ks_idx = cutlass.Uint64(b) * cutlass.Uint64(ks_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(ks_hs)
                    ks_val = op.ld_g_f32(cutlass.Uint64(k_scale_ptr) + ks_idx * cutlass.Uint64(4))
                l2scale = sm_scale * qs_val * ks_val * cutlass.Float32(LOG2_E_F32)

                vsc_head = v_scale_scalar
                vs_row_ptr = cutlass.Uint64(0)
                if v_scale_ptr != cutlass.Int64(0):
                    if cutlass.const_expr(v_gran == "per_channel"):
                        vs_idx = cutlass.Uint64(b) * cutlass.Uint64(vs_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(vs_hs)
                        vs_row_ptr = cutlass.Uint64(v_scale_ptr) + vs_idx * cutlass.Uint64(4)
                    elif cutlass.const_expr(v_gran == "per_head"):
                        vs_idx = cutlass.Uint64(b) * cutlass.Uint64(vs_bs) + cutlass.Uint64(hkv) * cutlass.Uint64(vs_hs)
                        vsc_head = op.ld_g_f32(cutlass.Uint64(v_scale_ptr) + vs_idx * cutlass.Uint64(4))
                    elif cutlass.const_expr(v_gran == "per_tensor"):
                        vsc_head = op.ld_g_f32(cutlass.Uint64(v_scale_ptr))

                # TMEM load/store copy atoms (32x32b x32)
                ld32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
                st32_f32_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
                st32_u32_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x32), cutlass.Uint32)

                tS_2d = tStS[(None, None), 0, 0]
                ld_s_copy = tcgen05.make_tmem_copy(ld32_atom, tS_2d)
                thr_ld_s = ld_s_copy.get_slice(tid)
                tS_ld_part = thr_ld_s.partition_S(tS_2d)
                rS_shape = thr_ld_s.partition_D(cute.make_identity_tensor((128, 128))).shape

                tP_u32_2d = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + p_col, dtype=cutlass.Uint32),
                    cute.make_layout((128, 32), stride=(65536, 1)),
                )
                st_p_copy = tcgen05.make_tmem_copy(st32_u32_atom, tP_u32_2d)
                thr_st_p = st_p_copy.get_slice(tid)
                tP_st_part = thr_st_p.partition_D(tP_u32_2d)
                rP_shape = thr_st_p.partition_S(cute.make_identity_tensor((128, 32))).shape

                # 32-col TMEM O chunk template (each chunk loaded/stored via 1 x32 op)
                tO_chunk_lay = cute.make_layout((128, 32), stride=(65536, 1))
                tO_tmp0 = cute.make_tensor(tmem_ptr + o_col, tO_chunk_lay)
                ld_o_copy = tcgen05.make_tmem_copy(ld32_atom, tO_tmp0)
                st_o_copy = tcgen05.make_tmem_copy(st32_f32_atom, tO_tmp0)
                thr_ld_o = ld_o_copy.get_slice(tid)
                thr_st_o = st_o_copy.get_slice(tid)
                rO_ch_shape = thr_ld_o.partition_D(cute.make_identity_tensor((128, 32))).shape

                s_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                p_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                o_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

                mcur = cutlass.Float32(neg_inf)
                dcur = cutlass.Float32(0.0)
                p_bias = cutlass.Float32(FP8_P_BIAS_LOG2)

                if cutlass.const_expr(use_diag):
                    diag_bar = pipeline.NamedBarrier(barrier_id=diag_bar_id, num_threads=diag_bar_thr)
                    sPdiag_base = op.smem_ptr_u32(sPdiag.iterator)
                    sVdiag_base = op.smem_ptr_u32(sVdiag.iterator)

                for step in range(n_it):
                    k_start = step << cutlass.Int32(7)

                    # 1. Wait for QK scores in tS, load 128 F32 scores, wait::ld, release s_empty
                    s_pipe.consumer_wait(s_cons)
                    op.tmem_fence_after_sync()
                    rS = cute.make_rmem_tensor(rS_shape, cutlass.Float32)
                    cute.copy(ld_s_copy, tS_ld_part, rS)
                    if cutlass.const_expr(not is_racy):
                        cute.arch.fence_view_async_tmem_load()
                    op.tmem_fence_before_sync()
                    s_pipe.consumer_release(s_cons)
                    s_cons.advance()

                    rS_f = cute.make_tensor(rS.iterator, cute.make_layout((128,)))

                    # 2. Scale, causal/bounds mask, block max
                    mblk = cutlass.Float32(neg_inf)
                    for c in cutlass.range_constexpr(128):
                        sc = rS_f[c] * l2scale
                        kj = k_start + cutlass.Int32(c)
                        msk = (kj >= TKV) or q_oob
                        if cutlass.const_expr(is_causal):
                            msk = msk or (kj > q_pos)
                        sc = cutlass.Float32(neg_inf) if msk else sc
                        rS_f[c] = sc
                        mblk = op.max_f32(mblk, sc)

                    # 3. Online max, alpha, 2^8-biased exp2, sum, and E4M3x4 pack
                    mnew = op.max_f32(mcur, mblk)
                    no_a = (mcur == cutlass.Float32(neg_inf)) or (mnew == cutlass.Float32(neg_inf))
                    alpha = cutlass.Float32(0.0) if no_a else op.ex2_ftz_f32(mcur - mnew)
                    dblk = cutlass.Float32(0.0)

                    is_diag_step = cutlass.Boolean(False)
                    if cutlass.const_expr(use_diag):
                        is_diag_step = (k_start + cutlass.Int32(128)) > q_start_pos
                        pdiag_row_u32 = sPdiag_base + cutlass.Uint32(tid << cutlass.Int32(8))

                    rP = cute.make_rmem_tensor(rP_shape, cutlass.Uint32)
                    rP_f = cute.make_tensor(rP.iterator, cute.make_layout((32,)))
                    for j in cutlass.range_constexpr(32):
                        c0 = 4 * j
                        sv0 = rS_f[c0]
                        sv1 = rS_f[c0 + 1]
                        sv2 = rS_f[c0 + 2]
                        sv3 = rS_f[c0 + 3]
                        p0 = cutlass.Float32(0.0) if (sv0 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv0 - mnew) + p_bias)
                        p1 = cutlass.Float32(0.0) if (sv1 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv1 - mnew) + p_bias)
                        p2 = cutlass.Float32(0.0) if (sv2 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv2 - mnew) + p_bias)
                        p3 = cutlass.Float32(0.0) if (sv3 == cutlass.Float32(neg_inf)) else op.ex2_ftz_f32((sv3 - mnew) + p_bias)
                        dblk = dblk + p0 + p1 + p2 + p3
                        rP_f[j] = op.pack_e4m3x4(p0, p1, p2, p3)
                        if cutlass.const_expr(use_diag):
                            if is_diag_step:
                                bf0 = op.pack_bf16x2(p0, p1)
                                bf1 = op.pack_bf16x2(p2, p3)
                                op.st_s_v2_b32(pdiag_row_u32 + cutlass.Uint32(j * 8), bf0, bf1)

                    dcur = op.fma_rn_f32(dcur, alpha, dblk)
                    mcur = mnew

                    # 4. Acquire p_empty, store packed E4M3 tP (32 cols), wait::st
                    p_pipe.producer_acquire(p_prod)
                    op.tmem_fence_after_sync()
                    cute.copy(st_p_copy, rP, tP_st_part)
                    if cutlass.const_expr(not is_racy):
                        cute.arch.fence_view_async_tmem_store()
                    op.tmem_fence_before_sync()

                    # 5. Online tO rescale / per-tile merge and p_full commit
                    if cutlass.const_expr(not two_o_buf):
                        if step > cutlass.Int32(0):
                            o_pipe.consumer_wait(o_cons)
                            op.tmem_fence_after_sync()
                            rO_ch = cute.make_rmem_tensor(rO_ch_shape, cutlass.Float32)
                            rO_ch_f = cute.make_tensor(rO_ch.iterator, cute.make_layout((32,)))
                            for ch in cutlass.range_constexpr(o_chunks):
                                tO_c = cute.make_tensor(tmem_ptr + (o_col + ch * 32), tO_chunk_lay)
                                cute.copy(ld_o_copy, thr_ld_o.partition_S(tO_c), rO_ch)
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_load()
                                for i in cutlass.range_constexpr(32):
                                    rO_ch_f[i] = rO_ch_f[i] * alpha
                                cute.copy(st_o_copy, rO_ch, thr_st_o.partition_D(tO_c))
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_store()
                            op.tmem_fence_before_sync()
                            o_pipe.consumer_release(o_cons)
                            o_cons.advance()
                        p_pipe.producer_commit(p_prod)
                        p_prod.advance()
                    else:
                        p_pipe.producer_commit(p_prod)
                        p_prod.advance()
                        o_pipe.consumer_wait(o_cons)
                        op.tmem_fence_after_sync()

                        if cutlass.const_expr(use_diag) and is_diag_step:
                            # BF16 diagonal tile: P_bf16 @ V_bf16 directly into tOacc (zero v_fp8/v_scale touch!)
                            rO_ch = cute.make_rmem_tensor(rO_ch_shape, cutlass.Float32)
                            rO_ch_f = cute.make_tensor(rO_ch.iterator, cute.make_layout((32,)))
                            rsub = tid >> cutlass.Int32(3)
                            c4 = (tid & cutlass.Int32(7)) << cutlass.Int32(2)
                            vdiag_wr = sVdiag_base + cutlass.Uint32(tid << cutlass.Int32(3))
                            for ch in cutlass.range_constexpr(o_chunks):
                                col_off = ch * 32
                                tO_acc_c = cute.make_tensor(tmem_ptr + (o_acc_col + col_off), tO_chunk_lay)
                                cute.copy(ld_o_copy, thr_ld_o.partition_S(tO_acc_c), rO_ch)
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_load()
                                for i in cutlass.range_constexpr(32):
                                    ov = cutlass.Float32(0.0) if (step == cutlass.Int32(0)) else rO_ch_f[i]
                                    rO_ch_f[i] = ov * alpha

                                for kgrp_i in range(8):
                                    kgrp = kgrp_i << cutlass.Int32(4)
                                    kr = k_start + kgrp + rsub
                                    bf0 = cutlass.Uint32(0)
                                    bf1 = cutlass.Uint32(0)
                                    if kr < TKV:
                                        if cutlass.const_expr(is_batched):
                                            v_el = (
                                                (cutlass.Uint64(bh_kv) * cutlass.Uint64(TKV) + cutlass.Uint64(kr))
                                                * cutlass.Uint64(bd)
                                                + cutlass.Uint64(c4 + cutlass.Int32(col_off))
                                            )
                                        else:
                                            v_el = (
                                                (cutlass.Uint64(kr) * cutlass.Uint64(Hkv) + cutlass.Uint64(hkv))
                                                * cutlass.Uint64(bd)
                                                + cutlass.Uint64(c4 + cutlass.Int32(col_off))
                                            )
                                        bf0, bf1 = op.ld_g_v2_b32(cutlass.Uint64(v_bf16_ptr) + v_el * cutlass.Uint64(2))
                                    op.st_s_v2_b32(vdiag_wr, bf0, bf1)
                                    diag_bar.arrive_and_wait()

                                    for kk in range(16):
                                        p_u16 = op.ld_s_u16(pdiag_row_u32 + cutlass.Uint32((kgrp + kk) << cutlass.Int32(1)))
                                        pv = op.cvt_bf16_u16_to_f32(p_u16)
                                        v_row_u32 = sVdiag_base + cutlass.Uint32(kk << cutlass.Int32(6))
                                        for pi in cutlass.range_constexpr(16):
                                            v_pk = op.ld_s_b32(v_row_u32 + cutlass.Uint32(pi * 4))
                                            v0, v1 = op.unpack_bf16x2(v_pk)
                                            rO_ch_f[2 * pi] = op.fma_rn_f32(pv, v0, rO_ch_f[2 * pi])
                                            rO_ch_f[2 * pi + 1] = op.fma_rn_f32(pv, v1, rO_ch_f[2 * pi + 1])
                                    diag_bar.arrive_and_wait()

                                cute.copy(st_o_copy, rO_ch, thr_st_o.partition_D(tO_acc_c))
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_store()
                        else:
                            vsc_blk = vsc_head
                            if cutlass.const_expr(v_gran == "per_block"):
                                vsc_blk = v_scale_scalar
                                if v_scale_ptr != cutlass.Int64(0):
                                    vb_idx = (
                                        cutlass.Uint64(b) * cutlass.Uint64(vs_bs)
                                        + cutlass.Uint64(hkv) * cutlass.Uint64(vs_hs)
                                        + cutlass.Uint64(step)
                                    )
                                    vsc_blk = op.ld_g_f32(cutlass.Uint64(v_scale_ptr) + vb_idx * cutlass.Uint64(4))

                            rT_ch = cute.make_rmem_tensor(rO_ch_shape, cutlass.Float32)
                            rO_ch = cute.make_rmem_tensor(rO_ch_shape, cutlass.Float32)
                            rT_ch_f = cute.make_tensor(rT_ch.iterator, cute.make_layout((32,)))
                            rO_ch_f = cute.make_tensor(rO_ch.iterator, cute.make_layout((32,)))
                            for ch in cutlass.range_constexpr(o_chunks):
                                col_off = ch * 32
                                tO_t_c = cute.make_tensor(tmem_ptr + (o_col + col_off), tO_chunk_lay)
                                tO_a_c = cute.make_tensor(tmem_ptr + (o_acc_col + col_off), tO_chunk_lay)
                                cute.copy(ld_o_copy, thr_ld_o.partition_S(tO_t_c), rT_ch)
                                cute.copy(ld_o_copy, thr_ld_o.partition_S(tO_a_c), rO_ch)
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_load()
                                for i in cutlass.range_constexpr(32):
                                    ov = cutlass.Float32(0.0) if (step == cutlass.Int32(0)) else rO_ch_f[i]
                                    ov = ov * alpha
                                    if cutlass.const_expr(v_gran == "per_channel"):
                                        vsc_i = v_scale_scalar
                                        if vs_row_ptr != cutlass.Uint64(0):
                                            vsc_i = op.ld_g_f32(vs_row_ptr + cutlass.Uint64((col_off + i) * 4))
                                        rO_ch_f[i] = op.fma_rn_f32(rT_ch_f[i], vsc_i, ov)
                                    else:
                                        rO_ch_f[i] = op.fma_rn_f32(rT_ch_f[i], vsc_blk, ov)
                                cute.copy(st_o_copy, rO_ch, thr_st_o.partition_D(tO_a_c))
                                if cutlass.const_expr(not is_racy):
                                    cute.arch.fence_view_async_tmem_store()

                        op.tmem_fence_before_sync()
                        o_pipe.consumer_release(o_cons)
                        o_cons.advance()

                # Final epilogue
                if cutlass.const_expr(not two_o_buf):
                    o_pipe.consumer_wait(o_cons)
                    op.tmem_fence_after_sync()

                d_pos = dcur > cutlass.Float32(0.0)
                safe_d = dcur if d_pos else cutlass.Float32(1.0)
                invd = op.div_rn_f32(cutlass.Float32(1.0), safe_d) if d_pos else cutlass.Float32(0.0)
                if cutlass.const_expr((not two_o_buf) and (v_gran in ("per_head", "per_tensor"))):
                    invd = invd * vsc_head

                o_src_col = o_acc_col if two_o_buf else o_col
                rO_epi = cute.make_rmem_tensor(rO_ch_shape, cutlass.Float32)
                rO_epi_f = cute.make_tensor(rO_epi.iterator, cute.make_layout((32,)))
                for ch in cutlass.range_constexpr(o_chunks):
                    col_off = ch * 32
                    tO_src = cute.make_tensor(tmem_ptr + (o_src_col + col_off), tO_chunk_lay)
                    cute.copy(ld_o_copy, thr_ld_o.partition_S(tO_src), rO_epi)
                    if cutlass.const_expr(not is_racy):
                        cute.arch.fence_view_async_tmem_load()
                    for pi in cutlass.range_constexpr(16):
                        d0 = 2 * pi
                        d1 = d0 + 1
                        if cutlass.const_expr((not two_o_buf) and (v_gran == "per_channel")):
                            vs0 = v_scale_scalar
                            vs1 = v_scale_scalar
                            if vs_row_ptr != cutlass.Uint64(0):
                                vs0 = op.ld_g_f32(vs_row_ptr + cutlass.Uint64((col_off + d0) * 4))
                                vs1 = op.ld_g_f32(vs_row_ptr + cutlass.Uint64((col_off + d1) * 4))
                            y0 = rO_epi_f[d0] * (invd * vs0)
                            y1 = rO_epi_f[d1] * (invd * vs1)
                        else:
                            y0 = rO_epi_f[d0] * invd
                            y1 = rO_epi_f[d1] * invd
                        pk = op.pack_bf16x2(y0, y1)
                        if not q_oob:
                            op.st_g_b32(o_row_ptr + cutlass.Uint64((col_off + d0) * 2), pk)

                if cutlass.const_expr(not two_o_buf):
                    op.tmem_fence_before_sync()
                    o_pipe.consumer_release(o_cons)
                    o_cons.advance()

                if (lse_ptr != cutlass.Int64(0)) and (not q_oob):
                    lse_val = (
                        ((mcur + op.lg2_ftz_f32(safe_d)) - p_bias) * cutlass.Float32(LN2_F32)
                        if d_pos
                        else cutlass.Float32(neg_inf)
                    )
                    op.st_g_f32(lse_row_ptr, lse_val)

                p_pipe.producer_tail(p_prod)

        cute.arch.barrier()
        tmem.free(tmem_ptr)

    @cute.jit
    def go(
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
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
        mma_qk = cute.make_tiled_mma(
            tcgen05.MmaF8F6F4Op(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cutlass.Float32,
                (128, 128, 32),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        )
        mma_pv = cute.make_tiled_mma(
            tcgen05.MmaF8F6F4Op(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                cutlass.Float32,
                (128, bd, 32),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        lay_q = bh.make_smem_layout_a(mma_qk, (128, 128, bd), cutlass.Float8E4M3FN, 1)
        lay_k = bh.make_smem_layout_b(mma_qk, (128, 128, bd), cutlass.Float8E4M3FN, stages)
        lay_v = bh.make_smem_layout_b(mma_pv, (128, bd, 128), cutlass.Float8E4M3FN, stages)
        lay_q1 = cute.slice_(lay_q, (None, None, None, 0))
        lay_k1 = cute.slice_(lay_k, (None, None, None, 0))
        lay_v1 = cute.slice_(lay_v, (None, None, None, 0))
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_q, mQ_tma = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mQ, lay_q1, (128, 128, bd), mma_qk, (1, 1, 1, 1))
        tma_k, mK_tma = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mK, lay_k1, (128, 128, bd), mma_qk, (1, 1, 1, 1))
        tma_v, mV_tma = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mV, lay_v1, (128, bd, 128), mma_pv, (1, 1, 1, 1))
        tx_q = cute.size_in_bytes(cutlass.Float8E4M3FN, lay_q1)
        tx_k = cute.size_in_bytes(cutlass.Float8E4M3FN, lay_k1)
        tx_v = cute.size_in_bytes(cutlass.Float8E4M3FN, lay_v1)

        _fp8_attn_tcgen05_kernel(
            mma_qk,
            mma_pv,
            tma_q,
            mQ_tma,
            tma_k,
            mK_tma,
            tma_v,
            mV_tma,
            lay_q,
            lay_k,
            lay_v,
            tx_q,
            tx_k,
            tx_v,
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
        ).launch(
            grid=(n_q_tiles, Hq, B),
            block=(192, 1, 1),
            stream=stream,
        )

    sT = cute.sym_int()
    sTKV = cute.sym_int()
    sLq = cute.sym_int()
    sLkv = cute.sym_int()
    sSq = cute.sym_int(divisibility=16)
    sSk = cute.sym_int(divisibility=16)
    sSLq = cute.sym_int(divisibility=16)
    sSLk = cute.sym_int(divisibility=16)
    fQ = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (sT, bd, sLq), stride=(sSq, 1, sSLq), assumed_align=16)
    fK = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (sTKV, bd, sLkv), stride=(sSk, 1, sSLk), assumed_align=16)
    fV = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (bd, sTKV, sLkv), stride=(1, sSk, sSLk), assumed_align=16)
    fake_args = (
        fQ,
        fK,
        fV,
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(128),
        cutlass.Int32(128),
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
    return go, fake_args


def fp8_attn_tcgen05_aot_artifact(
    target: str = "sm_100f",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
):
    """Compile (or fetch cached) Layer-2 CuTe ``AotArtifact`` for SM10x ``tcgen05`` FP8 attention."""
    from ..._aot import compile_cute_factory_aot

    eff_target = str(target or "sm_100f").strip().lower()
    use_diag = bool(bf16_diagonal_band and causal)
    export_name = fp8_attn_tcgen05_export_name(
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        kv_stages=kv_stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=False,
    )
    return compile_cute_factory_aot(
        _THIS_MOD,
        "make_fp8_attn_tcgen05_kernel",
        factory_kwargs={
            "target": eff_target,
            "head_dim": int(head_dim),
            "causal": bool(causal),
            "batched": bool(batched),
            "kv_stages": int(kv_stages),
            "v_scale_granularity": str(v_scale_granularity),
            "bf16_diagonal_band": use_diag,
            "allow_racy": False,
        },
        target=eff_target,
        name=export_name,
        allow_spill=False,
        mod_file=_THIS_FILE,
    )


def fp8_attn_tcgen05_aot_ptx(
    target: str = "sm_100f",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Compile (or fetch cached) CuTe AOT PTX for SM10x ``tcgen05`` FP8 attention (normal or racy control)."""
    from ..._aot import (
        _compile_cute_factory_via_worker,
        default_aot_cache_dir,
        dsl_ptx_for,
    )

    eff_target = str(target or "sm_100f").strip().lower()
    use_diag = bool(bf16_diagonal_band and causal)
    if not allow_racy:
        art = fp8_attn_tcgen05_aot_artifact(
            eff_target,
            head_dim=head_dim,
            causal=causal,
            batched=batched,
            kv_stages=kv_stages,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=use_diag,
        )
        return dsl_ptx_for(art)

    export_name = fp8_attn_tcgen05_export_name(
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        kv_stages=kv_stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=True,
    )
    fkw = {
        "target": eff_target,
        "head_dim": int(head_dim),
        "causal": bool(causal),
        "batched": bool(batched),
        "kv_stages": int(kv_stages),
        "v_scale_granularity": str(v_scale_granularity),
        "bf16_diagonal_band": use_diag,
        "allow_racy": True,
    }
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
            "make_fp8_attn_tcgen05_kernel",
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


def compile_fp8_attn_candidates_parallel(
    candidates: list[dict[str, Any]],
    *,
    allow_spill: bool = False,
    max_workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compile a batch of 1-CTA ``tcgen05`` FP8 attention schedule candidates in parallel via Layer-2 CuTe AOT."""
    from concurrent.futures import ThreadPoolExecutor

    from ..._aot import compile_cute_factory_aot

    if not candidates:
        return {}

    def _run_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        cid = str(item["candidate_id"])
        tgt = str(item["target"]).strip().lower()
        bd = int(item["head_dim"])
        causal = bool(item["causal"])
        batched = bool(item.get("batched", True))
        kv_st = int(item["kv_stages"])
        v_gran = str(item.get("v_scale_granularity", "per_channel"))
        use_diag = bool(item.get("bf16_diagonal_band", False) and causal)
        export_name = fp8_attn_tcgen05_export_name(
            head_dim=bd,
            causal=causal,
            batched=batched,
            kv_stages=kv_st,
            v_scale_granularity=v_gran,
            bf16_diagonal_band=use_diag,
            allow_racy=False,
        )
        try:
            art = compile_cute_factory_aot(
                _THIS_MOD,
                "make_fp8_attn_tcgen05_kernel",
                factory_kwargs={
                    "target": tgt,
                    "head_dim": bd,
                    "causal": causal,
                    "batched": batched,
                    "kv_stages": kv_st,
                    "v_scale_granularity": v_gran,
                    "bf16_diagonal_band": use_diag,
                    "allow_racy": False,
                },
                target=tgt,
                name=export_name,
                allow_spill=bool(allow_spill),
                mod_file=_THIS_FILE,
            )
        except Exception as exc:  # noqa: BLE001
            return cid, {"ok": False, "error": str(exc)}
        lint_val = str((art.lint or {}).get("lint") or "unknown")
        return cid, {
            "regs": art.regs,
            "stack_bytes": None if art.stack_bytes is None else int(art.stack_bytes),
            "fence_lint": lint_val,
            "ptx_norm": art.ptx_norm,
            "ptx_bag": art.ptx_bag,
            "ok": True,
            "error": "",
        }

    default_w = max(1, min(4, (os.cpu_count() or 2) // 2))
    eff_workers = min(int(max_workers) if max_workers is not None else default_w, len(candidates))
    if eff_workers <= 1 or len(candidates) <= 1:
        return dict(_run_one(c) for c in candidates)
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        return dict(pool.map(_run_one, candidates))
