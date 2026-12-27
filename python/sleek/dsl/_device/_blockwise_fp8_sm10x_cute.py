# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL factory for SM10x/SM107 2-CTA ``tcgen05`` DeepSeek FP8 Blockwise GEMM.

Driven by the Peled-POR schedule specification in ``sleek.dsl._core.ws.tcgen05_blockwise_fp8``:
  - 8-warp (256-thread) warp-specialized ``cta_group=2`` (``cluster=(2, 1, 1)``) persistent
    ``tcgen05.MmaF8F6F4Op`` pipeline (``BM_CL=256``, ``BN=128``, ``BK=128``).
  - Supports both dense ``[M, K] @ [N, K]^T`` (2-D TMA A & B) and ragged MoE grouped
    ``[M_total, K] @ [E, N, K]^T`` (2-D TMA A + 3-D TMA B + SMEM CSR prefix table).
  - Explicit warpgroup register redistribution (``setmaxregister_increase(232)`` epilogue WG0,
    ``setmaxregister_decrease(40)`` producer WG1) achieving ``0 B`` stack spills at ``<= 232`` regs.
  - Native Vera Rubin ``sm_107f``/``sm_107a`` 544/576-col ``.exclusive`` TMEM allocation via
    ``TmemAllocator(..., is_two_cta=True, arch=target.rstrip("af"))``.
  - Deliberate ``allow_racy=True`` negative control omitting ``tcgen05.wait::ld`` to trigger
    ``SLK-TCGEN05-005``.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext`` resolves
lazy ``cutlass`` annotations cleanly on Python 3.14. Zero top-level third-party imports.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from .._core.base import TARGETS, EmitError
from .._core.ws.spec import (
    TCGEN05_VALID_TMEM_COLS,
    tmem_alloc_chunks,
    tmem_round_up_cols,
)
from .._core.ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
    BLOCKWISE_MAX_EXPERTS,
    build_tcgen05_blockwise_fp8_spec,
)

__all__ = [
    "tcgen05_blockwise_fp8_aot_artifact",
    "tcgen05_blockwise_fp8_aot_ptx",
    "tcgen05_blockwise_fp8_export_name",
    "make_tcgen05_blockwise_fp8_kernel",
]

_THIS_MOD = "sleek.dsl._device._blockwise_fp8_sm10x_cute"
_THIS_FILE = Path(__file__).resolve()
_EPI_SC_ROW_STRIDE = 144  # bytes/row (72 BF16 or 36 FP32): zero bank conflicts for 128-bit STS/LDS
_PTX_ENTRY_HDR_RE = re.compile(r"(?m)^(\s*\.visible\s+\." + r"entry\s+)([A-Za-z_][A-Za-z0-9_$]*)")


def _rename_ptx_entry(ptx: str, canonical_name: str) -> str:
    """Rewrite CuTe's mangled kernel symbol to ``canonical_name`` (preserving ABI & param refs)."""
    m = _PTX_ENTRY_HDR_RE.search(ptx)
    if m is None:
        return ptx
    old_sym = m.group(2)
    if old_sym == canonical_name:
        return ptx
    return ptx.replace(old_sym, canonical_name)

_OPS_CACHE = None
_CTL_PTX_LOCK = threading.Lock()
_CTL_PTX_MEMO: dict[tuple[Any, ...], str] = {}


def _normalize_out_dtype(out_dtype: str) -> str:
    s = str(out_dtype).strip().lower()
    if s in ("bfloat16", "bf16"):
        return "bfloat16"
    if s in ("float32", "f32"):
        return "float32"
    raise ValueError(f"tcgen05_blockwise_fp8_ptx: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")


def tcgen05_blockwise_fp8_export_name(
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
    allow_racy: bool = False,
) -> str:
    norm = _normalize_out_dtype(out_dtype)
    mode = "grouped" if grouped else "dense"
    base = f"sleek_tcgen05_fp8_blockwise_{mode}_{norm}"
    sfx = []
    if int(stages) != BLOCKWISE_DEFAULT_STAGES:
        sfx.append(f"s{int(stages)}")
    if int(acc_stages) != BLOCKWISE_DEFAULT_ACC_STAGES:
        sfx.append(f"a{int(acc_stages)}")
    if int(rubin_aux_tmem_cols) > 0:
        sfx.append(f"x{int(rubin_aux_tmem_cols)}")
    if allow_racy:
        sfx.append("rc")
    return base if not sfx else f"{base}_{'_'.join(sfx)}"


def _ops():
    """Return cached namespace of lazy ``@dsl_user_op`` Blackwell 2-CTA primitives."""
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
    def ld_g_s32(addr, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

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
    def ld_g_f32_pred(addr, pred, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "{ .reg .pred p; setp.ne.u32 p, {$r1}, 0; mov.f32 {$w0}, 0f00000000; @p ld.global.f32 {$w0}, [{$r0}]; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr), cutlass.Int32(pred)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_v4_b32(sptr_u32, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(sptr_u32),
                cutlass.Uint32(v0),
                cutlass.Uint32(v1),
                cutlass.Uint32(v2),
                cutlass.Uint32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_b32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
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
    def st_s_v4_f32(sptr_u32, v0, v1, v2, v3, *, loc=None, ip=None):
        _arch.inline_ptx(
            "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
            read_only_args=[
                cutlass.Uint32(sptr_u32),
                cutlass.Float32(v0),
                cutlass.Float32(v1),
                cutlass.Float32(v2),
                cutlass.Float32(v3),
            ],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_v4_f32(sptr_u32, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[cutlass.Uint32(sptr_u32)],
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
    def fma_rn_f32(a, b, c, *, loc=None, ip=None):
        return _arch.inline_ptx(
            "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    ns.tmem_fence_after_sync = tmem_fence_after_sync
    ns.tmem_fence_before_sync = tmem_fence_before_sync
    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_f32_pred = ld_g_f32_pred
    ns.st_s_v4_b32 = st_s_v4_b32
    ns.ld_s_v4_b32 = ld_s_v4_b32
    ns.st_g_v4_b32 = st_g_v4_b32
    ns.st_s_v4_f32 = st_s_v4_f32
    ns.ld_s_v4_f32 = ld_s_v4_f32
    ns.st_g_v4_f32 = st_g_v4_f32
    ns.pack_bf16x2 = pack_bf16x2
    ns.fma_rn_f32 = fma_rn_f32
    _OPS_CACHE = ns
    return ns


def make_tcgen05_blockwise_fp8_kernel(
    *,
    target: str = "sm_100f",
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
    allow_racy: bool = False,
):
    """Build Peled-POR-driven CuTe DSL 2-CTA ``tcgen05`` FP8 blockwise GEMM kernel."""
    tgt_str = str(target).strip().lower()
    if not tgt_str.startswith(("sm_100", "sm_103", "sm_107")):
        raise EmitError(
            "E-TARGET",
            f"tcgen05_blockwise_fp8_ptx requires sm_100*/sm_103*/sm_107*, got {tgt_str!r}",
            None,
            "target sm_100f, sm_103f, or sm_107f",
        )
    norm_out = _normalize_out_dtype(out_dtype)
    is_bf16 = norm_out == "bfloat16"
    is_grouped = bool(grouped)
    st = int(stages)
    ast = int(acc_stages)
    aux_cols = int(rubin_aux_tmem_cols)
    is_racy = bool(allow_racy)

    if st < 2 or st > 8:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: stages must be in 2..8, got {st}")
    if ast not in (1, 2, 4):
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: acc_stages must be in (1, 2, 4), got {ast}")
    if aux_cols < 0:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols must be >= 0, got {aux_cols}")

    tgt_obj = TARGETS.get(tgt_str)
    tmem_max = tgt_obj.tmem_cols if tgt_obj is not None and tgt_obj.tmem_cols > 0 else 512
    if aux_cols > 0:
        if not tgt_str.startswith("sm_107"):
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} requires sm_107*, got {tgt_str!r}",
                None,
                "set rubin_aux_tmem_cols=0 or target sm_107f/sm_107a",
            )
        if aux_cols not in TCGEN05_VALID_TMEM_COLS:
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} must be in {sorted(TCGEN05_VALID_TMEM_COLS)}",
                None,
                "use rubin_aux_tmem_cols=64 (or 32)",
            )

    spec = build_tcgen05_blockwise_fp8_spec(
        grouped=is_grouped,
        stages=st,
        acc_stages=ast,
        target=tgt_str,
        rubin_aux_tmem_cols=aux_cols,
    )
    total_tmem_cols = int(spec.tmem_cols)
    assert total_tmem_cols == tmem_round_up_cols(ast * 128 + aux_cols, max_cols=tmem_max)
    tmem_alloc_chunks(total_tmem_cols, max_cols=tmem_max)
    arch_base = tgt_str.rstrip("af")
    max_exp_p1 = BLOCKWISE_MAX_EXPERTS + 1

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as bh
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.memory import SmemAllocator, TmemAllocator

    op = _ops()

    @cute.jit
    def _decode_tile(
        tile_id: cutlass.Int32,
        n_tiles: cutlass.Int32,
        total_mt: cutlass.Int32,
        M: cutlass.Int32,
        E: cutlass.Int32,
        sOff: cute.Tensor,
        sTileOff: cute.Tensor,
    ):
        # 8-M-tile L2 swizzle along N (bijection over [0, total_mt) x [0, n_tiles))
        grp_sz = n_tiles << cutlass.Int32(3)
        gid = tile_id // grp_sz
        fm = gid << cutlass.Int32(3)
        rem_m = total_mt - fm
        gm = rem_m if rem_m < cutlass.Int32(8) else cutlass.Int32(8)
        ig = tile_id - gid * grp_sz
        gmt = fm + (ig % gm)
        nb = ig // gm
        n_base = nb << cutlass.Int32(7)

        m_base = gmt << cutlass.Int32(8)
        m_end = M
        exp_e = cutlass.Int32(0)
        if cutlass.const_expr(is_grouped):
            lo = cutlass.Int32(0)
            hi = E
            while (lo + cutlass.Int32(1)) < hi:
                mid = (lo + hi) >> cutlass.Int32(1)
                if sTileOff[mid] <= gmt:
                    lo = mid
                else:
                    hi = mid
            exp_e = lo
            loc_mt = gmt - sTileOff[exp_e]
            e0 = sOff[exp_e]
            m_end = sOff[exp_e + cutlass.Int32(1)]
            m_base = e0 + (loc_mt << cutlass.Int32(8))
        return m_base, m_end, nb, n_base, exp_e

    @cute.jit
    def _kernel_body(
        tma_a: cute.CopyAtom,
        tma_b: cute.CopyAtom,
        mA_tma: cute.Tensor,
        mB_tma: cute.Tensor,
        sa_ptr: cutlass.Int64,
        sb_ptr: cutlass.Int64,
        c_ptr: cutlass.Int64,
        offsets_ptr: cutlass.Int64,
        num_experts: cutlass.Int32,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        kb_num: cutlass.Int32,
    ):
        tiled_mma = bh.make_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.TWO,
            (256, 128),
        )
        cta_lay_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_lay = bh.make_smem_layout_a(tiled_mma, (256, 128, 128), cutlass.Float8E4M3FN, st)
        b_lay = bh.make_smem_layout_b(tiled_mma, (256, 128, 128), cutlass.Float8E4M3FN, st)
        a_lay1 = cute.slice_(a_lay, (None, None, None, 0))
        b_lay1 = cute.slice_(b_lay, (None, None, None, 0))
        tx_bytes = (cute.size_in_bytes(cutlass.Float8E4M3FN, a_lay1) + cute.size_in_bytes(cutlass.Float8E4M3FN, b_lay1)) * 2

        tid, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        @cute.struct
        class SharedStorage:
            tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_buf: cute.struct.MemRange[cutlass.Int32, 1]
            meta_buf: cute.struct.MemRange[cutlass.Int32, 2]
            ab_bars: cute.struct.MemRange[cutlass.Int64, st * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, ast * 2]
            sC_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, 128 * _EPI_SC_ROW_STRIDE], 128]
            sOff_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, max_exp_p1 if is_grouped else 2], 16]
            sTileOff_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, max_exp_p1 if is_grouped else 2], 16]

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sMeta = cute.make_tensor(storage.meta_buf.data_ptr(), cute.make_layout((2,)))
        sA = smem.allocate_tensor(cutlass.Float8E4M3FN, a_lay.outer, 128, swizzle=a_lay.inner)
        sB = smem.allocate_tensor(cutlass.Float8E4M3FN, b_lay.outer, 128, swizzle=b_lay.inner)
        sOff = cute.make_tensor(storage.sOff_buf.data_ptr(), cute.make_layout((max_exp_p1 if is_grouped else 2,)))
        sTileOff = cute.make_tensor(storage.sTileOff_buf.data_ptr(), cute.make_layout((max_exp_p1 if is_grouped else 2,)))

        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=st,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=tx_bytes,
            cta_layout_vmnk=cta_lay_vmnk,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=ast,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
            cta_layout_vmnk=cta_lay_vmnk,
            defer_sync=True,
        )

        tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=256)
        tmem = TmemAllocator(
            storage.tmem_buf.data_ptr(),
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=4,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr(),
            arch=arch_base,
        )

        # Grouped CSR prefix table setup (stored in sMeta so zero extra live regs cross setmaxnreg!)
        if cutlass.const_expr(is_grouped):
            idx_i = tid
            while idx_i <= num_experts:
                v_raw = op.ld_g_s32(cutlass.Uint64(offsets_ptr) + cutlass.Uint64(idx_i) * cutlass.Uint64(4))
                v_cl = v_raw if v_raw > cutlass.Int32(0) else cutlass.Int32(0)
                if v_cl > M:
                    v_cl = M
                sOff[idx_i] = v_cl
                idx_i = idx_i + cutlass.Int32(256)
            cute.arch.barrier()

            if tid == cutlass.Int32(0):
                sTileOff[0] = cutlass.Int32(0)
                acc_mt = cutlass.Int32(0)
                e_i = cutlass.Int32(0)
                while e_i < num_experts:
                    e0 = sOff[e_i]
                    e1 = sOff[e_i + cutlass.Int32(1)]
                    span = (e1 - e0) if e1 > e0 else cutlass.Int32(0)
                    acc_mt = acc_mt + ((span + cutlass.Int32(255)) >> cutlass.Int32(8))
                    sTileOff[e_i + cutlass.Int32(1)] = acc_mt
                    e_i = e_i + cutlass.Int32(1)
                sMeta[0] = acc_mt
                sMeta[1] = acc_mt * (N >> cutlass.Int32(7))
            cute.arch.barrier()

        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

        # Cooperatively allocate TMEM columns from warp 4 on BOTH CTAs
        tmem.allocate(total_tmem_cols)
        tmem.relinquish_alloc_permit()
        tmem.wait_for_alloc()

        # ---- Warp-Specialized Dispatch (no reconvergence between WG0@232r and WG1@40r) ----
        if warp_id < cutlass.Int32(4):
            # =========================================================================
            # ROLE 3: FP32 Blockwise Scale-Promoting Epilogue (Warps 0..3, 232 regs/thr)
            # =========================================================================
            cute.arch.setmaxregister_increase(232)
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            bidx_e, _, _ = cute.arch.block_idx()
            gdim_e, _, _ = cute.arch.grid_dim()
            cid = bidx_e >> cutlass.Int32(1)
            num_clusters = gdim_e >> cutlass.Int32(1)
            n_tiles = N >> cutlass.Int32(7)
            if cutlass.const_expr(is_grouped):
                total_mt = sMeta[0]
                total_tiles = sMeta[1]
            else:
                total_mt = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
                total_tiles = total_mt * n_tiles
            if K <= cutlass.Int32(0):
                total_tiles = cutlass.Int32(0)
            epi_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)

            ld32_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
            tAcc_chunk_lay = cute.make_layout((128, 32), stride=(65536, 1))
            tAcc_proto = cute.make_tensor(tmem_ptr, tAcc_chunk_lay)
            ld_acc_copy = tcgen05.make_tmem_copy(ld32_atom, tAcc_proto)
            thr_ld_acc = ld_acc_copy.get_slice(tid)
            rIn_shape = thr_ld_acc.partition_D(cute.make_identity_tensor((128, 32))).shape

            acc_outer = cute.make_rmem_tensor(cute.make_layout((128,)), cutlass.Float32)
            r_in = cute.make_rmem_tensor(rIn_shape, cutlass.Float32)
            r_in_f = cute.make_tensor(r_in.iterator, cute.make_layout((32,)))

            acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, ast)
            tile_id = cid
            while tile_id < total_tiles:
                m_base, m_end, nb, n_base, exp_e = _decode_tile(tile_id, n_tiles, total_mt, M, num_experts, sOff, sTileOff)
                cta_m_base = m_base + (cta_rank << cutlass.Int32(7))
                row_lim = (m_end - cta_m_base) if cta_m_base < m_end else cutlass.Int32(0)
                my_row = cta_m_base + tid
                row_inb = cutlass.Int32(1) if tid < row_lim else cutlass.Int32(0)

                sa_row = cutlass.Uint64(sa_ptr) + cutlass.Uint64(my_row) * cutlass.Uint64(kb_num) * cutlass.Uint64(4)
                if cutlass.const_expr(is_grouped):
                    sb_row = (
                        cutlass.Uint64(sb_ptr)
                        + (cutlass.Uint64(exp_e) * cutlass.Uint64(n_tiles) + cutlass.Uint64(nb))
                        * cutlass.Uint64(kb_num)
                        * cutlass.Uint64(4)
                    )
                else:
                    sb_row = cutlass.Uint64(sb_ptr) + cutlass.Uint64(nb) * cutlass.Uint64(kb_num) * cutlass.Uint64(4)

                for j in cutlass.range_constexpr(128):
                    acc_outer[j] = cutlass.Float32(0.0)

                for kb in range(0, kb_num, 1, unroll=1):
                    acc_pipe.consumer_wait(acc_cons)
                    op.tmem_fence_after_sync()

                    f_sb = op.ld_g_f32(sb_row)
                    f_sa = op.ld_g_f32_pred(sa_row, row_inb)
                    f_scale = f_sa * f_sb

                    st_col_base = acc_cons.index << cutlass.Int32(7)

                    for ch_i in cutlass.range_constexpr(4):
                        col_off = ch_i * 32
                        tAcc_c = cute.make_tensor(tmem_ptr + (st_col_base + cutlass.Int32(col_off)), tAcc_chunk_lay)
                        cute.copy(ld_acc_copy, thr_ld_acc.partition_S(tAcc_c), r_in)
                        if cutlass.const_expr(not is_racy):
                            cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(ch_i == 3):
                            op.tmem_fence_before_sync()
                            acc_pipe.consumer_release(acc_cons)
                            acc_cons.advance()
                        for j in cutlass.range_constexpr(32):
                            acc_outer[col_off + j] = op.fma_rn_f32(r_in_f[j], f_scale, acc_outer[col_off + j])

                    sa_row = sa_row + cutlass.Uint64(4)
                    sb_row = sb_row + cutlass.Uint64(4)

                # Zero-bank-conflict sC staging & coalesced STG.128 stores
                sc_base_u32 = op.smem_ptr_u32(storage.sC_buf.data_ptr())
                sc_wrow = sc_base_u32 + cutlass.Uint32(tid * cutlass.Int32(_EPI_SC_ROW_STRIDE))
                cvec = tid & cutlass.Int32(7)
                rbase = tid >> cutlass.Int32(3)
                sc_rbase = (
                    sc_base_u32
                    + cutlass.Uint32(rbase * cutlass.Int32(_EPI_SC_ROW_STRIDE))
                    + cutlass.Uint32(cvec << cutlass.Int32(4))
                )

                if cutlass.const_expr(is_bf16):
                    for ch in cutlass.range_constexpr(2):
                        if cutlass.const_expr(ch > 0):
                            epi_bar.arrive_and_wait()
                        col_off = ch * 64
                        for v in cutlass.range_constexpr(8):
                            bj = col_off + v * 8
                            pk0 = op.pack_bf16x2(acc_outer[bj + 0], acc_outer[bj + 1])
                            pk1 = op.pack_bf16x2(acc_outer[bj + 2], acc_outer[bj + 3])
                            pk2 = op.pack_bf16x2(acc_outer[bj + 4], acc_outer[bj + 5])
                            pk3 = op.pack_bf16x2(acc_outer[bj + 6], acc_outer[bj + 7])
                            op.st_s_v4_b32(sc_wrow + cutlass.Uint32(v * 16), pk0, pk1, pk2, pk3)
                        epi_bar.arrive_and_wait()

                        col_g = n_base + cutlass.Int32(col_off) + (cvec << cutlass.Int32(3))
                        for it in cutlass.range_constexpr(8):
                            rr = rbase + cutlass.Int32(it * 16)
                            if rr < row_lim:
                                q0, q1, q2, q3 = op.ld_s_v4_b32(sc_rbase + cutlass.Uint32(it * 16 * _EPI_SC_ROW_STRIDE))
                                gr = cta_m_base + rr
                                g_addr = cutlass.Uint64(c_ptr) + (cutlass.Uint64(gr) * cutlass.Uint64(N) + cutlass.Uint64(col_g)) * cutlass.Uint64(2)
                                op.st_g_v4_b32(g_addr, q0, q1, q2, q3)
                else:
                    for ch in cutlass.range_constexpr(4):
                        if cutlass.const_expr(ch > 0):
                            epi_bar.arrive_and_wait()
                        col_off = ch * 32
                        for v in cutlass.range_constexpr(8):
                            bj = col_off + v * 4
                            op.st_s_v4_f32(
                                sc_wrow + cutlass.Uint32(v * 16),
                                acc_outer[bj + 0],
                                acc_outer[bj + 1],
                                acc_outer[bj + 2],
                                acc_outer[bj + 3],
                            )
                        epi_bar.arrive_and_wait()

                        col_g = n_base + cutlass.Int32(col_off) + (cvec << cutlass.Int32(2))
                        for it in cutlass.range_constexpr(8):
                            rr = rbase + cutlass.Int32(it * 16)
                            if rr < row_lim:
                                f0, f1, f2, f3 = op.ld_s_v4_f32(sc_rbase + cutlass.Uint32(it * 16 * _EPI_SC_ROW_STRIDE))
                                gr = cta_m_base + rr
                                g_addr = cutlass.Uint64(c_ptr) + (cutlass.Uint64(gr) * cutlass.Uint64(N) + cutlass.Uint64(col_g)) * cutlass.Uint64(4)
                                op.st_g_v4_f32(g_addr, f0, f1, f2, f3)

                epi_bar.arrive_and_wait()
                tile_id = tile_id + num_clusters

            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        else:
            # =========================================================================
            # Warpgroup 1 (warps 4..7): donate registers down to 40/thread
            # =========================================================================
            cute.arch.setmaxregister_decrease(40)
            bidx_w, _, _ = cute.arch.block_idx()
            gdim_w, _, _ = cute.arch.grid_dim()
            cid_w = bidx_w >> cutlass.Int32(1)
            num_clusters_w = gdim_w >> cutlass.Int32(1)
            n_tiles_w = N >> cutlass.Int32(7)
            is_leader = cta_rank == cutlass.Int32(0)
            if cutlass.const_expr(is_grouped):
                total_mt_w = sMeta[0]
                total_tiles_w = sMeta[1]
            else:
                total_mt_w = (M + cutlass.Int32(255)) >> cutlass.Int32(8)
                total_tiles_w = total_mt_w * n_tiles_w
            if K <= cutlass.Int32(0):
                total_tiles_w = cutlass.Int32(0)

            if warp_id == cutlass.Int32(5):
                # ROLE 1: Hardware 2-CTA TMA Loader (Warp 5 on BOTH CTAs)
                thr_mma = tiled_mma.get_slice(cta_rank)
                if cutlass.const_expr(is_grouped):
                    gB_all = cute.local_tile(mB_tma, (128, 128), (None, None, None))
                    tBsB, tBgB_all = cpasync.tma_partition(
                        tma_b,
                        cutlass.Int32(0),
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(thr_mma.partition_B(gB_all), 0, 3),
                    )
                else:
                    gB_all = cute.local_tile(mB_tma, (128, 128), (None, None))
                    tBsB, tBgB_all = cpasync.tma_partition(
                        tma_b,
                        cutlass.Int32(0),
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(thr_mma.partition_B(gB_all), 0, 3),
                    )

                ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, st)
                tile_id = cid_w
                while tile_id < total_tiles_w:
                    m_base, _m_end, nb, _n_base, exp_e = _decode_tile(tile_id, n_tiles_w, total_mt_w, M, num_experts, sOff, sTileOff)
                    mA_off = cute.domain_offset((m_base, cutlass.Int32(0)), mA_tma)
                    gA_k = cute.local_tile(mA_off, (256, 128), (cutlass.Int32(0), None))
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_a,
                        cutlass.Int32(0),
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(thr_mma.partition_A(gA_k), 0, 3),
                    )
                    for kb in range(0, kb_num, 1, unroll=1):
                        ab_pipe.producer_acquire(ab_prod)
                        mbar_ab = ab_pipe.producer_get_barrier(ab_prod)
                        cute.copy(tma_a, tAgA[(None, kb)], tAsA[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)
                        if cutlass.const_expr(is_grouped):
                            cute.copy(tma_b, tBgB_all[(None, nb, kb, exp_e)], tBsB[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)
                        else:
                            cute.copy(tma_b, tBgB_all[(None, nb, kb)], tBsB[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)
                        ab_pipe.producer_commit(ab_prod)
                        ab_prod.advance()
                    tile_id = tile_id + num_clusters_w
                ab_pipe.producer_tail(ab_prod)

            elif (warp_id == cutlass.Int32(4)) and is_leader:
                # ROLE 2: 2-CTA tcgen05 MMA Issuer (Warp 4 on CTA 0 ONLY)
                tmem_ptr_m = tmem.retrieve_ptr(cutlass.Float32)
                acc_shape = tiled_mma.partition_shape_C((256, 128))
                tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, ast))
                tCtAcc_base = cute.make_tensor(tmem_ptr_m, tCtAcc_fake.layout)
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, st)
                acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, ast)

                tile_id = cid_w
                while tile_id < total_tiles_w:
                    for kb in range(0, kb_num, 1, unroll=1):
                        acc_pipe.producer_acquire(acc_prod)
                        op.tmem_fence_after_sync()
                        ab_pipe.consumer_wait(ab_cons)

                        tCtAcc = tCtAcc_base[(None, None, None, acc_prod.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for ks in cutlass.range_constexpr(4):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[None, None, ks, ab_cons.index],
                                tCrB[None, None, ks, ab_cons.index],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        ab_pipe.consumer_release(ab_cons)
                        ab_cons.advance()
                        acc_pipe.producer_commit(acc_prod)
                        acc_prod.advance()
                    tile_id = tile_id + num_clusters_w
                acc_pipe.producer_tail(acc_prod)

            op.tmem_fence_before_sync()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            if warp_id == cutlass.Int32(4):
                cute.arch.dealloc_tmem(
                    tmem.retrieve_ptr(cutlass.Float32),
                    total_tmem_cols,
                    is_two_cta=True,
                    arch=arch_base,
                    exclusive=(total_tmem_cols > 512),
                )
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    if is_grouped:
        @cute.kernel
        def _tcgen05_blockwise_fp8_kernel(
            tma_a: cute.CopyAtom,
            tma_b: cute.CopyAtom,
            mA_tma: cute.Tensor,
            mB_tma: cute.Tensor,
            sa_ptr: cutlass.Int64,
            sb_ptr: cutlass.Int64,
            c_ptr: cutlass.Int64,
            offsets_ptr: cutlass.Int64,
            num_experts: cutlass.Int32,
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            kb_num: cutlass.Int32,
        ):
            _kernel_body(
                tma_a, tma_b, mA_tma, mB_tma,
                sa_ptr, sb_ptr, c_ptr, offsets_ptr, num_experts,
                M, N, K, kb_num,
            )
    else:
        @cute.kernel
        def _tcgen05_blockwise_fp8_kernel(
            tma_a: cute.CopyAtom,
            tma_b: cute.CopyAtom,
            mA_tma: cute.Tensor,
            mB_tma: cute.Tensor,
            sa_ptr: cutlass.Int64,
            sb_ptr: cutlass.Int64,
            c_ptr: cutlass.Int64,
            M: cutlass.Int32,
            N: cutlass.Int32,
            K: cutlass.Int32,
            kb_num: cutlass.Int32,
        ):
            _kernel_body(
                tma_a, tma_b, mA_tma, mB_tma,
                sa_ptr, sb_ptr, c_ptr, cutlass.Int64(0), cutlass.Int32(1),
                M, N, K, kb_num,
            )

    @cute.jit
    def go(
        mA: cute.Tensor,
        mB: cute.Tensor,
        sa_ptr: cutlass.Int64,
        sb_ptr: cutlass.Int64,
        c_ptr: cutlass.Int64,
        offsets_ptr: cutlass.Int64,
        num_experts: cutlass.Int32,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        kb_num: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        tiled_mma = bh.make_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.TWO,
            (256, 128),
        )
        cta_lay_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_lay = bh.make_smem_layout_a(tiled_mma, (256, 128, 128), cutlass.Float8E4M3FN, st)
        b_lay = bh.make_smem_layout_b(tiled_mma, (256, 128, 128), cutlass.Float8E4M3FN, st)
        a_lay1 = cute.slice_(a_lay, (None, None, None, 0))
        b_lay1 = cute.slice_(b_lay, (None, None, None, 0))
        tma_op_a = bh.cluster_shape_to_tma_atom_A((2, 1, 1), tiled_mma.thr_id)
        tma_op_b = bh.cluster_shape_to_tma_atom_B((2, 1, 1), tiled_mma.thr_id)
        tma_a, mA_tma = cute.nvgpu.make_tiled_tma_atom_A(tma_op_a, mA, a_lay1, (256, 128, 128), tiled_mma, cta_lay_vmnk.shape)
        tma_b, mB_tma = cute.nvgpu.make_tiled_tma_atom_B(tma_op_b, mB, b_lay1, (256, 128, 128), tiled_mma, cta_lay_vmnk.shape)

        if cutlass.const_expr(is_grouped):
            _tcgen05_blockwise_fp8_kernel(
                tma_a,
                tma_b,
                mA_tma,
                mB_tma,
                sa_ptr,
                sb_ptr,
                c_ptr,
                offsets_ptr,
                num_experts,
                M,
                N,
                K,
                kb_num,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(256, 1, 1),
                cluster=(2, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            _tcgen05_blockwise_fp8_kernel(
                tma_a,
                tma_b,
                mA_tma,
                mB_tma,
                sa_ptr,
                sb_ptr,
                c_ptr,
                M,
                N,
                K,
                kb_num,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(256, 1, 1),
                cluster=(2, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    fA = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (1 << 24, 1 << 20), stride=(1 << 20, 1), assumed_align=16)
    if is_grouped:
        fB = cute.runtime.make_fake_tensor(
            cutlass.Float8E4M3FN, (1 << 24, 1 << 20, 1 << 12), stride=(1 << 20, 1, 1 << 44), assumed_align=16
        )
    else:
        fB = cute.runtime.make_fake_tensor(cutlass.Float8E4M3FN, (1 << 24, 1 << 20), stride=(1 << 20, 1), assumed_align=16)

    fake_args = (
        fA,
        fB,
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(256),
        cutlass.Int32(128),
        cutlass.Int32(128),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cuda_driver.CUstream(0),
    )
    return go, fake_args


def tcgen05_blockwise_fp8_aot_artifact(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
):
    """Compile (or fetch cached) Layer-2 CuTe ``AotArtifact`` for 2-CTA ``tcgen05`` blockwise FP8."""
    from ..._aot import compile_cute_factory_aot

    eff_target = str(target or "sm_100f").strip().lower()
    norm_out = _normalize_out_dtype(out_dtype)
    export_name = tcgen05_blockwise_fp8_export_name(
        out_dtype=norm_out,
        grouped=grouped,
        stages=stages,
        acc_stages=acc_stages,
        rubin_aux_tmem_cols=rubin_aux_tmem_cols,
        allow_racy=False,
    )
    return compile_cute_factory_aot(
        _THIS_MOD,
        "make_tcgen05_blockwise_fp8_kernel",
        factory_kwargs={
            "target": eff_target,
            "out_dtype": norm_out,
            "grouped": bool(grouped),
            "stages": int(stages),
            "acc_stages": int(acc_stages),
            "rubin_aux_tmem_cols": int(rubin_aux_tmem_cols),
            "allow_racy": False,
        },
        target=eff_target,
        name=export_name,
        allow_spill=False,
        mod_file=_THIS_FILE,
    )


def tcgen05_blockwise_fp8_aot_ptx(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
    allow_racy: bool = False,
) -> str:
    """Compile (or fetch cached) CuTe AOT PTX for 2-CTA ``tcgen05`` blockwise FP8 (normal or racy control)."""
    from ..._aot import (
        _compile_cute_factory_via_worker,
        default_aot_cache_dir,
        dsl_ptx_for,
    )

    eff_target = str(target or "sm_100f").strip().lower()
    norm_out = _normalize_out_dtype(out_dtype)
    canonical_entry = f"sleek_tcgen05_fp8_blockwise_{'grouped' if grouped else 'dense'}_{norm_out}"
    if not allow_racy:
        art = tcgen05_blockwise_fp8_aot_artifact(
            eff_target,
            out_dtype=norm_out,
            grouped=grouped,
            stages=stages,
            acc_stages=acc_stages,
            rubin_aux_tmem_cols=rubin_aux_tmem_cols,
        )
        return _rename_ptx_entry(dsl_ptx_for(art), canonical_entry)

    export_name = tcgen05_blockwise_fp8_export_name(
        out_dtype=norm_out,
        grouped=grouped,
        stages=stages,
        acc_stages=acc_stages,
        rubin_aux_tmem_cols=rubin_aux_tmem_cols,
        allow_racy=True,
    )
    fkw = {
        "target": eff_target,
        "out_dtype": norm_out,
        "grouped": bool(grouped),
        "stages": int(stages),
        "acc_stages": int(acc_stages),
        "rubin_aux_tmem_cols": int(rubin_aux_tmem_cols),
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
            "make_tcgen05_blockwise_fp8_kernel",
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
        txt = _rename_ptx_entry(
            "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files),
            canonical_entry,
        )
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


def compile_blockwise_fp8_candidates_parallel(
    candidates: list[dict[str, Any]],
    *,
    allow_spill: bool = False,
    max_workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compile a batch of 2-CTA blockwise FP8 schedule candidates in parallel via Layer-2 CuTe AOT."""
    from concurrent.futures import ThreadPoolExecutor

    from ..._aot import compile_cute_factory_aot

    if not candidates:
        return {}

    def _run_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        cid = str(item["candidate_id"])
        tgt = str(item["target"]).strip().lower()
        norm_out = _normalize_out_dtype(str(item.get("out_dtype", "bfloat16")))
        grouped = bool(item.get("grouped", False))
        st = int(item["ab_stages"])
        ast = int(item["acc_stages"])
        aux = int(item.get("rubin_aux_tmem_cols", 0))
        export_name = tcgen05_blockwise_fp8_export_name(
            out_dtype=norm_out,
            grouped=grouped,
            stages=st,
            acc_stages=ast,
            rubin_aux_tmem_cols=aux,
            allow_racy=False,
        )
        try:
            art = compile_cute_factory_aot(
                _THIS_MOD,
                "make_tcgen05_blockwise_fp8_kernel",
                factory_kwargs={
                    "target": tgt,
                    "out_dtype": norm_out,
                    "grouped": grouped,
                    "stages": st,
                    "acc_stages": ast,
                    "rubin_aux_tmem_cols": aux,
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
