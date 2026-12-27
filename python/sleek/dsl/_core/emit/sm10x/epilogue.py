# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Epilogue codegen helpers for the SM100/SM103 ``tcgen05`` / TMEM GEMM emitter."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ... import expr as _expr
from ...base import EmitError
from ..sm12x.gemm import _W as W
from ...graph.nodes import GatherOp, GraphValue, QuantiseOp, ReduceOp, StoreOp, TapOp
from ...graph.program import ProgramGraph
from ..sinks._base import EpiL
from ..sinks._quant import QFmt


from .epilogue_helpers import (
    _EpiNode,
    _Tcgen05EpiCtx,
    _emit_bcolsum_reduce_scatter,
    _emit_bcolsum_reduce_scatter_from_16,
    _emit_bcolsum_write,
    _emit_chunk8_args,
    _emit_epi_1d_col_direct_load,
    _emit_epi_1d_col_smem_load,
    _emit_epi_1d_row_load,
    _emit_epi_2d_load,
    _emit_epi_smem_fields,
    _emit_epi_smem_tensors,
    _emit_tcgen05_blockred_finish,
    _emit_tcgen05_blockred_init,
    _emit_tcgen05_blockred_subtile,
    _emit_tcgen05_lse_merge_fn,
    _emit_tcgen05_quant_sink,
    _fp8x2_ptx_tag,
    _ptx_bf16x4_to_fp8x4_scalar,
    _ptx_bf16x4_to_fp8x4_vec,
    _tcgen05_warp_run_offsets,
    _use_pack_sfd32,
)


def _emit_subtile_body(
    w: W,
    ctx: _Tcgen05EpiCtx,
    sn_expr: str,
    *,
    has_wait_ld: bool,
    has_rel_acc: bool,
    has_fence_proxy: bool,
    has_tma_commit: bool,
) -> None:
    """Emit the body for one (128, 32) epilogue subtile."""
    g = ctx.g
    if ctx.use_expand_pair_tma:
        for en, _eg in ctx.epi_paired_inputs:
            w(f"if cutlass.const_expr(sm * sub_n + {sn_expr} + 1 < sub_m * sub_n):")
            with w.block():
                w("if warp_id == 0:")
                with w.block():
                    w(f"cute.arch.mbarrier_wait(ep_in_empty_ptr_{en} + ep_in_prod_{en}.index, ep_in_prod_{en}.phase)")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w(f"cute.arch.mbarrier_arrive_and_expect_tx(ep_in_full_ptr_{en} + ep_in_prod_{en}.index, tx_bytes_ep_in_{en})")
                    w(f"cute.copy(tma_atom_ep_in_{en}, bSG_gEpIn_{en}[(None, (sm * sub_n + {sn_expr} + 1) // sub_n, (sm * sub_n + {sn_expr} + 1) % sub_n)], bSG_sEpIn_{en}[(None, ep_in_prod_{en}.index)], tma_bar_ptr=ep_in_full_ptr_{en} + ep_in_prod_{en}.index)")
                    w(f"ep_in_prod_{en}.advance()")
        w(f"cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sm, {sn_expr})], tTR_rAcc)")
        if has_wait_ld:
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_view_async_tmem_load()")
        if ctx.early_acc_rel:
            w(f"if cutlass.const_expr(sm == sub_m - 1 and {sn_expr} == sub_n - 1):")
            with w.block():
                if has_rel_acc:
                    w("acc_pipe.consumer_release(acc_cons)")
        for en, _eg in ctx.epi_paired_inputs:
            w(f"cute.arch.mbarrier_wait(ep_in_full_ptr_{en} + ep_in_cons_{en}.index, ep_in_cons_{en}.phase)")
            w(f"sEpIn_2d_{en} = cute.coalesce(sEpIn_{en}[(None, None, ep_in_cons_{en}.index)], target_profile=(1, 1))")
        for ps in ctx.pair_stores:
            w(f"sEpOut_2d_{ps.dest} = cute.coalesce(sEpOut_{ps.dest}[(None, None, ep_out_stage)], target_profile=(1, 1))")
        for b in ctx.post_blockreds:
            per = int(g.values[b.out].vtype.vec)
            subs_per_blk = per // 32
            if subs_per_blk < ctx.cta_n // 32:
                w(f"if cutlass.const_expr({sn_expr} > 0 and {sn_expr} % {subs_per_blk} == 0):")
                with w.block():
                    _emit_tcgen05_blockred_init(w, b)
        # Tight 4-pair chunk loop (8 chunks x 4 pairs = 32 cols): LDS.128 -> SwiGLU bwd -> STS.128 -> exact warp_runs(2,8) fold
        w("for _ck in cutlass.range_constexpr(8):")
        with w.block():
            w("rAcc_ck = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
            w("for _j in cutlass.range_constexpr(4):")
            with w.block():
                w("rAcc_ck[_j] = tTR_rAcc[_ck * 4 + _j]")
            w("acc_ck = rAcc_ck.load()")
            for en, eg in ctx.epi_paired_inputs:
                dt_in = eg.vtype.dtype.cutlass
                w(f"rZ_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{dt_in})")
                w(f"cute.autovec_copy(cute.local_tile(sEpIn_2d_{en}, (1, 8), (tidx, _ck)), rZ_ck_{en})")
                w(f"rP_even_{en} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                w(f"rP_odd_{en} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                w("for _j in cutlass.range_constexpr(4):")
                with w.block():
                    w(f"rP_even_{en}[_j] = rZ_ck_{en}[2 * _j].to(cutlass.Float32)")
                    w(f"rP_odd_{en}[_j] = rZ_ck_{en}[2 * _j + 1].to(cutlass.Float32)")
                w(f"v_{en}_even = rP_even_{en}.load()")
                w(f"v_{en}_odd = rP_odd_{en}.load()")
            y_ck_by_vid: dict[str, str] = {}
            for vid in ctx.needed_vids:
                el = ctx.epi_ls[vid]
                in_args = []
                for en, eg in el.inputs:
                    if eg.pair_mode == "expand":
                        in_args.extend([f"v_{en}_even", f"v_{en}_odd"])
                    else:
                        in_args.append(f"v_{en}")
                c_args = ["acc_ck"] + in_args
                yv = f"y_ck_{vid}"
                y_ck_by_vid[vid] = yv
                w(f"{yv} = {el.fn}({', '.join(c_args)})")
            for ps in ctx.pair_stores:
                pdt = g.values[ps.dest].vtype.dtype.cutlass
                w(f"rEP_ck_{ps.dest} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{pdt})")
                w(f"rEP_ck_{ps.dest}.store({y_ck_by_vid[ps.source]}.to(cutlass.{pdt}))")
                w(f"cute.autovec_copy(rEP_ck_{ps.dest}, cute.local_tile(sEpOut_2d_{ps.dest}, (1, 8), (tidx, _ck)))")
            for b in ctx.post_blockreds:
                w(f"rSink_ck_{b.out} = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                w(f"rSink_ck_{b.out}.store({y_ck_by_vid[b.source]}.to(cutlass.Float32))")
                for _ck_idx in range(8):
                    _wi = (_ck_idx // 2) % 2
                    _q0 = (_ck_idx % 2) * 2
                    _q1 = _q0 + 1
                    w(f"if cutlass.const_expr(_ck == {_ck_idx}):")
                    with w.block():
                        w(f"br_{b.out}_w{_wi}_q{_q0} = br_{b.out}_w{_wi}_q{_q0} + rSink_ck_{b.out}[0]")
                        w(f"br_{b.out}_w{_wi}_q{_q0} = br_{b.out}_w{_wi}_q{_q0} + rSink_ck_{b.out}[1]")
                        w(f"br_{b.out}_w{_wi}_q{_q1} = br_{b.out}_w{_wi}_q{_q1} + rSink_ck_{b.out}[2]")
                        w(f"br_{b.out}_w{_wi}_q{_q1} = br_{b.out}_w{_wi}_q{_q1} + rSink_ck_{b.out}[3]")
        for en, _eg in ctx.epi_paired_inputs:
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_proxy('async.shared', space='cta')")
                w("cute.arch.sync_warp()")
            w(f"cute.arch.mbarrier_arrive(ep_in_empty_ptr_{en} + ep_in_cons_{en}.index)")
            w(f"ep_in_cons_{en}.advance()")
        for ps in ctx.pair_stores:
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_proxy('async.shared', space='cta')")
            w("self.epi_barrier.arrive_and_wait()")
            w("if warp_id == 0:")
            with w.block():
                w("with cute.arch.elect_one():")
                with w.block():
                    w(f"cute.copy(tma_atom_ep_out_{ps.dest}, bSG_sEpOut_{ps.dest}[(None, ep_out_stage)], bSG_gEpOut_{ps.dest}[(None, sm, {sn_expr})])")
                    w("cute.arch.cp_async_bulk_commit_group()")
                    w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
            w("ep_out_stage = cutlass.Int32(1) - ep_out_stage")
            w("self.epi_barrier.arrive_and_wait()")
        for b in ctx.post_blockreds:
            per = int(g.values[b.out].vtype.vec)
            subs_per_blk = per // 32
            if subs_per_blk < ctx.cta_n // 32:
                w(f"if cutlass.const_expr(({sn_expr} + 1) % {subs_per_blk} == 0):")
                with w.block():
                    _emit_tcgen05_blockred_finish(w, b, per, f"n_t * (CTA_TILE_MNK[1] // {per}) + ({sn_expr} // {subs_per_blk})")
        return

    non_bcolsum_vids = (
        ({ctx.store.source} if ctx.c_t is not None else set())
        | {es.source for es in ctx.extra_stores}
        | {t.source for t, _ in ctx.taps}
        | {q.source for q in ctx.quants}
        | {b.source for b in ctx.post_blockreds}
        | {pk.source for pk in ctx.picks}
        | {ps.source for ps in ctx.pair_stores}
    )
    early_bcolsum = (
        ctx.piggyback_bcolsum
        and ctx.c_t is not None
        and ctx.use_tma_store
        and not ctx.pre_items
        and not ctx.epi_paired_inputs
        and not ctx.taps
        and not ctx.extra_stores
        and not ctx.quants
        and not ctx.post_blockreds
        and not ctx.picks
        and not ctx.pair_stores
        and all(cb.source not in non_bcolsum_vids for cb in ctx.bcolsum_ops)
    )
    early_bcolsum_vids = {cb.source for cb in ctx.bcolsum_ops} if early_bcolsum else set()
    early_bcolsum_inputs: set[str] = set()
    if early_bcolsum:
        for vid in early_bcolsum_vids:
            for en, _eg in ctx.epi_ls[vid].inputs:
                early_bcolsum_inputs.add(en)

    stream_pair_tma = (
        ctx.has_pairs
        and ctx.c_t is not None
        and ctx.use_tma_store
        and not early_bcolsum
        and not ctx.extra_stores
        and not ctx.pair_stores
        and not ctx.quants
        and not ctx.post_blockreds
        and not ctx.bcolsum_ops
        and not ctx.picks
        and not ctx.taps
        and not ctx.epi_2d_tensors
        and not ctx.epi_paired_inputs
        and len(ctx.needed_vids) == 1
    )
    overlap_tma_epi = bool(ctx.fuse_epi_in_fence and not early_bcolsum and not stream_pair_tma)

    for en, _eg in ctx.tma_epi_tensors:
        w(f"if cutlass.const_expr(sm * sub_n + {sn_expr} + 1 < sub_m * sub_n):")
        with w.block():
            w("if warp_id == 0:")
            with w.block():
                w(f"cute.arch.mbarrier_wait(epi_in_empty_ptr_{en} + epi_in_prod_{en}.index, epi_in_prod_{en}.phase)")
                w("with cute.arch.elect_one():")
                with w.block():
                    w(f"cute.arch.mbarrier_arrive_and_expect_tx(epi_in_full_ptr_{en} + epi_in_prod_{en}.index, tx_bytes_epi_{en})")
                w(f"cute.copy(tma_atom_epi_{en}, bSG_gEpiIn_{en}[(None, (sm * sub_n + {sn_expr} + 1) // sub_n, (sm * sub_n + {sn_expr} + 1) % sub_n)], bSG_sEpiIn_{en}[(None, epi_in_prod_{en}.index)], tma_bar_ptr=epi_in_full_ptr_{en} + epi_in_prod_{en}.index)")
                w(f"epi_in_prod_{en}.advance()")
    w(f"cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sm, {sn_expr})], tTR_rAcc)")
    if overlap_tma_epi:
        # Overlap async tcgen05.ld with TMA G2S mbarrier_wait + LDS.128 before tcgen05.wait::ld
        for en, eg in ctx.tma_epi_tensors:
            _emit_epi_2d_load(w, ctx, en, eg, sn_expr, keep_narrow=True, defer_release=True)
    if ctx.tma_epi_tensors and has_wait_ld:
        w("if not self.allow_racy:")
        with w.block():
            w("cute.arch.fence_view_async_tmem_load()")
    if ctx.early_acc_rel:
        w(f"if cutlass.const_expr(sm == sub_m - 1 and {sn_expr} == sub_n - 1):")
        with w.block():
            if has_wait_ld and not ctx.tma_epi_tensors:
                if not ctx.use_tma_store:
                    w("if not self.allow_racy:")
                    with w.block():
                        w("cute.arch.fence_view_async_tmem_load()")
                else:
                    w("cute.arch.fence_view_async_tmem_load()")
            if has_rel_acc:
                w("acc_pipe.consumer_release(acc_cons)")
    if ctx.epi_1d_col_direct_tensors:
        w(f"col0_e = n_t * CTA_TILE_MNK[1] + {sn_expr} * 32")

    if early_bcolsum:
        # Phase 1: load only bcolsum 2D / col-direct inputs (narrow BF16/F16 regs)
        for en, eg in ctx.epi_2d_tensors:
            if en in early_bcolsum_inputs:
                _emit_epi_2d_load(w, ctx, en, eg, sn_expr, keep_narrow=True)
        for en, eg in ctx.epi_1d_col_direct_tensors:
            if en in early_bcolsum_inputs:
                _emit_epi_1d_col_direct_load(w, en, eg)
        for cb in ctx.bcolsum_ops:
            el = ctx.epi_ls[cb.source]
            w(f"rCsum_{cb.out} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
            w("for _ck in cutlass.range_constexpr(4):")
            with w.block():
                c_args = _emit_chunk8_args(w, ctx, el, "_ck", sn_expr)
                w(f"rCb_ck_{cb.out} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
                w(f"rCb_ck_{cb.out}.store({el.fn}({', '.join(c_args)}).to(cutlass.Float32))")
                w("for _j in cutlass.range_constexpr(8):")
                with w.block():
                    w(f"rCsum_{cb.out}[_ck * 8 + _j] = rCb_ck_{cb.out}[_j]")
            w(f"lane_cb_{cb.out} = tidx % 32")
            w(f"in_m_cb_{cb.out} = row_e < m_dim")
            w(f"rC16_{cb.out} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
            w("for _k in cutlass.range_constexpr(16):")
            with w.block():
                w(f"v_lo = cutlass.select_(in_m_cb_{cb.out}, rCsum_{cb.out}[_k], cutlass.Float32(0.0))")
                w(f"v_hi = cutlass.select_(in_m_cb_{cb.out}, rCsum_{cb.out}[_k + 16], cutlass.Float32(0.0))")
                w(f"s_16 = cutlass.select_((lane_cb_{cb.out} & 16) == 0, v_hi, v_lo)")
                w(f"k_16 = cutlass.select_((lane_cb_{cb.out} & 16) == 0, v_lo, v_hi)")
                w(f"rC16_{cb.out}[_k] = k_16 + cute.arch.shuffle_sync_bfly(s_16, offset=16)")
            _emit_bcolsum_reduce_scatter_from_16(w, cb)
        # Phase 2: load remaining 2D / col-direct inputs for main TMA store & stream 4x8 into tTR_rD
        for en, eg in ctx.epi_2d_tensors:
            if en not in early_bcolsum_inputs:
                _emit_epi_2d_load(w, ctx, en, eg, sn_expr, keep_narrow=True)
        for en, eg in ctx.epi_1d_col_direct_tensors:
            if en not in early_bcolsum_inputs:
                _emit_epi_1d_col_direct_load(w, en, eg)
        el_st = ctx.epi_ls[ctx.store.source]
        w("for _ck in cutlass.range_constexpr(4):")
        with w.block():
            c_args = _emit_chunk8_args(w, ctx, el_st, "_ck", sn_expr)
            w("rD_ck = cute.make_rmem_tensor(cute.make_layout(8), self.c_dtype)")
            w(f"rD_ck.store({el_st.fn}({', '.join(c_args)}).to(self.c_dtype))")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w("tTR_rD[_ck * 8 + _j] = rD_ck[_j]")
    elif stream_pair_tma:
        for en, eg in ctx.epi_1d_col_direct_tensors:
            _emit_epi_1d_col_direct_load(w, en, eg)
        el_st = ctx.epi_ls[ctx.store.source]
        w("for _ck in cutlass.range_constexpr(4):")
        with w.block():
            w("rAcc_ck = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w("rAcc_ck[_j] = tTR_rAcc[_ck * 8 + _j]")
            c_args = ["rAcc_ck.load()"]
            for en, eg in el_st.inputs:
                if any(en == x for x, _ in ctx.epi_1d_row_tensors):
                    w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{eg.vtype.dtype.cutlass})")
                    w("for _j in cutlass.range_constexpr(8):")
                    with w.block():
                        w(f"rIn_ck_{en}[_j] = row_val_{en}")
                    c_args.append(f"rIn_ck_{en}.load()")
                elif any(en == x for x, _ in ctx.epi_1d_col_smem_tensors):
                    w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
                    w(f"cute.autovec_copy(cute.local_tile(sColVec_{en}, (8,), ({sn_expr} * 4 + _ck,)), rIn_ck_{en})")
                    c_args.append(f"rIn_ck_{en}.load()")
                else:
                    w(f"rIn_ck_{en} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.{eg.vtype.dtype.cutlass})")
                    w("for _j in cutlass.range_constexpr(8):")
                    with w.block():
                        w(f"rIn_ck_{en}[_j] = rEpi_{en}[_ck * 8 + _j]")
                    c_args.append(f"rIn_ck_{en}.load()")
            for idx, _key in el_st.prepass:
                w(f"rPre_ck_{idx} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)")
                w("for _j in cutlass.range_constexpr(8):")
                with w.block():
                    w(f"rPre_ck_{idx}[_j] = pre_rval_{idx}")
                c_args.append(f"rPre_ck_{idx}.load()")
            c_args.extend([
                ctx.dscalar_vars.get(sn, f"s_dv_{sn}") if sn in ctx.dscalar_names else ctx.host_scalar_vars.get(sn, f"s_sc_{sn}")
                for sn in ctx.slot_names if sn in el_st.scalars
            ])
            w("rD_ck = cute.make_rmem_tensor(cute.make_layout(8), self.c_dtype)")
            w(f"rD_ck.store({el_st.fn}({', '.join(c_args)}).to(self.c_dtype))")
            w("for _j in cutlass.range_constexpr(8):")
            with w.block():
                w("tTR_rD[_ck * 8 + _j] = rD_ck[_j]")
    else:
        if ctx.is_split_k:
            w("if k_len == cutlass.Int32(0):")
            with w.block():
                w("tTR_rAcc.fill(0.0)")
        w("acc_vec = tTR_rAcc.load()")
        for en, eg in ctx.epi_2d_tensors:
            if overlap_tma_epi and en in ctx.tma_epi_names:
                w(f"v_{en} = rEpi_{en}.load().to(cutlass.Float32)")
            else:
                _emit_epi_2d_load(w, ctx, en, eg, sn_expr)
        for en, eg in ctx.epi_1d_row_tensors:
            _emit_epi_1d_row_load(w, en, eg)
        for en, eg in ctx.epi_1d_col_direct_tensors:
            _emit_epi_1d_col_direct_load(w, en, eg)
        for en, _eg in ctx.epi_1d_col_smem_tensors:
            _emit_epi_1d_col_smem_load(w, en, sn_expr)
    for en, eg in ctx.epi_paired_inputs:
        w(f"rP_even_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
        w(f"rP_odd_{en} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
        w(f"col0_p = n_t * CTA_TILE_MNK[1] + {sn_expr} * 32")
        w("for _pi in cutlass.range_constexpr(32):")
        with w.block():
            w("cg_p = col0_p + _pi")
            w("if row_e < m_dim and cg_p < n_dim:")
            with w.block():
                w(f"rP_even_{en}[_pi] = {en}[(row_e, 2 * cg_p, l_t)].to(cutlass.Float32)")
                w(f"rP_odd_{en}[_pi] = {en}[(row_e, 2 * cg_p + 1, l_t)].to(cutlass.Float32)")
            w("else:")
            with w.block():
                w(f"rP_even_{en}[_pi] = cutlass.Float32(0.0)")
                w(f"rP_odd_{en}[_pi] = cutlass.Float32(0.0)")
        w(f"v_{en}_even = rP_even_{en}.load()")
        w(f"v_{en}_odd = rP_odd_{en}.load()")
    if not stream_pair_tma:
        for item in ctx.pre_items:
            k = item["idx"]
            w(f"rPre_{k} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
            w("for _i in cutlass.range_constexpr(32):")
            with w.block():
                w(f"rPre_{k}[_i] = pre_rval_{k}")
            w(f"v_pre_{k} = rPre_{k}.load()")
    single_plain_epi = (
        len(ctx.needed_vids) == 1
        and not ctx.quants
        and not ctx.post_blockreds
        and not ctx.bcolsum_ops
        and not ctx.picks
        and not ctx.pre_items
        and not ctx.extra_stores
        and not ctx.pair_stores
    )
    y_var_by_vid: dict[str, str] = {}
    if early_bcolsum or stream_pair_tma:
        y_var_by_vid[ctx.store.source] = "__chunked_tTR_rD__"
    else:
        for vid in ctx.needed_vids:
            el = ctx.epi_ls[vid]
            in_args = []
            for en, eg in el.inputs:
                if eg.pair_mode == "expand":
                    in_args.extend([f"v_{en}_even", f"v_{en}_odd"])
                else:
                    in_args.append(f"v_{en}")
            c_args = (
                ["acc_vec"]
                + in_args
                + [f"v_pre_{idx}" for idx, _ in el.prepass]
                + [
                    ctx.dscalar_vars.get(sn, f"s_dv_{sn}") if sn in ctx.dscalar_names else ctx.host_scalar_vars.get(sn, f"s_sc_{sn}")
                    for sn in ctx.slot_names if sn in el.scalars
                ]
            )
            yv = "y_vec" if single_plain_epi else f"y_vec_{vid}"
            y_var_by_vid[vid] = yv
            w(f"{yv} = {el.fn}({', '.join(c_args)})")
    for t, _ in ctx.taps:
        w("rTap = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
        w(f"rTap.store({y_var_by_vid[t.source]}.to(cutlass.Float32))")
        w(f"tTR_cSub_t = tTR_cMN_all[(None, None, None, sm, {sn_expr}, m_cta, n_t)]")
        w("for _i in cutlass.range_constexpr(cute.size(rTap)):")
        with w.block():
            w("if not cute.elem_less(tTR_cSub_t[_i], (m_dim, n_dim)):")
            with w.block():
                w("rTap[_i] = cutlass.Float32(0.0)")
        w(f"tap_m_{t.dest} = tap_update_{t.dest}(tap_m_{t.dest}, rTap.load())")
    can_reuse_rD_bf16 = (
        ctx.c_t is not None
        and not ctx.extra_tma_stores
        and g.values[ctx.store.dest].vtype.dtype.cutlass == "BFloat16"
    )
    hoisted_q = bool(ctx.tma_quant_specs or ctx.hoist_row_quant)

    def _emit_all_quant_sinks() -> None:
        quant_src_cache: dict[tuple[str, str | None, bool], str] = {}
        # Emit row-quant sinks before col-quant sinks when using BF16 SMEM staging so
        # non-shared row-quant sources (e.g. act) retire before col-quant register work.
        ordered_quant_specs = (
            sorted(
                ctx.quant_specs,
                key=lambda it: (0 if it[2].along == it[1].vtype.shape[1] else 1),
            )
            if ctx.use_col_smem_bf16 else ctx.quant_specs
        )
        for q, cgv, sgv, qfmt in ordered_quant_specs:
            rcut = q.round_to.cutlass if q.round_to is not None else None
            is_tma_q = q.out_codes in ctx.tma_quant_names
            is_row_q = (sgv.along == cgv.vtype.shape[1])
            use_bf16_src = (
                rcut == "BFloat16"
                and qfmt.nan
                and qfmt.vec == 32
                and (is_row_q or (is_tma_q and ctx.use_col_smem_bf16))
            )
            ckey = (q.source, rcut, use_bf16_src)
            if ckey not in quant_src_cache:
                if use_bf16_src and can_reuse_rD_bf16 and q.source == ctx.store.source:
                    quant_src_cache[ckey] = "tTR_rD"
                elif use_bf16_src:
                    rname = f"rQ_bf16_{q.source}"
                    quant_src_cache[ckey] = rname
                    w(f"{rname} = cute.make_rmem_tensor(tTR_rShape, cutlass.BFloat16)")
                    w(f"{rname}.store({y_var_by_vid[q.source]}.to(cutlass.BFloat16))")
                else:
                    rname = f"rQ_src_{q.source}_{rcut or 'f32'}"
                    quant_src_cache[ckey] = rname
                    w(f"{rname} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
                    if rcut is not None:
                        w(f"{rname}.store({y_var_by_vid[q.source]}.to(cutlass.{rcut}).to(cutlass.Float32))")
                    else:
                        w(f"{rname}.store({y_var_by_vid[q.source]}.to(cutlass.Float32))")
            _emit_tcgen05_quant_sink(
                w,
                q,
                cgv,
                sgv,
                qfmt,
                quant_src_cache[ckey],
                bool(g.batch),
                use_tma_q=is_tma_q,
                src_is_bf16=use_bf16_src,
                use_col_smem_bf16=ctx.use_col_smem_bf16,
                cta_n=ctx.cta_n,
                hoisted_q=hoisted_q,
                pack_sfd32=_use_pack_sfd32(ctx, q, cgv, sgv, qfmt),
                sn_expr=sn_expr,
            )

    defer_sC_wait_bar = False
    if ctx.c_t is not None:
        if ctx.use_tma_store:
            _tma_store_list = [(ctx.store, "tma_atom_c", "bSG_gC")] + [
                (es, f"tma_atom_c_{es.dest}", f"bSG_gC_{es.dest}") for es, _egv in ctx.extra_tma_stores
            ]
            _n_tma_st = len(_tma_store_list)
            use_pipe_1bar = bool(
                ctx.epi_1bar
                and _n_tma_st == 1
                and not ctx.piggyback_bcolsum
                and ctx.epi_stages >= 2
            )
            defer_sC_wait_bar = bool(
                (not use_pipe_1bar)
                and _n_tma_st == 1
                and not ctx.epi_1bar
                and not ctx.piggyback_bcolsum
                and not ctx.tma_quant_specs
                and (ctx.quants or ctx.picks or ctx.post_blockreds)
            )
            for _st_op, _tma_atom_sym, _bsg_gc_sym in _tma_store_list:
                if y_var_by_vid[_st_op.source] != "__chunked_tTR_rD__":
                    w(f"tTR_rD.store({y_var_by_vid[_st_op.source]}.to(self.c_dtype))")
                w("cute.copy(tiled_copy_r2s, tRS_rD, tRS_sC[(None, None, None, epi_stage_idx)])")
                if ctx.fuse_tma_q_with_c:
                    _emit_all_quant_sinks()
                if ctx.piggyback_bcolsum and not early_bcolsum:
                    for cb in ctx.bcolsum_ops:
                        _emit_bcolsum_reduce_scatter(w, cb, y_var_by_vid[cb.source])
                if has_fence_proxy:
                    w("if not self.allow_racy:")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                        if overlap_tma_epi:
                            w("cute.arch.sync_warp()")
                if overlap_tma_epi:
                    for en, _eg in ctx.tma_epi_tensors:
                        w(f"cute.arch.mbarrier_arrive(epi_in_empty_ptr_{en} + epi_in_cons_{en}.index)")
                        w(f"epi_in_cons_{en}.advance()")
                if use_pipe_1bar:
                    # Single-barrier pipelined TMA store: wait(EPI_STAGES - 2) before barrier guarantees
                    # next subtile's stage is free without a second epi_barrier (works for any sub_n).
                    _wait_n = 0 if ctx.fuse_tma_q_with_c else (ctx.epi_stages - 2)
                    if ctx.epi_elect or ctx.fuse_tma_q_with_c:
                        w("if warp_id == 0:")
                        with w.block():
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"cute.arch.cp_async_bulk_wait_group({_wait_n}, read=True)")
                    else:
                        w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
                        with w.block():
                            w(f"cute.arch.cp_async_bulk_wait_group({_wait_n}, read=True)")
                    w("self.epi_barrier.arrive_and_wait()")
                    if has_tma_commit:
                        if ctx.epi_elect or ctx.fuse_tma_q_with_c:
                            w("if warp_id == 0:")
                            with w.block():
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w(f"cute.copy({_tma_atom_sym}, bSG_sC_all[(None, epi_stage_idx)], {_bsg_gc_sym}[(None, sm, {sn_expr})])")
                                    if ctx.fuse_tma_q_with_c:
                                        for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
                                            oc = q.out_codes
                                            w(f"cute.copy(tma_atom_q_{oc}, bSG_sQ_{oc}[(None, q_stage_idx)], bSG_gQ_{oc}[(None, sm, {sn_expr})])")
                                    w("cute.arch.cp_async_bulk_commit_group()")
                        else:
                            w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
                            with w.block():
                                w(f"cute.copy({_tma_atom_sym}, bSG_sC_all[(None, epi_stage_idx)], {_bsg_gc_sym}[(None, sm, {sn_expr})])")
                                w("cute.arch.cp_async_bulk_commit_group()")
                    w("epi_stage_idx = epi_stage_idx + 1")
                    w("if epi_stage_idx == EPI_STAGES:")
                    with w.block():
                        w("epi_stage_idx = cutlass.Int32(0)")
                    if ctx.fuse_tma_q_with_c:
                        w("q_stage_idx = cutlass.Int32(1) - q_stage_idx")
                else:
                    w("self.epi_barrier.arrive_and_wait()")
                    if has_tma_commit:
                        _wait_expr = "1" if ctx.fuse_tma_q_with_c else "EPI_STAGES - 1"
                        if ctx.epi_elect or ctx.fuse_tma_q_with_c:
                            w("if warp_id == 0:")
                            with w.block():
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w(f"cute.copy({_tma_atom_sym}, bSG_sC_all[(None, epi_stage_idx)], {_bsg_gc_sym}[(None, sm, {sn_expr})])")
                                    if ctx.fuse_tma_q_with_c:
                                        for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
                                            oc = q.out_codes
                                            w(f"cute.copy(tma_atom_q_{oc}, bSG_sQ_{oc}[(None, q_stage_idx)], bSG_gQ_{oc}[(None, sm, {sn_expr})])")
                                    w("cute.arch.cp_async_bulk_commit_group()")
                                    if (not defer_sC_wait_bar) and (not ctx.epi_1bar or _n_tma_st > 1):
                                        w(f"cute.arch.cp_async_bulk_wait_group({_wait_expr}, read=True)")
                        else:
                            w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
                            with w.block():
                                w(f"cute.copy({_tma_atom_sym}, bSG_sC_all[(None, epi_stage_idx)], {_bsg_gc_sym}[(None, sm, {sn_expr})])")
                                w("cute.arch.cp_async_bulk_commit_group()")
                                if (not defer_sC_wait_bar) and (not ctx.epi_1bar or _n_tma_st > 1):
                                    w(f"cute.arch.cp_async_bulk_wait_group({_wait_expr}, read=True)")
                    if ctx.piggyback_bcolsum:
                        for cb in ctx.bcolsum_ops:
                            _emit_bcolsum_write(w, ctx, cb, sn_expr, writer_warp=1)
                    w("epi_stage_idx = epi_stage_idx + 1")
                    w("if epi_stage_idx == EPI_STAGES:")
                    with w.block():
                        w("epi_stage_idx = cutlass.Int32(0)")
                    if ctx.fuse_tma_q_with_c:
                        w("q_stage_idx = cutlass.Int32(1) - q_stage_idx")
                    if not defer_sC_wait_bar:
                        if ctx.epi_1bar and _n_tma_st == 1:
                            w(f"if cutlass.const_expr(sub_m * sub_n > EPI_STAGES) or cutlass.const_expr(sm == sub_m - 1 and {sn_expr} == sub_n - 1):")
                            with w.block():
                                if ctx.epi_elect:
                                    w("if warp_id == 0:")
                                    with w.block():
                                        w("with cute.arch.elect_one():")
                                        with w.block():
                                            w("cute.arch.cp_async_bulk_wait_group(0 if cutlass.const_expr(sub_m * sub_n <= EPI_STAGES) else EPI_STAGES - 1, read=True)")
                                else:
                                    w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
                                    with w.block():
                                        w("cute.arch.cp_async_bulk_wait_group(0 if cutlass.const_expr(sub_m * sub_n <= EPI_STAGES) else EPI_STAGES - 1, read=True)")
                                w("self.epi_barrier.arrive_and_wait()")
                        else:
                            w("self.epi_barrier.arrive_and_wait()")
        else:
            w(f"tTR_rD.store({y_var_by_vid[ctx.store.source]}.to(self.c_dtype))")
            w(f"tTR_gSub_C = tTR_gC_all[(None, None, None, sm, {sn_expr}, m_cta, n_t, l_t)]")
            w(f"tTR_cSub_C = tTR_cMN_all[(None, None, None, sm, {sn_expr}, m_cta, n_t)]")
            w("for _i in cutlass.range_constexpr(cute.size(tTR_rD)):")
            with w.block():
                w("if cute.elem_less(tTR_cSub_C[_i], (m_dim, n_dim)):")
                with w.block():
                    w("tTR_gSub_C[_i] = tTR_rD[_i]")
    for es, egv in ctx.extra_direct_stores:
        w(f"rDir_{es.dest} = cute.make_rmem_tensor(tTR_rShape, cutlass.{egv.vtype.dtype.cutlass})")
        w(f"rDir_{es.dest}.store({y_var_by_vid[es.source]}.to(cutlass.{egv.vtype.dtype.cutlass}))")
        w(f"col0_dir_{es.dest} = n_t * CTA_TILE_MNK[1] + {sn_expr} * 32")
        w(f"if row_e < m_dim and col0_dir_{es.dest} < n_dim:")
        with w.block():
            w("for _e in cutlass.range_constexpr(32):")
            with w.block():
                w(f"if col0_dir_{es.dest} + _e < n_dim:")
                with w.block():
                    w(f"mC_dir_{es.dest}[(row_e, col0_dir_{es.dest} + _e, l_t)] = rDir_{es.dest}[_e]")
    if ctx.use_compact_pair_tma:
        # Buffer 2 consecutive compact subtiles (16+16 = 32 cols) and flush via SMEM TMA store
        cp_half_by_src: dict[tuple[str, str], str] = {}
        for ps in ctx.pair_stores:
            pgv = g.values[ps.dest]
            pdt = pgv.vtype.dtype.cutlass
            w(f"rCP_half_{ps.dest} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.{pdt})")
            w(f"rCP_half_{ps.dest}.store({y_var_by_vid[ps.source]}.to(cutlass.{pdt}))")
            cp_half_by_src[(ps.source, pdt)] = f"rCP_half_{ps.dest}"
            w(f"if cutlass.const_expr({sn_expr} % 2 == 0):")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rCP_pair_{ps.dest}[_e] = rCP_half_{ps.dest}[_e]")
            w("else:")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rCP_pair_{ps.dest}[16 + _e] = rCP_half_{ps.dest}[_e]")
        for cq, cgv, sgv, qfmt in ctx.compact_quant_specs:
            oc = cq.out_codes
            os_ = cq.out_scales
            rcut = cq.round_to.cutlass if cq.round_to is not None else None
            reused_half = cp_half_by_src.get((cq.source, rcut)) if rcut is not None else None
            if reused_half is None:
                w(f"rCQ_half_{oc} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
                if rcut is not None:
                    w(f"rCQ_half_{oc}.store({y_var_by_vid[cq.source]}.to(cutlass.{rcut}).to(cutlass.Float32))")
                else:
                    w(f"rCQ_half_{oc}.store({y_var_by_vid[cq.source]}.to(cutlass.Float32))")
                src_elem = f"rCQ_half_{oc}[_e]"
            else:
                src_elem = f"{reused_half}[_e].to(cutlass.Float32)"
            w(f"if cutlass.const_expr({sn_expr} % 2 == 0):")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rf_cpair_{oc}[_e] = {src_elem}")
            w("else:")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rf_cpair_{oc}[16 + _e] = {src_elem}")
                w("a = cutlass.Float32(0.0)")
                w("for _e in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"a = cute.arch.fmax(a, rf_cpair_{oc}[_e], abs=True{qfmt.max_kw})")
                w(f"a = cute.arch.fmax(a, -a{qfmt.max_kw})")
                qfmt.scale_and_rescale(w)
                w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{qfmt.elem})")
                qfmt.codes(w, f"rf_cpair_{oc}", f"rq_{oc}", 32)
                w(f"sCq_2d_{oc} = cute.coalesce(sCq_{oc}[(None, None, cp_stage_idx)], target_profile=(1, 1))")
                w(f"cute.autovec_copy(rq_{oc}, cute.local_tile(sCq_2d_{oc}, (1, 32), (tidx, 0)))")
                w(f"q_col0_{oc} = n_t * (CTA_TILE_MNK[1] // 2) + ({sn_expr} // 2) * 32")
                w(f"n_half_{oc} = n_dim // 2")
                w(f"if row_e < m_dim and q_col0_{oc} < n_half_{oc}:")
                with w.block():
                    w(f"blk_n_{oc} = n_t * (CTA_TILE_MNK[1] // 64) + ({sn_expr} // 2)")
                    w(f"sfd_idx_{oc} = (m_cta * ((n_half_{oc} + 127) // 128) + (blk_n_{oc} // 4)) * 512 + (tidx % 32) * 16 + (tidx // 32) * 4 + (blk_n_{oc} % 4)")
                    w(f"mSFD_{os_}[sfd_idx_{oc}] = cutlass.Uint8(b)")
        w(f"if cutlass.const_expr({sn_expr} % 2 == 1):")
        with w.block():
            for ps in ctx.pair_stores:
                w(f"sCp_2d_{ps.dest} = cute.coalesce(sCp_{ps.dest}[(None, None, cp_stage_idx)], target_profile=(1, 1))")
                w(f"cute.autovec_copy(rCP_pair_{ps.dest}, cute.local_tile(sCp_2d_{ps.dest}, (1, 32), (tidx, 0)))")
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_proxy('async.shared', space='cta')")
            w("self.epi_barrier.arrive_and_wait()")
            w("if warp_id == 0:")
            with w.block():
                w("with cute.arch.elect_one():")
                with w.block():
                    for ps in ctx.pair_stores:
                        w(f"cute.copy(tma_atom_cp_{ps.dest}, bSG_sCp_{ps.dest}[(None, cp_stage_idx)], bSG_gCp_{ps.dest}[(None, sm, {sn_expr} // 2)])")
                    for cq, _cgv, _sgv, _qfmt in ctx.compact_quant_specs:
                        oc = cq.out_codes
                        w(f"cute.copy(tma_atom_cq_{oc}, bSG_sCq_{oc}[(None, cp_stage_idx)], bSG_gCq_{oc}[(None, sm, {sn_expr} // 2)])")
                    w("cute.arch.cp_async_bulk_commit_group()")
                    w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
            w("cp_stage_idx = cutlass.Int32(1) - cp_stage_idx")
            w("self.epi_barrier.arrive_and_wait()")
    else:
        for ps in ctx.pair_stores:
            pgv = g.values[ps.dest]
            pdt = pgv.vtype.dtype.cutlass
            if ps.pair_mode == "compact":
                w(f"rCP_{ps.dest} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.{pdt})")
                w(f"rCP_{ps.dest}.store({y_var_by_vid[ps.source]}.to(cutlass.{pdt}))")
                w(f"col0_cp_{ps.dest} = n_t * (CTA_TILE_MNK[1] // 2) + {sn_expr} * 16")
                w(f"if row_e < m_dim and col0_cp_{ps.dest} + 16 <= n_dim // 2:")
                with w.block():
                    div_cp = max(1, min(16, 128 // pgv.vtype.dtype.width))
                    off_cp = f"(l_t * m_dim + row_e) * (n_dim // 2) + col0_cp_{ps.dest}" if g.batch else f"row_e * (n_dim // 2) + col0_cp_{ps.dest}"
                    w(f"dst_cp_{ps.dest} = cute.make_tensor(mP_pair_{ps.dest}.iterator + cute.assume({off_cp}, divby={div_cp}), cute.make_layout(16))")
                    w(f"cute.autovec_copy(rCP_{ps.dest}, dst_cp_{ps.dest})")
                if ctx.partial_tiles:
                    w("else:")
                    with w.block():
                        w(f"if row_e < m_dim and col0_cp_{ps.dest} < n_dim // 2:")
                        with w.block():
                            w("for _e in cutlass.range_constexpr(16):")
                            with w.block():
                                w(f"if col0_cp_{ps.dest} + _e < n_dim // 2:")
                                with w.block():
                                    w(f"mP_pair_{ps.dest}[(row_e, col0_cp_{ps.dest} + _e, l_t)] = rCP_{ps.dest}[_e]")
            elif ps.pair_mode == "expand":
                w(f"rEP_{ps.dest} = cute.make_rmem_tensor(cute.make_layout(64), cutlass.{pdt})")
                w(f"rEP_{ps.dest}.store({y_var_by_vid[ps.source]}.to(cutlass.{pdt}))")
                w(f"col0_ep_{ps.dest} = (n_t * CTA_TILE_MNK[1] + {sn_expr} * 32) * 2")
                w(f"if row_e < m_dim and col0_ep_{ps.dest} + 64 <= n_dim * 2:")
                with w.block():
                    div_ep = max(1, min(64, 128 // pgv.vtype.dtype.width))
                    off_ep = f"(l_t * m_dim + row_e) * (n_dim * 2) + col0_ep_{ps.dest}" if g.batch else f"row_e * (n_dim * 2) + col0_ep_{ps.dest}"
                    w(f"dst_ep_{ps.dest} = cute.make_tensor(mP_pair_{ps.dest}.iterator + cute.assume({off_ep}, divby={div_ep}), cute.make_layout(64))")
                    w(f"cute.autovec_copy(rEP_{ps.dest}, dst_ep_{ps.dest})")
                if ctx.partial_tiles:
                    w("else:")
                    with w.block():
                        w(f"if row_e < m_dim and col0_ep_{ps.dest} < n_dim * 2:")
                        with w.block():
                            w("for _e in cutlass.range_constexpr(64):")
                            with w.block():
                                w(f"if col0_ep_{ps.dest} + _e < n_dim * 2:")
                                with w.block():
                                    w(f"mP_pair_{ps.dest}[(row_e, col0_ep_{ps.dest} + _e, l_t)] = rEP_{ps.dest}[_e]")
    if not ctx.piggyback_bcolsum:
        for cb in ctx.bcolsum_ops:
            _emit_bcolsum_reduce_scatter(w, cb, y_var_by_vid[cb.source])
            w("self.epi_barrier.arrive_and_wait()")
            _emit_bcolsum_write(w, ctx, cb, sn_expr, writer_warp=0)
            w("self.epi_barrier.arrive_and_wait()")
    if not ctx.use_compact_pair_tma:
        for cq, cgv, sgv, qfmt in ctx.compact_quant_specs:
            oc = cq.out_codes
            os_ = cq.out_scales
            rcut = cq.round_to.cutlass if cq.round_to is not None else None
            w(f"rCQ_half_{oc} = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)")
            if rcut is not None:
                w(f"rCQ_half_{oc}.store({y_var_by_vid[cq.source]}.to(cutlass.{rcut}).to(cutlass.Float32))")
            else:
                w(f"rCQ_half_{oc}.store({y_var_by_vid[cq.source]}.to(cutlass.Float32))")
            w(f"if cutlass.const_expr({sn_expr} % 2 == 0):")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rf_cpair_{oc}[_e] = rCQ_half_{oc}[_e]")
            w("else:")
            with w.block():
                w("for _e in cutlass.range_constexpr(16):")
                with w.block():
                    w(f"rf_cpair_{oc}[16 + _e] = rCQ_half_{oc}[_e]")
                w("a = cutlass.Float32(0.0)")
                w("for _e in cutlass.range_constexpr(32):")
                with w.block():
                    w(f"a = cute.arch.fmax(a, rf_cpair_{oc}[_e], abs=True{qfmt.max_kw})")
                w(f"a = cute.arch.fmax(a, -a{qfmt.max_kw})")
                qfmt.scale_and_rescale(w)
                w(f"rq_{oc} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{qfmt.elem})")
                qfmt.codes(w, f"rf_cpair_{oc}", f"rq_{oc}", 32)
                w(f"q_col0_{oc} = n_t * (CTA_TILE_MNK[1] // 2) + ({sn_expr} // 2) * 32")
                w(f"n_half_{oc} = n_dim // 2")
                w(f"if row_e < m_dim and q_col0_{oc} < n_half_{oc}:")
                with w.block():
                    divby = min(qfmt.vec, 128 // qfmt.bits)
                    off_cq = f"(l_t * m_dim + row_e) * n_half_{oc} + q_col0_{oc}" if g.batch else f"row_e * n_half_{oc} + q_col0_{oc}"
                    w(f"dst_{oc} = cute.make_tensor(mQ_{oc}.iterator + cute.assume({off_cq}, divby={divby}), cute.make_layout(32))")
                    w(f"cute.autovec_copy(rq_{oc}, dst_{oc})")
                    w(f"blk_n_{oc} = n_t * (CTA_TILE_MNK[1] // 64) + ({sn_expr} // 2)")
                    w(f"sfd_idx_{oc} = (m_cta * ((n_half_{oc} + 127) // 128) + (blk_n_{oc} // 4)) * 512 + (tidx % 32) * 16 + (tidx // 32) * 4 + (blk_n_{oc} % 4)")
                    w(f"mSFD_{os_}[sfd_idx_{oc}] = cutlass.Uint8(b)")
    if not ctx.fuse_tma_q_with_c:
        _emit_all_quant_sinks()
        if ctx.tma_quant_specs:
            w("if not self.allow_racy:")
            with w.block():
                w("cute.arch.fence_proxy('async.shared', space='cta')")
            w("self.epi_barrier.arrive_and_wait()")
            w("if warp_id == 0:")
            with w.block():
                w("with cute.arch.elect_one():")
                with w.block():
                    for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
                        oc = q.out_codes
                        w(f"cute.copy(tma_atom_q_{oc}, bSG_sQ_{oc}[(None, q_stage_idx)], bSG_gQ_{oc}[(None, sm, {sn_expr})])")
                    w("cute.arch.cp_async_bulk_commit_group()")
                    w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
            w("q_stage_idx = cutlass.Int32(1) - q_stage_idx")
            w("self.epi_barrier.arrive_and_wait()")
    f32_sink_cache: dict[str, str] = {}
    for pk in ctx.picks:
        if pk.source not in f32_sink_cache:
            rname = f"rSink_{pk.source}"
            f32_sink_cache[pk.source] = rname
            w(f"{rname} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
            w(f"{rname}.store({y_var_by_vid[pk.source]}.to(cutlass.Float32))")
        o = pk.out
        w(f"# fused pick sink: {pk.source} at {pk.index} -> {o}")
        w(f"if pick_in_tile_{o} and pick_sub_sn_{o} == {sn_expr}:")
        with w.block():
            w("for _e in cutlass.range_constexpr(32):")
            with w.block():
                w(f"p_val_{o} = cutlass.Float32(cutlass.select_(pick_sub_off_{o} == _e, {f32_sink_cache[pk.source]}[_e], p_val_{o}))")
    for b in ctx.post_blockreds:
        per = int(g.values[b.out].vtype.vec)
        subs_per_blk = per // 32
        if b.source not in f32_sink_cache:
            rname = f"rSink_{b.source}"
            f32_sink_cache[b.source] = rname
            w(f"{rname} = cute.make_rmem_tensor(tTR_rShape, cutlass.Float32)")
            w(f"{rname}.store({y_var_by_vid[b.source]}.to(cutlass.Float32))")
        if subs_per_blk < ctx.cta_n // 32:
            w(f"if cutlass.const_expr({sn_expr} > 0 and {sn_expr} % {subs_per_blk} == 0):")
            with w.block():
                _emit_tcgen05_blockred_init(w, b)
        _emit_tcgen05_blockred_subtile(w, b, f32_sink_cache[b.source], ctx.blk_run, sn_expr=sn_expr, subs_per_blk=subs_per_blk)
        if subs_per_blk < ctx.cta_n // 32:
            w(f"if cutlass.const_expr(({sn_expr} + 1) % {subs_per_blk} == 0):")
            with w.block():
                _emit_tcgen05_blockred_finish(w, b, per, f"n_t * (CTA_TILE_MNK[1] // {per}) + ({sn_expr} // {subs_per_blk})")
    if defer_sC_wait_bar:
        if ctx.epi_elect:
            w("if warp_id == 0:")
            with w.block():
                w("with cute.arch.elect_one():")
                with w.block():
                    w("cute.arch.cp_async_bulk_wait_group(EPI_STAGES - 1, read=True)")
        else:
            w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
            with w.block():
                w("cute.arch.cp_async_bulk_wait_group(EPI_STAGES - 1, read=True)")
        w("self.epi_barrier.arrive_and_wait()")


def _emit_tcgen05_epilogue_role(
    w: W,
    ctx: _Tcgen05EpiCtx,
    rs: Any,
    *,
    emit_role_regs: Callable[[W, int], None],
    emit_tile_loop_open: Callable[[W, bool], None],
    emit_tile_coords: Callable[[W], None],
    emit_tile_loop_advance: Callable[[W], None],
    print_extra_step: Callable[[W, Any], None],
) -> None:
    """Emit the complete epilogue role schedule (warps 0..3, 128 threads)."""
    g = ctx.g
    epi_steps = rs.per_tile_epilogue
    has_wait_acc = any(st.op == "wait" and st.target == "acc" for st in epi_steps)
    has_wait_ld = any(st.op == "wait_tmem_ld" for st in epi_steps)
    has_rel_acc = any(st.op == "release" and st.target == "acc" for st in epi_steps)
    has_fence_proxy = any(st.op == "fence_proxy" for st in epi_steps)
    has_tma_commit = any(st.op == "tma_store_commit" for st in epi_steps)
    has_tail_tma_wait = any(st.op == "tma_store_wait" for st in rs.tail)

    w("# ---- Role 3: Epilogue Warps (warps 0..3, 128 threads)")
    w(f"if warp_id < {ctx.epi_role.warps}:")
    with w.block():
        emit_role_regs(w, ctx.epi_role.regs)
        w("epi_tile = bh.compute_epilogue_tile_shape(CTA_TILE_MNK, USE_2CTA, self.c_layout, self.c_dtype)")
        w("tCtAcc_epi_all = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)")
        w("tmem_load_atom = bh.get_tmem_load_op(CTA_TILE_MNK, self.c_layout, self.c_dtype, self.acc_dtype, epi_tile, USE_2CTA)")
        w("tiled_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tCtAcc_epi_all[(None, None, 0, 0, 0)])")
        w("thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)")
        w("tTR_tAcc_all = thr_copy_t2r.partition_S(tCtAcc_epi_all)")
        if ctx.use_tma_store:
            w("copy_atom_r2s = bh.get_smem_store_op(self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r)")
            w("tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)")
            w("thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)")
            w("tRS_sC = thr_copy_r2s.partition_D(sC)")
            w("")
            w("tTR_rShape = thr_copy_t2r.partition_D(sC[(None, None, 0)]).shape")
            w("tTR_rAcc = cute.make_rmem_tensor(tTR_rShape, self.acc_dtype)")
            w("tTR_rD = cute.make_rmem_tensor(tTR_rShape, self.c_dtype)")
            w("tRS_rD = tiled_copy_r2s.retile(tTR_rD)")
            w("")
            w("gC_epi_all = cute.flat_divide(gC_all, epi_tile)")
            w("bSG_sC_all, bSG_gC_all = cpasync.tma_partition(tma_atom_c, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(gC_epi_all, 0, 2))")
            for es, _egv in ctx.extra_tma_stores:
                w(f"gC_epi_all_{es.dest} = cute.flat_divide(gC_all_{es.dest}, epi_tile)")
                w(f"bSG_sC_all_{es.dest}, bSG_gC_all_{es.dest} = cpasync.tma_partition(tma_atom_c_{es.dest}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(gC_epi_all_{es.dest}, 0, 2))")
        elif ctx.c_t is not None:
            w("gC_epi_all = cute.flat_divide(gC_all, epi_tile)")
            w("tTR_gC_all = thr_copy_t2r.partition_D(gC_epi_all)")
            w("tTR_rShape = thr_copy_t2r.partition_D(gC_epi_all[(None, None, 0, 0, 0, 0, 0)]).shape")
            w("tTR_rAcc = cute.make_rmem_tensor(tTR_rShape, self.acc_dtype)")
            w("tTR_rD = cute.make_rmem_tensor(tTR_rShape, self.c_dtype)")
        else:
            w("cMN_all = cute.flat_divide(cute.local_tile(cute.make_identity_tensor((m_dim, n_dim)), (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None)), epi_tile)")
            w("tTR_cMN_all = thr_copy_t2r.partition_D(cMN_all)")
            w("tTR_rShape = thr_copy_t2r.partition_D(cMN_all[(None, None, 0, 0, 0, 0)]).shape")
            w("tTR_rAcc = cute.make_rmem_tensor(tTR_rShape, self.acc_dtype)")
        if ctx.c_t is not None and ((not ctx.use_tma_store) or ctx.scalar_epi_tensors or ctx.taps):
            w("cMN_all = cute.flat_divide(cute.local_tile(cute.make_identity_tensor((m_dim, n_dim)), (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None)), epi_tile)")
            w("tTR_cMN_all = thr_copy_t2r.partition_D(cMN_all)")
        seen_rcp: set[str] = set()
        for _q, _cgv, _sgv, _fmt in ctx.quant_specs + ctx.compact_quant_specs:
            if _fmt.rcp not in seen_rcp:
                seen_rcp.add(_fmt.rcp)
                _fmt.constants(w)
        for en, _eg in ctx.scalar_epi_tensors:
            w(f"gEpi_all_{en} = cute.flat_divide(cute.local_tile({en}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None)), epi_tile)")
            w(f"tTR_gEpi_all_{en} = thr_copy_t2r.partition_D(gEpi_all_{en})")
        for en, _eg in ctx.tma_epi_tensors:
            w(f"gEpiIn_all_{en} = cute.flat_divide(cute.local_tile(tma_tensor_epi_{en}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None)), epi_tile)")
            w(f"bSG_sEpiIn_{en}, bSG_gEpiIn_all_{en} = cpasync.tma_partition(tma_atom_epi_{en}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sEpiIn_{en}, 0, 2), cute.group_modes(gEpiIn_all_{en}, 0, 2))")
            w(f"tTR_sEpiIn_{en} = thr_copy_t2r.partition_D(sEpiIn_{en})")
            w(f"epi_in_prod_{en} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
            w(f"epi_in_cons_{en} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
        hoist_q_all = bool(ctx.tma_quant_specs or ctx.hoist_row_quant)
        pack_sfd32_specs = [
            (q, cgv, sgv, qfmt) for q, cgv, sgv, qfmt in ctx.quant_specs
            if _use_pack_sfd32(ctx, q, cgv, sgv, qfmt)
        ]
        has_direct_row_q = any(
            (sgv.along == cgv.vtype.shape[1])
            and qfmt.vec == 32
            and (q.out_codes not in ctx.tma_quant_names)
            and (cgv.vtype.major == cgv.vtype.shape[1])
            for q, cgv, sgv, qfmt in ctx.quant_specs
        )
        if ctx.tma_quant_specs:
            for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
                oc = q.out_codes
                w(f"gQ_all_{oc} = cute.flat_divide(cute.local_tile(tma_tensor_q_{oc}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None)), (128, 32))")
                w(f"bSG_sQ_{oc}, bSG_gQ_all_{oc} = cpasync.tma_partition(tma_atom_q_{oc}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sQ_{oc}, 0, 2), cute.group_modes(gQ_all_{oc}, 0, 2))")
            w("q_stage_idx = cutlass.Int32(0)")
        if hoist_q_all:
            w("q_m_tiles_sf = (m_dim + 127) // 128")
            w("q_n_tiles_sf = (n_dim + 127) // 128")
            w("q_tidx_sf = (tidx % 32) * 16 + (tidx // 32) * 4")
            for q, _cgv, _sgv, _qfmt in pack_sfd32_specs:
                oc = q.out_codes
                os_ = q.out_scales
                w(f"sfd32_{oc} = cute.make_tensor(cute.recast_ptr(mSFD_{os_}.iterator, dtype=cutlass.Uint32), cute.make_layout(cute.size(mSFD_{os_}) // 4))")
            if ctx.use_col_smem_bf16:
                w("q_lane_h = tidx % 32")
                w("q_swz_w_h = (q_lane_h >> 1) & 3")
                w("q_g_col_h = q_lane_h >> 3")
                w("q_row_i_h = q_lane_h & 7")
                w("q_swz_r_h = q_g_col_h ^ ((q_row_i_h >> 1) & 3)")
                w("q_wrow_h = warp_id * 32 + q_row_i_h")
                w("q_col_lane_sf = q_lane_h * 16 + warp_id")
        if ctx.use_expand_pair_tma:
            for en, _eg in ctx.epi_paired_inputs:
                w(f"gEpIn_all_{en} = cute.flat_divide(cute.local_tile(tma_tensor_ep_in_{en}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1] * 2), (None, None, None)), (128, 64))")
                w(f"bSG_sEpIn_{en}, bSG_gEpIn_all_{en} = cpasync.tma_partition(tma_atom_ep_in_{en}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sEpIn_{en}, 0, 2), cute.group_modes(gEpIn_all_{en}, 0, 2))")
                w(f"ep_in_prod_{en} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                w(f"ep_in_cons_{en} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
            for ps in ctx.pair_stores:
                w(f"gEpOut_all_{ps.dest} = cute.flat_divide(cute.local_tile(tma_tensor_ep_out_{ps.dest}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1] * 2), (None, None, None)), (128, 64))")
                w(f"bSG_sEpOut_{ps.dest}, bSG_gEpOut_all_{ps.dest} = cpasync.tma_partition(tma_atom_ep_out_{ps.dest}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sEpOut_{ps.dest}, 0, 2), cute.group_modes(gEpOut_all_{ps.dest}, 0, 2))")
            w("ep_out_stage = cutlass.Int32(0)")
        if ctx.use_compact_pair_tma:
            for ps in ctx.pair_stores:
                w(f"gCp_all_{ps.dest} = cute.flat_divide(cute.local_tile(tma_tensor_cp_{ps.dest}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1] // 2), (None, None, None)), (128, 32))")
                w(f"bSG_sCp_{ps.dest}, bSG_gCp_all_{ps.dest} = cpasync.tma_partition(tma_atom_cp_{ps.dest}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sCp_{ps.dest}, 0, 2), cute.group_modes(gCp_all_{ps.dest}, 0, 2))")
            for cq, _cgv, _sgv, _qfmt in ctx.compact_quant_specs:
                oc = cq.out_codes
                w(f"gCq_all_{oc} = cute.flat_divide(cute.local_tile(tma_tensor_cq_{oc}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1] // 2), (None, None, None)), (128, 32))")
                w(f"bSG_sCq_{oc}, bSG_gCq_all_{oc} = cpasync.tma_partition(tma_atom_cq_{oc}, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sCq_{oc}, 0, 2), cute.group_modes(gCq_all_{oc}, 0, 2))")
            w("cp_stage_idx = cutlass.Int32(0)")
        for en, _eg in ctx.epi_1d_tensors:
            w(f"ext_{en} = cute.size({en}, mode=[0])")
        for sn in ctx.dscalar_names:
            w(f"{ctx.dscalar_vars.get(sn, f's_dv_{sn}')} = {sn}[cutlass.Int32(0)]")
        for sn in ctx.host_scalar_names:
            sc_dt = ctx.g.values[sn].vtype.dtype.cutlass
            w(f"{ctx.host_scalar_vars.get(sn, f's_sc_{sn}')} = cutlass.{sc_dt}({sn})")
        for b in ctx.all_blockreds:
            w(f"nblk_dim_{b.out} = cute.size(mR_{b.out}, mode=[1])")
        if ctx.needs_neg_epi:
            w('NEG_EPI = cutlass.Float32(float("-inf"))')
        for t, _ in ctx.taps:
            w(f"tap_m_{t.dest} = cutlass.Float32(0.0)")
        w("sub_m = cute.size(tCtAcc_epi_all, mode=[2])")
        w("sub_n = cute.size(tCtAcc_epi_all, mode=[3])")
        w("acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, ACC_STAGES)")
        if ctx.use_tma_store:
            w("epi_stage_idx = cutlass.Int32(0)")
        emit_tile_loop_open(w, True)
        with w.block():
            emit_tile_coords(w)
            if ctx.is_split_k:
                sk_n = "SPLIT_K" if ctx.split_k_static is not None else "l_dim"
                w(f"sk_base = k_tiles // {sk_n}")
                w(f"sk_rem = k_tiles - sk_base * {sk_n}")
                w("k_len = sk_base + cutlass.select_(l_t < sk_rem, cutlass.Int32(1), cutlass.Int32(0))")
            if getattr(ctx, "is_multicast", False):
                w("m_cta = m_cl * CTA_GROUP_N + cta_v")
            else:
                w("m_cta = m_cl * CLUSTER_MNK[0] + cta_rank")
            for en, _eg in ctx.tma_epi_tensors:
                w(f"bSG_gEpiIn_{en} = bSG_gEpiIn_all_{en}[(None, None, None, m_cta, n_t, l_t)]")
                w("if warp_id == 0:")
                with w.block():
                    w(f"cute.arch.mbarrier_wait(epi_in_empty_ptr_{en} + epi_in_prod_{en}.index, epi_in_prod_{en}.phase)")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w(f"cute.arch.mbarrier_arrive_and_expect_tx(epi_in_full_ptr_{en} + epi_in_prod_{en}.index, tx_bytes_epi_{en})")
                    w(f"cute.copy(tma_atom_epi_{en}, bSG_gEpiIn_{en}[(None, 0, 0)], bSG_sEpiIn_{en}[(None, epi_in_prod_{en}.index)], tma_bar_ptr=epi_in_full_ptr_{en} + epi_in_prod_{en}.index)")
                    w(f"epi_in_prod_{en}.advance()")
            if ctx.epi_1d_col_smem_tensors and ctx.use_tma_store and ctx.cta_n == 128:
                # Prefetch 1D column vectors into registers before acc_pipe.consumer_wait
                # to hide global load latency behind MMA execution.
                w("col_g_v = n_t * CTA_TILE_MNK[1] + tidx")
                for en, _eg in ctx.epi_1d_col_smem_tensors:
                    if ctx.partial_tiles:
                        w(f"col_reg_{en} = cutlass.Float32(0.0)")
                        w(f"if col_g_v < ext_{en}:")
                        with w.block():
                            w(f"col_reg_{en} = {en}[(col_g_v, l_t)].to(cutlass.Float32)")
                    else:
                        w(f"col_reg_{en} = {en}[(col_g_v, l_t)].to(cutlass.Float32) if col_g_v < ext_{en} else cutlass.Float32(0.0)")
            if has_wait_acc:
                w("acc_pipe.consumer_wait(acc_cons)")
            w("tTR_tAcc = tTR_tAcc_all[(None, None, None, None, None, acc_cons.index)]")
            if ctx.use_tma_store:
                w("bSG_gC = bSG_gC_all[(None, None, None, m_cta, n_t, l_t)]")
                for es, _egv in ctx.extra_tma_stores:
                    w(f"bSG_gC_{es.dest} = bSG_gC_all_{es.dest}[(None, None, None, m_cta, n_t, l_t)]")
            if ctx.epi_1d_col_smem_tensors:
                if ctx.use_tma_store and ctx.cta_n == 128:
                    for en, _eg in ctx.epi_1d_col_smem_tensors:
                        w(f"sColVec_{en}[tidx] = col_reg_{en}")
                    w("self.epi_barrier.arrive_and_wait()")
                else:
                    w("self.epi_barrier.arrive_and_wait()")
                    for en, _eg in ctx.epi_1d_col_smem_tensors:
                        w("for _ci in cutlass.range_constexpr(CTA_TILE_MNK[1] // 128):")
                        with w.block():
                            w("col_loc = _ci * 128 + tidx")
                            w("col_g_v = n_t * CTA_TILE_MNK[1] + col_loc")
                            if ctx.partial_tiles:
                                w(f"sColVec_{en}[col_loc] = cutlass.Float32(0.0)")
                                w(f"if col_g_v < ext_{en}:")
                                with w.block():
                                    w(f"sColVec_{en}[col_loc] = {en}[(col_g_v, l_t)].to(cutlass.Float32)")
                            else:
                                w(f"sColVec_{en}[col_loc] = {en}[(col_g_v, l_t)].to(cutlass.Float32) if col_g_v < ext_{en} else cutlass.Float32(0.0)")
                    w("self.epi_barrier.arrive_and_wait()")
            for q, _cgv, _sgv, _qfmt in ctx.tma_quant_specs:
                oc = q.out_codes
                w(f"bSG_gQ_{oc} = bSG_gQ_all_{oc}[(None, None, None, m_cta, n_t, l_t)]")
            if hoist_q_all:
                w("q_col_tile = n_t * CTA_TILE_MNK[1]")
                if ctx.cta_n % 128 == 0:
                    b_row_pfx = "l_t * q_m_tiles_sf * q_n_tiles_sf * 512 + " if g.batch else ""
                    w(f"q_row_sfd_base = {b_row_pfx}(m_cta * q_n_tiles_sf + n_t * (CTA_TILE_MNK[1] // 128)) * 512 + q_tidx_sf")
                    if pack_sfd32_specs:
                        w("q_row_sfd_base32 = q_row_sfd_base >> 2")
                    if ctx.use_col_smem_bf16:
                        b_col_pfx = "l_t * q_n_tiles_sf * q_m_tiles_sf * 512 + " if g.batch else ""
                        w(f"q_col_sfd_base = {b_col_pfx}((n_t * (CTA_TILE_MNK[1] // 128)) * q_m_tiles_sf + m_cta) * 512 + q_col_lane_sf")
            if ctx.use_expand_pair_tma:
                for en, _eg in ctx.epi_paired_inputs:
                    w(f"bSG_gEpIn_{en} = bSG_gEpIn_all_{en}[(None, None, None, m_cta, n_t, l_t)]")
                    w("if warp_id == 0:")
                    with w.block():
                        w(f"cute.arch.mbarrier_wait(ep_in_empty_ptr_{en} + ep_in_prod_{en}.index, ep_in_prod_{en}.phase)")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w(f"cute.arch.mbarrier_arrive_and_expect_tx(ep_in_full_ptr_{en} + ep_in_prod_{en}.index, tx_bytes_ep_in_{en})")
                        w(f"cute.copy(tma_atom_ep_in_{en}, bSG_gEpIn_{en}[(None, 0, 0)], bSG_sEpIn_{en}[(None, ep_in_prod_{en}.index)], tma_bar_ptr=ep_in_full_ptr_{en} + ep_in_prod_{en}.index)")
                        w(f"ep_in_prod_{en}.advance()")
                for ps in ctx.pair_stores:
                    w(f"bSG_gEpOut_{ps.dest} = bSG_gEpOut_all_{ps.dest}[(None, None, None, m_cta, n_t, l_t)]")
            if ctx.use_compact_pair_tma:
                for ps in ctx.pair_stores:
                    w(f"bSG_gCp_{ps.dest} = bSG_gCp_all_{ps.dest}[(None, None, None, m_cta, n_t, l_t)]")
                for cq, _cgv, _sgv, _qfmt in ctx.compact_quant_specs:
                    oc = cq.out_codes
                    w(f"bSG_gCq_{oc} = bSG_gCq_all_{oc}[(None, None, None, m_cta, n_t, l_t)]")

            w("for sm in cutlass.range_constexpr(sub_m):")
            with w.block():
                if hoist_q_all:
                    w("q_row_base = m_cta * CTA_TILE_MNK[0] + sm * 128")
                    w("q_row_t = q_row_base + tidx")
                    if has_direct_row_q:
                        w("q_dst_row_base = (l_t * m_dim + q_row_t) * n_dim + q_col_tile" if g.batch else "q_dst_row_base = q_row_t * n_dim + q_col_tile")
                    for q, _cgv, _sgv, _qfmt in pack_sfd32_specs:
                        w(f"sfd_w_{q.out_codes} = cutlass.Uint32(0)")
                    if ctx.use_col_smem_bf16:
                        w("q_row0_w = q_row_base + warp_id * 32")
                if ctx.needs_row_e:
                    w("row_e = m_cta * CTA_TILE_MNK[0] + sm * 128 + tidx")
                for en, eg in ctx.epi_1d_row_tensors:
                    dt_c = eg.vtype.dtype.cutlass
                    w(f"row_val_{en} = cutlass.{dt_c}(0)")
                    w(f"if row_e < ext_{en}:")
                    with w.block():
                        w(f"row_val_{en} = {en}[(row_e, l_t)]")
                row_1d_names = {en for en, _ in ctx.epi_1d_row_tensors}
                if ctx.picks:
                    w("pick_col_base = n_t * CTA_TILE_MNK[1]")
                for pk in ctx.picks:
                    w(f"pick_tgt_{pk.out} = cutlass.Int32(-1)")
                    w("if row_e < m_dim:")
                    with w.block():
                        if pk.index in row_1d_names:
                            w(f"pick_tgt_{pk.out} = cutlass.Int32(row_val_{pk.index})")
                        else:
                            w(f"pick_tgt_{pk.out} = cutlass.Int32({pk.index}[(row_e, l_t)])")
                    w(f"pick_in_tile_{pk.out} = (row_e < m_dim) and (pick_tgt_{pk.out} >= pick_col_base) and (pick_tgt_{pk.out} < pick_col_base + CTA_TILE_MNK[1]) and (pick_tgt_{pk.out} < n_dim)")
                    w(f"pick_tile_off_{pk.out} = pick_tgt_{pk.out} - pick_col_base")
                    w(f"pick_sub_sn_{pk.out} = pick_tile_off_{pk.out} >> 5")
                    w(f"pick_sub_off_{pk.out} = pick_tile_off_{pk.out} & 31")
                    w(f"p_val_{pk.out} = NEG_EPI")
                for b in ctx.post_blockreds:
                    _emit_tcgen05_blockred_init(w, b)
                for cq, _cgv, _sgv, _fmt in ctx.compact_quant_specs:
                    w(f"rf_cpair_{cq.out_codes} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Float32)")
                if ctx.use_compact_pair_tma:
                    for ps in ctx.pair_stores:
                        pdt = g.values[ps.dest].vtype.dtype.cutlass
                        w(f"rCP_pair_{ps.dest} = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{pdt})")
                if ctx.pre_items:
                    pre_per = int(ctx.pre_items[0]["per"])
                    for item in ctx.pre_items[1:]:
                        if int(item["per"]) != pre_per:
                            raise EmitError("E-SHAPE", f"{g.name}: multiple prepass block_rstd widths ({pre_per}, {item['per']}) not supported on tcgen05", g.where, "use uniform block_rstd width")
                    pre_subs = pre_per // 32
                    w(f"# 2-pass TMEM read per {pre_per}-col block: Pass 1 computes block_rstd, Pass 2 applies spread + epilogue")
                    w(f"for gb in cutlass.range_constexpr(sub_n // {pre_subs}):")
                    with w.block():
                        for item in ctx.pre_items:
                            k = item["idx"]
                            for w_i in (0, 1):
                                for q_i in (0, 1, 2, 3):
                                    w(f"pre_{k}_s_w{w_i}_q{q_i} = cutlass.Float32(0.0)")
                        w(f"for sb in cutlass.range_constexpr({pre_subs}):")
                        with w.block():
                            w(f"cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sm, gb * {pre_subs} + sb)], tTR_rAcc)")
                            for item in ctx.pre_items:
                                k = item["idx"]
                                for w_i, q_i, offs in _tcgen05_warp_run_offsets(ctx.blk_run):
                                    w("part_p = cutlass.Float32(0.0)")
                                    for e_i, off in enumerate(offs):
                                        w(f"x_p = tTR_rAcc[{off}]")
                                        plines, pres = _expr.emit_tensorssa_lines(
                                            item["inner"],
                                            {"acc": "x_p"},
                                            prefix=f"pr{k}_{w_i}_{q_i}_{e_i}_",
                                            contract=None,
                                            scalar_all=True,
                                        )
                                        for ln in plines:
                                            w(ln)
                                        w(f"part_p = part_p + {pres}")
                                    w(f"pre_{k}_s_w{w_i}_q{q_i} = pre_{k}_s_w{w_i}_q{q_i} + part_p")
                        for item in ctx.pre_items:
                            k = item["idx"]
                            w(f"pre_{k}_w0 = (pre_{k}_s_w0_q0 + pre_{k}_s_w0_q2) + (pre_{k}_s_w0_q1 + pre_{k}_s_w0_q3)")
                            w(f"pre_{k}_w1 = (pre_{k}_s_w1_q0 + pre_{k}_s_w1_q2) + (pre_{k}_s_w1_q1 + pre_{k}_s_w1_q3)")
                            w(f"pre_{k}_tot = pre_{k}_w0 + pre_{k}_w1")
                            w(f"pre_rval_{k} = cute.math.rsqrt(pre_{k}_tot * cutlass.Float32(1.0 / {pre_per}) + cutlass.Float32({item['eps']!r}), fastmath=True)")
                            for b in item["outs"]:
                                o = b.out
                                w(f"blk_idx_{o} = n_t * (CTA_TILE_MNK[1] // {pre_per}) + gb")
                                w(f"if row_e < m_dim and blk_idx_{o} < nblk_dim_{o}:")
                                with w.block():
                                    w(f"mR_{o}[(row_e, blk_idx_{o}, l_t)] = pre_rval_{k}")
                        w(f"for sb in cutlass.range_constexpr({pre_subs}):")
                        with w.block():
                            _emit_subtile_body(
                                w,
                                ctx,
                                f"(gb * {pre_subs} + sb)",
                                has_wait_ld=has_wait_ld,
                                has_rel_acc=has_rel_acc,
                                has_fence_proxy=has_fence_proxy,
                                has_tma_commit=has_tma_commit,
                            )
                else:
                    w("for sn in cutlass.range_constexpr(sub_n):")
                    with w.block():
                        _emit_subtile_body(
                            w,
                            ctx,
                            "sn",
                            has_wait_ld=has_wait_ld,
                            has_rel_acc=has_rel_acc,
                            has_fence_proxy=has_fence_proxy,
                            has_tma_commit=has_tma_commit,
                        )
                for pk in ctx.picks:
                    o = pk.out
                    w(f"if pick_in_tile_{o} and p_val_{o} != NEG_EPI:")
                    with w.block():
                        w(f"mP_{o}[(row_e, l_t)] = p_val_{o}")
                for b in ctx.post_blockreds:
                    per = int(g.values[b.out].vtype.vec)
                    subs_per_blk = per // 32
                    if subs_per_blk == ctx.cta_n // 32:
                        _emit_tcgen05_blockred_finish(w, b, per, "n_t")
            if not ctx.early_acc_rel:
                if has_wait_ld and not ctx.tma_epi_tensors:
                    if not ctx.use_tma_store:
                        w("if not self.allow_racy:")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_load()")
                    else:
                        w("cute.arch.fence_view_async_tmem_load()")
                if has_rel_acc:
                    w("acc_pipe.consumer_release(acc_cons)")
            w("acc_cons.advance()")
            emit_tile_loop_advance(w)
        for t, _ in ctx.taps:
            w(f"tap_flush_{t.dest}(tap_m_{t.dest}, {t.dest})")
        for en, _eg in ctx.tma_epi_tensors:
            w("if warp_id == 0:")
            with w.block():
                w("for _tail_s in cutlass.range_constexpr(2):")
                with w.block():
                    w(f"cute.arch.mbarrier_wait(epi_in_empty_ptr_{en} + epi_in_prod_{en}.index, epi_in_prod_{en}.phase)")
                    w(f"epi_in_prod_{en}.advance()")
        if ctx.use_expand_pair_tma:
            for en, _eg in ctx.epi_paired_inputs:
                w("if warp_id == 0:")
                with w.block():
                    w("for _tail_s in cutlass.range_constexpr(2):")
                    with w.block():
                        w(f"cute.arch.mbarrier_wait(ep_in_empty_ptr_{en} + ep_in_prod_{en}.index, ep_in_prod_{en}.phase)")
                        w(f"ep_in_prod_{en}.advance()")
        for st in rs.tail:
            if st.op == "tma_store_wait" and (ctx.use_tma_store or ctx.use_expand_pair_tma or ctx.use_compact_pair_tma or bool(ctx.tma_quant_specs)) and has_tail_tma_wait:
                if ctx.epi_elect or ctx.use_expand_pair_tma or ctx.use_compact_pair_tma or bool(ctx.tma_quant_specs):
                    w("if warp_id == 0:")
                    with w.block():
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w(f"cute.arch.cp_async_bulk_wait_group({st.wait_group}, read=True)")
                else:
                    w("if warp_id == 0 and cute.arch.lane_idx() == 0:")
                    with w.block():
                        w(f"cute.arch.cp_async_bulk_wait_group({st.wait_group}, read=True)")
                w("self.epi_barrier.arrive_and_wait()")
            elif (st.op in ("named_barrier", "cluster_sync", "tmem_dealloc") and st.target in ("init", "exit", "done", "tAcc")) or st.op == "pdl_launch":
                continue
            else:
                print_extra_step(w, st)
