# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM10x ``tcgen05`` 16-warp pipelined 5-MMA KV-outer causal GQA attention backward kernel emitter (Layer 5).

Contains the SharedStorage layout, TMA loader warp, 2-CTA peer-relay warp, 5-MMA warp
(1-CTA & 2-CTA pipelined), and flat C-ABI host launcher. Dispatched from ``attn_bwd/__init__.py``.
"""
from __future__ import annotations

from contextlib import nullcontext

from ....base import CARDS, TARGETS, default_card_for
from ...sm12x.gemm import _W
from ....ws import Tcgen05Spec
from ....ws.tcgen05_attn_bwd import (
    attn_bwd_smem_layout_bytes,
    attn_bwd_tile_shape,
    attn_bwd_reg_budget,
)
from .ptx import (
    _SMEM_DESC_HI_SW128,
    emit_bwd_mma_ptx_helpers,
    emit_bwd_ptx_helpers,
    emit_persistent_tile_preamble,
)
from .roles import (
    emit_compute_wg,
    emit_dq_reduce_wg,
)

LOG2_E_F32 = 1.4426950408889634


def _resolve_bwd_num_sms(tc_spec: Tcgen05Spec, num_sms: int | None = None) -> int:
    """Resolve target/card SM count for persistent backward cluster capping (default 148 on sm_100*)."""
    if num_sms is not None:
        if isinstance(num_sms, bool) or not isinstance(num_sms, int) or num_sms <= 0:
            raise ValueError(f"emit_bwd_kernel: num_sms must be a positive int or None, got {num_sms!r}")
        return int(num_sms)
    meta = dict(getattr(tc_spec, "meta", ()) or ())
    for key in ("max_active_clusters", "num_sms"):
        val = meta.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    tgt_key = str(getattr(tc_spec, "target", "") or "")
    tgt = TARGETS.get(tgt_key)
    if tgt is not None and int(tgt.num_sms) > 0:
        return int(tgt.num_sms)
    card_key = default_card_for(tgt_key)
    if card_key in CARDS and int(CARDS[card_key].num_sms) > 0:
        return int(CARDS[card_key].num_sms)
    return 148


def emit_bwd_kernel(
    w: _W,
    *,
    head_dim: int,
    cta_group: int,
    q_stages: int,
    nondet_dq: bool,
    pack_factor: int,
    pack_gqa_5d: bool,
    use_spt: bool,
    allow_racy: bool,
    tc_spec: Tcgen05Spec,
    fast_exp2_mode: str = "none",
    dq_fp16: bool = False,
    dq_fp16_prescale: float = 32.0,
    fixed_shift_bwd: bool = False,
    causal: bool = True,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    score_mod: object | None = None,
    block_mask: bool = False,
    mask_mod: object | None = None,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    persistent: bool = True,
    dq_chunk_cols: int = 16,
    nondet_grid_mode: str = "auto",
    use_pdl: bool = False,
    num_sms: int | None = None,
    qkv_dtype: str = "bfloat16",
) -> Tcgen05Spec:
    """Emit the 16-warp ``setmaxnreg`` Stage A (1-CTA) / Stage B (2-CTA) v2.6 backward module."""
    if qkv_dtype not in ("bfloat16", "float16"):
        raise ValueError(f"emit_bwd_kernel: qkv_dtype must be 'bfloat16' or 'float16', got {qkv_dtype!r}")
    is_f16 = qkv_dtype == "float16"
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    bm_cl, bn_q, bd = attn_bwd_tile_shape(head_dim, cta_group=cta_group)
    is_2cta = (cta_group == 2)
    split_p_ds = (not is_2cta and bd == 64)
    full_tile_d64 = split_p_ds
    layout_info = attn_bwd_smem_layout_bytes(bd, q_stages, cta_group=cta_group)
    do_stages = layout_info["do_stages"]
    upper_pad_bytes = layout_info["upper_pad_bytes"]
    eff_dq_chunk_cols = 8 if (is_2cta and (not dq_fp16) and int(dq_chunk_cols) == 8) else 16
    dq_stages = 4 if eff_dq_chunk_cols == 8 else 2
    eff_nondet_grid = ("head_major" if causal else "kv_fastest") if nondet_grid_mode == "auto" else str(nondet_grid_mode)
    use_head_major = bool(nondet_dq and eff_nondet_grid == "head_major")
    dq_chunk_cols = eff_dq_chunk_cols
    has_sb = bool(score_bias) or bool(score_bias_grad)
    has_sm = (
        (float(softcap or 0.0) > 0.0) or bool(alibi) or (score_mod is not None)
        or (mask_mod is not None) or bool(key_mask) or bool(head_bias) or has_sb
    )
    regs_dq, regs_c0, regs_c1, regs_wg3 = attn_bwd_reg_budget(
        head_dim=bd, cta_group=cta_group, nondet_dq=nondet_dq, has_score_mod=has_sm, has_score_bias=has_sb, persistent=persistent,
    )
    rmap = tc_spec.res_map()
    q_desc_stride = (bn_q * bd * 2) >> 4
    do_desc_stride = (bn_q * bd * 2) >> 4

    # Flat C-ABI parameter lists
    host_params = [
        "q: cute.Tensor",
        "k: cute.Tensor",
        "v: cute.Tensor",
        "do: cute.Tensor",
        "lse_log2: cute.Tensor",
        "delta: cute.Tensor",
        "dq_accum: cute.Tensor",
        "dk: cute.Tensor",
        "dv: cute.Tensor",
    ]
    if not nondet_dq:
        host_params.append("dq_sem: cute.Tensor")
    if block_mask:
        host_params.append("q_num_blocks: cute.Tensor")
        host_params.append("q_indices: cute.Tensor")
        if not nondet_dq:
            host_params.append("q_sem_ranks: cute.Tensor")
    if doc_mask:
        host_params.append("doc_id: cute.Tensor")
    if key_mask:
        host_params.append("key_mask: cute.Tensor")
    if head_bias:
        host_params.append("head_bias: cute.Tensor")
    if score_bias:
        host_params.append("score_bias: cute.Tensor")
    if score_bias_grad:
        host_params.append("d_score_bias: cute.Tensor")
    host_params.extend([
        "batch_size: Int32",
        "t_len: Int32",
        "h_q: Int32",
        "h_kv: Int32",
        "sm_scale: Float32",
    ])
    if block_mask:
        host_params.extend(["bm_b_stride: Int32", "bm_h_stride: Int32", "n_kv_blocks: Int32"])
    if score_bias:
        host_params.extend(["sb_b_div: Int32", "sb_b_stride: Int32", "sb_h_stride: Int32", "sb_q_stride: Int32"])
    host_params_str = ", ".join(host_params)

    kern_params = [
        "tma_k: cute.CopyAtom", "mK: cute.Tensor",
        "tma_v: cute.CopyAtom", "mV: cute.Tensor",
        "tma_q: cute.CopyAtom", "mQ: cute.Tensor",
        "tma_do: cute.CopyAtom", "mDO: cute.Tensor",
    ]
    if is_2cta:
        kern_params.extend([
            "tma_kt: cute.CopyAtom", "mKt: cute.Tensor",
            "tma_qt: cute.CopyAtom", "mQt: cute.Tensor",
            "tma_dot: cute.CopyAtom", "mDOt: cute.Tensor",
        ])
    kern_params.extend([
        "tma_dk: cute.CopyAtom", "mDK: cute.Tensor",
        "tma_dv: cute.CopyAtom", "mDV: cute.Tensor",
        "lse_log2: cute.Tensor",
        "delta: cute.Tensor",
        "dq_accum: cute.Tensor",
    ])
    if not nondet_dq:
        kern_params.append("dq_sem: cute.Tensor")
    if block_mask:
        kern_params.extend(["q_num_blocks: cute.Tensor", "q_indices: cute.Tensor"])
        if not nondet_dq:
            kern_params.append("q_sem_ranks: cute.Tensor")
    if doc_mask:
        kern_params.append("doc_id: cute.Tensor")
    if key_mask:
        kern_params.append("key_mask: cute.Tensor")
    if head_bias:
        kern_params.append("head_bias: cute.Tensor")
    if score_bias:
        kern_params.append("score_bias: cute.Tensor")
    if score_bias_grad:
        kern_params.append("d_score_bias: cute.Tensor")
    kern_params.extend([
        "mma_ss: cute.TiledMma",
        "mma_ts: cute.TiledMma",
        "mma_dq: cute.TiledMma",
        "lay_kv_a: cute.ComposedLayout",
        "lay_q_bk: cute.ComposedLayout",
        "lay_do_bk: cute.ComposedLayout",
        "lay_ds_mn: cute.ComposedLayout",
        "lay_dkv_epi: cute.ComposedLayout",
    ])
    if is_2cta:
        kern_params.extend([
            "lay_kt_b: cute.ComposedLayout",
            "lay_qt_b: cute.ComposedLayout",
        ])
    else:
        kern_params.extend([
            "lay_k_mn: cute.ComposedLayout",
            "lay_q_bmn: cute.ComposedLayout",
            "lay_do_bmn: cute.ComposedLayout",
        ])
    kern_params.extend([
        "batch_size: Int32",
        "t_len: Int32",
        "h_q: Int32",
        "h_kv: Int32",
        "sm_scale: Float32",
        "swz_shift: Int32",
        "gqa_group_in: Int32",
        "n_packs_in: Int32",
        "pack_heads_in: Int32",
        "np_shift_in: Int32",
    ])
    if block_mask:
        kern_params.extend(["bm_b_stride: Int32", "bm_h_stride: Int32", "n_kv_blocks: Int32"])
    if score_bias:
        kern_params.extend(["sb_b_div: Int32", "sb_b_stride: Int32", "sb_h_stride: Int32", "sb_q_stride: Int32"])
    if persistent:
        kern_params.extend([
            "h_grid_in: Int32",
            "bh_grid_in: Int32",
            "h_mul_in: Uint32",
            "h_rshift_in: Int32",
            "bh_mul_in: Uint32",
            "bh_rshift_in: Int32",
            "step_wn_in: Int32",
            "step_rem_in: Int32",
        ])

    kern_args = [
        "tma_k", "gK",
        "tma_v", "gV",
        "tma_q", "gQ",
        "tma_do", "gDO",
    ]
    if is_2cta:
        kern_args.extend(["tma_kt", "gKt", "tma_qt", "gQt", "tma_dot", "gDOt"])
    kern_args.extend(["tma_dk", "gDK", "tma_dv", "gDV", "lse_log2", "delta", "dq_accum"])
    if not nondet_dq:
        kern_args.append("dq_sem")
    if block_mask:
        kern_args.extend(["q_num_blocks", "q_indices"])
        if not nondet_dq:
            kern_args.append("q_sem_ranks")
    if doc_mask:
        kern_args.append("doc_id")
    if key_mask:
        kern_args.append("key_mask")
    if head_bias:
        kern_args.append("head_bias")
    if score_bias:
        kern_args.append("score_bias")
    if score_bias_grad:
        kern_args.append("d_score_bias")
    kern_args.extend(["mma_ss", "mma_ts", "mma_dq", "lay_kv_a", "lay_q_bk", "lay_do_bk", "lay_ds_mn", "lay_dkv_epi"])
    if is_2cta:
        kern_args.extend(["lay_kt_b", "lay_qt_b"])
    else:
        kern_args.extend(["lay_k_mn", "lay_q_bmn", "lay_do_bmn"])
    kern_args.extend(["batch_size", "t_len", "h_q", "h_kv", "sm_scale", "swz_shift", "gqa_group", "n_packs", "pack_heads", "np_shift"])
    if block_mask:
        kern_args.extend(["bm_b_stride", "bm_h_stride", "n_kv_blocks"])
    if score_bias:
        kern_args.extend(["sb_b_div", "sb_b_stride", "sb_h_stride", "sb_q_stride"])
    if persistent:
        kern_args.extend(["h_grid", "bh_grid", "h_mul", "h_rshift", "bh_mul", "bh_rshift", "step_wn", "step_rem"])

    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    w("")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"BM_KV_CL = {bm_cl}")
    w(f"BN_Q = {bn_q}")
    w(f"BD = {bd}")
    w(f"CTA_GROUP = {cta_group}")
    w(f"Q_STAGES = {q_stages}")
    w(f"DO_STAGES = {do_stages}")
    w(f"TMEM_COLS = {tc_spec.tmem_cols}")
    w(f"TC_THREADS = {tc_spec.total_threads}")
    w(f"REGS_DQ = {regs_dq}")
    w(f"REGS_COMPUTE = {regs_c0}")
    w(f"REGS_WG3 = {regs_wg3}")
    w("REGS_EMPTY = 24")
    w(f"DQ_CHUNK_COLS = {dq_chunk_cols}")
    w(f"Q_DESC_STRIDE = {q_desc_stride}")
    w(f"DO_DESC_STRIDE = {do_desc_stride}")
    w(f"PACK_FACTOR = {pack_factor}")
    w(f"PACK_GQA_5D = {bool(pack_gqa_5d)!r}")
    w(f"USE_SPT = {use_spt!r}")
    w(f"NONDET_DQ = {bool(nondet_dq)!r}")
    w(f"CAUSAL = {bool(causal)!r}")
    w(f"DQ_FP16 = {bool(dq_fp16)!r}")
    w(f"FIXED_SHIFT_BWD = {bool(fixed_shift_bwd)!r}")
    if use_pdl:
        w("USE_PDL = True")
    w("")
    sm_ops: frozenset[str] = frozenset()
    sm_vars: frozenset[str] = frozenset()
    if score_mod is not None or mask_mod is not None:
        from ....score_mod import simplify_score_expr, uses_ops, uses_vars

        if score_mod is not None:
            sm_opt, _ = simplify_score_expr(score_mod)
            sm_diff_tmp, _ = simplify_score_expr(sm_opt.diff_score())
            sm_ops = uses_ops(sm_opt) | uses_ops(sm_diff_tmp)
            sm_vars = uses_vars(sm_opt) | uses_vars(sm_diff_tmp)
        if mask_mod is not None:
            sm_ops = sm_ops | uses_ops(mask_mod)
            sm_vars = sm_vars | uses_vars(mask_mod)
    need_head_idx = bool(alibi or ("head" in sm_vars) or head_bias or score_bias)
    emit_bwd_ptx_helpers(
        w,
        is_2cta=is_2cta,
        nondet_dq=nondet_dq,
        fast_exp2_mode=fast_exp2_mode,
        dq_fp16=dq_fp16,
        emit_tanh=(float(softcap) > 0.0 or ("tanh" in sm_ops)),
        emit_lg2=("log2" in sm_ops),
        emit_score_bias=bool(score_bias),
        emit_score_bias_grad=bool(score_bias_grad),
        emit_fast_div=bool(persistent),
        qkv_dtype=qkv_dtype,
    )
    emit_bwd_mma_ptx_helpers(w, bm_cl=bm_cl, bn_q=bn_q, bd=bd, is_2cta=is_2cta, qkv_dtype=qkv_dtype)

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({', '.join(kern_params)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, bidy, batch = cute.arch.block_idx()")
            w("warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            if is_2cta:
                w("cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())")
                w("is_leader = (cta_rank == Int32(0))")
            else:
                w("cta_rank = Int32(0)")
            w("if warp_id == 13:")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_k)")
                w("cpasync.prefetch_descriptor(tma_v)")
                w("cpasync.prefetch_descriptor(tma_q)")
                w("cpasync.prefetch_descriptor(tma_do)")
                if is_2cta:
                    w("cpasync.prefetch_descriptor(tma_kt)")
                    w("cpasync.prefetch_descriptor(tma_qt)")
                    w("cpasync.prefetch_descriptor(tma_dot)")
                w("cpasync.prefetch_descriptor(tma_dk)")
                w("cpasync.prefetch_descriptor(tma_dv)")
            w("")
            # ---- SharedStorage: lower MMA operand buffers FIRST (> 130,048 B),
            # then upper-half sLSE / sdPsum / sdQaccum, then mbarriers!
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                w(f"sK: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_kv_a.outer)], 128]")
                w(f"sV: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_kv_a.outer)], 128]")
                if is_2cta:
                    w(f"sKt: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_kt_b.outer)], 128]")
                w(f"sQ: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_q_bk.outer)], 128]")
                if is_2cta:
                    w(f"sQt: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_qt_b.outer)], 128]")
                w(f"sDO: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_do_bk.outer)], 128]")
                if is_2cta:
                    w(f"sDOt: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_qt_b.outer)], 128]")
                w(f"sDS: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_ds_mn.outer)], 128]")
                if is_2cta:
                    # 16 KiB peer exchange staging buffer (128 KV x 64 Q BF16/FP16)
                    w(f"sdS_xchg: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, 8192], 128]")
                if upper_pad_bytes > 0:
                    w(f"upper_pad: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, {upper_pad_bytes // 2}], 128]")
                # Upper 128 KiB SMEM half (> 130,048 B): sLSE, sdPsum, sdQaccum
                if fixed_shift_bwd:
                    w("tmem_buf: cute.struct.MemRange[Int32, 1]")
                w("sLSE: cute.struct.Align[cute.struct.MemRange[Float32, 256], 128]")
                w("sdPsum: cute.struct.Align[cute.struct.MemRange[Float32, 256], 128]")
                if doc_mask:
                    w("sDocQ: cute.struct.Align[cute.struct.MemRange[Int32, 128], 128]")
                if full_tile_d64:
                    w("sdQaccum: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 4 * 128 * DQ_CHUNK_COLS], 128]")
                else:
                    w(f"sdQaccum: cute.struct.Align[cute.struct.MemRange[Float32, {dq_stages} * 128 * DQ_CHUNK_COLS], 128]")
                # Mbarriers & TMEM pointer slot (v2.4: k/v/kt/dot/xchg pipes eliminated!)
                w("q_bars: cute.struct.MemRange[Int64, Q_STAGES * 2]")
                w("do_bars: cute.struct.MemRange[Int64, DO_STAGES * 2]")
                if is_2cta:
                    w("qt_bars: cute.struct.MemRange[Int64, 2]")
                    w("xchg_rx_mbar: cute.struct.MemRange[Int64, 1]")
                    w("ds_cl_mbar: cute.struct.MemRange[Int64, 1]")
                    w("tmem_dealloc_mbar: cute.struct.MemRange[Int64, 1]")
                if not fixed_shift_bwd:
                    w("lse_bars: cute.struct.MemRange[Int64, 4]")
                w("dpsum_bars: cute.struct.MemRange[Int64, 4]")
                w("st_bars: cute.struct.MemRange[Int64, 2]")
                w("dpt_bars: cute.struct.MemRange[Int64, 2]")
                w("pt_bars: cute.struct.MemRange[Int64, 2]")
                w("dst_bars: cute.struct.MemRange[Int64, 2]")
                w("ds_bars: cute.struct.MemRange[Int64, 2]")
                w("dq_bars: cute.struct.MemRange[Int64, 2]")
                w("dv_bars: cute.struct.MemRange[Int64, 2]")
                w("dk_bars: cute.struct.MemRange[Int64, 2]")
                if persistent:
                    w("epi_done_mbar: cute.struct.MemRange[Int64, 1]")
                if not fixed_shift_bwd:
                    w("tmem_buf: cute.struct.MemRange[Int32, 1]")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            w("")
            if is_2cta:
                w("cta_layout = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_ss.thr_id.shape,))")
                w("cta_layout_1 = cute.make_layout((1, 1, 1, 1))")
                w(f"tx_kv = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_kv_a, (None, None, None, 0))) * 2")
                w(f"tx_kt = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_kt_b, (None, None, None, 0))) * 2")
                w(f"tx_q = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_q_bk, (None, None, None, 0))) * 2")
                w(f"tx_do = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_do_bk, (None, None, None, 0))) * 2")
                w(f"tx_qt = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_qt_b, (None, None, None, 0))) * 2")
                w("tx_do_both = tx_do + tx_qt")
                # v2.4: 1 elected thread per warp -> 32x less mbarrier contention!
                comp_thr = 16    # 8 compute warps/CTA x 2 CTAs
                dq_thr = 8       # 4 dq_reduce warps/CTA x 2 CTAs
            else:
                w("cta_layout = cute.make_layout((1, 1, 1, 1))")
                w("cta_layout_1 = cta_layout")
                w(f"tx_kv = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_kv_a, (None, None, None, 0)))")
                w(f"tx_q = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_q_bk, (None, None, None, 0)))")
                w(f"tx_do = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_do_bk, (None, None, None, 0)))")
                comp_thr = 8     # 8 compute warps
                dq_thr = 4       # 4 dq_reduce warps

            def _emit_pipe(pname: str, bar_field: str, kind: str, stages_expr: str, prod_cnt: int = 1, cons_cnt: int = 1, tx_expr: str = "", cl_expr: str = "cta_layout") -> None:
                if kind == "tma_umma":
                    w(f"{pname} = pipeline.PipelineTmaUmma.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                    w(f"    tx_count={tx_expr}, cta_layout_vmnk={cl_expr}, defer_sync=True,")
                    w(")")
                elif kind == "tma_async":
                    w(f"{pname} = pipeline.PipelineTmaAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cons_cnt}),")
                    w(f"    tx_count={tx_expr}, cta_layout_vmnk={cl_expr}, enable_multicast_signaling=True, defer_sync=True,")
                    w(")")
                elif kind == "async_umma":
                    w(f"{pname} = pipeline.PipelineAsyncUmma.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w(f"    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {prod_cnt}),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                    w(f"    cta_layout_vmnk={cl_expr}, defer_sync=True,")
                    w(")")
                elif kind == "umma_async":
                    w(f"{pname} = pipeline.PipelineUmmaAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cons_cnt}),")
                    w(f"    cta_layout_vmnk={cl_expr}, defer_sync=True,")
                    w(")")
                else:
                    w(f"{pname} = pipeline.PipelineAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
                    w(f"    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {prod_cnt}),")
                    w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cons_cnt}),")
                    w("    defer_sync=True,")
                    w(")")

            _emit_pipe("q_pipe", "q_bars", "tma_umma", "Q_STAGES", tx_expr="tx_q")
            _emit_pipe("do_pipe", "do_bars", "tma_umma", "DO_STAGES", tx_expr="tx_do_both" if is_2cta else "tx_do")
            if is_2cta:
                _emit_pipe("qt_pipe", "qt_bars", "tma_umma", "1", tx_expr="tx_qt")
            if is_2cta or persistent:
                w("if tidx == Int32(0):")
                with w.block():
                    if is_2cta:
                        w("cute.arch.mbarrier_init(storage.xchg_rx_mbar.data_ptr(), Int32(1))")
                        w("cute.arch.mbarrier_init(storage.ds_cl_mbar.data_ptr(), Int32(2))")
                    if persistent:
                        w("cute.arch.mbarrier_init(storage.epi_done_mbar.data_ptr(), Int32(1))")
            # Split CTA-local async TMA bulk stats pipes (512 B each; enable_multicast_signaling=True -> 256 // 32 = 8 lane-0 arrivals!)
            if not fixed_shift_bwd:
                _emit_pipe("lse_pipe", "lse_bars", "tma_async", "2", cons_cnt=256, tx_expr="512", cl_expr="cta_layout_1")
            _emit_pipe("dpsum_pipe", "dpsum_bars", "tma_async", "2", cons_cnt=256, tx_expr="512", cl_expr="cta_layout_1")
            _emit_pipe("st_pipe", "st_bars", "umma_async", "1", cons_cnt=comp_thr)
            _emit_pipe("dpt_pipe", "dpt_bars", "umma_async", "1", cons_cnt=comp_thr)
            _emit_pipe("pt_pipe", "pt_bars", "async_umma", "1", prod_cnt=comp_thr)
            _emit_pipe("dst_pipe", "dst_bars", "async_umma", "1", prod_cnt=comp_thr)
            _emit_pipe("ds_pipe", "ds_bars", "async_umma", "1", prod_cnt=comp_thr)
            _emit_pipe("dq_pipe", "dq_bars", "umma_async", "1", cons_cnt=dq_thr)
            _emit_pipe("dv_pipe", "dv_bars", "umma_async", "1", cons_cnt=comp_thr)
            _emit_pipe("dk_pipe", "dk_bars", "umma_async", "1", cons_cnt=comp_thr)
            w("")
            if is_2cta:
                w("tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=TC_THREADS)")
                w("tmem = utils.TmemAllocator(")
                w("    storage.tmem_buf.data_ptr(),")
                w("    barrier_for_retrieve=tmem_bar,")
                w("    allocator_warp_id=12,")
                w("    is_two_cta=True,")
                w("    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr(),")
                w(")")
                w("cute.arch.mbarrier_init_fence()")
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            else:
                # 1-CTA: warps 14..15 early-exit immediately after prologue sync (freeing 2 warp-scheduler slots + regs!),
                # while active warps 0..13 (448 threads) use NamedBarrier(2, 448) for TMEM & NamedBarrier(4, 448) for exit!
                w("tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=448)")
                w("bar_exit = pipeline.NamedBarrier(barrier_id=4, num_threads=448)")
                w("tmem = utils.TmemAllocator(")
                w("    storage.tmem_buf.data_ptr(),")
                w("    barrier_for_retrieve=tmem_bar,")
                w("    allocator_warp_id=12,")
                w("    is_two_cta=False,")
                w(")")
                w("cute.arch.mbarrier_init_fence()")
                w("cute.arch.sync_threads()")
                w("if warp_id >= 14:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_EMPTY)")
                    w("_warp_exit()")
            w("tmem.allocate(TMEM_COLS)")
            w("tmem.relinquish_alloc_permit()")
            w("tmem.wait_for_alloc()")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("")
            cyclic_qb = bool((not causal) and nondet_dq and (not block_mask))

            # Helper: zero-MUFU.RCP shift-based tile coordinates (precomputed shifts from host!)
            def _emit_tile_coords_v2(*, need_kv_cta: bool = False, need_hq_start: bool = False) -> None:
                need_bh = need_kv_cta or need_hq_start or block_mask
                w("n_kv_tiles = cute.ceil_div(t_len, BM_KV_CL)")
                w("gqa_group = gqa_group_in")
                w("n_packs = n_packs_in")
                w("pack_heads = pack_heads_in")
                if pack_gqa_5d:
                    w("h_q_pairs = h_q >> Int32(1)")
                    w("gqa_pairs = gqa_group >> Int32(1)")
                if persistent:
                    # O(1) Granlund-Montgomery exact integer division (mul.hi.u32 + shr.u32, zero MUFU.RCP,
                    # zero serial while loop for arbitrary non-pow2 H >= 1 / B >= 1): heads vary fastest ->
                    # 8x less L2 dQ contention, zero wave quantization, and strictly monotone work_n_ord -> deadlock-free det!
                    if need_bh:
                        w("batch = cutlass.select_(h_mul_in == Uint32(0), rem_bh, Int32(_mulhi_u32(Uint32(rem_bh), h_mul_in) >> Uint32(h_rshift_in)))")
                        w("h_linear = rem_bh - batch * h_grid_in")
                    w("work_n_desc = work_n_ord")
                else:
                    if use_head_major:
                        # Nondet causal (1-CTA & 2-CTA): heads fastest on bidx (less dQ L2 atomic contention), work_n on bidy!
                        w("work_n_desc = bidy")
                    else:
                        w("cluster_x = bidx >> Int32(1)" if is_2cta else "cluster_x = bidx")
                        w("work_n_desc = cluster_x >> swz_shift")
                if use_spt:
                    w("work_n = n_kv_tiles - Int32(1) - work_n_desc")
                else:
                    w("work_n = work_n_desc")
                if need_bh:
                    if not persistent:
                        if use_head_major:
                            w("h_linear = bidx >> Int32(1)" if is_2cta else "h_linear = bidx")
                        else:
                            w("h_in_sec = cluster_x & ((Int32(1) << swz_shift) - Int32(1))")
                            w("h_linear = (bidy << swz_shift) + h_in_sec")
                    if pack_factor == 0:
                        w("h_kv_idx = h_linear")
                    else:
                        w("h_kv_idx = (h_linear >> np_shift_in) if (np_shift_in >= Int32(0)) else (h_linear // n_packs)")
                if block_mask:
                    w("qb_end = (t_len + Int32(127)) >> Int32(7)")
                    w("bm_row = cute.arch.make_warp_uniform((batch * bm_b_stride + h_kv_idx * bm_h_stride) * n_kv_blocks + work_n)")
                    w("n_qb = cute.arch.make_warp_uniform(q_num_blocks[bm_row])")
                    w("qb_start = Int32(0)")
                    w("total_steps = n_qb" if pack_factor == 1 else "total_steps = pack_heads * n_qb")
                elif pack_gqa_5d:
                    w("qb_start = work_n * Int32(2 * CTA_GROUP)" if causal else "qb_start = Int32(0)")
                    w("qb_end = (t_len + Int32(63)) >> Int32(6)")
                    w("n_qb = cutlass.max(Int32(0), qb_end - qb_start)")
                    w("total_steps = n_qb" if pack_factor != 0 else "total_steps = pack_heads * n_qb")
                else:
                    w("qb_start = work_n * Int32(CTA_GROUP)" if causal else "qb_start = Int32(0)")
                    w("qb_end = (t_len + Int32(127)) >> Int32(7)")
                    w("n_qb = cutlass.max(Int32(0), qb_end - qb_start)")
                    w("total_steps = n_qb" if pack_factor == 1 else "total_steps = pack_heads * n_qb")
                if need_hq_start:
                    if pack_gqa_5d:
                        w("h_q_start = h_kv_idx * gqa_pairs" if pack_factor == 0 else "h_q_start = h_linear")
                    elif pack_factor == 1:
                        w("h_q_start = h_linear")
                    else:
                        w("pack_idx = h_linear - h_kv_idx * n_packs")
                        w("h_q_start = h_kv_idx * gqa_group + pack_idx * pack_heads")
                if need_kv_cta:
                    w("kv_blk_cta = cute.arch.make_warp_uniform(work_n * Int32(CTA_GROUP) + cta_rank)")
                    w("k_start = cute.arch.make_warp_uniform(kv_blk_cta * Int32(128))")

            # ==================================================================
            # Warpgroup 3 (warps 12..15): fine-grained per-warp USETMAXREG split
            #   Active TMA/MMA[/Relay] = 88 (D=64) / 104 (D=128); Empty warp(s) = 24 (0x18)!
            # ==================================================================
            w("if warp_id >= 12:")
            with w.block():
                # ---- Warp 13: TMA loader (K, V, [Kt], Q, [Qt], dO, [dOt], async 1D bulk sLSE/sdPsum)
                w("if warp_id == 13:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_WG3)")
                    if not persistent:
                        _emit_tile_coords_v2(need_hq_start=True)
                    w("sK_a = storage.sK.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sV_a = storage.sV.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sQ_k = storage.sQ.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                    w("sDO_k = storage.sDO.get_tensor(lay_do_bk.outer, swizzle=lay_do_bk.inner)")
                    if is_2cta:
                        w("sKt_b = storage.sKt.get_tensor(lay_kt_b.outer, swizzle=lay_kt_b.inner)")
                        w("sQt_b = storage.sQt.get_tensor(lay_qt_b.outer, swizzle=lay_qt_b.inner)")
                        w("sDOt_b = storage.sDOt.get_tensor(lay_qt_b.outer, swizzle=lay_qt_b.inner)")
                    w("thr_ss = mma_ss.get_slice(cta_rank)")
                    w("gK_all = cute.local_tile(mK, (BM_KV_CL, BD), (None, None, None, None))")
                    w("gV_all = cute.local_tile(mV, (BM_KV_CL, BD), (None, None, None, None))")
                    w("gQ_all = cute.local_tile(mQ, (BN_Q, BD), (None, None, None, None))")
                    w("gDO_all = cute.local_tile(mDO, (BN_Q, BD), (None, None, None, None))")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK_a, 0, 3), cute.group_modes(thr_ss.partition_A(gK_all), 0, 3))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV_a, 0, 3), cute.group_modes(thr_ss.partition_A(gV_all), 0, 3))")
                    w("tQs, tQg_all = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ_k, 0, 3), cute.group_modes(thr_ss.partition_B(gQ_all), 0, 3))")
                    w("tDOs, tDOg_all = cpasync.tma_partition(tma_do, Int32(0), cute.make_layout(1), cute.group_modes(sDO_k, 0, 3), cute.group_modes(thr_ss.partition_B(gDO_all), 0, 3))")
                    if is_2cta:
                        w("thr_ts = mma_ts.get_slice(cta_rank)")
                        w("thr_dq = mma_dq.get_slice(cta_rank)")
                        w("gKt_all = cute.local_tile(mKt, (BD, BM_KV_CL), (None, None, None, None))")
                        w("gQt_all = cute.local_tile(mQt, (BD, BN_Q), (None, None, None, None))")
                        w("gDOt_all = cute.local_tile(mDOt, (BD, BN_Q), (None, None, None, None))")
                        w("tKts, tKtg_all = cpasync.tma_partition(tma_kt, Int32(0), cute.make_layout(1), cute.group_modes(sKt_b, 0, 3), cute.group_modes(thr_dq.partition_B(gKt_all), 0, 3))")
                        w("tQts, tQtg_all = cpasync.tma_partition(tma_qt, Int32(0), cute.make_layout(1), cute.group_modes(sQt_b, 0, 3), cute.group_modes(thr_ts.partition_B(gQt_all), 0, 3))")
                        w("tDOts, tDOtg_all = cpasync.tma_partition(tma_dot, Int32(0), cute.make_layout(1), cute.group_modes(sDOt_b, 0, 3), cute.group_modes(thr_ts.partition_B(gDOt_all), 0, 3))")
                    w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, Q_STAGES)")
                    w("do_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, DO_STAGES)")
                    if not fixed_shift_bwd:
                        w("lse_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                        w("lse_base_u64 = Uint64(lse_log2.iterator.toint())")
                        w("slse_base_u32 = Uint32(storage.sLSE.data_ptr().toint())")
                    w("dpsum_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                    if is_2cta:
                        w("qt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("del_base_u64 = Uint64(delta.iterator.toint())")
                    w("sdps_base_u32 = Uint32(storage.sdPsum.data_ptr().toint())")
                    if persistent:
                        emit_persistent_tile_preamble(w, is_2cta=is_2cta, extra_lines=("epi_done_phase = Int32(0)", "tile_iter = Int32(0)"))
                    tma_tile_ctx = w.block() if persistent else nullcontext()
                    with tma_tile_ctx:
                        if persistent:
                            w("if tile_iter > Int32(0):")
                            with w.block():
                                w("cute.arch.mbarrier_wait(storage.epi_done_mbar.data_ptr(), epi_done_phase)")
                                w("epi_done_phase = epi_done_phase ^ Int32(1)")
                            w("tile_iter = tile_iter + Int32(1)")
                            _emit_tile_coords_v2(need_hq_start=True)
                        w("if total_steps > Int32(0):")
                        with w.block():
                            w("h_q_cur = h_q_start")
                            w("q_step = Int32(0)")
                            if block_mask:
                                w("qb = cute.arch.make_warp_uniform(q_indices[bm_row, Int32(0)] & Int32(0x7FFFFFFF))")
                            elif cyclic_qb:
                                w("qb_init = work_n")
                                w("qb = qb_init")
                            else:
                                w("qb = qb_start")
                            # Peeled step 0: fold K into q_pipe(0), V[+dOt] into do_pipe(0), Kt into qt_pipe(0)!
                            w("q_pipe.producer_acquire(q_prod, expected_tx=tx_q + tx_kv)")
                            w("q0_bar = q_pipe.producer_get_barrier(q_prod)")
                            w("cute.copy(tma_k, tKg_all[(None, work_n, 0, h_kv_idx, batch)], tKs[(None, 0)], tma_bar_ptr=q0_bar)")
                            w("cute.copy(tma_q, tQg_all[(None, qb, 0, h_q_cur, batch)], tQs[(None, q_prod.index)], tma_bar_ptr=q0_bar)")
                            w("q_pipe.producer_commit(q_prod)")
                            w("q_prod.advance()")
                            if not fixed_shift_bwd:
                                w("lse_pipe.producer_acquire(lse_prod)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    if pack_gqa_5d:
                                        w("lse_off = ((Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)) * Int64(128)")
                                    else:
                                        w("lse_off = Int64(batch) * Int64(lse_log2.stride[0]) + Int64(h_q_cur) * Int64(lse_log2.stride[1]) + Int64(qb) * Int64(128)")
                                    w("_cp_async_bulk_g2s(slse_base_u32 + Uint32(lse_prod.index * Int32(512)), lse_base_u64 + Uint64(lse_off) * Uint64(4), Int32(512), Uint32(lse_pipe.producer_get_barrier(lse_prod).toint()))")
                                w("lse_pipe.producer_commit(lse_prod)")
                                w("lse_prod.advance()")
                            if is_2cta:
                                w("do_pipe.producer_acquire(do_prod, expected_tx=tx_do_both + tx_kv)")
                            else:
                                w("do_pipe.producer_acquire(do_prod, expected_tx=tx_do + tx_kv)")
                            w("do0_bar = do_pipe.producer_get_barrier(do_prod)")
                            w("cute.copy(tma_v, tVg_all[(None, work_n, 0, h_kv_idx, batch)], tVs[(None, 0)], tma_bar_ptr=do0_bar)")
                            w("cute.copy(tma_do, tDOg_all[(None, qb, 0, h_q_cur, batch)], tDOs[(None, do_prod.index)], tma_bar_ptr=do0_bar)")
                            if is_2cta:
                                w("cute.copy(tma_dot, tDOtg_all[(None, 0, qb, h_q_cur, batch)], tDOts[(None, 0)], tma_bar_ptr=do0_bar)")
                            w("do_pipe.producer_commit(do_prod)")
                            w("do_prod.advance()")
                            w("dpsum_pipe.producer_acquire(dpsum_prod)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                if pack_gqa_5d:
                                    w("del_off = ((Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)) * Int64(128)")
                                else:
                                    w("del_off = Int64(batch) * Int64(delta.stride[0]) + Int64(h_q_cur) * Int64(delta.stride[1]) + Int64(qb) * Int64(128)")
                                w("_cp_async_bulk_g2s(sdps_base_u32 + Uint32(dpsum_prod.index * Int32(512)), del_base_u64 + Uint64(del_off) * Uint64(4), Int32(512), Uint32(dpsum_pipe.producer_get_barrier(dpsum_prod).toint()))")
                            w("dpsum_pipe.producer_commit(dpsum_prod)")
                            w("dpsum_prod.advance()")
                            if is_2cta:
                                w("qt_pipe.producer_acquire(qt_prod, expected_tx=tx_qt + tx_kt)")
                                w("qt0_bar = qt_pipe.producer_get_barrier(qt_prod)")
                                w("cute.copy(tma_kt, tKtg_all[(None, 0, work_n, h_kv_idx, batch)], tKts[(None, 0)], tma_bar_ptr=qt0_bar)")
                                w("cute.copy(tma_qt, tQtg_all[(None, 0, qb, h_q_cur, batch)], tQts[(None, 0)], tma_bar_ptr=qt0_bar)")
                                w("qt_pipe.producer_commit(qt_prod)")
                                w("qt_prod.advance()")
                            # Steady TMA loop (steps 1 .. total_steps - 1): zero branches on K/V/Kt!
                            w("for step in range(1, total_steps, 1, unroll=1):")
                            with w.block():
                                w("q_step = q_step + Int32(1)")
                                if block_mask:
                                    w("if q_step == n_qb:")
                                    with w.block():
                                        w("q_step = Int32(0)")
                                        w("h_q_cur = h_q_cur + Int32(1)")
                                    w("qb = cute.arch.make_warp_uniform(q_indices[bm_row, q_step] & Int32(0x7FFFFFFF))")
                                else:
                                    if cyclic_qb:
                                        w("qb_nxt = qb + Int32(1)")
                                        w("qb = Int32(0) if qb_nxt == qb_end else qb_nxt")
                                    else:
                                        w("qb = qb + Int32(1)")
                                    w("if q_step == n_qb:")
                                    with w.block():
                                        w("q_step = Int32(0)")
                                        w("qb = qb_init" if cyclic_qb else "qb = qb_start")
                                        w("h_q_cur = h_q_cur + Int32(1)")
                                w("q_pipe.producer_acquire(q_prod)")
                                w("cute.copy(tma_q, tQg_all[(None, qb, 0, h_q_cur, batch)], tQs[(None, q_prod.index)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                                w("q_pipe.producer_commit(q_prod)")
                                w("q_prod.advance()")
                                if not fixed_shift_bwd:
                                    w("lse_pipe.producer_acquire(lse_prod)")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        if pack_gqa_5d:
                                            w("lse_off = ((Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)) * Int64(128)")
                                        else:
                                            w("lse_off = Int64(batch) * Int64(lse_log2.stride[0]) + Int64(h_q_cur) * Int64(lse_log2.stride[1]) + Int64(qb) * Int64(128)")
                                        w("_cp_async_bulk_g2s(slse_base_u32 + Uint32(lse_prod.index * Int32(512)), lse_base_u64 + Uint64(lse_off) * Uint64(4), Int32(512), Uint32(lse_pipe.producer_get_barrier(lse_prod).toint()))")
                                    w("lse_pipe.producer_commit(lse_prod)")
                                    w("lse_prod.advance()")
                                w("do_pipe.producer_acquire(do_prod)")
                                w("do_bar = do_pipe.producer_get_barrier(do_prod)")
                                w("cute.copy(tma_do, tDOg_all[(None, qb, 0, h_q_cur, batch)], tDOs[(None, do_prod.index)], tma_bar_ptr=do_bar)")
                                if is_2cta:
                                    w("cute.copy(tma_dot, tDOtg_all[(None, 0, qb, h_q_cur, batch)], tDOts[(None, 0)], tma_bar_ptr=do_bar)")
                                w("do_pipe.producer_commit(do_prod)")
                                w("do_prod.advance()")
                                w("dpsum_pipe.producer_acquire(dpsum_prod)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    if pack_gqa_5d:
                                        w("del_off = ((Int64(batch) * Int64(h_q_pairs) + Int64(h_q_cur)) * Int64(qb_end) + Int64(qb)) * Int64(128)")
                                    else:
                                        w("del_off = Int64(batch) * Int64(delta.stride[0]) + Int64(h_q_cur) * Int64(delta.stride[1]) + Int64(qb) * Int64(128)")
                                    w("_cp_async_bulk_g2s(sdps_base_u32 + Uint32(dpsum_prod.index * Int32(512)), del_base_u64 + Uint64(del_off) * Uint64(4), Int32(512), Uint32(dpsum_pipe.producer_get_barrier(dpsum_prod).toint()))")
                                w("dpsum_pipe.producer_commit(dpsum_prod)")
                                w("dpsum_prod.advance()")
                                if is_2cta:
                                    w("qt_pipe.producer_acquire(qt_prod)")
                                    w("cute.copy(tma_qt, tQtg_all[(None, 0, qb, h_q_cur, batch)], tQts[(None, 0)], tma_bar_ptr=qt_pipe.producer_get_barrier(qt_prod))")
                                    w("qt_pipe.producer_commit(qt_prod)")
                                    w("qt_prod.advance()")
                        if persistent:
                            w("work_n_ord = work_n_ord + step_wn_in")
                            w("rem_bh = rem_bh + step_rem_in")
                            w("if rem_bh >= bh_grid_in:")
                            with w.block():
                                w("rem_bh = rem_bh - bh_grid_in")
                                w("work_n_ord = work_n_ord + Int32(1)")
                    w("q_pipe.producer_tail(q_prod)")
                    w("do_pipe.producer_tail(do_prod)")
                    if not fixed_shift_bwd:
                        w("lse_pipe.producer_tail(lse_prod)")
                    w("dpsum_pipe.producer_tail(dpsum_prod)")
                    if is_2cta:
                        w("qt_pipe.producer_tail(qt_prod)")

                # ---- Warp 14: Lightweight 2-CTA Peer Mbarrier Forwarder (24 regs! Zero xchg_pipe bubble!)
                if is_2cta:
                    w("elif warp_id == 14:")
                    with w.block():
                        w("cute.arch.setmaxregister_decrease(REGS_EMPTY)")
                        if not persistent:
                            _emit_tile_coords_v2()
                        w("leader_mbar_u32 = _mapa_cluster_u32(Uint32(storage.ds_cl_mbar.data_ptr().toint()), Int32(0))")
                        w("rx_phase = Int32(0)")
                        if persistent:
                            emit_persistent_tile_preamble(w, is_2cta=True)
                        w14_tile_ctx = w.block() if persistent else nullcontext()
                        with w14_tile_ctx:
                            if persistent:
                                _emit_tile_coords_v2()
                            w("if total_steps > Int32(0):")
                            with w.block():
                                w("for step in range(0, total_steps, 1, unroll=1):")
                                with w.block():
                                    w("cute.arch.mbarrier_wait(storage.xchg_rx_mbar.data_ptr(), rx_phase)")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w("_mbar_arrive_cluster(leader_mbar_u32)")
                                    w("rx_phase = rx_phase ^ Int32(1)")

                            if persistent:
                                w("work_n_ord = work_n_ord + step_wn_in")
                                w("rem_bh = rem_bh + step_rem_in")
                                w("if rem_bh >= bh_grid_in:")
                                with w.block():
                                    w("rem_bh = rem_bh - bh_grid_in")
                                    w("work_n_ord = work_n_ord + Int32(1)")

                # ---- Warp 12: MMA Warp (precomputed 32-bit desc_lo + unrolled inline-PTX + peeled final step!)
                w("elif warp_id == 12:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_WG3)")
                    mma_indent_ctx = w.block() if is_2cta else None
                    if is_2cta:
                        w("if is_leader:")
                        mma_indent_ctx.__enter__()
                    try:
                        if not persistent:
                            _emit_tile_coords_v2()
                        w("sK_a = storage.sK.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                        w("sV_a = storage.sV.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                        w("sQ_k = storage.sQ.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                        w("sDO_k = storage.sDO.get_tensor(lay_do_bk.outer, swizzle=lay_do_bk.inner)")
                        w("sDS_mn = storage.sDS.get_tensor(lay_ds_mn.outer, swizzle=lay_ds_mn.inner)")
                        if is_2cta:
                            w("sKt_b = storage.sKt.get_tensor(lay_kt_b.outer, swizzle=lay_kt_b.inner)")
                            w("sQt_b = storage.sQt.get_tensor(lay_qt_b.outer, swizzle=lay_qt_b.inner)")
                            w("sDOt_b = storage.sDOt.get_tensor(lay_qt_b.outer, swizzle=lay_qt_b.inner)")
                            w("rK = mma_ss.make_fragment_A(sK_a)")
                            w("rV = mma_ss.make_fragment_A(sV_a)")
                            w("rQk = mma_ss.make_fragment_B(sQ_k)")
                            w("rDOk = mma_ss.make_fragment_B(sDO_k)")
                            w("rQt = mma_ts.make_fragment_B(sQt_b)")
                            w("rDOt = mma_ts.make_fragment_B(sDOt_b)")
                            w("rDS_dq = mma_dq.make_fragment_A(sDS_mn)")
                            w("rKt_dq = mma_dq.make_fragment_B(sKt_b)")
                            w("k_lo = Uint32(tcgen05.smem_descriptor_to_int(rK[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("v_lo = Uint32(tcgen05.smem_descriptor_to_int(rV[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("qk_lo = Uint32(tcgen05.smem_descriptor_to_int(rQk[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("dok_lo = Uint32(tcgen05.smem_descriptor_to_int(rDOk[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("qt_lo = Uint32(tcgen05.smem_descriptor_to_int(rQt[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("dot_lo = Uint32(tcgen05.smem_descriptor_to_int(rDOt[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("ds_lo = Uint32(tcgen05.smem_descriptor_to_int(rDS_dq[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("kt_lo = Uint32(tcgen05.smem_descriptor_to_int(rKt_dq[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                        else:
                            w("sK_mn = storage.sK.get_tensor(lay_k_mn.outer, swizzle=lay_k_mn.inner)")
                            w("sQ_mn = storage.sQ.get_tensor(lay_q_bmn.outer, swizzle=lay_q_bmn.inner)")
                            w("sDO_mn = storage.sDO.get_tensor(lay_do_bmn.outer, swizzle=lay_do_bmn.inner)")
                            w("thr_ss = mma_ss.get_slice(0)")
                            w("thr_ts = mma_ts.get_slice(0)")
                            w("thr_dq = mma_dq.get_slice(0)")
                            w("rK = thr_ss.make_fragment_A(sK_a)")
                            w("rV = thr_ss.make_fragment_A(sV_a)")
                            w("rQk = thr_ss.make_fragment_B(sQ_k)")
                            w("rQmn = thr_ts.make_fragment_B(sQ_mn)")
                            w("rDOk = thr_ss.make_fragment_B(sDO_k)")
                            w("rDOmn = thr_ts.make_fragment_B(sDO_mn)")
                            w("rDS_dq = thr_dq.make_fragment_A(sDS_mn)")
                            w("rK_dq = thr_dq.make_fragment_B(sK_mn)")
                            w("k_lo = Uint32(tcgen05.smem_descriptor_to_int(rK[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("v_lo = Uint32(tcgen05.smem_descriptor_to_int(rV[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("qk_lo = Uint32(tcgen05.smem_descriptor_to_int(rQk[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("qmn_lo = Uint32(tcgen05.smem_descriptor_to_int(rQmn[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("dok_lo = Uint32(tcgen05.smem_descriptor_to_int(rDOk[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("domn_lo = Uint32(tcgen05.smem_descriptor_to_int(rDOmn[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("ds_lo = Uint32(tcgen05.smem_descriptor_to_int(rDS_dq[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                            w("kmn_lo = Uint32(tcgen05.smem_descriptor_to_int(rK_dq[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                        w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                        w("tmem_addr = cute.arch.make_warp_uniform(Int32(tmem_ptr.toint()))")
                        t_st_addr = f"tmem_addr + Int32({rmap['tST'].col_start})"
                        t_dpt_addr = f"tmem_addr + Int32({rmap['tDPT'].col_start})"
                        t_pt_addr = f"tmem_addr + Int32({rmap['tPT'].col_start})"
                        t_dst_addr = f"tmem_addr + Int32({rmap['tDST'].col_start})"
                        t_dq_addr = f"tmem_addr + Int32({rmap['tDQ'].col_start})"
                        t_dv_addr = f"tmem_addr + Int32({rmap['tDV'].col_start})"
                        t_dk_addr = f"tmem_addr + Int32({rmap['tDK'].col_start})"

                        w("q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, Q_STAGES)")
                        w("do_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, DO_STAGES)")
                        if not is_2cta:
                            w("q_nxt = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, Q_STAGES)")
                            if do_stages > 1:
                                w("do_nxt = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, DO_STAGES)")
                        else:
                            w("qt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                            w("ds_cl_phase = Int32(0)")
                        w("st_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                        w("dpt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                        w("pt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                        w("dst_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                        w("ds_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                        w("dq_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                        w("dv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                        w("dk_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")

                        def _emit_ss(dst_a: str, a_lo_e: str, b_lo_e: str, guard_e: str) -> None:
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ss_unrolled({dst_a}, {a_lo_e}, {b_lo_e}, {guard_e})")

                        def _emit_ts(dst_a: str, tmem_a: str, b_lo_e: str, acc_e: str, guard_e: str) -> None:
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ts_unrolled({dst_a}, {tmem_a}, {b_lo_e}, {acc_e}, {guard_e})")

                        def _emit_dq(dst_a: str, a_lo_e: str, b_lo_e: str, guard_e: str) -> None:
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_dq_unrolled({dst_a}, {a_lo_e}, {b_lo_e}, {guard_e})")

                        def _q_lo(base_lo: str, st_e: str) -> str:
                            return f"({base_lo} + Uint32({st_e}) * Uint32(Q_DESC_STRIDE))" if q_stages > 1 else base_lo

                        def _do_lo(base_lo: str, st_e: str) -> str:
                            return f"({base_lo} + Uint32({st_e}) * Uint32(DO_DESC_STRIDE))" if do_stages > 1 else base_lo

                        mma_tile_guard = "work_n_ord" if persistent else "total_steps"
                        if is_2cta and persistent:
                            w("st_acquired = Int32(0)")
                        if persistent:
                            emit_persistent_tile_preamble(w, is_2cta=is_2cta)
                        mma_tile_ctx = w.block() if persistent else nullcontext()
                        with mma_tile_ctx:
                            if persistent:
                                _emit_tile_coords_v2()
                            w("if total_steps > Int32(0):")
                            with w.block():
                                w("dv_pipe.producer_acquire(dv_prod)")
                                w("dk_pipe.producer_acquire(dk_prod)")
                                w("dq_pipe.producer_acquire(dq_prod)")

                                if is_2cta:
                                    # ---- Stage B v2.4: Zero-bubble TWO_CTA_PIPELINED!
                                    # dQ(step) waits ONLY on st_pipe (tST(step+1) loaded via 2 LDTMs),
                                    # overlapping ALL 64 MUFU.EX2 of P(step+1), followed by dV(step+1)!
                                    if persistent:
                                        w("if st_acquired == Int32(0):")
                                        with w.block():
                                            w("st_pipe.producer_acquire(st_prod)")
                                            w("st_acquired = Int32(1)")
                                    else:
                                        w("st_pipe.producer_acquire(st_prod)")
                                    w("q_pipe.consumer_wait(q_cons)")
                                    _emit_ss(t_st_addr, "k_lo", "qk_lo", mma_tile_guard)
                                    w("st_pipe.producer_commit(st_prod)")
                                    if persistent:
                                        w("st_acquired = Int32(0)")
                                    w("st_prod.advance()")
                                    w("q_pipe.consumer_release(q_cons)")
                                    w("q_cons.advance()")

                                    w("do_pipe.consumer_wait(do_cons)")
                                    w("dpt_pipe.producer_acquire(dpt_prod)")
                                    _emit_ss(t_dpt_addr, "v_lo", "dok_lo", mma_tile_guard)
                                    w("dpt_pipe.producer_commit(dpt_prod)")
                                    w("dpt_prod.advance()")

                                    w("pt_pipe.consumer_wait(pt_cons)")
                                    _emit_ts(t_dv_addr, t_pt_addr, "dot_lo", "Int32(0)", mma_tile_guard)
                                    w("pt_pipe.consumer_release(pt_cons)")
                                    w("pt_cons.advance()")
                                    w("do_pipe.consumer_release(do_cons)")
                                    w("do_cons.advance()")
                                    # Pre-acquire st_pipe for S(1) (already released by compute on S(0)!)
                                    w("st_pipe.producer_acquire(st_prod)")
                                    if persistent:
                                        w("st_acquired = Int32(1)")

                                    w("for step in range(0, total_steps - Int32(1), 1, unroll=1):")
                                    with w.block():
                                        w("acc_dk = Int32(1) if step > Int32(0) else Int32(0)")
                                        # 1. S(step + 1) (st_pipe & dq_pipe already acquired!)
                                        w("q_pipe.consumer_wait(q_cons)")
                                        _emit_ss(t_st_addr, "k_lo", "qk_lo", "step")
                                        w("st_pipe.producer_commit(st_prod)")
                                        if persistent:
                                            w("st_acquired = Int32(0)")
                                        w("st_prod.advance()")
                                        w("q_pipe.consumer_release(q_cons)")
                                        w("q_cons.advance()")
                                        # 2. dK(step) (step==0 qt_pipe also carries sKt!)
                                        w("dst_pipe.consumer_wait(dst_cons)")
                                        w("qt_pipe.consumer_wait(qt_cons)")
                                        _emit_ts(t_dk_addr, t_dst_addr, "qt_lo", "acc_dk", "step")
                                        w("dst_pipe.consumer_release(dst_cons)")
                                        w("dst_cons.advance()")
                                        w("qt_pipe.consumer_release(qt_cons)")
                                        w("qt_cons.advance()")
                                        # 3. dP(step + 1) (keep do_pipe holding both sDO & sDOt until dV(step+1)!)
                                        w("do_pipe.consumer_wait(do_cons)")
                                        w("dpt_pipe.producer_acquire(dpt_prod)")
                                        _emit_ss(t_dpt_addr, "v_lo", "dok_lo", "step")
                                        w("dpt_pipe.producer_commit(dpt_prod)")
                                        w("dpt_prod.advance()")
                                        # 4. dQ(step) -> waits ONLY for tST(step+1) load (st_pipe) + ds_pipe + ds_cl_mbar!
                                        # Runs concurrently with compute's 64 MUFU.EX2 + tPT[0..64) store!
                                        w("st_pipe.producer_acquire(st_prod)")
                                        if persistent:
                                            w("st_acquired = Int32(1)")
                                        w("ds_pipe.consumer_wait(ds_cons)")
                                        w("cute.arch.mbarrier_wait(storage.ds_cl_mbar.data_ptr(), ds_cl_phase)")
                                        w("ds_cl_phase = ds_cl_phase ^ Int32(1)")
                                        _emit_dq(t_dq_addr, "ds_lo", "kt_lo", "step")
                                        w("dq_pipe.producer_commit(dq_prod)")
                                        w("dq_prod.advance()")
                                        w("ds_pipe.consumer_release(ds_cons)")
                                        w("ds_cons.advance()")
                                        # 5. dV(step + 1) overlapped with dq_reduce draining tDQ(step)[64..128)!
                                        w("pt_pipe.consumer_wait(pt_cons)")
                                        _emit_ts(t_dv_addr, t_pt_addr, "dot_lo", "Int32(1)", "step")
                                        w("pt_pipe.consumer_release(pt_cons)")
                                        w("pt_cons.advance()")
                                        w("do_pipe.consumer_release(do_cons)")
                                        w("do_cons.advance()")
                                        # Acquire next dq_pipe slot -> ensures dq_reduce finished Ld(tDQ(step)) before next S(step+2)!
                                        w("dq_pipe.producer_acquire(dq_prod)")

                                    # Peeled final step (step == total_steps - 1): dK(last) -> dQ(last)
                                    w("acc_last = Int32(1) if total_steps > Int32(1) else Int32(0)")
                                    w("dst_pipe.consumer_wait(dst_cons)")
                                    w("qt_pipe.consumer_wait(qt_cons)")
                                    _emit_ts(t_dk_addr, t_dst_addr, "qt_lo", "acc_last", mma_tile_guard)
                                    w("dst_pipe.consumer_release(dst_cons)")
                                    w("dst_cons.advance()")
                                    w("ds_pipe.consumer_wait(ds_cons)")
                                    w("cute.arch.mbarrier_wait(storage.ds_cl_mbar.data_ptr(), ds_cl_phase)")
                                    w("ds_cl_phase = ds_cl_phase ^ Int32(1)")
                                    _emit_dq(t_dq_addr, "ds_lo", "kt_lo", mma_tile_guard)
                                    w("dq_pipe.producer_commit(dq_prod)")
                                    w("dq_prod.advance()")
                                    w("ds_pipe.consumer_release(ds_cons)")
                                    w("ds_cons.advance()")
                                    w("qt_pipe.consumer_release(qt_cons)")
                                    w("qt_cons.advance()")
                                else:
                                    # ---- Stage A: 1-CTA peeled 1-step software-pipelined 5-MMA loop
                                    # Prologue: S(0) -> dP(0)
                                    w("q_pipe.consumer_wait(q_nxt)")
                                    w("q_cur_st = q_nxt.index")
                                    w("q_nxt.advance()")
                                    w("st_pipe.producer_acquire(st_prod)")
                                    _emit_ss(t_st_addr, "k_lo", _q_lo("qk_lo", "q_cur_st"), mma_tile_guard)
                                    w("st_pipe.producer_commit(st_prod)")
                                    w("st_prod.advance()")

                                    if do_stages > 1:
                                        w("do_pipe.consumer_wait(do_nxt)")
                                        w("do_cur_st = do_nxt.index")
                                        w("do_nxt.advance()")
                                    else:
                                        w("do_pipe.consumer_wait(do_cons)")
                                        w("do_cur_st = Int32(0)")
                                    w("dpt_pipe.producer_acquire(dpt_prod)")
                                    _emit_ss(t_dpt_addr, "v_lo", _do_lo("dok_lo", "do_cur_st"), mma_tile_guard)
                                    w("dpt_pipe.producer_commit(dpt_prod)")
                                    w("dpt_prod.advance()")

                                    w("for step in range(0, total_steps - Int32(1), 1, unroll=1):")
                                    with w.block():
                                        w("acc_step = Int32(1) if step > Int32(0) else Int32(0)")
                                        if split_p_ds:
                                            # D=64 (split_P_dS=True): S(t+1) runs FIRST because tST is disjoint from tPT!
                                            w("q_pipe.consumer_wait(q_nxt)")
                                            w("q_nxt_st = q_nxt.index")
                                            w("q_nxt.advance()")
                                            w("st_pipe.producer_acquire(st_prod)")
                                            _emit_ss(t_st_addr, "k_lo", _q_lo("qk_lo", "q_nxt_st"), "step")
                                            w("st_pipe.producer_commit(st_prod)")
                                            w("st_prod.advance()")
                                            # dV(t)
                                            w("pt_pipe.consumer_wait(pt_cons)")
                                            _emit_ts(t_dv_addr, t_pt_addr, _do_lo("domn_lo", "do_cur_st"), "acc_step", "step")
                                            w("pt_pipe.consumer_release(pt_cons)")
                                            w("pt_cons.advance()")
                                            w("do_pipe.consumer_release(do_cons)")
                                            w("do_cons.advance()")
                                        else:
                                            # D=128 (aliased tST/tPT, do_stages=1): dV(t) runs FIRST -> frees tST & sDO!
                                            w("pt_pipe.consumer_wait(pt_cons)")
                                            _emit_ts(t_dv_addr, t_pt_addr, "domn_lo", "acc_step", "step")
                                            w("pt_pipe.consumer_release(pt_cons)")
                                            w("pt_cons.advance()")
                                            w("do_pipe.consumer_release(do_cons)")
                                            w("do_cons.advance()")
                                            # S(t+1) immediately after dV(t) frees tST!
                                            w("q_pipe.consumer_wait(q_nxt)")
                                            w("q_nxt_st = q_nxt.index")
                                            w("q_nxt.advance()")
                                            w("st_pipe.producer_acquire(st_prod)")
                                            _emit_ss(t_st_addr, "k_lo", _q_lo("qk_lo", "q_nxt_st"), "step")
                                            w("st_pipe.producer_commit(st_prod)")
                                            w("st_prod.advance()")
                                        # dK(t)
                                        w("dst_pipe.consumer_wait(dst_cons)")
                                        _emit_ts(t_dk_addr, t_dst_addr, _q_lo("qmn_lo", "q_cur_st"), "acc_step", "step")
                                        w("dst_pipe.consumer_release(dst_cons)")
                                        w("dst_cons.advance()")
                                        w("q_pipe.consumer_release(q_cons)")
                                        w("q_cons.advance()")
                                        w("q_cur_st = q_nxt_st")
                                        # dQ(t) (already acquired!)
                                        w("ds_pipe.consumer_wait(ds_cons)")
                                        _emit_dq(t_dq_addr, "ds_lo", "kmn_lo", "step")
                                        w("dq_pipe.producer_commit(dq_prod)")
                                        w("dq_prod.advance()")
                                        w("ds_pipe.consumer_release(ds_cons)")
                                        w("ds_cons.advance()")
                                        # Acquire next dq_pipe slot -> ensures dq_reduce finished Ld(tDQ(t)) before dP(t+1) writes aliased tDPT!
                                        w("dq_pipe.producer_acquire(dq_prod)")
                                        # dP(t+1)
                                        if do_stages > 1:
                                            w("do_pipe.consumer_wait(do_nxt)")
                                            w("do_cur_st = do_nxt.index")
                                            w("do_nxt.advance()")
                                        else:
                                            w("do_pipe.consumer_wait(do_cons)")
                                            w("do_cur_st = Int32(0)")
                                        w("dpt_pipe.producer_acquire(dpt_prod)")
                                        _emit_ss(t_dpt_addr, "v_lo", _do_lo("dok_lo", "do_cur_st"), "step")
                                        w("dpt_pipe.producer_commit(dpt_prod)")
                                        w("dpt_prod.advance()")

                                    # Peeled final step (step == total_steps - 1): dV(last) -> dK(last) -> dQ(last)
                                    w("acc_last = Int32(1) if total_steps > Int32(1) else Int32(0)")
                                    w("pt_pipe.consumer_wait(pt_cons)")
                                    _emit_ts(t_dv_addr, t_pt_addr, _do_lo("domn_lo", "do_cur_st"), "acc_last", mma_tile_guard)
                                    w("pt_pipe.consumer_release(pt_cons)")
                                    w("pt_cons.advance()")
                                    w("do_pipe.consumer_release(do_cons)")
                                    w("do_cons.advance()")
                                    w("dst_pipe.consumer_wait(dst_cons)")
                                    _emit_ts(t_dk_addr, t_dst_addr, _q_lo("qmn_lo", "q_cur_st"), "acc_last", mma_tile_guard)
                                    w("dst_pipe.consumer_release(dst_cons)")
                                    w("dst_cons.advance()")
                                    w("q_pipe.consumer_release(q_cons)")
                                    w("q_cons.advance()")
                                    w("ds_pipe.consumer_wait(ds_cons)")
                                    _emit_dq(t_dq_addr, "ds_lo", "kmn_lo", mma_tile_guard)
                                    w("dq_pipe.producer_commit(dq_prod)")
                                    w("dq_prod.advance()")
                                    w("ds_pipe.consumer_release(ds_cons)")
                                    w("ds_cons.advance()")

                                w("dv_pipe.producer_commit(dv_prod)")
                                w("dv_prod.advance()")
                                w("dk_pipe.producer_commit(dk_prod)")
                                w("dk_prod.advance()")
                            if persistent:
                                w("work_n_ord = work_n_ord + step_wn_in")
                                w("rem_bh = rem_bh + step_rem_in")
                                w("if rem_bh >= bh_grid_in:")
                                with w.block():
                                    w("rem_bh = rem_bh - bh_grid_in")
                                    w("work_n_ord = work_n_ord + Int32(1)")
                        if not is_2cta:
                            w("st_pipe.producer_tail(st_prod)")
                        w("dpt_pipe.producer_tail(dpt_prod)")
                        w("dq_pipe.producer_tail(dq_prod)")
                        w("dv_pipe.producer_tail(dv_prod)")
                        w("dk_pipe.producer_tail(dk_prod)")
                    finally:
                        if mma_indent_ctx is not None:
                            mma_indent_ctx.__exit__(None, None, None)

                # ---- Unused WG3 warp(s): warp 15 (2-CTA) drops to 24 regs (0x18); 1-CTA warps 14..15 already exited!
                if is_2cta:
                    w("else:")
                    with w.block():
                        w("cute.arch.setmaxregister_decrease(REGS_EMPTY)")

            # ==================================================================
            # Warpgroups 1 & 2 (warps 4..11): Dual Compute WGs (136 / 144 regs)
            # ==================================================================
            w("elif warp_id >= 4:")
            with w.block():
                w("cute.arch.setmaxregister_increase(REGS_COMPUTE)")
                w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                if not persistent:
                    _emit_tile_coords_v2(need_kv_cta=True, need_hq_start=need_head_idx)
                    if pack_factor > 0 and not nondet_dq:
                        w("dkv_out_head = h_linear")
                    else:
                        w("dkv_out_head = h_kv_idx")
                w("sLSE = storage.sLSE.get_tensor(cute.make_layout((2, 128), stride=(128, 1)))")
                w("sdPsum = storage.sdPsum.get_tensor(cute.make_layout((2, 128), stride=(128, 1)))")
                w("ds_half_lay = cute.make_composed_layout(lay_ds_mn.inner, 0, cute.make_layout((128, 64), stride=(64, 1)))")
                w("c_ss_fake = mma_ss.make_fragment_C(mma_ss.partition_shape_C((BM_KV_CL, BN_Q)))")
                w("c_ts_fake = mma_ts.make_fragment_C(mma_ts.partition_shape_C((BM_KV_CL, BD)))")
                w("log2_scale = sm_scale * Float32(LOG2_E)")
                if is_2cta:
                    w("wg_id_tmp = Int32(0) if warp_id < 8 else Int32(1)")
                    w("sDS_dst_u32 = (Uint32(storage.sDS.data_ptr().toint()) + Uint32(cta_rank * Int32(16384))) if (wg_id_tmp == cta_rank) else Uint32(storage.sdS_xchg.data_ptr().toint())")
                    w(f"sDS_dst_ptr = cute.make_ptr({qkv_ct}, sDS_dst_u32, cute.AddressSpace.smem, assumed_align=128)")
                    w(f"sDS_dst_2cta = cute.make_tensor(cute.recast_ptr(sDS_dst_ptr, ds_half_lay.inner, dtype={qkv_ct}), ds_half_lay.outer)")
                emit_compute_wg(
                    w,
                    bd=bd,
                    is_2cta=is_2cta,
                    split_p_ds=split_p_ds,
                    pack_factor=pack_factor,
                    pack_gqa_5d=pack_gqa_5d,
                    nondet_dq=nondet_dq,
                    rmap=rmap,
                    fast_exp2_mode=fast_exp2_mode,
                    fixed_shift_bwd=fixed_shift_bwd,
                    causal=causal,
                    softcap=float(softcap or 0.0),
                    alibi=bool(alibi),
                    alibi_scale=float(alibi_scale),
                    score_mod=score_mod,
                    block_mask=block_mask,
                    mask_mod=mask_mod,
                    doc_mask=doc_mask,
                    key_mask=key_mask,
                    head_bias=head_bias,
                    score_bias=score_bias,
                    score_bias_grad=score_bias_grad,
                    persistent=persistent,
                    emit_tile_coords=_emit_tile_coords_v2 if persistent else None,
                    qkv_dtype=qkv_dtype,
                )

            # ==================================================================
            # Warpgroup 0 (warps 0..3): Dedicated dQ Reduce WG (136 / 152 regs)
            # ==================================================================
            w("else:")
            with w.block():
                if regs_dq < 128:
                    w("cute.arch.setmaxregister_decrease(REGS_DQ)")
                elif regs_dq > 128:
                    w("cute.arch.setmaxregister_increase(REGS_DQ)")
                if not persistent:
                    _emit_tile_coords_v2(need_hq_start=True)
                w("c_dq_fake = mma_dq.make_fragment_C(mma_dq.partition_shape_C((BN_Q, BD)))")
                w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                w(f"tDQ = cute.make_tensor(tmem_ptr + {rmap['tDQ'].col_start}, c_dq_fake.layout)")
                if full_tile_d64:
                    w("sdQaccum = storage.sdQaccum.get_tensor(cute.make_layout((2, 4, 128, DQ_CHUNK_COLS), stride=(4 * 128 * DQ_CHUNK_COLS, 128 * DQ_CHUNK_COLS, DQ_CHUNK_COLS, 1)))")
                    if dq_fp16:
                        w("sdQaccum_u32 = cute.make_tensor(cute.recast_ptr(storage.sdQaccum.data_ptr(), dtype=Uint32), cute.make_layout((2, 4, 128, 8), stride=(4096, 1024, 8, 1)))")
                else:
                    w(f"sdQaccum = storage.sdQaccum.get_tensor(cute.make_layout(({dq_stages}, 128, DQ_CHUNK_COLS), stride=(128 * DQ_CHUNK_COLS, DQ_CHUNK_COLS, 1)))")
                    if dq_fp16:
                        if is_2cta:
                            w("sdQaccum_u32 = cute.make_tensor(cute.recast_ptr(storage.sdQaccum.data_ptr(), dtype=Uint32), cute.make_layout((2, 128, 16), stride=(2048, 16, 1)))")
                        else:
                            w("sdQaccum_u32 = cute.make_tensor(cute.recast_ptr(storage.sdQaccum.data_ptr(), dtype=Uint32), cute.make_layout((2, 128, 8), stride=(1024, 8, 1)))")
                emit_dq_reduce_wg(
                    w,
                    bd=bd,
                    is_2cta=is_2cta,
                    pack_gqa_5d=pack_gqa_5d,
                    nondet_dq=nondet_dq,
                    use_spt=use_spt,
                    dq_fp16=dq_fp16,
                    dq_fp16_prescale=dq_fp16_prescale,
                    causal=causal,
                    block_mask=block_mask,
                    persistent=persistent,
                    dq_chunk_cols=eff_dq_chunk_cols,
                    emit_tile_coords=_emit_tile_coords_v2 if persistent else None,
                )
            w("")
            if is_2cta:
                w("cute.arch.sync_threads()")
                # CRITICAL 2-CTA exit: BOTH CTAs' warp 12 execute tmem.free (never gated by is_leader!)
                w("if warp_id == 12:")
                with w.block():
                    w("tmem.free(tmem.retrieve_ptr(Float32))")
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            else:
                # 1-CTA: active warps 0..13 sync via bar_exit (warps 14..15 already exited early!)
                w("bar_exit.arrive_and_wait()")
                w("if warp_id == 12:")
                with w.block():
                    w("tmem.free(tmem.retrieve_ptr(Float32))")
            if use_pdl:
                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")

        # ---- Flat C-ABI Host launcher
        w("@cute.jit")
        w(f"def host({host_params_str}, stream: cuda.CUstream):")
        with w.block():
            cg_enum = "tcgen05.CtaGroup.TWO" if is_2cta else "tcgen05.CtaGroup.ONE"
            w("mma_ss = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w(f"    Float32, {cg_enum}, (BM_KV_CL, BN_Q),")
            w(")")
            w("mma_ts = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
            w(f"    Float32, {cg_enum}, (BM_KV_CL, BD),")
            w("    a_source=tcgen05.OperandSource.TMEM,")
            w(")")
            w("mma_dq = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.MN,")
            w(f"    Float32, {cg_enum}, (BN_Q, BD),")
            w(")")
            w(f"lay_kv_a = bh.make_smem_layout_a(mma_ss, (BM_KV_CL, BN_Q, BD), {qkv_ct}, 1)")
            w(f"lay_q_bk = bh.make_smem_layout_b(mma_ss, (BM_KV_CL, BN_Q, BD), {qkv_ct}, Q_STAGES)")
            w(f"lay_do_bk = bh.make_smem_layout_b(mma_ss, (BM_KV_CL, BN_Q, BD), {qkv_ct}, DO_STAGES)")
            w(f"lay_ds_mn = bh.make_smem_layout_a(mma_dq, (BN_Q, BD, BM_KV_CL), {qkv_ct}, 1)")
            if pack_factor == 0:
                w(f"atom_dkv_epi = cute.nvgpu.warpgroup.make_smem_layout_atom(cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, {qkv_ct})")
                w("lay_dkv_epi = cute.tile_to_shape(atom_dkv_epi, (128, 64), (0, 1))")
            else:
                w("atom_dkv_epi = cute.nvgpu.warpgroup.make_smem_layout_atom(cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, Float32)")
                w("lay_dkv_epi = cute.tile_to_shape(atom_dkv_epi, (128, 32), (0, 1))")
            if is_2cta:
                w(f"lay_kt_b = bh.make_smem_layout_b(mma_dq, (BN_Q, BD, BM_KV_CL), {qkv_ct}, 1)")
                w(f"lay_qt_b = bh.make_smem_layout_b(mma_ts, (BM_KV_CL, BD, BN_Q), {qkv_ct}, 1)")
                w("cta_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_ss.thr_id.shape,))")
            else:
                w(f"lay_k_mn = bh.make_smem_layout_b(mma_dq, (BN_Q, BD, BM_KV_CL), {qkv_ct}, 1)")
                w(f"lay_q_bmn = bh.make_smem_layout_b(mma_ts, (BM_KV_CL, BD, BN_Q), {qkv_ct}, Q_STAGES)")
                w(f"lay_do_bmn = bh.make_smem_layout_b(mma_ts, (BM_KV_CL, BD, BN_Q), {qkv_ct}, DO_STAGES)")
            w("n_kv_tiles = cute.ceil_div(t_len, BM_KV_CL)")
            w("gqa_group = h_q // h_kv")
            if pack_gqa_5d:
                w("h_q_pairs = h_q // Int32(2)")
                w("gqa_pairs = gqa_group // Int32(2)")
                if pack_factor == 0:
                    w("n_packs = Int32(1)")
                    w("pack_heads = gqa_pairs")
                    w("h_grid = h_kv")
                else:
                    w("pack_heads = Int32(1)")
                    w("n_packs = gqa_pairs")
                    w("h_grid = h_kv * gqa_pairs")
            elif pack_factor == 0:
                w("n_packs = Int32(1)")
                w("pack_heads = gqa_group")
                w("h_grid = h_kv")
            elif pack_factor == 1:
                w("pack_heads = Int32(1)")
                w("n_packs = gqa_group")
                w("h_grid = h_kv * gqa_group")
            else:
                w(f"pack_heads = cutlass.min(Int32({pack_factor}), gqa_group)")
                w("n_packs = gqa_group // pack_heads")
                w("h_grid = h_kv * n_packs")
            # Power-of-two shift for n_packs (eliminates device-side MUFU.RCP integer division!)
            w("np_shift = Int32(0) if n_packs == Int32(1) else (Int32(1) if n_packs == Int32(2) else (Int32(2) if n_packs == Int32(4) else (Int32(3) if n_packs == Int32(8) else (Int32(4) if n_packs == Int32(16) else Int32(-1)))))")
            if persistent:
                eff_num_sms = _resolve_bwd_num_sms(tc_spec, num_sms)
                max_clusters = max(1, eff_num_sms // (2 if is_2cta else 1))
                w("bh_grid = batch_size * h_grid")
                w("total_tiles = n_kv_tiles * bh_grid")
                w(f"grid_clusters = cutlass.min(total_tiles, Int32({max_clusters}))")
                w("step_wn = grid_clusters // bh_grid")
                w("step_rem = grid_clusters - step_wn * bh_grid")
                w("h_mul, h_rshift = _fast_div_params(h_grid)")
                w("bh_mul, bh_rshift = _fast_div_params(bh_grid)")
            # L2 head-swizzle: det uses 4-head swizzle; nondet supports auto (causal=head_major, dense=kv_fastest) or explicit swz2/4/8
            if nondet_dq and eff_nondet_grid in ("head_major", "kv_fastest"):
                w("swz_heads = Int32(1)")
                w("swz_shift = Int32(0)")
            elif nondet_dq and eff_nondet_grid == "swz8":
                w("swz_heads = Int32(8) if (h_grid % Int32(8) == Int32(0)) else (Int32(4) if (h_grid % Int32(4) == Int32(0)) else (Int32(2) if (h_grid % Int32(2) == Int32(0)) else Int32(1)))")
                w("swz_shift = Int32(3) if swz_heads == Int32(8) else (Int32(2) if swz_heads == Int32(4) else (Int32(1) if swz_heads == Int32(2) else Int32(0)))")
            elif nondet_dq and eff_nondet_grid == "swz2":
                w("swz_heads = Int32(2) if (h_grid % Int32(2) == Int32(0)) else Int32(1)")
                w("swz_shift = Int32(1) if swz_heads == Int32(2) else Int32(0)")
            else:
                w("swz_heads = Int32(4) if (h_grid % Int32(4) == Int32(0)) else (Int32(2) if (h_grid % Int32(2) == Int32(0)) else Int32(1))")
                w("swz_shift = Int32(2) if swz_heads == Int32(4) else (Int32(1) if swz_heads == Int32(2) else Int32(0))")
            w("if n_kv_tiles > Int32(0) and batch_size > Int32(0) and h_kv > Int32(0) and h_q > Int32(0):")
            with w.block():
                w("k_st = cute.assume(k.stride[2], divby=8)")
                w("k_sh = cute.assume(k.stride[1], divby=8)")
                w("k_sb = cute.assume(k.stride[0], divby=8)")
                w("v_st = cute.assume(v.stride[2], divby=8)")
                w("v_sh = cute.assume(v.stride[1], divby=8)")
                w("v_sb = cute.assume(v.stride[0], divby=8)")
                w("q_st = cute.assume(q.stride[2], divby=8)")
                w("q_sh = cute.assume(q.stride[1], divby=8)")
                w("q_sb = cute.assume(q.stride[0], divby=8)")
                w("do_st = cute.assume(do.stride[2], divby=8)")
                w("do_sh = cute.assume(do.stride[1], divby=8)")
                w("do_sb = cute.assume(do.stride[0], divby=8)")
                k_it = "cute.recast_ptr(k.iterator, dtype=Float16)" if is_f16 else "k.iterator"
                v_it = "cute.recast_ptr(v.iterator, dtype=Float16)" if is_f16 else "v.iterator"
                q_it = "cute.recast_ptr(q.iterator, dtype=Float16)" if is_f16 else "q.iterator"
                do_it = "cute.recast_ptr(do.iterator, dtype=Float16)" if is_f16 else "do.iterator"
                dk_it = "cute.recast_ptr(dk.iterator, dtype=Float16)" if is_f16 else "dk.iterator"
                dv_it = "cute.recast_ptr(dv.iterator, dtype=Float16)" if is_f16 else "dv.iterator"
                w(f"mK_4d = cute.make_tensor({k_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(k_st, 1, k_sh, k_sb)))")
                w(f"mV_4d = cute.make_tensor({v_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(v_st, 1, v_sh, v_sb)))")
                if pack_gqa_5d:
                    # True 5D PACK_GQA: fold (2 adjacent Q heads, t_len) into mode 0 -> hardware UTMALDG.5D!
                    w(f"mQ_4d = cute.make_tensor({q_it}, cute.make_layout(((2, t_len), BD, h_q_pairs, batch_size), stride=((q_sh, q_st), 1, q_sh * Int64(2), q_sb)))")
                    w(f"mDO_4d = cute.make_tensor({do_it}, cute.make_layout(((2, t_len), BD, h_q_pairs, batch_size), stride=((do_sh, do_st), 1, do_sh * Int64(2), do_sb)))")
                else:
                    w(f"mQ_4d = cute.make_tensor({q_it}, cute.make_layout((t_len, BD, h_q, batch_size), stride=(q_st, 1, q_sh, q_sb)))")
                    w(f"mDO_4d = cute.make_tensor({do_it}, cute.make_layout((t_len, BD, h_q, batch_size), stride=(do_st, 1, do_sh, do_sb)))")
                # 4D TMA descriptors for dK / dV epilogue (UTMASTG.4D or UTMAREDG.4D.ADD)
                if pack_factor == 0:
                    w("dk_st = cute.assume(dk.stride[2], divby=8)")
                    w("dk_sh = cute.assume(dk.stride[1], divby=8)")
                    w("dk_sb = cute.assume(dk.stride[0], divby=8)")
                    w("dv_st = cute.assume(dv.stride[2], divby=8)")
                    w("dv_sh = cute.assume(dv.stride[1], divby=8)")
                    w("dv_sb = cute.assume(dv.stride[0], divby=8)")
                    w(f"mDK_4d = cute.make_tensor({dk_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(dk_st, 1, dk_sh, dk_sb)))")
                    w(f"mDV_4d = cute.make_tensor({dv_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(dv_st, 1, dv_sh, dv_sb)))")
                    w("tma_dk, gDK = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDK_4d, lay_dkv_epi, (128, 64))")
                    w("tma_dv, gDV = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDV_4d, lay_dkv_epi, (128, 64))")
                else:
                    w("dk_st = cute.assume(dk.stride[2], divby=4)")
                    w("dk_sh = cute.assume(dk.stride[1], divby=4)")
                    w("dk_sb = cute.assume(dk.stride[0], divby=4)")
                    w("dv_st = cute.assume(dv.stride[2], divby=4)")
                    w("dv_sh = cute.assume(dv.stride[1], divby=4)")
                    w("dv_sb = cute.assume(dv.stride[0], divby=4)")
                    dkv_h_dim = "h_kv" if nondet_dq else "h_grid"
                    dkv_op = "cpasync.CopyReduceBulkTensorTileS2GOp()" if nondet_dq else "cpasync.CopyBulkTensorTileS2GOp()"
                    w(f"mDK_4d = cute.make_tensor(dk.iterator, cute.make_layout((t_len, BD, {dkv_h_dim}, batch_size), stride=(dk_st, 1, dk_sh, dk_sb)))")
                    w(f"mDV_4d = cute.make_tensor(dv.iterator, cute.make_layout((t_len, BD, {dkv_h_dim}, batch_size), stride=(dv_st, 1, dv_sh, dv_sb)))")
                    w(f"tma_dk, gDK = cpasync.make_tiled_tma_atom({dkv_op}, mDK_4d, lay_dkv_epi, (128, 32))")
                    w(f"tma_dv, gDV = cpasync.make_tiled_tma_atom({dkv_op}, mDV_4d, lay_dkv_epi, (128, 32))")
                if is_2cta:
                    w(f"mKt_4d = cute.make_tensor({k_it}, cute.make_layout((BD, t_len, h_kv, batch_size), stride=(1, k_st, k_sh, k_sb)))")
                    if pack_gqa_5d:
                        w(f"mQt_4d = cute.make_tensor({q_it}, cute.make_layout((BD, (2, t_len), h_q_pairs, batch_size), stride=(1, (q_sh, q_st), q_sh * Int64(2), q_sb)))")
                        w(f"mDOt_4d = cute.make_tensor({do_it}, cute.make_layout((BD, (2, t_len), h_q_pairs, batch_size), stride=(1, (do_sh, do_st), do_sh * Int64(2), do_sb)))")
                    else:
                        w(f"mQt_4d = cute.make_tensor({q_it}, cute.make_layout((BD, t_len, h_q, batch_size), stride=(1, q_st, q_sh, q_sb)))")
                        w(f"mDOt_4d = cute.make_tensor({do_it}, cute.make_layout((BD, t_len, h_q, batch_size), stride=(1, do_st, do_sh, do_sb)))")
                    w("op_a_ss = bh.cluster_shape_to_tma_atom_A((2, 1, 1), mma_ss.thr_id)")
                    w("op_b_ss = bh.cluster_shape_to_tma_atom_B((2, 1, 1), mma_ss.thr_id)")
                    w("op_b_ts = bh.cluster_shape_to_tma_atom_B((2, 1, 1), mma_ts.thr_id)")
                    w("op_b_dq = bh.cluster_shape_to_tma_atom_B((2, 1, 1), mma_dq.thr_id)")
                    w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_A(op_a_ss, mK_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cta_vmnk.shape)")
                    w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_A(op_a_ss, mV_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cta_vmnk.shape)")
                    w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_B(op_b_ss, mQ_4d, cute.slice_(lay_q_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cta_vmnk.shape)")
                    w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_B(op_b_ss, mDO_4d, cute.slice_(lay_do_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cta_vmnk.shape)")
                    w("tma_kt, gKt = cute.nvgpu.make_tiled_tma_atom_B(op_b_dq, mKt_4d, cute.slice_(lay_kt_b, (None, None, None, 0)), (BN_Q, BD, BM_KV_CL), mma_dq, cta_vmnk.shape)")
                    w("tma_qt, gQt = cute.nvgpu.make_tiled_tma_atom_B(op_b_ts, mQt_4d, cute.slice_(lay_qt_b, (None, None, None, 0)), (BM_KV_CL, BD, BN_Q), mma_ts, cta_vmnk.shape)")
                    w("tma_dot, gDOt = cute.nvgpu.make_tiled_tma_atom_B(op_b_ts, mDOt_4d, cute.slice_(lay_qt_b, (None, None, None, 0)), (BM_KV_CL, BD, BN_Q), mma_ts, cta_vmnk.shape)")
                    pdl_kw = ", use_pdl=True" if use_pdl else ""
                    w(f"kernel({', '.join(kern_args)}).launch(")
                    w("    grid=[grid_clusters * Int32(2), 1, 1]," if persistent else ("    grid=[h_grid * Int32(2), n_kv_tiles, batch_size]," if use_head_major else "    grid=[n_kv_tiles * swz_heads * Int32(2), h_grid // swz_heads, batch_size],"))
                    w(f"    block=[TC_THREADS, 1, 1], cluster=(2, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                    w(")")
                else:
                    pdl_kw = ", use_pdl=True" if use_pdl else ""
                    w("cl_1 = cute.make_layout((1, 1, 1))")
                    w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                    w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                    w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_4d, cute.slice_(lay_q_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                    w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mDO_4d, cute.slice_(lay_do_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                    w(f"kernel({', '.join(kern_args)}).launch(")
                    w("    grid=[grid_clusters, 1, 1]," if persistent else ("    grid=[h_grid, n_kv_tiles, batch_size]," if use_head_major else "    grid=[n_kv_tiles * swz_heads, h_grid // swz_heads, batch_size],"))
                    w(f"    block=[TC_THREADS, 1, 1], cluster=(1, 1, 1), min_blocks_per_mp=1, stream=stream{pdl_kw},")
                    w(")")
        w("")
        w("return host")
    w("")
    return tc_spec



# --------------------------------------------------------------------------- Public Entry Points (Catalog Adapter + Standalone)
