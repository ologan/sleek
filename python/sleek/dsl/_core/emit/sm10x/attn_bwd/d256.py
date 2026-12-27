# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM100/SM103 ``tcgen05`` 1-CTA ``D=256`` 16-warp 5-MMA KV-outer attention backward emitter (Layer 5).

Clean-room architecture for ``head_dim=256`` (``BM_KV=128, BN_Q=64, BD=256``, ``cta_group=1``):
  - **TMEM (512/512 cols exact):**
      * ``[0..64)``: ``tST`` (``128x64`` F32) / ``tPT`` (``128x64`` BF16 in ``[0..32)``).
      * ``[64..128)``: ``tDPT`` (``128x64`` F32) / ``tDST`` (``128x64`` BF16 in ``[64..96)``).
      * ``[0..128)``: ``tDQ`` (``64x128`` F32, aliased after ``dV``/``dK`` finish: ``dQ_lo`` then ``dQ_hi``).
      * ``[128..384)``: ``tDV`` (``128x256`` F32, persistent across all Q steps: ``dV_lo`` + ``dV_hi``).
      * ``[384..512)``: ``tDK_step`` (``128x128`` F32 scratch: per-step ``dK_step_lo`` drained into
        ``compute_0``'s 128-float register accumulator, then ``dK_step_hi`` drained into ``compute_1``'s
        128-float register accumulator).
  - **SMEM (219 KiB <= 227 KiB):**
      * Lower MMA buffers: ``sK`` (64 KiB) + ``sV`` (64 KiB) + ``sQ`` (32 KiB) + ``sDO`` (32 KiB)
        + ``sDS`` (16 KiB) = 208 KiB (212,992 B > 130,048 B).
      * Upper 128 KiB SMEM: ``sLSE[2]`` (512 B) + ``sdPsum[2]`` (512 B) + optional ``sDocQ`` (256 B)
        + ``sdQaccum`` (``2 x 64 x 16`` FP32 = 8 KiB) + mbarriers.
  - **4-D Hardware TMA bulk ``dQ`` reduce:**
      * ``dq_reduce`` loads ``tDQ`` (``64x128``) via ``Ld16x256b.x4`` (16 floats/thr), stages
        row-major ``(64, 16)`` chunks into ``sdQaccum``, and issues 4-D ``CopyReduceBulkTensorTileS2GOp``
        into plain row-major ``dq_accum[B, Hq, T, 256]`` (hardware OOB clipping -> arbitrary ``T >= 1``!).
  - **Full ``AttentionVariant`` parity:**
      * Causal, bidirectional, GQA/MQA/MHA, arbitrary ``T >= 1``, deterministic SPT ``dq_sem`` default
        + opt-in ``nondet_dq``, ``softcap``, ``alibi``, ``score_mod``, ``block_mask``, ``mask_mod``,
        ``doc_mask``, ``key_mask``, ``head_bias``, ``score_bias``, and fused FP32 ``score_bias_grad``.

Pure Python standard library only (Layer 5; zero third-party imports).
"""
from __future__ import annotations

from typing import Any

from ....base import EmitError
from ...sm12x.gemm import _W
from ....ws import Tcgen05Spec
from ....ws.tcgen05_attn_bwd import attn_bwd_reg_budget
from .ptx import (
    _SMEM_DESC_HI_SW128,
    _tcgen05_idesc,
    emit_bwd_ptx_helpers,
)

LOG2_E_F32 = 1.4426950408889634


def _emit_d256_mma_ptx_helpers(w: _W, *, qkv_dtype: str = "bfloat16") -> None:
    """Emit unrolled inline-PTX ``tcgen05.mma.cta_group::1`` helpers for ``D=256`` (``128x64x256``)."""
    idesc_ss = _tcgen05_idesc(128, 64, a_mn=False, b_mn=False, qkv_dtype=qkv_dtype)
    idesc_ts = _tcgen05_idesc(128, 128, a_mn=False, b_mn=True, qkv_dtype=qkv_dtype)
    idesc_dq = _tcgen05_idesc(64, 128, a_mn=True, b_mn=True, qkv_dtype=qkv_dtype)

    # 1. SS MMA (128x64x256): S = K @ Q^T, dP = V @ dO^T (16 K-steps of 16; A hi-stride 1024, B hi-stride 512)
    ss_lines = [
        f"{{ .reg .b32 la, lb, hi, id; .reg .b64 da, db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_ss}; "
        f"setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r3}}, 0; selp.b32 la, {{$r3}}, {{$r1}}, pz; selp.b32 lb, {{$r3}}, {{$r2}}, pz;"
    ]
    prev_a, prev_b = 0, 0
    for ki in range(16):
        a_off = (ki % 4) * 2 + (ki // 4) * 1024
        b_off = (ki % 4) * 2 + (ki // 4) * 512
        p_reg = "p0" if ki == 0 else "p1"
        da_step = a_off - prev_a
        db_step = b_off - prev_b
        prev_a, prev_b = a_off, b_off
        a_inc = "" if da_step == 0 else f"add.u32 la, la, {da_step}; "
        b_inc = "" if db_step == 0 else f"add.u32 lb, lb, {db_step}; "
        ss_lines.append(
            f"{a_inc}mov.b64 da, {{la, hi}}; {b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::1.kind::f16 [{{$r0}}], da, db, id, {p_reg};"
        )
    ss_lines.append("}")
    ss_ptx = " ".join(ss_lines)

    # 2. TS MMA (128x128x64): dV_lo/hi += P^T @ dO_lo/hi, dK_step_lo/hi = dS^T @ Q_lo/hi (4 K-steps of 16)
    ts_lines = [
        f"{{ .reg .b32 ta, lb, hi, id; .reg .b64 db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_ts}; "
        f"setp.ne.s32 p0, {{$r3}}, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r4}}, 0; selp.b32 ta, {{$r4}}, {{$r1}}, pz; selp.b32 lb, {{$r4}}, {{$r2}}, pz;"
    ]
    for ki in range(4):
        p_reg = "p0" if ki == 0 else "p1"
        a_inc = "" if ki == 0 else "add.u32 ta, ta, 8; "
        b_inc = "" if ki == 0 else "add.u32 lb, lb, 128; "
        ts_lines.append(
            f"{a_inc}{b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::1.kind::f16 [{{$r0}}], [ta], db, id, {p_reg};"
        )
    ts_lines.append("}")
    ts_ptx = " ".join(ts_lines)

    # 3. dQ MMA (64x128x128): dQ_lo/hi = sDS @ sK_lo/hi (8 K-steps of 16)
    dq_lines = [
        f"{{ .reg .b32 la, lb, hi, id; .reg .b64 da, db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_dq}; "
        f"setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r3}}, 0; selp.b32 la, {{$r3}}, {{$r1}}, pz; selp.b32 lb, {{$r3}}, {{$r2}}, pz;"
    ]
    for ki in range(8):
        p_reg = "p0" if ki == 0 else "p1"
        a_inc = "" if ki == 0 else "add.u32 la, la, 128; "
        b_inc = "" if ki == 0 else "add.u32 lb, lb, 128; "
        dq_lines.append(
            f"{a_inc}mov.b64 da, {{la, hi}}; {b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::1.kind::f16 [{{$r0}}], da, db, id, {p_reg};"
        )
    dq_lines.append("}")
    dq_ptx = " ".join(dq_lines)

    w("@cute.jit")
    w("def _mma_ss_d256(tmem_d: Int32, a_lo: Uint32, b_lo: Uint32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({ss_ptx!r}, write_only_types=[], read_only_args=[tmem_d, a_lo, b_lo, guard])")
    w("")
    w("@cute.jit")
    w("def _mma_ts_d256(tmem_d: Int32, tmem_a: Int32, b_lo: Uint32, acc0: Int32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({ts_ptx!r}, write_only_types=[], read_only_args=[tmem_d, tmem_a, b_lo, acc0, guard])")
    w("")
    w("@cute.jit")
    w("def _mma_dq_d256(tmem_d: Int32, a_lo: Uint32, b_lo: Uint32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({dq_ptx!r}, write_only_types=[], read_only_args=[tmem_d, a_lo, b_lo, guard])")
    w("")


def emit_bwd_d256_kernel(
    w: _W,
    *,
    nondet_dq: bool,
    use_spt: bool,
    allow_racy: bool,
    tc_spec: Tcgen05Spec,
    pack_factor: int = 0,
    pack_gqa_5d: bool = False,
    fast_exp2_mode: str = "none",
    dq_fp16: bool = False,
    fixed_shift_bwd: bool = False,
    causal: bool = True,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    score_mod: Any = None,
    block_mask: bool = False,
    mask_mod: Any = None,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    qkv_dtype: str = "bfloat16",
) -> Tcgen05Spec:
    """Emit the 16-warp ``setmaxnreg`` 1-CTA ``D=256`` ``tcgen05`` attention backward module."""
    if qkv_dtype not in ("bfloat16", "float16"):
        raise ValueError(f"emit_bwd_d256_kernel: qkv_dtype must be 'bfloat16' or 'float16', got {qkv_dtype!r}")
    is_f16 = qkv_dtype == "float16"
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    cvt_16x2 = "_cvt_f16x2" if is_f16 else "_cvt_bf16x2"
    if pack_factor != 0 or pack_gqa_5d or dq_fp16 or fixed_shift_bwd or fast_exp2_mode != "none":
        raise EmitError(
            "E-SHAPE",
            "D=256 tcgen05 backward supports standard 1-CTA 4D FP32 dq_accum (pack_factor=0)",
            None,
            "use pack_factor=0, pack_gqa_5d=False, dq_fp16=False, fixed_shift_bwd=False, fast_exp2_mode='none' for head_dim=256",
        )

    has_sb = bool(score_bias) or bool(score_bias_grad)
    has_sm = (
        (float(softcap or 0.0) > 0.0) or bool(alibi) or (score_mod is not None)
        or (mask_mod is not None) or bool(key_mask) or bool(head_bias) or has_sb
    )
    regs_dq, regs_c0, _regs_c1, regs_wg3 = attn_bwd_reg_budget(
        head_dim=256, cta_group=1, nondet_dq=nondet_dq, has_score_mod=has_sm, has_score_bias=has_sb,
    )
    rmap = tc_spec.res_map()

    # Flat C-ABI parameter list (exact match to emit_bwd_kernel / _compile.py)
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
        "tma_dk: cute.CopyAtom", "mDK: cute.Tensor",
        "tma_dv: cute.CopyAtom", "mDV: cute.Tensor",
        "tma_dq: cute.CopyAtom", "mDQ: cute.Tensor",
        "lse_log2: cute.Tensor",
        "delta: cute.Tensor",
    ]
    kern_args = [
        "tma_k", "gK",
        "tma_v", "gV",
        "tma_q", "gQ",
        "tma_do", "gDO",
        "tma_dk", "gDK",
        "tma_dv", "gDV",
        "tma_dq", "gDQ",
        "lse_log2",
        "delta",
    ]
    if not nondet_dq:
        kern_params.append("dq_sem: cute.Tensor")
        kern_args.append("dq_sem")
    if block_mask:
        kern_params.extend(["q_num_blocks: cute.Tensor", "q_indices: cute.Tensor"])
        kern_args.extend(["q_num_blocks", "q_indices"])
        if not nondet_dq:
            kern_params.append("q_sem_ranks: cute.Tensor")
            kern_args.append("q_sem_ranks")
    if doc_mask:
        kern_params.append("doc_id: cute.Tensor")
        kern_args.append("doc_id")
    if key_mask:
        kern_params.append("key_mask: cute.Tensor")
        kern_args.append("key_mask")
    if head_bias:
        kern_params.append("head_bias: cute.Tensor")
        kern_args.append("head_bias")
    if score_bias:
        kern_params.append("score_bias: cute.Tensor")
        kern_args.append("score_bias")
    if score_bias_grad:
        kern_params.append("d_score_bias: cute.Tensor")
        kern_args.append("d_score_bias")
    kern_params.extend([
        "mma_ss: cute.TiledMma",
        "mma_ts: cute.TiledMma",
        "mma_dq: cute.TiledMma",
        "lay_kv_a: cute.ComposedLayout",
        "lay_q_bk: cute.ComposedLayout",
        "lay_ds_mn: cute.ComposedLayout",
        "lay_k_mn: cute.ComposedLayout",
        "lay_q_bmn: cute.ComposedLayout",
        "lay_dkv_epi: cute.ComposedLayout",
        "lay_dq_epi: cute.Layout",
        "batch_size: Int32",
        "t_len: Int32",
        "h_q: Int32",
        "h_kv: Int32",
        "sm_scale: Float32",
        "swz_shift: Int32",
        "gqa_group_in: Int32",
    ])
    kern_args.extend([
        "mma_ss", "mma_ts", "mma_dq",
        "lay_kv_a", "lay_q_bk", "lay_ds_mn", "lay_k_mn", "lay_q_bmn", "lay_dkv_epi", "lay_dq_epi",
        "batch_size", "t_len", "h_q", "h_kv", "sm_scale", "swz_shift", "gqa_group",
    ])
    if block_mask:
        kern_params.extend(["bm_b_stride: Int32", "bm_h_stride: Int32", "n_kv_blocks: Int32"])
        kern_args.extend(["bm_b_stride", "bm_h_stride", "n_kv_blocks"])
    if score_bias:
        kern_params.extend(["sb_b_div: Int32", "sb_b_stride: Int32", "sb_h_stride: Int32", "sb_q_stride: Int32"])
        kern_args.extend(["sb_b_div", "sb_b_stride", "sb_h_stride", "sb_q_stride"])

    sm_ops: frozenset[str] = frozenset()
    sm_vars: frozenset[str] = frozenset()
    sm_diff = None
    sm_diff_is_one = True
    if score_mod is not None or mask_mod is not None:
        from ....score_mod import (
            Const as _SmConst,
            emit_cute_cond,
            emit_cute_expr,
            emit_cute_expr_pair,
            simplify_score_expr,
            uses_ops,
            uses_vars,
        )

        if score_mod is not None:
            score_mod, _ = simplify_score_expr(score_mod)
            sm_diff, _ = simplify_score_expr(score_mod.diff_score())
            sm_diff_is_one = isinstance(sm_diff, _SmConst) and sm_diff.val == 1.0
            sm_ops = uses_ops(score_mod) | uses_ops(sm_diff)
            sm_vars = uses_vars(score_mod) | uses_vars(sm_diff)
        if mask_mod is not None:
            sm_ops = sm_ops | uses_ops(mask_mod)
            sm_vars = sm_vars | uses_vars(mask_mod)

    has_score_mod = (float(softcap) > 0.0) or bool(alibi) or (score_mod is not None) or bool(score_bias)
    need_head = bool(alibi or head_bias or score_bias or ("head" in sm_vars))
    need_q_pos = bool(alibi or score_bias or ("q_pos" in sm_vars))

    w("import cutlass.pipeline as pipeline")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    w(f"from cutlass import {qkv_ct}, Float32, Int32, Int64, Uint8, Uint32, Uint64")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    w("")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w("BM_KV_CL = 128")
    w("BN_Q = 64")
    w("BD = 256")
    w("TMEM_COLS = 512")
    w("TC_THREADS = 512")
    w(f"REGS_DQ = {regs_dq}")
    w(f"REGS_COMPUTE = {regs_c0}")
    w(f"REGS_WG3 = {regs_wg3}")
    w("REGS_EMPTY = 24")
    w(f"USE_SPT = {bool(use_spt)!r}")
    w(f"NONDET_DQ = {bool(nondet_dq)!r}")
    w(f"CAUSAL = {bool(causal)!r}")
    w("")

    emit_bwd_ptx_helpers(
        w,
        is_2cta=False,
        nondet_dq=nondet_dq,
        fast_exp2_mode="none",
        dq_fp16=False,
        emit_tanh=(float(softcap) > 0.0 or ("tanh" in sm_ops)),
        emit_lg2=("log2" in sm_ops),
        emit_score_bias=bool(score_bias),
        emit_score_bias_grad=bool(score_bias_grad),
        qkv_dtype=qkv_dtype,
    )
    _emit_d256_mma_ptx_helpers(w, qkv_dtype=qkv_dtype)

    def _emit_tile_coords(*, need_kv: bool = False, need_hq: bool = False) -> None:
        w("n_kv_tiles = cute.ceil_div(t_len, BM_KV_CL)")
        w("gqa_group = gqa_group_in")
        w("work_n_desc = bidx >> swz_shift")
        if use_spt:
            w("work_n = n_kv_tiles - Int32(1) - work_n_desc")
        else:
            w("work_n = work_n_desc")
        if need_kv or need_hq or block_mask:
            w("h_in_sec = bidx & ((Int32(1) << swz_shift) - Int32(1))")
            w("h_kv_idx = (bidy << swz_shift) + h_in_sec")
        if block_mask:
            w("qb_end = (t_len + Int32(63)) >> Int32(6)")
            w("bm_row = cute.arch.make_warp_uniform((batch * bm_b_stride + h_kv_idx * bm_h_stride) * n_kv_blocks + work_n)")
            w("n_qb = cute.arch.make_warp_uniform(q_num_blocks[bm_row])")
            w("qb_start = Int32(0)")
        else:
            w("qb_start = work_n * Int32(2)" if causal else "qb_start = Int32(0)")
            w("qb_end = (t_len + Int32(63)) >> Int32(6)")
            w("n_qb = cutlass.max(Int32(0), qb_end - qb_start)")
        w("total_steps = gqa_group * n_qb")
        if need_hq:
            w("h_q_start = h_kv_idx * gqa_group")
        if need_kv:
            w("k_start = cute.arch.make_warp_uniform(work_n * Int32(128))")

    t_st_col = rmap["tST"].col_start        # 0
    t_pt_col = rmap["tPT"].col_start        # 0
    t_dpt_col = rmap["tDPT"].col_start      # 64
    t_dst_col = rmap["tDST"].col_start      # 64
    t_dq_col = rmap["tDQ"].col_start        # 0
    t_dv_col = rmap["tDV"].col_start        # 128
    t_dk_col = rmap["tDK_step"].col_start   # 384

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({', '.join(kern_params)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, bidy, batch = cute.arch.block_idx()")
            w("warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            w("if warp_id == 13:")
            with w.block():
                w("cpasync.prefetch_descriptor(tma_k)")
                w("cpasync.prefetch_descriptor(tma_v)")
                w("cpasync.prefetch_descriptor(tma_q)")
                w("cpasync.prefetch_descriptor(tma_do)")
                w("cpasync.prefetch_descriptor(tma_dk)")
                w("cpasync.prefetch_descriptor(tma_dv)")
                w("cpasync.prefetch_descriptor(tma_dq)")
            w("")
            w("@cute.struct")
            w("class SharedStorage:")
            with w.block():
                w(f"sK: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_kv_a.outer)], 128]")
                w(f"sV: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_kv_a.outer)], 128]")
                w(f"sQ: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_q_bk.outer)], 128]")
                w(f"sDO: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_q_bk.outer)], 128]")
                w(f"sDS: cute.struct.Align[cute.struct.MemRange[{qkv_ct}, cute.cosize(lay_ds_mn.outer)], 128]")
                # Upper 128 KiB SMEM (> 130,048 B): sLSE[2], sdPsum[2], [sDocQ], sdQaccum[2]
                w("sLSE: cute.struct.Align[cute.struct.MemRange[Float32, 128], 128]")
                w("sdPsum: cute.struct.Align[cute.struct.MemRange[Float32, 128], 128]")
                if doc_mask:
                    w("sDocQ: cute.struct.Align[cute.struct.MemRange[Int32, 64], 128]")
                w("sdQaccum: cute.struct.Align[cute.struct.MemRange[Float32, 2 * 64 * 16], 128]")
                w("q_bars: cute.struct.MemRange[Int64, 2]")
                w("do_bars: cute.struct.MemRange[Int64, 2]")
                w("lse_bars: cute.struct.MemRange[Int64, 4]")
                w("dpsum_bars: cute.struct.MemRange[Int64, 4]")
                w("st_bars: cute.struct.MemRange[Int64, 2]")
                w("dpt_bars: cute.struct.MemRange[Int64, 2]")
                w("pt_bars: cute.struct.MemRange[Int64, 2]")
                w("dst_bars: cute.struct.MemRange[Int64, 2]")
                w("ds_bars: cute.struct.MemRange[Int64, 2]")
                w("dk0_bars: cute.struct.MemRange[Int64, 2]")
                w("dk1_bars: cute.struct.MemRange[Int64, 2]")
                w("dq_bars: cute.struct.MemRange[Int64, 2]")
                w("dv_bars: cute.struct.MemRange[Int64, 2]")
                w("tmem_buf: cute.struct.MemRange[Int32, 1]")
            w("")
            w("smem = utils.SmemAllocator()")
            w("storage = smem.allocate(SharedStorage)")
            w("cta_layout = cute.make_layout((1, 1, 1, 1))")
            w(f"tx_kv = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_kv_a, (None, None, None, 0)))")
            w(f"tx_q = cute.size_in_bytes({qkv_ct}, cute.slice_(lay_q_bk, (None, None, None, 0)))")

            def _emit_pipe(pname: str, bar_field: str, kind: str, stages: int, prod_cnt: int = 1, cons_cnt: int = 1, tx_expr: str = "") -> None:
                if kind == "tma_umma":
                    w(f"{pname} = pipeline.PipelineTmaUmma.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                    w(f"    tx_count={tx_expr}, cta_layout_vmnk=cta_layout, defer_sync=True,")
                    w(")")
                elif kind == "async_umma":
                    w(f"{pname} = pipeline.PipelineAsyncUmma.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages},")
                    w(f"    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {prod_cnt}),")
                    w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
                    w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
                    w(")")
                elif kind == "umma_async":
                    w(f"{pname} = pipeline.PipelineUmmaAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages},")
                    w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                    w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cons_cnt}),")
                    w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
                    w(")")
                else:
                    w(f"{pname} = pipeline.PipelineAsync.create(")
                    w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages},")
                    w(f"    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {prod_cnt}),")
                    w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {cons_cnt}),")
                    w("    defer_sync=True,")
                    w(")")

            _emit_pipe("q_pipe", "q_bars", "tma_umma", 1, tx_expr="tx_q")
            _emit_pipe("do_pipe", "do_bars", "tma_umma", 1, tx_expr="tx_q")
            _emit_pipe("lse_pipe", "lse_bars", "async", 2, prod_cnt=32, cons_cnt=256)
            _emit_pipe("dpsum_pipe", "dpsum_bars", "async", 2, prod_cnt=32, cons_cnt=256)
            _emit_pipe("st_pipe", "st_bars", "umma_async", 1, cons_cnt=8)
            _emit_pipe("dpt_pipe", "dpt_bars", "umma_async", 1, cons_cnt=8)
            _emit_pipe("pt_pipe", "pt_bars", "async_umma", 1, prod_cnt=8)
            _emit_pipe("dst_pipe", "dst_bars", "async_umma", 1, prod_cnt=8)
            _emit_pipe("ds_pipe", "ds_bars", "async_umma", 1, prod_cnt=8)
            _emit_pipe("dk0_pipe", "dk0_bars", "umma_async", 1, cons_cnt=4)
            _emit_pipe("dk1_pipe", "dk1_bars", "umma_async", 1, cons_cnt=4)
            _emit_pipe("dq_pipe", "dq_bars", "umma_async", 1, cons_cnt=4)
            _emit_pipe("dv_pipe", "dv_bars", "umma_async", 1, cons_cnt=8)
            w("")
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
            w("")

            # ==================================================================
            # Warpgroup 3 (warps 12..13): MMA (w12) & TMA + stats loader (w13)
            # ==================================================================
            w("if warp_id >= 12:")
            with w.block():
                w("if warp_id == 13:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_WG3)")
                    _emit_tile_coords(need_hq=True)
                    w("lane_13 = tidx & Int32(31)")
                    w("sK_a = storage.sK.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sV_a = storage.sV.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sQ_k = storage.sQ.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                    w("sDO_k = storage.sDO.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                    w("sLSE_t = storage.sLSE.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
                    w("sdPsum_t = storage.sdPsum.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
                    w("thr_ss = mma_ss.get_slice(0)")
                    w("gK_all = cute.local_tile(mK, (BM_KV_CL, BD), (None, None, None, None))")
                    w("gV_all = cute.local_tile(mV, (BM_KV_CL, BD), (None, None, None, None))")
                    w("gQ_all = cute.local_tile(mQ, (BN_Q, BD), (None, None, None, None))")
                    w("gDO_all = cute.local_tile(mDO, (BN_Q, BD), (None, None, None, None))")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK_a, 0, 3), cute.group_modes(thr_ss.partition_A(gK_all), 0, 3))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV_a, 0, 3), cute.group_modes(thr_ss.partition_A(gV_all), 0, 3))")
                    w("tQs, tQg_all = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ_k, 0, 3), cute.group_modes(thr_ss.partition_B(gQ_all), 0, 3))")
                    w("tDOs, tDOg_all = cpasync.tma_partition(tma_do, Int32(0), cute.make_layout(1), cute.group_modes(sDO_k, 0, 3), cute.group_modes(thr_ss.partition_B(gDO_all), 0, 3))")
                    w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("do_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("lse_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                    w("dpsum_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)")
                    w("if total_steps > Int32(0):")
                    with w.block():
                        w("h_q_cur = h_q_start")
                        w("q_step = Int32(0)")
                        if block_mask:
                            w("qb = cute.arch.make_warp_uniform(q_indices[bm_row, Int32(0)] & Int32(0x7FFFFFFF))")
                        else:
                            w("qb = qb_start")
                        # Step 0: fold sK into q_pipe(0), sV into do_pipe(0)
                        w("q_pipe.producer_acquire(q_prod, expected_tx=tx_q + tx_kv)")
                        w("q0_bar = q_pipe.producer_get_barrier(q_prod)")
                        w("cute.copy(tma_k, tKg_all[(None, work_n, 0, h_kv_idx, batch)], tKs[(None, 0)], tma_bar_ptr=q0_bar)")
                        w("cute.copy(tma_q, tQg_all[(None, qb, 0, h_q_cur, batch)], tQs[(None, 0)], tma_bar_ptr=q0_bar)")
                        w("q_pipe.producer_commit(q_prod)")
                        w("q_prod.advance()")
                        w("lse_pipe.producer_acquire(lse_prod)")
                        w("q_i0 = qb * Int32(64) + lane_13")
                        w("q_i1 = q_i0 + Int32(32)")
                        w("sLSE_t[lse_prod.index, lane_13] = lse_log2[batch, h_q_cur, q_i0] if q_i0 < t_len else Float32(0.0)")
                        w("sLSE_t[lse_prod.index, lane_13 + Int32(32)] = lse_log2[batch, h_q_cur, q_i1] if q_i1 < t_len else Float32(0.0)")
                        w("lse_pipe.producer_commit(lse_prod)")
                        w("lse_prod.advance()")
                        w("do_pipe.producer_acquire(do_prod, expected_tx=tx_q + tx_kv)")
                        w("do0_bar = do_pipe.producer_get_barrier(do_prod)")
                        w("cute.copy(tma_v, tVg_all[(None, work_n, 0, h_kv_idx, batch)], tVs[(None, 0)], tma_bar_ptr=do0_bar)")
                        w("cute.copy(tma_do, tDOg_all[(None, qb, 0, h_q_cur, batch)], tDOs[(None, 0)], tma_bar_ptr=do0_bar)")
                        w("do_pipe.producer_commit(do_prod)")
                        w("do_prod.advance()")
                        w("dpsum_pipe.producer_acquire(dpsum_prod)")
                        w("sdPsum_t[dpsum_prod.index, lane_13] = delta[batch, h_q_cur, q_i0] if q_i0 < t_len else Float32(0.0)")
                        w("sdPsum_t[dpsum_prod.index, lane_13 + Int32(32)] = delta[batch, h_q_cur, q_i1] if q_i1 < t_len else Float32(0.0)")
                        w("dpsum_pipe.producer_commit(dpsum_prod)")
                        w("dpsum_prod.advance()")
                        # Steady loop: steps 1 .. total_steps - 1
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
                                w("qb = qb + Int32(1)")
                                w("if q_step == n_qb:")
                                with w.block():
                                    w("q_step = Int32(0)")
                                    w("qb = qb_start")
                                    w("h_q_cur = h_q_cur + Int32(1)")
                            w("q_pipe.producer_acquire(q_prod)")
                            w("cute.copy(tma_q, tQg_all[(None, qb, 0, h_q_cur, batch)], tQs[(None, 0)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                            w("q_pipe.producer_commit(q_prod)")
                            w("q_prod.advance()")
                            w("lse_pipe.producer_acquire(lse_prod)")
                            w("q_i0 = qb * Int32(64) + lane_13")
                            w("q_i1 = q_i0 + Int32(32)")
                            w("sLSE_t[lse_prod.index, lane_13] = lse_log2[batch, h_q_cur, q_i0] if q_i0 < t_len else Float32(0.0)")
                            w("sLSE_t[lse_prod.index, lane_13 + Int32(32)] = lse_log2[batch, h_q_cur, q_i1] if q_i1 < t_len else Float32(0.0)")
                            w("lse_pipe.producer_commit(lse_prod)")
                            w("lse_prod.advance()")
                            w("do_pipe.producer_acquire(do_prod)")
                            w("cute.copy(tma_do, tDOg_all[(None, qb, 0, h_q_cur, batch)], tDOs[(None, 0)], tma_bar_ptr=do_pipe.producer_get_barrier(do_prod))")
                            w("do_pipe.producer_commit(do_prod)")
                            w("do_prod.advance()")
                            w("dpsum_pipe.producer_acquire(dpsum_prod)")
                            w("sdPsum_t[dpsum_prod.index, lane_13] = delta[batch, h_q_cur, q_i0] if q_i0 < t_len else Float32(0.0)")
                            w("sdPsum_t[dpsum_prod.index, lane_13 + Int32(32)] = delta[batch, h_q_cur, q_i1] if q_i1 < t_len else Float32(0.0)")
                            w("dpsum_pipe.producer_commit(dpsum_prod)")
                            w("dpsum_prod.advance()")
                    w("q_pipe.producer_tail(q_prod)")
                    w("do_pipe.producer_tail(do_prod)")
                    w("lse_pipe.producer_tail(lse_prod)")
                    w("dpsum_pipe.producer_tail(dpsum_prod)")

                # ---- Warp 12: MMA Warp (8-MMA per step: S, dP, dV_lo, dV_hi, dK_lo, dK_hi, dQ_lo, dQ_hi)
                w("else:")
                with w.block():
                    w("cute.arch.setmaxregister_decrease(REGS_WG3)")
                    _emit_tile_coords()
                    w("sK_a = storage.sK.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sV_a = storage.sV.get_tensor(lay_kv_a.outer, swizzle=lay_kv_a.inner)")
                    w("sQ_k = storage.sQ.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                    w("sDO_k = storage.sDO.get_tensor(lay_q_bk.outer, swizzle=lay_q_bk.inner)")
                    w("sDS_mn = storage.sDS.get_tensor(lay_ds_mn.outer, swizzle=lay_ds_mn.inner)")
                    w("sK_mn = storage.sK.get_tensor(lay_k_mn.outer, swizzle=lay_k_mn.inner)")
                    w("sQ_mn = storage.sQ.get_tensor(lay_q_bmn.outer, swizzle=lay_q_bmn.inner)")
                    w("sDO_mn = storage.sDO.get_tensor(lay_q_bmn.outer, swizzle=lay_q_bmn.inner)")
                    w("thr_ss = mma_ss.get_slice(0)")
                    w("thr_ts = mma_ts.get_slice(0)")
                    w("thr_dq = mma_dq.get_slice(0)")
                    w("k_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ss.make_fragment_A(sK_a)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("v_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ss.make_fragment_A(sV_a)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("qk_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ss.make_fragment_B(sQ_k)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("dok_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ss.make_fragment_B(sDO_k)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("qmn_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ts.make_fragment_B(sQ_mn)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("domn_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_ts.make_fragment_B(sDO_mn)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("ds_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_dq.make_fragment_A(sDS_mn)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("kmn_lo = Uint32(tcgen05.smem_descriptor_to_int(thr_dq.make_fragment_B(sK_mn)[None, None, 0, 0].iterator) & Int64(0xFFFFFFFF))")
                    w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                    w("tmem_addr = cute.arch.make_warp_uniform(Int32(tmem_ptr.toint()))")
                    w("q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("do_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("st_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("dpt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("pt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("dst_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("ds_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                    w("dk0_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("dk1_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("dq_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("dv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                    w("if total_steps > Int32(0):")
                    with w.block():
                        w("dv_pipe.producer_acquire(dv_prod)")
                        w("dk0_pipe.producer_acquire(dk0_prod)")
                        w("dk1_pipe.producer_acquire(dk1_prod)")
                        w("dq_pipe.producer_acquire(dq_prod)")
                        w("for step in range(0, total_steps, 1, unroll=1):")
                        with w.block():
                            w("acc_dv = Int32(1) if step > Int32(0) else Int32(0)")
                            # 1. S = K @ Q^T -> tST[0..64)
                            w("q_pipe.consumer_wait(q_cons)")
                            w("st_pipe.producer_acquire(st_prod)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ss_d256(tmem_addr + Int32({t_st_col}), k_lo, qk_lo, step)")
                            w("st_pipe.producer_commit(st_prod)")
                            w("st_prod.advance()")
                            # 2. dP = V @ dO^T -> tDPT[64..128)
                            w("do_pipe.consumer_wait(do_cons)")
                            w("dpt_pipe.producer_acquire(dpt_prod)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ss_d256(tmem_addr + Int32({t_dpt_col}), v_lo, dok_lo, step)")
                            w("dpt_pipe.producer_commit(dpt_prod)")
                            w("dpt_prod.advance()")
                            # 3. dV_lo & dV_hi += P^T @ dO -> tDV[128..384)
                            w("pt_pipe.consumer_wait(pt_cons)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ts_d256(tmem_addr + Int32({t_dv_col}), tmem_addr + Int32({t_pt_col}), domn_lo, acc_dv, step)")
                                w(f"_mma_ts_d256(tmem_addr + Int32({t_dv_col + 128}), tmem_addr + Int32({t_pt_col}), domn_lo + Uint32(1024), acc_dv, step)")
                            w("pt_pipe.consumer_release(pt_cons)")
                            w("pt_cons.advance()")
                            w("do_pipe.consumer_release(do_cons)")
                            w("do_cons.advance()")
                            # 4. dK_step_lo = dS^T @ Q_lo -> tDK_step[384..512) -> compute_0 drains
                            w("dst_pipe.consumer_wait(dst_cons)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ts_d256(tmem_addr + Int32({t_dk_col}), tmem_addr + Int32({t_dst_col}), qmn_lo, Int32(0), step)")
                            w("dk0_pipe.producer_commit(dk0_prod)")
                            w("dk0_prod.advance()")
                            w("dk0_pipe.producer_acquire(dk0_prod)")
                            # 5. dK_step_hi = dS^T @ Q_hi -> tDK_step[384..512) -> compute_1 drains in parallel with dQ!
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_ts_d256(tmem_addr + Int32({t_dk_col}), tmem_addr + Int32({t_dst_col}), qmn_lo + Uint32(1024), Int32(0), step)")
                            w("dk1_pipe.producer_commit(dk1_prod)")
                            w("dk1_prod.advance()")
                            w("dst_pipe.consumer_release(dst_cons)")
                            w("dst_cons.advance()")
                            w("q_pipe.consumer_release(q_cons)")
                            w("q_cons.advance()")
                            # 6. dQ_lo = sDS @ sK_lo -> tDQ[0..128) -> dq_reduce drains
                            w("ds_pipe.consumer_wait(ds_cons)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_dq_d256(tmem_addr + Int32({t_dq_col}), ds_lo, kmn_lo, step)")
                            w("dq_pipe.producer_commit(dq_prod)")
                            w("dq_prod.advance()")
                            w("dq_pipe.producer_acquire(dq_prod)")
                            # 7. dQ_hi = sDS @ sK_hi -> tDQ[0..128) -> dq_reduce drains
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w(f"_mma_dq_d256(tmem_addr + Int32({t_dq_col}), ds_lo, kmn_lo + Uint32(2048), step)")
                            w("dq_pipe.producer_commit(dq_prod)")
                            w("dq_prod.advance()")
                            w("ds_pipe.consumer_release(ds_cons)")
                            w("ds_cons.advance()")
                            # Ensure dq_reduce finished dQ_hi (frees [0..128)) & compute_1 finished dK_hi (frees [384..512))
                            w("dq_pipe.producer_acquire(dq_prod)")
                            w("dk1_pipe.producer_acquire(dk1_prod)")
                        w("dv_pipe.producer_commit(dv_prod)")
                        w("dv_prod.advance()")
                    w("st_pipe.producer_tail(st_prod)")
                    w("dpt_pipe.producer_tail(dpt_prod)")
                    w("dv_pipe.producer_tail(dv_prod)")

            # ==================================================================
            # Warpgroups 1 & 2 (warps 4..11): Dual Compute WGs (200/208 regs)
            #   compute_0 (w4..7): q=0..31, rDK_acc[0:128], epilogue dK/dV[:, 0:128]
            #   compute_1 (w8..11): q=32..63, rDK_acc[128:256], epilogue dK/dV[:, 128:256]
            # ==================================================================
            w("elif warp_id >= 4:")
            with w.block():
                w("cute.arch.setmaxregister_increase(REGS_COMPUTE)")
                w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                _emit_tile_coords(need_kv=True, need_hq=need_head)
                w("wg_id = cute.arch.make_warp_uniform(Int32(0) if warp_id < 8 else Int32(1))")
                w("wg_tid = tidx - Int32(128) if warp_id < 8 else tidx - Int32(256)")
                w("q_col_base = cute.arch.make_warp_uniform(wg_id * Int32(32))")
                w("wg_bf16_col = cute.arch.make_warp_uniform(wg_id * Int32(16))")
                w("bar_compute = pipeline.NamedBarrier(barrier_id=1, num_threads=256)")
                w("sLSE = storage.sLSE.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
                w("sdPsum = storage.sdPsum.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
                w(f"sDS_view = cute.make_tensor(cute.recast_ptr(storage.sDS.data_ptr(), lay_ds_mn.inner, dtype={qkv_ct}), cute.make_layout((128, 64), stride=(64, 1)))")
                w("c_ss_fake = mma_ss.make_fragment_C(mma_ss.partition_shape_C((BM_KV_CL, BN_Q)))")
                w("c_ts_fake = mma_ts.make_fragment_C(mma_ts.partition_shape_C((BM_KV_CL, 128)))")
                w("ld_8_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8, tcgen05.Pack.NONE), Float32)")
                w(f"st_8_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x8, tcgen05.Unpack.NONE), {qkv_ct})")
                w(f"tST_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_st_col}) + q_col_base), c_ss_fake.layout)[(None, None), 0, 0], (128, 32), (0, 0))")
                w(f"tDPT_wg = cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dpt_col}) + q_col_base), c_ss_fake.layout)[(None, None), 0, 0], (128, 32), (0, 0))")
                w(f"tPT_wg = cute.recast_tensor(cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_pt_col}) + wg_bf16_col), c_ss_fake.layout)[(None, None), 0, 0], (128, 16), (0, 0)), {qkv_ct})")
                w(f"tDST_wg = cute.recast_tensor(cute.local_tile(cute.make_tensor(tmem_ptr + (Int32({t_dst_col}) + wg_bf16_col), c_ss_fake.layout)[(None, None), 0, 0], (128, 16), (0, 0)), {qkv_ct})")
                w(f"tDK_step = cute.make_tensor(tmem_ptr + {t_dk_col}, c_ts_fake.layout)[(None, None), 0, 0]")
                w("tiled_ld_8 = tcgen05.make_tmem_copy(ld_8_atom, cute.local_tile(tST_wg, (128, 8), (0, 0)))")
                w("tiled_st_8 = tcgen05.make_tmem_copy(st_8_atom, cute.local_tile(tPT_wg, (128, 16), (0, 0)))")
                w("thr_ld_8 = tiled_ld_8.get_slice(wg_tid)")
                w("thr_st_8 = tiled_st_8.get_slice(wg_tid)")
                w("ld8_shape = thr_ld_8.partition_D(cute.make_identity_tensor((128, 8))).shape")
                w("bf16_shape = thr_st_8.partition_S(cute.make_identity_tensor((128, 16))).shape")
                # Peak live data regs: 128 (rDK_acc) + 32 (rP_32, aliased w/ dS BF16) + 8 (rTmp_8) + 4 (rStat_4) = 172!
                w("rDK_acc = cute.make_rmem_tensor((128,), Float32)")
                w("rDK_acc.fill(Float32(0.0))")
                w("rP_32 = cute.make_rmem_tensor((32,), Float32)")
                w("rTmp_8 = cute.make_rmem_tensor(ld8_shape, Float32)")
                w("rP_ld0 = cute.make_tensor(rP_32.iterator, rTmp_8.layout)")
                w("rP_ld1 = cute.make_tensor(rP_32.iterator + 8, rTmp_8.layout)")
                w("rP_ld2 = cute.make_tensor(rP_32.iterator + 16, rTmp_8.layout)")
                w("rP_ld3 = cute.make_tensor(rP_32.iterator + 24, rTmp_8.layout)")
                w("p_u32 = cute.make_tensor(cute.recast_ptr(rP_32.iterator, dtype=Uint32), cute.make_layout((32,)))")
                w("tmp_f = cute.make_tensor(rTmp_8.iterator, cute.make_layout((8,)))")
                w("tmp_u32 = cute.make_tensor(cute.recast_ptr(rTmp_8.iterator, dtype=Uint32), cute.make_layout((8,)))")
                w(f"rBF_tmp8 = cute.make_tensor(cute.recast_ptr(rTmp_8.iterator, dtype={qkv_ct}), cute.make_layout(bf16_shape))")
                w(f"rBF_p0 = cute.make_tensor(cute.recast_ptr(rP_32.iterator, dtype={qkv_ct}), cute.make_layout(bf16_shape))")
                w(f"rBF_p1 = cute.make_tensor(cute.recast_ptr(rP_32.iterator + 8, dtype={qkv_ct}), cute.make_layout(bf16_shape))")
                w(f"bf_p_flat = cute.make_tensor(cute.recast_ptr(rP_32.iterator, dtype={qkv_ct}), cute.make_layout((32,)))")
                w("rStat_4 = cute.make_rmem_tensor((4,), Float32)")
                if doc_mask:
                    w("sDocQ = cute.make_tensor(storage.sDocQ.data_ptr(), cute.make_layout((64,)))")
                    w("rDoc_4 = cute.make_tensor(cute.recast_ptr(rStat_4.iterator, dtype=Int32), cute.make_layout((4,)))")
                w("lse_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                w("dpsum_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
                w("st_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("dpt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("pt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("dst_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("ds_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("dk_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("dv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("log2_scale = sm_scale * Float32(LOG2_E)")
                pure_softcap = (float(softcap) > 0.0) and (not alibi) and (score_mod is None) and (not score_bias)
                if pure_softcap:
                    w(f"scale_inv_cap = sm_scale * Float32({(1.0 / float(softcap))!r})")
                else:
                    w("scale_pair = (log2_scale, log2_scale)")
                w("q_full_end = t_len >> Int32(6)")
                w("ki = k_start + wg_tid")
                w("ki_oob = (ki >= t_len)")
                if key_mask:
                    w("ki_safe_km = cutlass.min(ki, t_len - Int32(1))")
                    w("ki_oob = ki_oob or (key_mask[batch, ki_safe_km] == Uint8(0))")
                    w("k_oob = True")
                else:
                    w("k_oob = (k_start + Int32(128)) > t_len")
                if has_score_mod or (mask_mod is not None) or head_bias:
                    if "k_pos" in sm_vars:
                        w("ki_f = Float32(ki)")
                    if "h_q" in sm_vars:
                        w("h_q_f = Float32(h_q)")
                    if "batch" in sm_vars:
                        w("batch_f = Float32(batch)")
                    if need_head:
                        w("h_cur = h_q_start")
                if score_bias:
                    w("sb_b_u = cute.arch.make_warp_uniform(batch // sb_b_div)")
                    w("sb_b_off_u = Int64(sb_b_u) * Int64(sb_b_stride)")
                    w("sb_h_stride_b = Int64(sb_h_stride) * Int64(4)")
                    w("sb_q_stride_b = Int64(sb_q_stride) * Int64(4)")
                    w("sb_k_off_b = (sb_b_off_u + Int64(h_cur) * Int64(sb_h_stride) + Int64(ki)) * Int64(4)")
                    w("sb_k_ptr_u64 = Uint64(score_bias.iterator.toint()) + Uint64(sb_k_off_b)")
                    if score_bias_grad:
                        w("dsb_delta_i64 = Int64(d_score_bias.iterator.toint()) - Int64(score_bias.iterator.toint())")
                if doc_mask:
                    w("ki_safe_doc = cutlass.min(ki, t_len - Int32(1))")
                    w("k_doc_id = doc_id[batch, ki_safe_doc]")
                if causal:
                    # BM_KV=128, BN_Q=64 -> 2 diagonal Q-blocks per KV tile!
                    w("n_pre_mask = n_qb if k_oob else cutlass.min(n_qb, Int32(2))")
                else:
                    w("n_pre_mask = n_qb if k_oob else Int32(0)")
                w("n_tail_q_step = cutlass.max(Int32(0), q_full_end - qb_start)")
                w("qb_start_base = qb_start * Int32(64)")
                w("q_step = Int32(0)")
                w("qb_base = qb_start_base")
                w("q_v8_base = cute.arch.make_warp_uniform(wg_id * Int32(4))")

                w("if total_steps > Int32(0):")
                with w.block():
                    w("for step in range(0, total_steps, 1, unroll=1):")
                    with w.block():
                        if block_mask:
                            w("qb_raw = cute.arch.make_warp_uniform(q_indices[bm_row, q_step])")
                            w("qb = cute.arch.make_warp_uniform(qb_raw & Int32(0x7FFFFFFF))")
                            w("qb_base = cute.arch.make_warp_uniform(qb * Int32(64))")
                            w("need_mask = cute.arch.make_warp_uniform(k_oob or (qb_raw >= Int32(0)))")
                        else:
                            w("need_mask = cute.arch.make_warp_uniform((q_step < n_pre_mask) or (q_step >= n_tail_q_step))")
                        w("lse_pipe.consumer_wait(lse_cons)")
                        w("lse_idx = lse_cons.index")
                        # ---- Phase 1: S -> P (4 x Ld32x32b.x8 -> rP_32, pack BF16 into tmp_u32[0..7] -> 2 x St32x32b.x8 -> tPT)
                        w("st_pipe.consumer_wait(st_cons)")
                        w("cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tST_wg, (128, 8), (0, 0))), rP_ld0)")
                        w("cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tST_wg, (128, 8), (0, 1))), rP_ld1)")
                        w("cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tST_wg, (128, 8), (0, 2))), rP_ld2)")
                        w("cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tST_wg, (128, 8), (0, 3))), rP_ld3)")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_load()")
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("st_pipe.consumer_release(st_cons)")
                        w("st_cons.advance()")
                        w("bar_compute.arrive_and_wait()")
                        if need_q_pos:
                            w("qb_col_base = qb_base + q_col_base")
                        w("if need_mask:")
                        with w.block():
                            if not need_q_pos:
                                w("qb_col_base = qb_base + q_col_base")
                            if doc_mask:
                                w("if q_col_base == Int32(0) and wg_tid < Int32(64):")
                                with w.block():
                                    w("sDocQ[wg_tid] = doc_id[batch, cutlass.min(qb_base + wg_tid, t_len - Int32(1))]")
                                w("bar_compute.arrive_and_wait()")
                            if mask_mod is not None:
                                if "head" in sm_vars:
                                    w("h_mm_f = Float32(h_cur)")
                                w("for v4 in cutlass.range_constexpr(8):")
                                with w.block():
                                    if doc_mask:
                                        w("cute.autovec_copy(cute.local_tile(sDocQ, (4,), ((q_col_base >> Int32(2)) + Int32(v4),)), rDoc_4)")
                                    for sub in range(4):
                                        w(f"qi_m = qb_col_base + Int32(v4 * 4 + {sub})")
                                        w("q_mm_f = Float32(qi_m)")
                                        mm_lines, mm_res = emit_cute_cond(
                                            mask_mod,
                                            {
                                                "score": "Float32(0.0)",
                                                "q_pos": "q_mm_f",
                                                "k_pos": "ki_f",
                                                "head": "h_mm_f",
                                                "h_q": "h_q_f",
                                                "head_bias": "Float32(0.0)",
                                                "batch": "batch_f",
                                            },
                                            float_type="Float32",
                                            prefix="_bmm",
                                            lg2_fn="_lg2_hw",
                                        )
                                        for ln in mm_lines:
                                            w(ln)
                                        if doc_mask:
                                            w(f"ok_m = (not ki_oob) and (qi_m < t_len) and ({mm_res}) and (rDoc_4[{sub}] == k_doc_id)")
                                        else:
                                            w(f"ok_m = (not ki_oob) and (qi_m < t_len) and ({mm_res})")
                                        w("if not ok_m:")
                                        with w.block():
                                            w(f"p_u32[v4 * 4 + {sub}] = Uint32(0xFF800000)")
                            else:
                                if causal:
                                    w("lo_c = Int32(32) if ki_oob else (ki - qb_col_base)")
                                else:
                                    w("lo_c = Int32(32) if ki_oob else Int32(0)")
                                w("hi_c = t_len - qb_col_base")
                                if doc_mask:
                                    w("for v4 in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w("cute.autovec_copy(cute.local_tile(sDocQ, (4,), ((q_col_base >> Int32(2)) + Int32(v4),)), rDoc_4)")
                                        for sub in range(4):
                                            c_idx = f"v4 * 4 + {sub}"
                                            w(f"if Int32({c_idx}) < lo_c or Int32({c_idx}) >= hi_c or (rDoc_4[{sub}] != k_doc_id):")
                                            with w.block():
                                                w(f"p_u32[{c_idx}] = Uint32(0xFF800000)")
                                else:
                                    w("for c_m in cutlass.range_constexpr(32):")
                                    with w.block():
                                        w("if Int32(c_m) < lo_c or Int32(c_m) >= hi_c:")
                                        with w.block():
                                            w("p_u32[c_m] = Uint32(0xFF800000)")
                        w("pt_pipe.producer_acquire(pt_prod)")
                        if has_score_mod:
                            if "head" in sm_vars:
                                w("h_cur_f = Float32(h_cur)")
                            if head_bias:
                                w("hb_val = head_bias[h_cur]")
                            if score_bias:
                                w("sb_q_rem = Int32(0) if ki_oob else (t_len - qb_col_base)")
                                w("sb_ptr = sb_k_ptr_u64 + Uint64(Int64(qb_col_base) * sb_q_stride_b)")
                            pure_alibi = (float(softcap) == 0.0) and (score_mod is None) and (not score_bias) and bool(alibi)
                            if pure_alibi:
                                w(f"alibi_slope_lg2 = Float32({-float(alibi_scale) * LOG2_E_F32!r}) * _ex2_hw((Float32(-8.0) * Float32(h_cur + Int32(1))) / Float32(h_q))")
                            elif alibi:
                                w(f"alibi_neg_slope = Float32({-float(alibi_scale)!r}) * _ex2_hw((Float32(-8.0) * Float32(h_cur + Int32(1))) / Float32(h_q))")
                            for half_p in (0, 1):
                                w("for v4 in cutlass.range_constexpr(4):")
                                with w.block():
                                    w(f"cute.autovec_copy(cute.local_tile(sLSE[lse_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({half_p * 4} + v4),)), rStat_4)")
                                    for sub in (0, 1):
                                        bf_idx = f"v4 * 2 + {sub}"
                                        if pure_alibi:
                                            for elem_k in (0, 1):
                                                c_expr = f"{half_p * 16} + v4 * 4 + {sub * 2 + elem_k}"
                                                p_var = f"p{elem_k}"
                                                w(f"raw_s = rP_32[{c_expr}]")
                                                w(f"d_a = (qb_col_base + Int32({c_expr})) - ki")
                                                if not causal:
                                                    w("d_a = cutlass.select_(d_a < Int32(0), -d_a, d_a)")
                                                w(f"v_lg2 = (raw_s * log2_scale + alibi_slope_lg2 * Float32(d_a)) - rStat_4[{sub * 2 + elem_k}]")
                                                w(f"{p_var} = _ex2_hw(v_lg2)")
                                                w(f"rP_32[{c_expr}] = {p_var}")
                                            w(f"tmp_u32[{bf_idx}] = {cvt_16x2}(p0, p1)")
                                            continue
                                        for elem_k in (0, 1):
                                            c_expr = f"{half_p * 16} + v4 * 4 + {sub * 2 + elem_k}"
                                            p_var = f"p{elem_k}"
                                            w(f"raw_s = rP_32[{c_expr}]")
                                            w("is_m = (raw_s == -Float32.inf)")
                                            if pure_softcap:
                                                w("t_cap = _tanh_approx(raw_s * scale_inv_cap)")
                                                w(f"v_lg2 = cutlass.select_(is_m, -Float32.inf, (t_cap * Float32({float(softcap) * LOG2_E_F32!r})) - rStat_4[{sub * 2 + elem_k}])")
                                                w(f"{p_var} = _ex2_hw(v_lg2)")
                                                w(f"rP_32[{c_expr}] = {p_var} * (Float32(1.0) - (t_cap * t_cap))")
                                                continue
                                            w("s_v = cutlass.select_(is_m, Float32(0.0), raw_s * sm_scale)")
                                            if score_bias:
                                                w(f"pred_sb = Int32(1) if ((not is_m) and (Int32({c_expr}) < sb_q_rem)) else Int32(0)")
                                                w("s_v = s_v + _ldg_f32_pred(sb_ptr, pred_sb)")
                                                w("sb_ptr = _step_u64(sb_ptr, Uint64(sb_q_stride_b))")
                                            has_df = False
                                            if float(softcap) > 0.0:
                                                w(f"t_cap = _tanh_approx(s_v * Float32({(1.0 / float(softcap))!r}))")
                                                w(f"s_v = Float32({float(softcap)!r}) * t_cap")
                                                w("df_v = Float32(1.0) - (t_cap * t_cap)")
                                                has_df = True
                                            if alibi:
                                                w(f"d_a = (qb_col_base + Int32({c_expr})) - ki")
                                                if not causal:
                                                    w("d_a = cutlass.select_(d_a < Int32(0), -d_a, d_a)")
                                                w("s_v = s_v + alibi_neg_slope * Float32(d_a)")
                                            if score_mod is not None:
                                                if "q_pos" in sm_vars:
                                                    w(f"q_pos_f = Float32(qb_col_base + Int32({c_expr}))")
                                                w("s_sm_in = s_v")
                                                vmap = {
                                                    "score": "s_sm_in",
                                                    "q_pos": "q_pos_f",
                                                    "k_pos": "ki_f",
                                                    "head": "h_cur_f",
                                                    "h_q": "h_q_f",
                                                    "head_bias": "hb_val",
                                                    "batch": "batch_f",
                                                }
                                                if not sm_diff_is_one:
                                                    sm_lines, sm_res, df_res, _ = emit_cute_expr_pair(
                                                        score_mod, sm_diff, vmap, float_type="Float32", prefix="_bsm", lg2_fn="_lg2_hw"
                                                    )
                                                    for ln in sm_lines:
                                                        w(ln)
                                                    w(f"s_v = {sm_res}")
                                                    if has_df:
                                                        w(f"df_v = df_v * ({df_res})")
                                                    else:
                                                        w(f"df_v = {df_res}")
                                                    has_df = True
                                                else:
                                                    sm_lines, sm_res = emit_cute_expr(
                                                        score_mod, vmap, float_type="Float32", prefix="_bsm", lg2_fn="_lg2_hw"
                                                    )
                                                    for ln in sm_lines:
                                                        w(ln)
                                                    w(f"s_v = {sm_res}")
                                            w(f"v_lg2 = (s_v * Float32(LOG2_E)) - rStat_4[{sub * 2 + elem_k}]")
                                            ex2_fn = "_ex2_hw_ord" if score_bias else "_ex2_hw"
                                            w(f"{p_var} = cutlass.select_(is_m, Float32(0.0), {ex2_fn}(v_lg2))")
                                            if has_df:
                                                w(f"rP_32[{c_expr}] = cutlass.select_(is_m, Float32(0.0), {p_var} * df_v)")
                                            else:
                                                w(f"rP_32[{c_expr}] = {p_var}")
                                        w(f"tmp_u32[{bf_idx}] = {cvt_16x2}(p0, p1)")
                                w(f"cute.copy(tiled_st_8, rBF_tmp8, thr_st_8.partition_D(cute.local_tile(tPT_wg, (128, 16), (0, {half_p}))))")
                        else:
                            for half_p in (0, 1):
                                w("for v4 in cutlass.range_constexpr(4):")
                                with w.block():
                                    w(f"cute.autovec_copy(cute.local_tile(sLSE[lse_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({half_p * 4} + v4),)), rStat_4)")
                                    for sub in (0, 1):
                                        c_base = f"{half_p * 16} + v4 * 4 + {sub * 2}"
                                        c_next = f"{half_p * 16} + v4 * 4 + {sub * 2 + 1}"
                                        bf_idx = f"v4 * 2 + {sub}"
                                        w(f"v0, v1 = cute.arch.fma_packed_f32x2((rP_32[{c_base}], rP_32[{c_next}]), scale_pair, (-rStat_4[{sub * 2}], -rStat_4[{sub * 2 + 1}]))")
                                        w("p0 = _ex2_hw(v0)")
                                        w("p1 = _ex2_hw(v1)")
                                        w(f"rP_32[{c_base}] = p0")
                                        w(f"rP_32[{c_next}] = p1")
                                        w(f"tmp_u32[{bf_idx}] = {cvt_16x2}(p0, p1)")
                                w(f"cute.copy(tiled_st_8, rBF_tmp8, thr_st_8.partition_D(cute.local_tile(tPT_wg, (128, 16), (0, {half_p}))))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_store()")
                        w("cute.arch.sync_warp()")
                        w("lse_pipe.consumer_release(lse_cons)")
                        w("lse_cons.advance()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("pt_pipe.producer_commit(pt_prod)")
                        w("pt_prod.advance()")

                        # ---- Phase 2: dP -> dS (4 x Ld32x32b.x8 -> in-place pack into p_u32[0..15] -> tDST & sDS)
                        w("dpsum_pipe.consumer_wait(dpsum_cons)")
                        w("dps_idx = dpsum_cons.index")
                        w("dpt_pipe.consumer_wait(dpt_cons)")
                        if score_bias_grad:
                            w("dsb_q_rem = Int32(0) if ki_oob else (t_len - qb_col_base)")
                            w("dsb_ptr = sb_k_ptr_u64 + Uint64(dsb_delta_i64 + Int64(qb_col_base) * sb_q_stride_b)")
                        for q8 in range(4):
                            w(f"cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tDPT_wg, (128, 8), (0, {q8}))), rTmp_8)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("for v4 in cutlass.range_constexpr(2):")
                            with w.block():
                                w(f"cute.autovec_copy(cute.local_tile(sdPsum[dps_idx, None], (4,), ((q_col_base >> Int32(2)) + Int32({q8 * 2} + v4),)), rStat_4)")
                                p_off = q8 * 8
                                w(f"pr0 = rP_32[{p_off} + v4 * 4]; pr1 = rP_32[{p_off} + v4 * 4 + 1]")
                                w(f"pr2 = rP_32[{p_off} + v4 * 4 + 2]; pr3 = rP_32[{p_off} + v4 * 4 + 3]")
                                w("df0, df1 = cute.arch.sub_packed_f32x2((tmp_f[v4 * 4], tmp_f[v4 * 4 + 1]), (rStat_4[0], rStat_4[1]))")
                                w("ds0, ds1 = cute.arch.mul_packed_f32x2((pr0, pr1), (df0, df1))")
                                w("df2, df3 = cute.arch.sub_packed_f32x2((tmp_f[v4 * 4 + 2], tmp_f[v4 * 4 + 3]), (rStat_4[2], rStat_4[3]))")
                                w("ds2, ds3 = cute.arch.mul_packed_f32x2((pr2, pr3), (df2, df3))")
                                if score_bias_grad:
                                    w(f"dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds0, Int32(1) if (Int32({p_off} + v4 * 4) < dsb_q_rem) else Int32(0))")
                                    w(f"dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds1, Int32(1) if (Int32({p_off} + v4 * 4 + 1) < dsb_q_rem) else Int32(0))")
                                    w(f"dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds2, Int32(1) if (Int32({p_off} + v4 * 4 + 2) < dsb_q_rem) else Int32(0))")
                                    w(f"dsb_ptr = _red_add_f32_pred_step(dsb_ptr, Uint64(sb_q_stride_b), ds3, Int32(1) if (Int32({p_off} + v4 * 4 + 3) < dsb_q_rem) else Int32(0))")
                                w(f"p_u32[{q8 * 4} + v4 * 2] = {cvt_16x2}(ds0, ds1)")
                                w(f"p_u32[{q8 * 4} + v4 * 2 + 1] = {cvt_16x2}(ds2, ds3)")
                        w("bar_compute.arrive_and_wait()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("dpt_pipe.consumer_release(dpt_cons)")
                        w("dpt_cons.advance()")
                        w("dst_pipe.producer_acquire(dst_prod)")
                        w("cute.copy(tiled_st_8, rBF_p0, thr_st_8.partition_D(cute.local_tile(tDST_wg, (128, 16), (0, 0))))")
                        w("cute.copy(tiled_st_8, rBF_p1, thr_st_8.partition_D(cute.local_tile(tDST_wg, (128, 16), (0, 1))))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_view_async_tmem_store()")
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("dst_pipe.producer_commit(dst_prod)")
                        w("dst_prod.advance()")
                        w("ds_pipe.producer_acquire(ds_prod)")
                        w("for v_ds in cutlass.range_constexpr(4):")
                        with w.block():
                            w("cute.autovec_copy(cute.local_tile(bf_p_flat, (8,), (v_ds,)), cute.local_tile(sDS_view[wg_tid, None], (8,), (q_v8_base + Int32(v_ds),)))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("cute.arch.sync_warp()")
                        w("dpsum_pipe.consumer_release(dpsum_cons)")
                        w("dpsum_cons.advance()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("ds_pipe.producer_commit(ds_prod)")
                        w("ds_prod.advance()")

                        # ---- Phase 3: Stream tDK_step[384..512) (16 x 8 cols) into 128-float register rDK_acc!
                        w("if wg_id == Int32(0):")
                        with w.block():
                            w("dk0_pipe.consumer_wait(dk_cons)")
                        w("else:")
                        with w.block():
                            w("dk1_pipe.consumer_wait(dk_cons)")
                        w("for c8 in cutlass.range_constexpr(16):")
                        with w.block():
                            w("cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tDK_step, (128, 8), (0, c8))), rTmp_8)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("for j2 in cutlass.range_constexpr(4):")
                            with w.block():
                                w("a0, a1 = cute.arch.add_packed_f32x2((rDK_acc[c8 * 8 + j2 * 2], rDK_acc[c8 * 8 + j2 * 2 + 1]), (tmp_f[j2 * 2], tmp_f[j2 * 2 + 1]))")
                                w("rDK_acc[c8 * 8 + j2 * 2] = a0")
                                w("rDK_acc[c8 * 8 + j2 * 2 + 1] = a1")
                        w("cute.arch.sync_warp()")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("if wg_id == Int32(0):")
                            with w.block():
                                w("dk0_pipe.consumer_release(dk_cons)")
                            w("else:")
                            with w.block():
                                w("dk1_pipe.consumer_release(dk_cons)")
                        w("dk_cons.advance()")

                        # Advance Q-step & GQA head
                        w("q_step = q_step + Int32(1)")
                        if block_mask:
                            w("if q_step == n_qb:")
                            with w.block():
                                w("q_step = Int32(0)")
                                if need_head:
                                    w("h_cur = h_cur + Int32(1)")
                                if score_bias:
                                    w("sb_k_ptr_u64 = sb_k_ptr_u64 + Uint64(sb_h_stride_b)")
                        else:
                            w("qb_base = qb_base + Int32(64)")
                            w("if q_step == n_qb:")
                            with w.block():
                                w("q_step = Int32(0)")
                                w("qb_base = qb_start_base")
                                if need_head:
                                    w("h_cur = h_cur + Int32(1)")
                                if score_bias:
                                    w("sb_k_ptr_u64 = sb_k_ptr_u64 + Uint64(sb_h_stride_b)")

                    # ---- Epilogue: Wait dv_pipe FIRST (guarantees MMA finished reading sK/sV/dQ!),
                    # then stage dK (from rDK_acc * sm_scale) and dV (streamed from tDV) into sK (wg0) / sV (wg1)!
                    w("dv_pipe.consumer_wait(dv_cons)")
                    w("is_epi_warp = cute.arch.make_warp_uniform((warp_id == Int32(4)) or (warp_id == Int32(8)))")
                    w(f"tDV_wg = cute.make_tensor(tmem_ptr + (Int32({t_dv_col}) + wg_id * Int32(128)), c_ts_fake.layout)[(None, None), 0, 0]")
                    w("epi_base_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                    w(f"sDK0 = cute.make_tensor(cute.recast_ptr(cute.make_ptr({qkv_ct}, epi_base_u32, cute.AddressSpace.smem, assumed_align=128), lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w(f"sDK1 = cute.make_tensor(cute.recast_ptr(cute.make_ptr({qkv_ct}, epi_base_u32 + Uint32(16384), cute.AddressSpace.smem, assumed_align=128), lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w(f"sDV0 = cute.make_tensor(cute.recast_ptr(cute.make_ptr({qkv_ct}, epi_base_u32 + Uint32(32768), cute.AddressSpace.smem, assumed_align=128), lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w(f"sDV1 = cute.make_tensor(cute.recast_ptr(cute.make_ptr({qkv_ct}, epi_base_u32 + Uint32(49152), cute.AddressSpace.smem, assumed_align=128), lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                    w("sc_dk = (sm_scale, sm_scale)")
                    # Stage dK (128 floats in rDK_acc -> 2 x (128, 64) BF16/FP16 K_SW128 tiles)
                    for blk_i, s_dst in ((0, "sDK0"), (1, "sDK1")):
                        for sub_h in (0, 1):
                            w("for c2 in cutlass.range_constexpr(16):")
                            with w.block():
                                off = blk_i * 64 + sub_h * 32
                                w(f"k0, k1 = cute.arch.mul_packed_f32x2((rDK_acc[{off} + c2 * 2], rDK_acc[{off} + c2 * 2 + 1]), sc_dk)")
                                w(f"p_u32[c2] = {cvt_16x2}(k0, k1)")
                            w("for v_ep in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"cute.autovec_copy(cute.local_tile(bf_p_flat, (8,), (v_ep,)), cute.local_tile({s_dst}[wg_tid, None], (8,), ({sub_h * 4} + v_ep,)))")
                    # Stage dV (stream 16 x 8 cols from tDV_wg -> 2 x (128, 64) BF16/FP16 K_SW128 tiles)
                    for blk_i, s_dst in ((0, "sDV0"), (1, "sDV1")):
                        for c8 in range(8):
                            col8 = blk_i * 8 + c8
                            w(f"cute.copy(tiled_ld_8, thr_ld_8.partition_S(cute.local_tile(tDV_wg, (128, 8), (0, {col8}))), rTmp_8)")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w("cute.arch.fence_view_async_tmem_load()")
                            w("for c2 in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"p_u32[c2] = {cvt_16x2}(tmp_f[c2 * 2], tmp_f[c2 * 2 + 1])")
                            w(f"cute.autovec_copy(cute.local_tile(bf_p_flat, (8,), (0,)), cute.local_tile({s_dst}[wg_tid, None], (8,), ({c8},)))")
                    w("cute.arch.sync_warp()")
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("dv_pipe.consumer_release(dv_cons)")
                    w("dv_cons.advance()")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                    w("bar_compute.arrive_and_wait()")
                    w("if is_epi_warp:")
                    with w.block():
                        w("if k_start < t_len:")
                        with w.block():
                            w("c_blk0 = wg_id * Int32(2)")
                            w("c_blk1 = c_blk0 + Int32(1)")
                            w("with cute.arch.elect_one():")
                            with w.block():
                                w("sk0, gk0 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sDK0, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (work_n, c_blk0, h_kv_idx, batch)), 0, 2))")
                                w("sk1, gk1 = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sDK1, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (work_n, c_blk1, h_kv_idx, batch)), 0, 2))")
                                w("sv0, gv0 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sDV0, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (work_n, c_blk0, h_kv_idx, batch)), 0, 2))")
                                w("sv1, gv1 = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sDV1, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (work_n, c_blk1, h_kv_idx, batch)), 0, 2))")
                                w("cute.copy(tma_dk, sk0, gk0)")
                                w("cute.copy(tma_dk, sk1, gk1)")
                                w("cute.copy(tma_dv, sv0, gv0)")
                                w("cute.copy(tma_dv, sv1, gv1)")
                            w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                if block_mask:
                    w("else:")
                    with w.block():
                        w("is_epi_warp = cute.arch.make_warp_uniform((warp_id == Int32(4)) or (warp_id == Int32(8)))")
                        w("epi_z_u32 = Uint32(storage.sK.data_ptr().toint()) if wg_id == Int32(0) else Uint32(storage.sV.data_ptr().toint())")
                        w(f"sZ_epi = cute.make_tensor(cute.recast_ptr(cute.make_ptr({qkv_ct}, epi_z_u32, cute.AddressSpace.smem, assumed_align=128), lay_dkv_epi.inner, dtype={qkv_ct}), lay_dkv_epi.outer)")
                        w("for c2 in cutlass.range_constexpr(16):")
                        with w.block():
                            w("p_u32[c2] = Uint32(0)")
                        w("for v_ep in cutlass.range_constexpr(4):")
                        with w.block():
                            w("cute.autovec_copy(cute.local_tile(bf_p_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (v_ep,)))")
                            w("cute.autovec_copy(cute.local_tile(bf_p_flat, (8,), (v_ep,)), cute.local_tile(sZ_epi[wg_tid, None], (8,), (4 + v_ep,)))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.fence_proxy('async.shared', space='cta')")
                        w("bar_compute.arrive_and_wait()")
                        w("if is_epi_warp:")
                        with w.block():
                            w("if k_start < t_len:")
                            with w.block():
                                w("c_blk0 = wg_id * Int32(2)")
                                w("c_blk1 = c_blk0 + Int32(1)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("for cb_i in cutlass.range_constexpr(2):")
                                    with w.block():
                                        w("cb_c = c_blk0 + Int32(cb_i)")
                                        w("szk, gzk = cpasync.tma_partition(tma_dk, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDK, (128, 64), (work_n, cb_c, h_kv_idx, batch)), 0, 2))")
                                        w("szv, gzv = cpasync.tma_partition(tma_dv, Int32(0), cute.make_layout(1), cute.group_modes(sZ_epi, 0, 2), cute.group_modes(cute.local_tile(mDV, (128, 64), (work_n, cb_c, h_kv_idx, batch)), 0, 2))")
                                        w("cute.copy(tma_dk, szk, gzk)")
                                        w("cute.copy(tma_dv, szv, gzv)")
                                w("cute.arch.cp_async_bulk_commit_group()")
                            w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
                w("pt_pipe.producer_tail(pt_prod)")
                w("dst_pipe.producer_tail(dst_prod)")
                w("ds_pipe.producer_tail(ds_prod)")

            # ==================================================================
            # Warpgroup 0 (warps 0..3): Dedicated dQ Reduce WG (56 regs)
            #   Loads tDQ[0..128) via Ld16x256b.x4 -> row-major sdQaccum (64, 16)
            #   -> 4D TMA CopyReduceBulkTensorTileS2GOp (hardware OOB clip!)
            # ==================================================================
            w("else:")
            with w.block():
                w("cute.arch.setmaxregister_decrease(REGS_DQ)")
                _emit_tile_coords(need_hq=True)
                w("bar_dq = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
                w("is_dq_tma_warp = cute.arch.make_warp_uniform(warp_id == Int32(0))")
                w("c_dq_fake = mma_dq.make_fragment_C(mma_dq.partition_shape_C((BN_Q, 128)))")
                w("tmem_ptr = tmem.retrieve_ptr(Float32)")
                w(f"tDQ_v = cute.make_tensor(tmem_ptr + {t_dq_col}, c_dq_fake.layout)[(None, None), 0, 0]")
                w("ld_dq_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x4, tcgen05.Pack.NONE), Float32)")
                w("tiled_ld_dq = tcgen05.make_tmem_copy(ld_dq_atom, cute.local_tile(tDQ_v, (64, 32), (0, 0)))")
                w("thr_ld_dq = tiled_ld_dq.get_slice(tidx)")
                w("tDQ_ld0 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (64, 32), (0, 0)))")
                w("tDQ_ld1 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (64, 32), (0, 1)))")
                w("tDQ_ld2 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (64, 32), (0, 2)))")
                w("tDQ_ld3 = thr_ld_dq.partition_S(cute.local_tile(tDQ_v, (64, 32), (0, 3)))")
                w("rDQ_16 = cute.make_rmem_tensor(thr_ld_dq.partition_D(cute.make_identity_tensor((64, 32))).shape, Float32)")
                w("dq16_f = cute.make_tensor(rDQ_16.iterator, cute.make_layout((16,)))")
                w("sdQ0 = cute.make_tensor(storage.sdQaccum.data_ptr(), lay_dq_epi)")
                w("sdQ1 = cute.make_tensor(storage.sdQaccum.data_ptr() + 1024, lay_dq_epi)")
                w("dq_w = tidx >> Int32(5)")
                w("dq_lane = tidx & Int32(31)")
                w("dq_r0 = dq_w * Int32(16) + (dq_lane >> Int32(2))")
                w("dq_r1 = dq_r0 + Int32(8)")
                w("dq_c0 = (dq_lane & Int32(3)) * Int32(2)")
                w("dq_c1 = dq_c0 + Int32(8)")
                w("dq_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
                w("dq_st = Int32(0)")
                if not nondet_dq:
                    w("dq_sem_base_u64 = Uint64(dq_sem.iterator.toint())")
                w("if total_steps > Int32(0):")
                with w.block():
                    w("h_q_cur = h_q_start")
                    w("q_step = Int32(0)")
                    if not block_mask:
                        w("qb = qb_start")
                    w("for step in range(0, total_steps, 1, unroll=1):")
                    with w.block():
                        if block_mask:
                            w("qb = cute.arch.make_warp_uniform(q_indices[bm_row, q_step] & Int32(0x7FFFFFFF))")
                        if not nondet_dq:
                            w("sem_off = Int64(batch) * Int64(dq_sem.stride[0]) + Int64(h_q_cur) * Int64(dq_sem.stride[1]) + Int64(qb)")
                            if block_mask:
                                w("lock_val = cute.arch.make_warp_uniform(q_sem_ranks[bm_row, q_step])")
                            else:
                                w("n_blk_max = cutlass.min((qb >> Int32(1)) + Int32(1), n_kv_tiles)" if causal else "n_blk_max = n_kv_tiles")
                                w("lock_val = n_blk_max - Int32(1) - work_n" if use_spt else "lock_val = work_n")
                            w("sem_u64 = dq_sem_base_u64 + Uint64(sem_off) * Uint64(4)")
                            w("if is_dq_tma_warp:")
                            with w.block():
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w('sem_cur = cute.arch.load(dq_sem.iterator + sem_off, Int32, sem="acquire", scope="gpu")')
                                    w("while sem_cur != lock_val:")
                                    with w.block():
                                        w("cute.arch.nanosleep(sleep_time=32)")
                                        w('sem_cur = cute.arch.load(dq_sem.iterator + sem_off, Int32, sem="acquire", scope="gpu")')
                            w("bar_dq.arrive_and_wait()")

                        # Drain dQ_lo (d_half=0: d=0..127) then dQ_hi (d_half=1: d=128..255)
                        w("for d_half in range(0, 2, 1, unroll=1):")
                        with w.block():
                            w("dq_pipe.consumer_wait(dq_cons)")
                            for t32, t_ld in enumerate(("tDQ_ld0", "tDQ_ld1", "tDQ_ld2", "tDQ_ld3")):
                                w(f"cute.copy(tiled_ld_dq, {t_ld}, rDQ_16)")
                                w("if cutlass.const_expr(not allow_racy):")
                                with w.block():
                                    w("cute.arch.fence_view_async_tmem_load()")
                                if t32 == 3:
                                    w("cute.arch.sync_warp()")
                                    w("with cute.arch.elect_one():")
                                    with w.block():
                                        w("dq_pipe.consumer_release(dq_cons)")
                                    w("dq_cons.advance()")
                                for sc in (0, 1):
                                    boff = sc * 8
                                    w("if dq_st == Int32(0):")
                                    with w.block():
                                        w(f"sdQ0[dq_r0, dq_c0] = dq16_f[{boff}]; sdQ0[dq_r0, dq_c0 + Int32(1)] = dq16_f[{boff + 1}]")
                                        w(f"sdQ0[dq_r1, dq_c0] = dq16_f[{boff + 2}]; sdQ0[dq_r1, dq_c0 + Int32(1)] = dq16_f[{boff + 3}]")
                                        w(f"sdQ0[dq_r0, dq_c1] = dq16_f[{boff + 4}]; sdQ0[dq_r0, dq_c1 + Int32(1)] = dq16_f[{boff + 5}]")
                                        w(f"sdQ0[dq_r1, dq_c1] = dq16_f[{boff + 6}]; sdQ0[dq_r1, dq_c1 + Int32(1)] = dq16_f[{boff + 7}]")
                                    w("else:")
                                    with w.block():
                                        w(f"sdQ1[dq_r0, dq_c0] = dq16_f[{boff}]; sdQ1[dq_r0, dq_c0 + Int32(1)] = dq16_f[{boff + 1}]")
                                        w(f"sdQ1[dq_r1, dq_c0] = dq16_f[{boff + 2}]; sdQ1[dq_r1, dq_c0 + Int32(1)] = dq16_f[{boff + 3}]")
                                        w(f"sdQ1[dq_r0, dq_c1] = dq16_f[{boff + 4}]; sdQ1[dq_r0, dq_c1 + Int32(1)] = dq16_f[{boff + 5}]")
                                        w(f"sdQ1[dq_r1, dq_c1] = dq16_f[{boff + 6}]; sdQ1[dq_r1, dq_c1 + Int32(1)] = dq16_f[{boff + 7}]")
                                    w("if cutlass.const_expr(not allow_racy):")
                                    with w.block():
                                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                                    w("bar_dq.arrive_and_wait()")
                                    w("if is_dq_tma_warp:")
                                    with w.block():
                                        w(f"ch_col = d_half * Int32(8) + Int32({t32 * 2 + sc})")
                                        w("if dq_st == Int32(0):")
                                        with w.block():
                                            w("sd_p, gd_p = cpasync.tma_partition(tma_dq, Int32(0), cute.make_layout(1), cute.group_modes(sdQ0, 0, 2), cute.group_modes(cute.local_tile(mDQ, (64, 16), (qb, ch_col, h_q_cur, batch)), 0, 2))")
                                            w("cute.copy(tma_dq, sd_p, gd_p)")
                                        w("else:")
                                        with w.block():
                                            w("sd_p, gd_p = cpasync.tma_partition(tma_dq, Int32(0), cute.make_layout(1), cute.group_modes(sdQ1, 0, 2), cute.group_modes(cute.local_tile(mDQ, (64, 16), (qb, ch_col, h_q_cur, batch)), 0, 2))")
                                            w("cute.copy(tma_dq, sd_p, gd_p)")
                                        w("cute.arch.cp_async_bulk_commit_group()")
                                        w("cute.arch.cp_async_bulk_wait_group(1, read=True)")
                                    w("bar_dq.arrive_and_wait()")
                                    w("dq_st = dq_st ^ Int32(1)")
                        if not nondet_dq:
                            w("if is_dq_tma_warp:")
                            with w.block():
                                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                                w("with cute.arch.elect_one():")
                                with w.block():
                                    w("_red_async_release_s32(sem_u64, Int32(1))")
                        w("q_step = q_step + Int32(1)")
                        if block_mask:
                            w("if q_step == n_qb:")
                            with w.block():
                                w("q_step = Int32(0)")
                                w("h_q_cur = h_q_cur + Int32(1)")
                        else:
                            w("qb = qb + Int32(1)")
                            w("if q_step == n_qb:")
                            with w.block():
                                w("q_step = Int32(0)")
                                w("qb = qb_start")
                                w("h_q_cur = h_q_cur + Int32(1)")
                w("if is_dq_tma_warp:")
                with w.block():
                    w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
            w("")
            w("bar_exit.arrive_and_wait()")
            w("if warp_id == 12:")
            with w.block():
                w("tmem.free(tmem.retrieve_ptr(Float32))")
        w("")

        # ---- Flat C-ABI Host launcher
        w("@cute.jit")
        w(f"def host({host_params_str}, stream: cuda.CUstream):")
        with w.block():
            w("mma_ss = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BM_KV_CL, BN_Q),")
            w(")")
            w("mma_ts = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BM_KV_CL, 128),")
            w("    a_source=tcgen05.OperandSource.TMEM,")
            w(")")
            w("mma_dq = bh.make_trivial_tiled_mma(")
            w(f"    {qkv_ct}, {qkv_ct},")
            w("    cute.nvgpu.OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.MN,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BN_Q, 128),")
            w(")")
            w(f"lay_kv_a = bh.make_smem_layout_a(mma_ss, (BM_KV_CL, BN_Q, BD), {qkv_ct}, 1)")
            w(f"lay_q_bk = bh.make_smem_layout_b(mma_ss, (BM_KV_CL, BN_Q, BD), {qkv_ct}, 1)")
            w(f"lay_ds_mn = bh.make_smem_layout_a(mma_dq, (BN_Q, 128, BM_KV_CL), {qkv_ct}, 1)")
            w(f"lay_k_mn = bh.make_smem_layout_b(mma_dq, (BN_Q, 128, BM_KV_CL), {qkv_ct}, 1)")
            w(f"lay_q_bmn = bh.make_smem_layout_b(mma_ts, (BM_KV_CL, 128, BN_Q), {qkv_ct}, 1)")
            w(f"atom_dkv_epi = cute.nvgpu.warpgroup.make_smem_layout_atom(cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, {qkv_ct})")
            w("lay_dkv_epi = cute.tile_to_shape(atom_dkv_epi, (128, 64), (0, 1))")
            w("lay_dq_epi = cute.make_layout((64, 16), stride=(16, 1))")
            w("n_kv_tiles = cute.ceil_div(t_len, BM_KV_CL)")
            w("gqa_group = h_q // h_kv")
            w("swz_heads = Int32(4) if (h_kv % Int32(4) == Int32(0)) else (Int32(2) if (h_kv % Int32(2) == Int32(0)) else Int32(1))")
            w("swz_shift = Int32(2) if swz_heads == Int32(4) else (Int32(1) if swz_heads == Int32(2) else Int32(0))")
            w("if n_kv_tiles > Int32(0) and batch_size > Int32(0) and h_kv > Int32(0) and h_q > Int32(0):")
            with w.block():
                w("k_st = cute.assume(k.stride[2], divby=8); k_sh = cute.assume(k.stride[1], divby=8); k_sb = cute.assume(k.stride[0], divby=8)")
                w("v_st = cute.assume(v.stride[2], divby=8); v_sh = cute.assume(v.stride[1], divby=8); v_sb = cute.assume(v.stride[0], divby=8)")
                w("q_st = cute.assume(q.stride[2], divby=8); q_sh = cute.assume(q.stride[1], divby=8); q_sb = cute.assume(q.stride[0], divby=8)")
                w("do_st = cute.assume(do.stride[2], divby=8); do_sh = cute.assume(do.stride[1], divby=8); do_sb = cute.assume(do.stride[0], divby=8)")
                w("dk_st = cute.assume(dk.stride[2], divby=8); dk_sh = cute.assume(dk.stride[1], divby=8); dk_sb = cute.assume(dk.stride[0], divby=8)")
                w("dv_st = cute.assume(dv.stride[2], divby=8); dv_sh = cute.assume(dv.stride[1], divby=8); dv_sb = cute.assume(dv.stride[0], divby=8)")
                w("dqa_st = cute.assume(dq_accum.stride[2], divby=4); dqa_sh = cute.assume(dq_accum.stride[1], divby=4); dqa_sb = cute.assume(dq_accum.stride[0], divby=4)")
                k_it = "cute.recast_ptr(k.iterator, dtype=Float16)" if is_f16 else "k.iterator"
                v_it = "cute.recast_ptr(v.iterator, dtype=Float16)" if is_f16 else "v.iterator"
                q_it = "cute.recast_ptr(q.iterator, dtype=Float16)" if is_f16 else "q.iterator"
                do_it = "cute.recast_ptr(do.iterator, dtype=Float16)" if is_f16 else "do.iterator"
                dk_it = "cute.recast_ptr(dk.iterator, dtype=Float16)" if is_f16 else "dk.iterator"
                dv_it = "cute.recast_ptr(dv.iterator, dtype=Float16)" if is_f16 else "dv.iterator"
                w(f"mK_4d = cute.make_tensor({k_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(k_st, 1, k_sh, k_sb)))")
                w(f"mV_4d = cute.make_tensor({v_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(v_st, 1, v_sh, v_sb)))")
                w(f"mQ_4d = cute.make_tensor({q_it}, cute.make_layout((t_len, BD, h_q, batch_size), stride=(q_st, 1, q_sh, q_sb)))")
                w(f"mDO_4d = cute.make_tensor({do_it}, cute.make_layout((t_len, BD, h_q, batch_size), stride=(do_st, 1, do_sh, do_sb)))")
                w(f"mDK_4d = cute.make_tensor({dk_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(dk_st, 1, dk_sh, dk_sb)))")
                w(f"mDV_4d = cute.make_tensor({dv_it}, cute.make_layout((t_len, BD, h_kv, batch_size), stride=(dv_st, 1, dv_sh, dv_sb)))")
                w("mDQ_4d = cute.make_tensor(dq_accum.iterator, cute.make_layout((t_len, BD, h_q, batch_size), stride=(dqa_st, 1, dqa_sh, dqa_sb)))")
                w("cl_1 = cute.make_layout((1, 1, 1))")
                w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_4d, cute.slice_(lay_kv_a, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_4d, cute.slice_(lay_q_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mDO_4d, cute.slice_(lay_q_bk, (None, None, None, 0)), (BM_KV_CL, BN_Q, BD), mma_ss, cl_1)")
                w("tma_dk, gDK = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDK_4d, lay_dkv_epi, (128, 64))")
                w("tma_dv, gDV = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDV_4d, lay_dkv_epi, (128, 64))")
                w("tma_dq, gDQ = cpasync.make_tiled_tma_atom(cpasync.CopyReduceBulkTensorTileS2GOp(), mDQ_4d, lay_dq_epi, (64, 16))")
                w(f"kernel({', '.join(kern_args)}).launch(")
                w("    grid=[n_kv_tiles * swz_heads, h_kv // swz_heads, batch_size],")
                w("    block=[TC_THREADS, 1, 1], cluster=(1, 1, 1), min_blocks_per_mp=1, stream=stream,")
                w(")")
        w("")
        w("return host")
    w("")
    return tc_spec
