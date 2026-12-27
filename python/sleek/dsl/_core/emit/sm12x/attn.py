# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Workstation/edge Blackwell (``sm_120a`` / ``sm_121a``) warp-MMA & scalar GQA attention emitters.

Dispatched from ``emit/families/attention.py`` when ``mma_op`` is not ``tcgen05.*``.
"""
from __future__ import annotations

from ..families import _mma_helpers as _mma
from ..families.common import _args, _params
from ...base import EmitError
from ...softmax_order import (
    LN2_F32,
    LOG2_E_F32,
    RESCALE_SKIP_DELTA,
    THRESHOLD_RESCALE_DELTA,
    SoftmaxOrder,
    validate_emitter_support,
)
from ..softmax_helpers import emit_ptx_float_helpers


def emit_sm12x_attn(w, prog, plan, op: str, tensors, scalars, slots: dict[str, str]) -> None:
    """Emit SM12x warp-MMA prefill, scalar prefill, or split-KV decode GQA attention."""
    def _s(canon: str) -> str:
        return slots.get(canon, canon)
    q_n, k_n, v_n, o_n, lse_n = _s("q"), _s("k"), _s("v"), _s("o"), _s("lse")
    qo_n, win_n, sc_n = _s("q_offset"), _s("window"), _s("scale")
    g_ir = getattr(prog, "graph", prog)
    dom_map = dict(getattr(g_ir, "domains", ()) or ())
    q_decl_f16 = any(
        getattr(d, "name", None) == q_n and str(getattr(d, "dtype", "")) in ("f16", "float16")
        for d in (getattr(g_ir, "decls", ()) or ())
    )
    is_f16 = (
        dom_map.get("attn.qkv_dtype") == "float16"
        or str(plan.get("attn.precision", "") or "") == "f16"
        or q_decl_f16
    )
    qkv_ct = "cutlass.Float16" if is_f16 else "cutlass.BFloat16"
    qkv_alias = "F16" if is_f16 else "BF16"
    if op == "prefill_tc":
        order = SoftmaxOrder.from_dict(plan["attn.softmax_order"])
        D = int(plan["attn.head_dim"])
        Bc = order.block
        validate_emitter_support(
            order,
            emitter=f"sm_120a warp-MMA attention({op})",
            supported_blocks=(32, 64, 128) if D == 64 else (32, 64),
        )
        from ...ws.base import build_desk_attn_spec
        spec = build_desk_attn_spec(prog, plan)
        spec.verify(stage_cap=None)
        threads = spec.total_threads
        warps = spec.total_warps
        kv_stages = spec.channels[0].stages
        if spec.smem_bytes > spec.smem_cap:
            raise EmitError(
                "E-WS",
                f"{getattr(prog, 'name', 'attention')}: SMEM overflow: {spec.smem_bytes} B > {spec.smem_cap} B",
                getattr(prog, "where", None),
                "reduce KV stages or tile size",
            )
        if kv_stages < 2:
            raise EmitError(
                "E-WS",
                f"{getattr(prog, 'name', 'attention')}: warp-MMA attention requires >= 2 KV stages, got {kv_stages}",
                getattr(prog, "where", None),
                "use at least 2 KV stages",
            )
        use_f16_p = (order.p_round == "f16") and (not is_f16)
        use_fma_denom = "denom_update" in order.fma_sites
        causal = bool(plan.get("attn.causal", True))
        softcap = float(plan.get("attn.softcap", 0.0) or 0.0)
        alibi = bool(plan.get("attn.alibi", False))
        alibi_scale = float(plan.get("attn.alibi_scale", 1.0))
        sink_raw = plan.get("attn.sink_logit", None)
        sink_logit = float(sink_raw) if sink_raw is not None else None
        score_mod_raw = plan.get("attn.score_mod", None)
        if score_mod_raw is not None:
            from ...score_mod import emit_cute_expr, trace_score_mod, uses_ops, uses_vars

            score_mod_expr = trace_score_mod(score_mod_raw)
            sm_vars = uses_vars(score_mod_expr)
            sm_ops = uses_ops(score_mod_expr)
        else:
            score_mod_expr = None
            sm_vars = frozenset()
            sm_ops = frozenset()
        batched_4d = bool(plan.get("attn.batched_4d", False))
        block_mask = bool(plan.get("attn.block_mask", False))
        mask_mod_raw = plan.get("attn.mask_mod", None)
        if mask_mod_raw is not None:
            from ...score_mod import emit_cute_cond, trace_mask_mod, uses_ops as _mm_ops, uses_vars as _mm_vars

            mask_mod_cond = trace_mask_mod(mask_mod_raw)
            sm_vars = sm_vars | _mm_vars(mask_mod_cond)
            sm_ops = sm_ops | _mm_ops(mask_mod_cond)
        else:
            mask_mod_cond = None
        doc_mask = bool(plan.get("attn.doc_mask", False))
        key_mask = bool(plan.get("attn.key_mask", False))
        head_bias = bool(plan.get("attn.head_bias", False))
        score_bias = bool(plan.get("attn.score_bias", False))
        has_score_mod = (softcap > 0.0) or alibi or (score_mod_expr is not None) or score_bias
        pure_softcap = (softcap > 0.0) and (not alibi) and (score_mod_expr is None) and (not score_bias)
        has_sink = sink_logit is not None
        scale_in_exp = False if (has_score_mod or has_sink) else (order.scale == "exponent")
        w("from cutlass.cute.nvgpu import cpasync, warp")
        w("")
        w(f"LOG2_E = {LOG2_E_F32!r}")
        w(f"LN2 = {LN2_F32!r}")
        w("")
        emit_ptx_float_helpers(w, emit_tanh=(softcap > 0.0 or ("tanh" in sm_ops)))
        _mma.emit_smem_swizzle_layout(w, fn_name="_shared_layout", dynamic_width=False)
        _mma.emit_acc_rowcol_view(w, fn_name="_mn_view")
        _mma.emit_smem_transpose_view(w, fn_name="_transposed")
        _mma.emit_acc_to_a_frag(w, fn_name="_as_a_p", dst_dtype="cutlass.Float16" if (is_f16 or use_f16_p) else "cutlass.BFloat16")
        w("@cute.jit")
        w("def _quad_sum_rn(x: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w("x = _add_rn(x, cute.arch.shuffle_sync_bfly(x, offset=2, mask=-1, mask_and_clamp=31))")
            w("return _add_rn(x, cute.arch.shuffle_sync_bfly(x, offset=1, mask=-1, mask_and_clamp=31))")
        w("")
        w("@cute.jit")
        w("def _quad_max(x: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w("x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=2, mask=-1, mask_and_clamp=31))")
            w("return cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, offset=1, mask=-1, mask_and_clamp=31))")
        w("")
        vecs_per_row = D // 8
        row_shift = vecs_per_row.bit_length() - 1
        col_mask = vecs_per_row - 1
        row_step = threads // vecs_per_row
        Br = warps * 16
        n_it_q = Br // row_step
        n_it_kv = Bc // row_step

        def _emit_loader(fn_name: str, tile_rows: int, n_it_rows: int) -> None:
            w("@cute.jit")
            w(f"def {fn_name}(src: cute.Tensor, dst: cute.Tensor, row_block: cutlass.Int32, head: cutlass.Int32, row_limit: cutlass.Int32, atom_g2s):")
            with w.block():
                w("tid, _, _ = cute.arch.thread_idx()")
                w("I32 = cutlass.Int32")
                if key_mask:
                    w("U8 = cutlass.Uint8")
                w("I64 = cutlass.Int64")
                w("src_base = src.iterator.toint()")
                if batched_4d:
                    w(f"head_off = I64(head) * I64(row_limit) * I64({D})")
                else:
                    w("row_stride = I64(src.stride[0])")
                    w(f"col_off = I64(head * I32({D}))")
                w(f"c_idx = tid & I32({col_mask})")
                w("cc = I64(c_idx << I32(3))")
                w(f"r0 = tid >> I32({row_shift})")
                w(f"for it in cutlass.range_constexpr({n_it_rows}):")
                with w.block():
                    w(f"rr = r0 + I32(it * {row_step})")
                    w("s_v = cute.local_tile(dst[rr, None], (8,), (c_idx,))")
                    w(f"row_idx = row_block * I32({tile_rows}) + rr")
                    w("if row_idx < row_limit:")
                    with w.block():
                        if batched_4d:
                            w(f"g_p = cute.make_ptr({qkv_ct}, src_base + (head_off + I64(row_idx) * I64({D}) + cc) * I64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        else:
                            w(f"g_p = cute.make_ptr({qkv_ct}, src_base + (I64(row_idx) * row_stride + col_off + cc) * I64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("g_v = cute.make_tensor(g_p, cute.make_layout((8,)))")
                        w("cute.copy(atom_g2s, g_v, s_v)")
                    w("else:")
                    with w.block():
                        w(f"s_v.fill({qkv_ct}(0.0))")
            w("")

        _emit_loader("_load_q_tile", Br, n_it_q)
        _emit_loader("_load_kv_tile", Bc, n_it_kv)
        if use_f16_p:
            w("@cute.jit")
            w(f"def _load_v_f16(src: cute.Tensor, dst: cute.Tensor, row_block: cutlass.Int32, head: cutlass.Int32, row_limit: cutlass.Int32):")
            with w.block():
                w("tid, _, _ = cute.arch.thread_idx()")
                w("I32 = cutlass.Int32")
                if key_mask:
                    w("U8 = cutlass.Uint8")
                w("F32 = cutlass.Float32")
                w("F16 = cutlass.Float16")
                w(f"c_idx = tid & I32({col_mask})")
                w(f"r0 = tid >> I32({row_shift})")
                w(f"for it in cutlass.range_constexpr({n_it_kv}):")
                with w.block():
                    w(f"rr = r0 + I32(it * {row_step})")
                    w(f"row_idx = row_block * I32({Bc}) + rr")
                    w("for e in cutlass.range_constexpr(8):")
                    with w.block():
                        w("col = (c_idx << I32(3)) + I32(e)")
                        w("if row_idx < row_limit:")
                        with w.block():
                            w(f"dst[rr, col] = F16(F32(src[row_idx, head * I32({D}) + col]))")
                        w("else:")
                        with w.block():
                            w("dst[rr, col] = F16(0.0)")
            w("")
        w("@cute.jit")
        w("def _load_a(a: cute.Tensor, tiled_mma: cute.TiledMma):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("th = tiled_mma.get_slice(tid)")
            w("ra = th.make_fragment_A(th.partition_A(a))")
            w("copy_a = cute.make_tiled_copy_A(")
            w(f"    cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), {qkv_ct}),")
            w("    tiled_mma,")
            w(")")
            w("ta = copy_a.get_slice(tid)")
            w("cute.copy(copy_a, ta.partition_S(a), ta.retile(ra))")
            w("return ra")
        w("")
        w("@cute.jit")
        w(f"def _mma_rs(ra: cute.Tensor, b: cute.Tensor, acc: cute.Tensor, tiled_mma: cute.TiledMma, b_transpose: cutlass.Constexpr = False, b_dtype: cutlass.Constexpr = {qkv_ct}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("th = tiled_mma.get_slice(tid)")
            w("rb = th.make_fragment_B(th.partition_B(b))")
            w("copy_b = cute.make_tiled_copy_B(")
            w("    cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=b_transpose, num_matrices=4), b_dtype),")
            w("    tiled_mma,")
            w(")")
            w("tb = copy_b.get_slice(tid)")
            w("sb, rbv = tb.partition_S(b), tb.retile(rb)")
            w("steps = cute.size(ra.shape[2])")
            w("cute.copy(copy_b, sb[None, None, 0], rbv[None, None, 0])")
            w("for ki in cutlass.range_constexpr(steps):")
            with w.block():
                w("if cutlass.const_expr(ki + 1 < steps):")
                with w.block():
                    w("cute.copy(copy_b, sb[None, None, ki + 1], rbv[None, None, ki + 1])")
                w("cute.gemm(tiled_mma, acc, ra[None, None, ki], rb[None, None, ki], acc)")
        w("")
        w("def make_kernel(*, info=None, allow_racy=False):")
        with w.block():
            extra_mma_param = ", mma32_pv: cute.TiledMma" if use_f16_p else ""
            w("@cute.kernel")
            w(f"def kernel({_params(tensors, scalars)}, mma32: cute.TiledMma{extra_mma_param}):")
            with w.block():
                w("F32 = cutlass.Float32")
                if is_f16:
                    w("F16 = cutlass.Float16")
                else:
                    w("BF16 = cutlass.BFloat16")
                    if use_f16_p:
                        w("F16 = cutlass.Float16")
                w("I32 = cutlass.Int32")
                if key_mask:
                    w("U8 = cutlass.Uint8")
                w("tid, _, _ = cute.arch.thread_idx()")
                w("bx, h, _ = cute.arch.block_idx()")
                w(f"atom_g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), {qkv_alias}, num_bits_per_copy=128)")
                w("n_q_tiles = (t_len + I32(63)) // I32(64)")
                w("owned = n_q_tiles - I32(1) - bx")
                if batched_4d:
                    w("b_idx = h // h_q")
                    w("h_local = h - b_idx * h_q")
                    w("kv_h = b_idx * h_kv + (h_local // (h_q // h_kv))")
                else:
                    w("kv_h = h // (h_q // h_kv)")
                w("allocator = cutlass.utils.SmemAllocator()")
                v_smem_dt = "F16" if (is_f16 or use_f16_p) else "BF16"
                for st in range(kv_stages):
                    w(f"sK{st} = allocator.allocate_tensor({qkv_alias}, _shared_layout({Bc}, {D}), byte_alignment=128)")
                    w(f"sV{st} = allocator.allocate_tensor({v_smem_dt}, _shared_layout({Bc}, {D}), byte_alignment=128)")
                if Bc < 64:
                    w(f"sQ = allocator.allocate_tensor({qkv_alias}, _shared_layout(64, {D}), byte_alignment=128)")
                if doc_mask:
                    w(f"sDocK = allocator.allocate_tensor(I32, cute.make_layout(({Bc},)), byte_alignment=16)")
                if key_mask:
                    w(f"sKeyM = allocator.allocate_tensor(U8, cute.make_layout(({Bc},)), byte_alignment=16)")
                w("th = mma32.get_slice(tid)")
                w(f"s_shape = th.partition_shape_C((64, {Bc}))")
                w(f"o_shape = th.partition_shape_C((64, {D}))")
                w(f"s_coord = _mn_view(th.partition_C(cute.make_identity_tensor((64, {Bc}))))")
                w(f"o_coord = th.partition_C(cute.make_identity_tensor((64, {D})))")
                w("row_count = cute.size(s_coord.shape[0])")
                w("col_count = cute.size(s_coord.shape[1])")
                w("o_cols = cute.size(_mn_view(th.partition_C(cute.make_identity_tensor((64, " + str(D) + ")))).shape[1])")
                w("acc = cute.make_rmem_tensor(o_shape, F32)")
                w("acc.fill(F32(0.0))")
                w("scores = cute.make_rmem_tensor(s_shape, F32)")
                w("s = _mn_view(scores)")
                w("maximum = cute.make_rmem_tensor((row_count,), F32)")
                if doc_mask:
                    doc_b = "b_idx" if batched_4d else "I32(0)"
                    w("q_doc = cute.make_rmem_tensor((row_count,), I32)")
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("qi_d = cutlass.min(owned * I32(64) + s_coord[r, 0][0], t_len - I32(1))")
                        w(f"q_doc[r] = doc_id[{doc_b}, qi_d]")
                w("denominator = cute.make_rmem_tensor((row_count,), F32)")
                if has_sink:
                    w(f"maximum.fill(F32({float(sink_logit) * float(LOG2_E_F32)!r}))")
                    w("denominator.fill(F32(1.0))")
                else:
                    w("maximum.fill(-F32.inf)")
                    w("denominator.fill(F32(0.0))")
                w(f"log2_scale = _mul_rn({sc_n}, F32(LOG2_E))")
                if pure_softcap:
                    w(f"scale_inv_cap = _mul_rn({sc_n}, F32({(1.0 / softcap)!r}))")
                    w(f"cap_log2 = _mul_rn(F32({softcap!r}), F32(LOG2_E))")
                if alibi:
                    h_alibi = "h_local" if batched_4d else "h"
                    w(f"alibi_neg_slope = _mul_rn(F32({-alibi_scale!r}), _ex2_hw(_div_rn(_mul_rn(F32(-8.0), F32({h_alibi} + I32(1))), F32(h_q))))")
                if head_bias:
                    h_hb = "h_local" if batched_4d else "h"
                    w(f"hb_sm = head_bias[{h_hb}]")
                if score_bias:
                    sb_b = "(b_idx // sb_b_div)" if batched_4d else "I32(0)"
                    sb_h = "h_local" if batched_4d else "h"
                    w(f"sb_b_u = cute.arch.make_warp_uniform({sb_b})")
                    w(f"sb_bh_off = cutlass.Int64(sb_b_u) * cutlass.Int64(sb_b_stride) + cutlass.Int64({sb_h}) * cutlass.Int64(sb_h_stride)")
                if Bc < 64:
                    w(f"_load_q_tile({q_n}, sQ, owned, h, t_len, atom_g2s)")
                    w("cute.arch.cp_async_commit_group()")
                    w("cute.arch.cp_async_wait_group(0)")
                    w("cute.arch.barrier()")
                    w("rq = _load_a(sQ, mma32)")
                elif Bc == 64:
                    w(f"_load_q_tile({q_n}, sK0, owned, h, t_len, atom_g2s)")
                    w("cute.arch.cp_async_commit_group()")
                    w("cute.arch.cp_async_wait_group(0)")
                    w("cute.arch.barrier()")
                    w("rq = _load_a(sK0, mma32)")
                else:
                    w(f"sQ_view = cute.local_tile(sK0, (64, {D}), (0, 0))")
                    w(f"_load_q_tile({q_n}, sQ_view, owned, h, t_len, atom_g2s)")
                    w("cute.arch.cp_async_commit_group()")
                    w("cute.arch.cp_async_wait_group(0)")
                    w("cute.arch.barrier()")
                    w("rq = _load_a(sQ_view, mma32)")
                w("cute.arch.barrier()  # all Q ldmatrix reads complete before stage-0 K overwrites sK0")
                if block_mask:
                    bm_b = "b_idx" if batched_4d else "I32(0)"
                    bm_h = "h_local" if batched_4d else "h"
                    w(f"bm_row = ({bm_b} * bm_b_stride + {bm_h} * bm_h_stride) * n_q_blocks + owned")
                    w("ao = _mn_view(acc)")
                    w("n_it = kv_num_blocks[bm_row]")
                elif causal:
                    w("q_last = cutlass.min((owned + I32(1)) * I32(64), t_len) - I32(1)")
                    w(f"k_hi = cutlass.min({qo_n} + q_last, tkv - I32(1))")
                    w(f"kb_end = (k_hi // I32({Bc})) + I32(1) if k_hi >= I32(0) else I32(0)")
                    w(f"k_lo = ({qo_n} + owned * I32(64) - {win_n} + I32(1)) if {win_n} > I32(0) else I32(0)")
                    w("if k_lo < I32(0):")
                    with w.block():
                        w("k_lo = I32(0)")
                    w(f"kb_start = k_lo // I32({Bc})")
                    w("ao = _mn_view(acc)")
                    w("n_it = kb_end - kb_start")
                else:
                    w("kb_start = I32(0)")
                    w(f"kb_end = (tkv + I32({Bc - 1})) // I32({Bc})")
                    w("ao = _mn_view(acc)")
                    w("n_it = kb_end - kb_start")
                w("if n_it > I32(0):")
                with w.block():
                    if block_mask:
                        w("kb0_sm12 = kv_indices[bm_row, I32(0)] & I32(0x7FFFFFFF)")
                        kb0_sm = "kb0_sm12"
                    else:
                        kb0_sm = "kb_start"
                    w(f"_load_kv_tile({k_n}, sK0, {kb0_sm}, kv_h, tkv, atom_g2s)")
                    if not use_f16_p:
                        w(f"_load_kv_tile({v_n}, sV0, {kb0_sm}, kv_h, tkv, atom_g2s)")
                    else:
                        w(f"_load_v_f16({v_n}, sV0, {kb0_sm}, kv_h, tkv)")
                    w("cute.arch.cp_async_commit_group()")
                    w(f"for step in cutlass.range(I32(0), n_it, I32({kv_stages})):")
                    with w.block():
                        def _emit_phase(sk_cur, sv_cur, sk_nxt, sv_nxt, kb_expr, nxt_step, nxt_kb):
                            if block_mask:
                                w(f"kb_raw = kv_indices[bm_row, {kb_expr}]")
                                w("kb = kb_raw & I32(0x7FFFFFFF)")
                            else:
                                w(f"kb = {kb_expr}")
                            w(f"if {nxt_step} < n_it:")
                            with w.block():
                                if block_mask:
                                    w(f"kb_nxt = kv_indices[bm_row, {nxt_step}] & I32(0x7FFFFFFF)")
                                    w(f"_load_kv_tile({k_n}, {sk_nxt}, kb_nxt, kv_h, tkv, atom_g2s)")
                                    if not use_f16_p:
                                        w(f"_load_kv_tile({v_n}, {sv_nxt}, kb_nxt, kv_h, tkv, atom_g2s)")
                                    else:
                                        w(f"_load_v_f16({v_n}, {sv_nxt}, kb_nxt, kv_h, tkv)")
                                else:
                                    w(f"_load_kv_tile({k_n}, {sk_nxt}, {nxt_kb}, kv_h, tkv, atom_g2s)")
                                    if not use_f16_p:
                                        w(f"_load_kv_tile({v_n}, {sv_nxt}, {nxt_kb}, kv_h, tkv, atom_g2s)")
                                    else:
                                        w(f"_load_v_f16({v_n}, {sv_nxt}, {nxt_kb}, kv_h, tkv)")
                            w("cute.arch.cp_async_commit_group()")
                            if doc_mask:
                                doc_b = "b_idx" if batched_4d else "I32(0)"
                                w(f"if tid < I32({Bc}):")
                                with w.block():
                                    w(f"kj_dl = cutlass.min(kb * I32({Bc}) + tid, tkv - I32(1))")
                                    w(f"sDocK[tid] = doc_id[{doc_b}, kj_dl]")
                            if key_mask:
                                km_b = "b_idx" if batched_4d else "I32(0)"
                                w(f"if tid < I32({Bc}):")
                                with w.block():
                                    w(f"kj_km = cutlass.min(kb * I32({Bc}) + tid, tkv - I32(1))")
                                    w(f"sKeyM[tid] = key_mask[{km_b}, kj_km]")
                            w(f"cute.arch.cp_async_wait_group({kv_stages - 1})")
                            w("cute.arch.barrier()")
                            w("scores.fill(F32(0.0))")
                            w(f"_mma_rs(rq, {sk_cur}, scores, mma32, False, {qkv_alias})")
                            if key_mask:
                                w("edge = True")
                            elif block_mask:
                                w("edge = (kb_raw >= I32(0))")
                            elif causal:
                                w("edge = (")
                                w("    (owned + I32(1)) * I32(64) > t_len")
                                w(f"    or (kb + I32(1)) * I32({Bc}) > tkv")
                                w(f"    or (kb + I32(1)) * I32({Bc}) > {qo_n} + owned * I32(64) + I32(1)")
                                w(f"    or ({win_n} > I32(0) and kb * I32({Bc}) < {qo_n} + (owned + I32(1)) * I32(64) - {win_n})")
                                w(")")
                            else:
                                w("edge = (")
                                w("    (owned + I32(1)) * I32(64) > t_len")
                                w(f"    or (kb + I32(1)) * I32({Bc}) > tkv")
                                w(f"    or ({win_n} > I32(0) and kb * I32({Bc}) < {qo_n} + (owned + I32(1)) * I32(64) - {win_n})")
                                w(")")
                            w("for r in cutlass.range_constexpr(row_count):")
                            with w.block():
                                if score_bias:
                                    w("qi_sb = owned * I32(64) + s_coord[r, 0][0]")
                                    w(f"sb_ptr_r = score_bias.iterator.toint() + (sb_bh_off + cutlass.Int64(cutlass.min(qi_sb, t_len - I32(1))) * cutlass.Int64(sb_q_stride) + cutlass.Int64(kb * I32({Bc}))) * cutlass.Int64(4)")
                                    w(f"gSB = cute.make_tensor(cute.make_ptr(F32, sb_ptr_r, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(({Bc},)))")
                                w("for c in cutlass.range_constexpr(col_count):")
                                with w.block():
                                    if pure_softcap:
                                        w("val = _mul_rn(cap_log2, _tanh_approx(_mul_rn(s[r, c], scale_inv_cap)))")
                                    elif has_score_mod:
                                        w(f"val = _mul_rn(s[r, c], {sc_n})")
                                        if score_bias:
                                            w(f"kj_sb = kb * I32({Bc}) + s_coord[r, c][1]")
                                            w("if (qi_sb < t_len) and (kj_sb < tkv):")
                                            with w.block():
                                                w("val = _add_rn(val, gSB[s_coord[r, c][1]])")
                                        if softcap > 0.0:
                                            w(f"val = _mul_rn(F32({softcap!r}), _tanh_approx(_mul_rn(val, F32({(1.0 / softcap)!r}))))")
                                        if alibi:
                                            w("qi_a = owned * I32(64) + s_coord[r, c][0]")
                                            w(f"kj_a = kb * I32({Bc}) + s_coord[r, c][1]")
                                            w(f"d_a = ({qo_n} + qi_a) - kj_a")
                                            if not causal:
                                                w("d_a = cutlass.select_(d_a < I32(0), -d_a, d_a)")
                                            w("val = _fma_rn(alibi_neg_slope, F32(d_a), val)")
                                        if score_mod_expr is not None:
                                            if "q_pos" in sm_vars:
                                                w(f"q_pos_sm_f = F32({qo_n} + owned * I32(64) + s_coord[r, c][0])")
                                            if "k_pos" in sm_vars:
                                                w(f"k_pos_sm_f = F32(kb * I32({Bc}) + s_coord[r, c][1])")
                                            sm_lines, sm_res = emit_cute_expr(
                                                score_mod_expr,
                                                {
                                                    "score": "val",
                                                    "q_pos": "q_pos_sm_f",
                                                    "k_pos": "k_pos_sm_f",
                                                    "head": "F32(h_local)" if batched_4d else "F32(h)",
                                                    "h_q": "F32(h_q)",
                                                    "head_bias": "hb_sm",
                                                    "batch": "F32(b_idx)" if batched_4d else "F32(0.0)",
                                                },
                                                float_type="F32",
                                                prefix="_smod",
                                                lg2_fn="_lg2_hw",
                                            )
                                            for ln in sm_lines:
                                                w(ln)
                                            w(f"val = {sm_res}")
                                        w("val = _mul_rn(val, F32(LOG2_E))")
                                    elif scale_in_exp:
                                        w("val = s[r, c]")
                                    else:
                                        w("val = _mul_rn(s[r, c], log2_scale)")
                                    w("if edge:")
                                    with w.block():
                                        w("qi = owned * I32(64) + s_coord[r, c][0]")
                                        w(f"kj = kb * I32({Bc}) + s_coord[r, c][1]")
                                        w(f"q_pos = {qo_n} + qi")
                                        if mask_mod_cond is None and not doc_mask and not block_mask and not key_mask:
                                            if causal:
                                                w(f"if qi >= t_len or kj >= tkv or kj > q_pos or ({win_n} > I32(0) and kj < q_pos - {win_n} + I32(1)):")
                                            else:
                                                w(f"if qi >= t_len or kj >= tkv or ({win_n} > I32(0) and kj < q_pos - {win_n} + I32(1)):")
                                            with w.block():
                                                w("val = -F32.inf")
                                        else:
                                            if mask_mod_cond is not None:
                                                w("q_pos_mm_f = F32(q_pos)")
                                                w("k_pos_mm_f = F32(kj)")
                                                mm_lines, mm_res = emit_cute_cond(
                                                    mask_mod_cond,
                                                    {
                                                        "score": "val",
                                                        "q_pos": "q_pos_mm_f",
                                                        "k_pos": "k_pos_mm_f",
                                                        "head": "F32(h_local)" if batched_4d else "F32(h)",
                                                        "h_q": "F32(h_q)",
                                                        "head_bias": "hb_sm",
                                                        "batch": "F32(b_idx)" if batched_4d else "F32(0.0)",
                                                    },
                                                    float_type="F32",
                                                    prefix="_mmod",
                                                    lg2_fn="_lg2_hw",
                                                )
                                                for ln in mm_lines:
                                                    w(ln)
                                                w(f"ok_e = (qi < t_len) & (kj < tkv) & ({mm_res})")
                                            elif causal:
                                                w(f"ok_e = (qi < t_len) & (kj < tkv) & (kj <= q_pos) & (({win_n} <= I32(0)) | (kj >= q_pos - {win_n} + I32(1)))")
                                            else:
                                                w(f"ok_e = (qi < t_len) & (kj < tkv) & (({win_n} <= I32(0)) | (kj >= q_pos - {win_n} + I32(1)))")
                                            if doc_mask:
                                                w("ok_e = ok_e & (q_doc[r] == sDocK[s_coord[r, c][1]])")
                                            if key_mask:
                                                w("ok_e = ok_e & (sKeyM[s_coord[r, c][1]] != U8(0))")
                                            w("val = cutlass.select_(ok_e, val, -F32.inf)")
                                    w("s[r, c] = val")
                            w("for r in cutlass.range_constexpr(row_count):")
                            with w.block():
                                w("tile_max = F32(-F32.inf)")
                                w("for c in cutlass.range_constexpr(col_count):")
                                with w.block():
                                    w("tile_max = cute.arch.fmax(tile_max, s[r, c])")
                                w("tile_max = _quad_max(tile_max)")
                                w("has_valid = tile_max > -F32.inf")
                                if order.rescale == "threshold":
                                    w(f"should_adv = has_valid and ((maximum[r] == -F32.inf) or (tile_max > _add_rn(maximum[r], F32({float(THRESHOLD_RESCALE_DELTA)!r}))))")
                                    w("new_max = cute.arch.fmax(maximum[r], tile_max) if should_adv else maximum[r]")
                                elif order.rescale == "rescale_skip":
                                    delta = float(RESCALE_SKIP_DELTA)
                                    if scale_in_exp:
                                        w(f"should_adv = has_valid and ((maximum[r] == -F32.inf) or (_mul_rn(_sub_rn(tile_max, maximum[r]), log2_scale) > F32({delta!r})))")
                                    else:
                                        w(f"should_adv = has_valid and ((maximum[r] == -F32.inf) or (tile_max > _add_rn(maximum[r], F32({delta!r}))))")
                                    w("new_max = cute.arch.fmax(maximum[r], tile_max) if should_adv else maximum[r]")
                                else:
                                    w("new_max = cute.arch.fmax(maximum[r], tile_max)")
                                w("eff_max = new_max if has_valid else F32(0.0)")
                                if scale_in_exp:
                                    w("rho = _ex2_hw(_mul_rn(_sub_rn(maximum[r], eff_max), log2_scale)) if has_valid else F32(1.0)")
                                else:
                                    w("rho = _ex2_hw(_sub_rn(maximum[r], eff_max)) if has_valid else F32(1.0)")
                                w("for c in cutlass.range_constexpr(col_count):")
                                with w.block():
                                    if scale_in_exp:
                                        w("arg_c = _mul_rn(_sub_rn(s[r, c], eff_max), log2_scale)")
                                    else:
                                        w("arg_c = _sub_rn(s[r, c], eff_max)")
                                    w("s[r, c] = _ex2_hw(arg_c) if has_valid else F32(0.0)")
                                if order.row_sum == "thread_chain+quad":
                                    w("t_sum = F32(0.0)")
                                    w("for c in cutlass.range_constexpr(col_count):")
                                    with w.block():
                                        w("t_sum = _add_rn(t_sum, s[r, c])")
                                    w("tile_sum = _quad_sum_rn(t_sum)")
                                else:
                                    # "linear": exact sequential order col 0..Bc-1 across the 4-lane quad
                                    w("quad_base = tid & I32(28)")
                                    w("tile_sum = F32(0.0)")
                                    w(f"for g in cutlass.range_constexpr({Bc // 8}):")
                                    with w.block():
                                        w("for ql in cutlass.range_constexpr(4):")
                                        with w.block():
                                            w("src_lane = quad_base + I32(ql)")
                                            w("v0 = cute.arch.shuffle_sync(s[r, g * 2 + 0], offset=src_lane, mask=-1, mask_and_clamp=31)")
                                            w("v1 = cute.arch.shuffle_sync(s[r, g * 2 + 1], offset=src_lane, mask=-1, mask_and_clamp=31)")
                                            w("tile_sum = _add_rn(_add_rn(tile_sum, v0), v1)")
                                w("if has_valid:")
                                with w.block():
                                    if use_fma_denom:
                                        w("denominator[r] = _fma_rn(rho, denominator[r], tile_sum)")
                                    else:
                                        w("denominator[r] = _add_rn(_mul_rn(rho, denominator[r]), tile_sum)")
                                    w("maximum[r] = new_max")
                                    if order.rescale in ("skip_unit", "threshold", "rescale_skip"):
                                        w("if rho != F32(1.0):")
                                        with w.block():
                                            w("for oc in cutlass.range_constexpr(o_cols):")
                                            with w.block():
                                                w("ao[r, oc] = _mul_rn(ao[r, oc], rho)")
                                    else:
                                        w("for oc in cutlass.range_constexpr(o_cols):")
                                        with w.block():
                                            w("ao[r, oc] = _mul_rn(ao[r, oc], rho)")
                            pv_mma = "mma32_pv" if use_f16_p else "mma32"
                            pv_dt = "F16" if (is_f16 or use_f16_p) else "BF16"
                            w(f"_mma_rs(_as_a_p(scores), _transposed({sv_cur}), acc, {pv_mma}, True, {pv_dt})")
                            w("if cutlass.const_expr(not allow_racy):")
                            with w.block():
                                w(f"cute.arch.barrier()  # all ldmatrix reads of {sk_cur}/{sv_cur} precede next cp.async overwrite")

                        for st in range(kv_stages):
                            nxt_st = (st + 1) % kv_stages
                            if block_mask:
                                kb_cur = "step" if st == 0 else f"step + I32({st})"
                            else:
                                kb_cur = "kb_start + step" if st == 0 else f"kb_start + step + I32({st})"
                            nxt_step = f"step + I32({st + 1})"
                            nxt_kb = f"kb_start + step + I32({st + 1})"
                            if st == 0:
                                _emit_phase(f"sK{st}", f"sV{st}", f"sK{nxt_st}", f"sV{nxt_st}", kb_cur, nxt_step, nxt_kb)
                            else:
                                w(f"if step + I32({st}) < n_it:")
                                with w.block():
                                    _emit_phase(f"sK{st}", f"sV{st}", f"sK{nxt_st}", f"sV{nxt_st}", kb_cur, nxt_step, nxt_kb)
                    w("cute.arch.cp_async_wait_group(0)")
                w("for r in cutlass.range_constexpr(row_count):")
                with w.block():
                    w("qi = owned * I32(64) + s_coord[r, 0][0]")
                    w("denom = denominator[r]")
                    w("if denom > F32(0.0):")
                    with w.block():
                        if order.finish == "rcp_rn_mul":
                            w("inv_d = _rcp_rn(denom)")
                            w("for oc in cutlass.range_constexpr(o_cols):")
                            with w.block():
                                w("ao[r, oc] = _mul_rn(ao[r, oc], inv_d)")
                        else:
                            w("for oc in cutlass.range_constexpr(o_cols):")
                            with w.block():
                                w("ao[r, oc] = _div_rn(ao[r, oc], denom)")
                        w("if tid % I32(4) == I32(0) and qi < t_len:")
                        with w.block():
                            lse_ix = "h, qi" if batched_4d else "qi, h"
                            if scale_in_exp:
                                w(f"{lse_n}[{lse_ix}] = _mul_rn(_add_rn(_mul_rn(maximum[r], log2_scale), _lg2_hw(denom)), F32(LN2))")
                            else:
                                w(f"{lse_n}[{lse_ix}] = _mul_rn(_add_rn(maximum[r], _lg2_hw(denom)), F32(LN2))")
                    w("else:")
                    with w.block():
                        w("if tid % I32(4) == I32(0) and qi < t_len:")
                        with w.block():
                            lse_ix = "h, qi" if batched_4d else "qi, h"
                            w(f"{lse_n}[{lse_ix}] = -F32.inf")
                if is_f16:
                    w(f"_o_out = cute.make_tensor(cute.recast_ptr({o_n}.iterator, dtype=F16), {o_n}.layout)")
                w("for i in cutlass.range_constexpr(cute.size(acc)):")
                with w.block():
                    w("rr, dd = o_coord[i]")
                    w("qi = owned * I32(64) + rr")
                    w("if qi < t_len:")
                    with w.block():
                        o_dst = "_o_out" if is_f16 else o_n
                        if batched_4d:
                            w(f"{o_dst}[h * t_len + qi, dd] = {qkv_alias}(acc[i])")
                        else:
                            w(f"{o_dst}[qi, h * I32({D}) + dd] = {qkv_alias}(acc[i])")
            w("")
            w("@cute.jit")
            w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
            with w.block():
                w("I32 = cutlass.Int32")
                if key_mask:
                    w("U8 = cutlass.Uint8")
                w("mma32 = cute.make_tiled_mma(")
                w(f"    warp.MmaF16BF16Op({qkv_ct}, cutlass.Float32, (16, 8, 16)),")
                w(f"    ({warps}, 1, 1),")
                w(f"    permutation_mnk=({Br}, 16, 16),")
                w(")")
                if use_f16_p:
                    w("mma32_pv = cute.make_tiled_mma(")
                    w("    warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),")
                    w(f"    ({warps}, 1, 1),")
                    w(f"    permutation_mnk=({Br}, 16, 16),")
                    w(")")
                w(f"n_q_tiles = (t_len + I32({Br - 1})) // I32({Br})")
                grid_h_sm12 = "batch_size * h_q" if batched_4d else "h_q"
                w(f"if n_q_tiles > I32(0) and {grid_h_sm12} > I32(0):")
                with w.block():
                    extra_mma_arg = ", mma32_pv" if use_f16_p else ""
                    w(f"kernel({_args(tensors, scalars)}, mma32{extra_mma_arg}).launch(grid=[n_q_tiles, {grid_h_sm12}, 1], block=[{threads}, 1, 1], stream=stream)")
            w("")
            w("return host")
        w("")
        w("")
        return

    use_pdl = bool(plan.get("attn.pdl", False))
    pdl_arg = ", use_pdl=True" if use_pdl else ""
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("F16 = cutlass.Float16" if is_f16 else "BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            w("lane, _, _ = cute.arch.thread_idx()")
            w("bx, by, _ = cute.arch.block_idx()")
            if op == "prefill_gqa":
                if is_f16:
                    w(f"_q_in = cute.make_tensor(cute.recast_ptr({q_n}.iterator, dtype=F16), {q_n}.layout)")
                    w(f"_k_in = cute.make_tensor(cute.recast_ptr({k_n}.iterator, dtype=F16), {k_n}.layout)")
                    w(f"_v_in = cute.make_tensor(cute.recast_ptr({v_n}.iterator, dtype=F16), {v_n}.layout)")
                    w(f"_o_out = cute.make_tensor(cute.recast_ptr({o_n}.iterator, dtype=F16), {o_n}.layout)")
                q_s = "_q_in" if is_f16 else q_n
                k_s = "_k_in" if is_f16 else k_n
                v_s = "_v_in" if is_f16 else v_n
                o_s = "_o_out" if is_f16 else o_n
                w("row, h = bx, by")
                w("if row < t_len and h < h_q:")
                with w.block():
                    w("kv_h = h // (h_q // h_kv)")
                    w("q_base, kv_base = h * head_dim, kv_h * head_dim")
                    w("d0, d1, d2, d3 = lane, lane + I32(32), lane + I32(64), lane + I32(96)")
                    w(f"q0 = F32({q_s}[row, q_base + d0]) if d0 < head_dim else F32(0.0)")
                    w(f"q1 = F32({q_s}[row, q_base + d1]) if d1 < head_dim else F32(0.0)")
                    w(f"q2 = F32({q_s}[row, q_base + d2]) if d2 < head_dim else F32(0.0)")
                    w(f"q3 = F32({q_s}[row, q_base + d3]) if d3 < head_dim else F32(0.0)")
                    w("o0, o1, o2, o3 = F32(0.0), F32(0.0), F32(0.0), F32(0.0)")
                    w("m_i, l_i = F32(-1e30), F32(0.0)")
                    w(f"limit = {qo_n} + row + I32(1)")
                    w("if limit > tkv:")
                    with w.block():
                        w("limit = tkv")
                    w("for kv in range(limit):")
                    with w.block():
                        w(f"k0 = F32({k_s}[kv, kv_base + d0]) if d0 < head_dim else F32(0.0)")
                        w(f"k1 = F32({k_s}[kv, kv_base + d1]) if d1 < head_dim else F32(0.0)")
                        w(f"k2 = F32({k_s}[kv, kv_base + d2]) if d2 < head_dim else F32(0.0)")
                        w(f"k3 = F32({k_s}[kv, kv_base + d3]) if d3 < head_dim else F32(0.0)")
                        w("dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3")
                        w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=16)")
                        w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=8)")
                        w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=4)")
                        w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=2)")
                        w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=1)")
                        w(f"sc = dot * {sc_n}")
                        w("m_new = cute.arch.fmax(m_i, sc)")
                        w("alpha = cute.math.exp(m_i - m_new)")
                        w("p = cute.math.exp(sc - m_new)")
                        w("l_i = l_i * alpha + p")
                        w("m_i = m_new")
                        w(f"v0 = F32({v_s}[kv, kv_base + d0]) if d0 < head_dim else F32(0.0)")
                        w(f"v1 = F32({v_s}[kv, kv_base + d1]) if d1 < head_dim else F32(0.0)")
                        w(f"v2 = F32({v_s}[kv, kv_base + d2]) if d2 < head_dim else F32(0.0)")
                        w(f"v3 = F32({v_s}[kv, kv_base + d3]) if d3 < head_dim else F32(0.0)")
                        w("o0 = o0 * alpha + p * v0")
                        w("o1 = o1 * alpha + p * v1")
                        w("o2 = o2 * alpha + p * v2")
                        w("o3 = o3 * alpha + p * v3")
                    w("inv_l = F32(1.0) / l_i if l_i > F32(0.0) else F32(0.0)")
                    w("if d0 < head_dim:")
                    with w.block():
                        w(f"{o_s}[row, q_base + d0] = {qkv_alias}(o0 * inv_l)")
                    w("if d1 < head_dim:")
                    with w.block():
                        w(f"{o_s}[row, q_base + d1] = {qkv_alias}(o1 * inv_l)")
                    w("if d2 < head_dim:")
                    with w.block():
                        w(f"{o_s}[row, q_base + d2] = {qkv_alias}(o2 * inv_l)")
                    w("if d3 < head_dim:")
                    with w.block():
                        w(f"{o_s}[row, q_base + d3] = {qkv_alias}(o3 * inv_l)")
            elif op == "decode_gqa_split":
                w("LOG2E = F32(1.4426950408889634)")
                w("LN2 = F32(0.6931471805599453)")
                w("sp, h = bx, by")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if sp < n_splits and h < h_q:")
                with w.block():
                    w("limit = pos_dev[I32(0)] + I32(1)")
                    w("kv_h = h // (h_q // h_kv)")
                    w("q_base, kv_base = h * head_dim, kv_h * head_dim")
                    w("d0, d1, d2, d3 = lane, lane + I32(32), lane + I32(64), lane + I32(96)")
                    w("q0 = F32(q[I32(0), q_base + d0]) if d0 < head_dim else F32(0.0)")
                    w("q1 = F32(q[I32(0), q_base + d1]) if d1 < head_dim else F32(0.0)")
                    w("q2 = F32(q[I32(0), q_base + d2]) if d2 < head_dim else F32(0.0)")
                    w("q3 = F32(q[I32(0), q_base + d3]) if d3 < head_dim else F32(0.0)")
                    w("o0, o1, o2, o3 = F32(0.0), F32(0.0), F32(0.0), F32(0.0)")
                    w("m_i, l_i = F32(-1e30), F32(0.0)")
                    w("sc_log2 = scale * LOG2E")
                    w("kv = sp")
                    w("if head_dim == I32(64):")
                    with w.block():
                        w("while kv < limit:")
                        with w.block():
                            w("k0 = F32(k_cache[kv, kv_base + d0])")
                            w("k1 = F32(k_cache[kv, kv_base + d1])")
                            w("dot = q0 * k0 + q1 * k1")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=16)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=8)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=4)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=2)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=1)")
                            w("sc = dot * sc_log2")
                            w("m_new = cute.arch.fmax(m_i, sc)")
                            w("alpha = cute.math.exp2(m_i - m_new, fastmath=True)")
                            w("p = cute.math.exp2(sc - m_new, fastmath=True)")
                            w("l_i = l_i * alpha + p")
                            w("m_i = m_new")
                            w("v0 = F32(v_cache[kv, kv_base + d0])")
                            w("v1 = F32(v_cache[kv, kv_base + d1])")
                            w("o0 = o0 * alpha + p * v0")
                            w("o1 = o1 * alpha + p * v1")
                            w("kv = kv + n_splits")
                    w("else:")
                    with w.block():
                        w("while kv < limit:")
                        with w.block():
                            w("k0 = F32(k_cache[kv, kv_base + d0]) if d0 < head_dim else F32(0.0)")
                            w("k1 = F32(k_cache[kv, kv_base + d1]) if d1 < head_dim else F32(0.0)")
                            w("k2 = F32(k_cache[kv, kv_base + d2]) if d2 < head_dim else F32(0.0)")
                            w("k3 = F32(k_cache[kv, kv_base + d3]) if d3 < head_dim else F32(0.0)")
                            w("dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=16)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=8)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=4)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=2)")
                            w("dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=1)")
                            w("sc = dot * sc_log2")
                            w("m_new = cute.arch.fmax(m_i, sc)")
                            w("alpha = cute.math.exp2(m_i - m_new, fastmath=True)")
                            w("p = cute.math.exp2(sc - m_new, fastmath=True)")
                            w("l_i = l_i * alpha + p")
                            w("m_i = m_new")
                            w("v0 = F32(v_cache[kv, kv_base + d0]) if d0 < head_dim else F32(0.0)")
                            w("v1 = F32(v_cache[kv, kv_base + d1]) if d1 < head_dim else F32(0.0)")
                            w("v2 = F32(v_cache[kv, kv_base + d2]) if d2 < head_dim else F32(0.0)")
                            w("v3 = F32(v_cache[kv, kv_base + d3]) if d3 < head_dim else F32(0.0)")
                            w("o0 = o0 * alpha + p * v0")
                            w("o1 = o1 * alpha + p * v1")
                            w("o2 = o2 * alpha + p * v2")
                            w("o3 = o3 * alpha + p * v3")
                            w("kv = kv + n_splits")
                    w("m_i = m_i * LN2")
                    w("slot = h * n_splits + sp")
                    if use_pdl:
                        w("cute.arch.griddepcontrol_launch_dependents()")
                    w("if d0 < head_dim:")
                    with w.block():
                        w("part_o[slot, d0] = o0")
                    w("if d1 < head_dim:")
                    with w.block():
                        w("part_o[slot, d1] = o1")
                    w("if d2 < head_dim:")
                    with w.block():
                        w("part_o[slot, d2] = o2")
                    w("if d3 < head_dim:")
                    with w.block():
                        w("part_o[slot, d3] = o3")
                    w("if lane == I32(0):")
                    with w.block():
                        w("part_ml[slot, I32(0)] = m_i")
                        w("part_ml[slot, I32(1)] = l_i")
            elif op == "decode_gqa_merge":
                w("h = bx")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if h < h_q:")
                with w.block():
                    w("d0, d1, d2, d3 = lane, lane + I32(32), lane + I32(64), lane + I32(96)")
                    w("m_tot, l_tot = F32(-1e30), F32(0.0)")
                    w("o0, o1, o2, o3 = F32(0.0), F32(0.0), F32(0.0), F32(0.0)")
                    w("for sp in range(n_splits):")
                    with w.block():
                        w("slot = h * n_splits + sp")
                        w("l_s = part_ml[slot, I32(1)]")
                        w("if l_s > F32(0.0):")
                        with w.block():
                            w("m_s = part_ml[slot, I32(0)]")
                            w("m_new = cute.arch.fmax(m_tot, m_s)")
                            w("a_old = cute.math.exp(m_tot - m_new) if l_tot > F32(0.0) else F32(0.0)")
                            w("a_new = cute.math.exp(m_s - m_new)")
                            w("l_tot = l_tot * a_old + l_s * a_new")
                            w("m_tot = m_new")
                            w("if d0 < head_dim:")
                            with w.block():
                                w("o0 = o0 * a_old + part_o[slot, d0] * a_new")
                            w("if d1 < head_dim:")
                            with w.block():
                                w("o1 = o1 * a_old + part_o[slot, d1] * a_new")
                            w("if d2 < head_dim:")
                            with w.block():
                                w("o2 = o2 * a_old + part_o[slot, d2] * a_new")
                            w("if d3 < head_dim:")
                            with w.block():
                                w("o3 = o3 * a_old + part_o[slot, d3] * a_new")
                    w("inv_l = F32(1.0) / l_tot if l_tot > F32(0.0) else F32(0.0)")
                    w("q_base = h * head_dim")
                    if use_pdl:
                        w("cute.arch.griddepcontrol_launch_dependents()")
                    if is_f16:
                        w("_o_m = cute.make_tensor(cute.recast_ptr(o.iterator, dtype=F16), o.layout)")
                    o_m = "_o_m" if is_f16 else "o"
                    w("if d0 < head_dim:")
                    with w.block():
                        w(f"{o_m}[I32(0), q_base + d0] = {qkv_alias}(o0 * inv_l)")
                    w("if d1 < head_dim:")
                    with w.block():
                        w(f"{o_m}[I32(0), q_base + d1] = {qkv_alias}(o1 * inv_l)")
                    w("if d2 < head_dim:")
                    with w.block():
                        w(f"{o_m}[I32(0), q_base + d2] = {qkv_alias}(o2 * inv_l)")
                    w("if d3 < head_dim:")
                    with w.block():
                        w(f"{o_m}[I32(0), q_base + d3] = {qkv_alias}(o3 * inv_l)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            if op == "prefill_gqa":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[t_len, h_q, 1], block=[32, 1, 1], stream=stream)")
            elif op == "decode_gqa_split":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[n_splits, h_q, 1], block=[32, 1, 1], stream=stream{pdl_arg})")
            elif op == "decode_gqa_merge":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[h_q, 1, 1], block=[32, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    w("")
