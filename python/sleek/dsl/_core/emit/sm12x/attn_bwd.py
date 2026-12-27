# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Workstation/GeForce Blackwell (``sm_120a`` / ``sm_121a``) 3-kernel warp-MMA attention backward (Layer 5).

Clean-room 8-warp (256-thread) ``m16n8k16`` KV-outer 5-MMA backward emitter with full
``AttentionVariant`` feature parity:
  - ``D=64``, ``D=128`` (``64x64``), and ``D=256`` (``32x32``), arbitrary ``T >= 1`` (no tile-multiple restriction),
  - GQA/MQA/MHA, causal, bidirectional, sliding ``window``, ``softcap``, ``alibi``, ``sink_logit``,
  - Symbolic ``score_mod`` + simplified joint-CSE ``diff_score()``, symbolic ``mask_mod``,
  - CSR ``BlockMask`` O(1) sparse tile skipping + deadlock-free ``q_sem_ranks``,
  - Unaligned ``doc_id``, zero-copy ``key_mask``, captured ``head_bias``,
  - Zero-copy broadcast ``score_bias`` + fused FP32 L2 ``red.global.add.f32`` ``dBias``,
  - Bit-deterministic ascending ``dq_sem`` ``dQ`` reduction by default (opt-in ``nondet_dq=True``),
  - Guaranteed ``0 B`` local-memory stack spills and ``sleek-ptx`` ``fence_lint`` PASS / control FAIL.

Pure Python standard library only (Layer 5; zero ``cutlass``, ``numpy``, or ``torch`` imports).
"""
from __future__ import annotations

import hashlib

from ..families import _mma_helpers as _mma
from ..softmax_helpers import emit_ptx_float_helpers
from ...base import EmitError, Where
from ...softmax_order import LOG2_E_F32
from .gemm import HEADER, _W

GEN = "sleek.dsl.sm12x_attn_bwd v3"
SM12X_BWD_Q_TILE = 64
SM12X_BWD_KV_TILE = 64
SM12X_BWD_D256_Q_TILE = 32
SM12X_BWD_D256_KV_TILE = 32
SM12X_BWD_VALID_HEAD_DIMS = frozenset({64, 128, 256})


def sm12x_bwd_tile_shape(head_dim: int) -> tuple[int, int]:
    """Return ``(q_tile, kv_tile)`` for SM12x backward: ``(32, 32)`` for ``D=256``, ``(64, 64)`` for ``D=64/128``."""
    d_val = int(head_dim)
    if d_val not in SM12X_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"sm12x attn_bwd supports head_dim in {{64, 128, 256}}, got {head_dim}",
            Where.here(),
            "use head_dim=64, 128, or 256",
        )
    if d_val == 256:
        return (SM12X_BWD_D256_Q_TILE, SM12X_BWD_D256_KV_TILE)
    return (SM12X_BWD_Q_TILE, SM12X_BWD_KV_TILE)


def _emit_bwd_sm12x_ptx_helpers(
    w: _W,
    *,
    nondet_dq: bool,
    emit_tanh: bool,
    emit_lg2: bool,
    emit_score_bias_grad: bool,
) -> None:
    """Emit inline-PTX math, L2-coherent semaphore/atomic helpers for SM12x backward."""
    emit_ptx_float_helpers(w, emit_tanh=emit_tanh)
    if not emit_lg2:
        # emit_ptx_float_helpers already defines _lg2_hw; nothing extra needed
        pass
    w("@cute.jit")
    w("def _ld_cg_f32(gmem_u64: Uint64) -> Float32:")
    with w.block():
        w("return cute.arch.inline_ptx('ld.global.cg.f32 {$w0}, [{$r0}];', write_only_types=[Float32], read_only_args=[gmem_u64])")
    w("")
    w("@cute.jit")
    w("def _st_cg_f32(gmem_u64: Uint64, val: Float32):")
    with w.block():
        w("cute.arch.inline_ptx('st.global.cg.f32 [{$r0}], {$r1};', write_only_types=[], read_only_args=[gmem_u64, val])")
    w("")
    w("@cute.jit")
    w("def _add_cg_v2_f32(gmem_u64: Uint64, v0: Float32, v1: Float32):")
    with w.block():
        w(
            "cute.arch.inline_ptx("
            "'{ .reg .f32 a0, a1; ld.global.cg.v2.f32 {a0, a1}, [{$r0}]; "
            "add.f32 a0, a0, {$r1}; add.f32 a1, a1, {$r2}; "
            "st.global.cg.v2.f32 [{$r0}], {a0, a1}; }', "
            "write_only_types=[], read_only_args=[gmem_u64, v0, v1])"
        )
    w("")
    if not nondet_dq:
        w("@cute.jit")
        w("def _sem_wait_eq(gmem_u64: Uint64, expected: Int32):")
        with w.block():
            w(
                "cute.arch.inline_ptx("
                "'{ .reg .s32 v; .reg .pred p; L_SM12_WAIT: ld.acquire.gpu.global.s32 v, [{$r0}]; "
                "setp.lt.s32 p, v, {$r1}; @p nanosleep.u32 32; @p bra L_SM12_WAIT; }', "
                "write_only_types=[], read_only_args=[gmem_u64, expected])"
            )
        w("")
        w("@cute.jit")
        w("def _sem_release(gmem_u64: Uint64, new_val: Int32):")
        with w.block():
            w(
                "cute.arch.inline_ptx("
                "'st.release.gpu.global.s32 [{$r0}], {$r1};', "
                "write_only_types=[], read_only_args=[gmem_u64, new_val])"
            )
        w("")
    if nondet_dq or emit_score_bias_grad:
        w("@cute.jit")
        w("def _red_add_f32(gmem_u64: Uint64, val: Float32):")
        with w.block():
            w(
                "cute.arch.inline_ptx("
                "'red.global.add.f32 [{$r0}], {$r1};', "
                "write_only_types=[], read_only_args=[gmem_u64, val])"
            )
        w("")


def emit_sm12x_attn_bwd_preprocess_module(
    *,
    head_dim: int,
    zero_sem: bool = True,
    from_thd: bool = False,
    qkv_dtype: str = "bfloat16",
    target: str = "sm_120a",
    name: str | None = None,
) -> str:
    """Emit SM12x backward preprocess kernel (``Br=64`` for ``D=64/128``, ``Br=32`` for ``D=256``, 256 threads, row-major ``dq_accum``, arbitrary ``T``).

    Computes ``delta[b, h, q] = rowsum(f32(do) * f32(o))`` and ``lse_log2[b, h, q]``,
    zeroes row-major FP32 ``dq_accum[b, h, q, 0:D]``, and zeroes ``dq_sem[b, h, qb]`` when ``zero_sem=True``.
    """
    if qkv_dtype not in ("bfloat16", "float16"):
        raise EmitError(
            "E-DTYPE",
            f"sm12x attn_bwd preprocess supports qkv_dtype in ('bfloat16', 'float16'), got {qkv_dtype!r}",
            Where.here(),
            "use qkv_dtype='bfloat16' or 'float16'",
        )
    qkv_ct = "Float16" if qkv_dtype == "float16" else "BFloat16"
    d_val = int(head_dim)
    q_tile, _ = sm12x_bwd_tile_shape(d_val)
    kname = name or f"sm12x_attn_bwd_pre_d{d_val}"
    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash="sm12x_pre_v1", nhash="sm12x_pre_v1").rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w(f"from cutlass import {qkv_ct}, Float32, Int32, Int64")
    w("")
    w(f"BD = {d_val}")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"ZERO_SEM = {bool(zero_sem)!r}")
    w("")

    params = [
        "do: cute.Tensor",
        "o: cute.Tensor",
        "lse: cute.Tensor",
        "delta: cute.Tensor",
        "lse_log2: cute.Tensor",
        "dq_accum: cute.Tensor",
    ]
    args = ["do", "o", "lse", "delta", "lse_log2", "dq_accum"]
    if zero_sem:
        params.append("dq_sem: cute.Tensor")
        args.append("dq_sem")
    params.extend(["batch_size: Int32", "t_len: Int32", "h_q: Int32", "h_kv: Int32"])
    args.extend(["batch_size", "t_len", "h_q", "h_kv"])

    vecs_per_row = d_val // 8            # 8 (D=64), 16 (D=128), 32 (D=256)
    rows_per_pass = 256 // vecs_per_row  # 32 (D=64), 16 (D=128), 8 (D=256)
    n_passes = q_tile // rows_per_pass   # 2 (D=64), 4 (D=128), 4 (D=256)
    vec_shift = vecs_per_row.bit_length() - 1
    v4_per_row = d_val // 4              # 16 (D=64), 32 (D=128), 64 (D=256)
    z_rows_per_pass = 256 // v4_per_row  # 16 (D=64), 8 (D=128), 4 (D=256)
    z_passes = q_tile // z_rows_per_pass # 4 (D=64), 8 (D=128), 8 (D=256)
    v4_shift = v4_per_row.bit_length() - 1

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({', '.join(params)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("qb, h_q_idx, batch = cute.arch.block_idx()")
            w(f"lane_v = tidx & Int32({vecs_per_row - 1})")
            w(f"row_in_p = tidx >> Int32({vec_shift})")
            w("do_base = do.iterator.toint()")
            w("o_base = o.iterator.toint()")
            w("do_s0 = Int64(do.stride[0])")
            w("do_s1 = Int64(do.stride[1])")
            w("do_s2 = Int64(do.stride[2])")
            if from_thd:
                w("o_s0 = Int64(o.stride[0])")
            else:
                w("o_s0 = Int64(o.stride[0])")
                w("o_s1 = Int64(o.stride[1])")
                w("o_s2 = Int64(o.stride[2])")
            w(f"r_do = cute.make_rmem_tensor((8,), {qkv_ct})")
            w(f"r_o = cute.make_rmem_tensor((8,), {qkv_ct})")
            w(f"for rp in cutlass.range_constexpr({n_passes}):")
            with w.block():
                w(f"rr = Int32(rp * {rows_per_pass}) + row_in_p")
                w(f"q_idx = qb * Int32({q_tile}) + rr")
                w("acc = Float32(0.0)")
                w("if q_idx < t_len:")
                with w.block():
                    w("do_off = Int64(batch) * do_s0 + Int64(h_q_idx) * do_s1 + Int64(q_idx) * do_s2 + Int64(lane_v * Int32(8))")
                    if from_thd:
                        w("o_off = Int64(q_idx) * o_s0 + Int64(h_q_idx * BD + lane_v * Int32(8))")
                    else:
                        w("o_off = Int64(batch) * o_s0 + Int64(h_q_idx) * o_s1 + Int64(q_idx) * o_s2 + Int64(lane_v * Int32(8))")
                    w(f"p_do = cute.make_ptr({qkv_ct}, do_base + do_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w(f"p_o = cute.make_ptr({qkv_ct}, o_base + o_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(cute.make_tensor(p_do, cute.make_layout((8,))), r_do)")
                    w("cute.autovec_copy(cute.make_tensor(p_o, cute.make_layout((8,))), r_o)")
                    w("for j in cutlass.range_constexpr(8):")
                    with w.block():
                        w("acc = acc + Float32(r_do[j]) * Float32(r_o[j])")
                shfl_off = vecs_per_row // 2
                while shfl_off >= 1:
                    w(f"acc = acc + cute.arch.shuffle_sync_bfly(acc, offset={shfl_off})")
                    shfl_off //= 2
                w("if lane_v == Int32(0) and q_idx < t_len:")
                with w.block():
                    w("delta[batch, h_q_idx, q_idx] = acc")
            w(f"if tidx < Int32({q_tile}):")
            with w.block():
                w(f"q_lse = qb * Int32({q_tile}) + tidx")
                w("if q_lse < t_len:")
                with w.block():
                    if from_thd:
                        w("lse_raw = lse[q_lse, h_q_idx]")
                    else:
                        w("lse_raw = lse[batch, h_q_idx, q_lse]")
                    w("lse_log2[batch, h_q_idx, q_lse] = (lse_raw * Float32(LOG2_E)) if (lse_raw > -Float32.inf) else Float32(0.0)")
            # Zero row-major dq_accum[batch, h_q_idx, qb*q_tile..qb*q_tile+q_tile-1, 0:D] (predicated for arbitrary T)
            w("z4 = cute.make_rmem_tensor((4,), Float32)")
            w("z4.fill(Float32(0.0))")
            w(f"z_col4 = tidx & Int32({v4_per_row - 1})")
            w(f"z_row_in_p = tidx >> Int32({v4_shift})")
            w("dq_base = dq_accum.iterator.toint()")
            w("dq_bh = Int64(batch) * Int64(dq_accum.stride[0]) + Int64(h_q_idx) * Int64(dq_accum.stride[1]) + Int64(z_col4 * Int32(4))")
            w("dq_s2 = Int64(dq_accum.stride[2])")
            w(f"for zp in cutlass.range_constexpr({z_passes}):")
            with w.block():
                w(f"q_z = qb * Int32({q_tile}) + Int32(zp * {z_rows_per_pass}) + z_row_in_p")
                w("if q_z < t_len:")
                with w.block():
                    w("e_dq = dq_bh + Int64(q_z) * dq_s2")
                    w("p_z = cute.make_ptr(Float32, dq_base + e_dq * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(z4, cute.make_tensor(p_z, cute.make_layout((4,))))")
            if zero_sem:
                w("if tidx == Int32(0):")
                with w.block():
                    w("dq_sem[batch, h_q_idx, qb] = Int32(0)")
        w("")
        w("@cute.jit")
        w(f"def host({', '.join(params)}, stream: cuda.CUstream):")
        with w.block():
            w(f"qb_end = (t_len + Int32({q_tile - 1})) // Int32({q_tile})")
            w("if qb_end > Int32(0) and batch_size > Int32(0) and h_q > Int32(0):")
            with w.block():
                w(f"kernel({', '.join(args)}).launch(grid=[qb_end, h_q, batch_size], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    return w.text()


def emit_sm12x_attn_bwd_dq_postprocess_module(
    *,
    head_dim: int,
    qkv_dtype: str = "bfloat16",
    target: str = "sm_120a",
    name: str | None = None,
) -> str:
    """Emit SM12x row-major ``dQ`` postprocess kernel: ``dq = qkv_dtype(dq_accum * sm_scale)`` (arbitrary ``T``)."""
    if qkv_dtype not in ("bfloat16", "float16"):
        raise EmitError(
            "E-DTYPE",
            f"sm12x attn_bwd postprocess supports qkv_dtype in ('bfloat16', 'float16'), got {qkv_dtype!r}",
            Where.here(),
            "use qkv_dtype='bfloat16' or 'float16'",
        )
    qkv_ct = "Float16" if qkv_dtype == "float16" else "BFloat16"
    d_val = int(head_dim)
    q_tile, _ = sm12x_bwd_tile_shape(d_val)
    kname = name or f"sm12x_attn_bwd_post_d{d_val}"
    v4_per_row = d_val // 4
    rows_per_pass = 256 // v4_per_row
    n_passes = q_tile // rows_per_pass
    v4_shift = v4_per_row.bit_length() - 1

    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash="sm12x_post_v1", nhash="sm12x_post_v1").rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w(f"from cutlass import {qkv_ct}, Float32, Int32, Int64")
    w("")
    w(f"BD = {d_val}")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w("def kernel(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("qb, h_q_idx, batch = cute.arch.block_idx()")
            w(f"col4 = tidx & Int32({v4_per_row - 1})")
            w(f"row_in_p = tidx >> Int32({v4_shift})")
            w("acc_base = dq_accum.iterator.toint()")
            w("out_base = dq.iterator.toint()")
            w("acc_bh = Int64(batch) * Int64(dq_accum.stride[0]) + Int64(h_q_idx) * Int64(dq_accum.stride[1]) + Int64(col4 * Int32(4))")
            w("acc_s2 = Int64(dq_accum.stride[2])")
            w("out_bh = Int64(batch) * Int64(dq.stride[0]) + Int64(h_q_idx) * Int64(dq.stride[1]) + Int64(col4 * Int32(4))")
            w("out_s2 = Int64(dq.stride[2])")
            w("r4 = cute.make_rmem_tensor((4,), Float32)")
            w(f"b4 = cute.make_rmem_tensor((4,), {qkv_ct})")
            w(f"for rp in cutlass.range_constexpr({n_passes}):")
            with w.block():
                w(f"q_idx = qb * Int32({q_tile}) + Int32(rp * {rows_per_pass}) + row_in_p")
                w("if q_idx < t_len:")
                with w.block():
                    w("p_in = cute.make_ptr(Float32, acc_base + (acc_bh + Int64(q_idx) * acc_s2) * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((4,))), r4)")
                    w("for j in cutlass.range_constexpr(4):")
                    with w.block():
                        w(f"b4[j] = {qkv_ct}(r4[j] * sm_scale)")
                    w(f"p_out = cute.make_ptr({qkv_ct}, out_base + (out_bh + Int64(q_idx) * out_s2) * Int64(2), cute.AddressSpace.gmem, assumed_align=8)")
                    w("cute.autovec_copy(b4, cute.make_tensor(p_out, cute.make_layout((4,))))")
        w("")
        w("@cute.jit")
        w("def host(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32, stream: cuda.CUstream):")
        with w.block():
            w(f"qb_end = (t_len + Int32({q_tile - 1})) // Int32({q_tile})")
            w("if qb_end > Int32(0) and batch_size > Int32(0) and h_q > Int32(0):")
            with w.block():
                w("kernel(dq_accum, dq, batch_size, t_len, h_q, sm_scale).launch(grid=[qb_end, h_q, batch_size], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    return w.text()


def emit_sm12x_attn_bwd_module(
    *,
    head_dim: int,
    nondet_dq: bool = False,
    causal: bool = True,
    window: int = 0,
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
    qkv_dtype: str = "bfloat16",
    target: str = "sm_120a",
    name: str | None = None,
) -> tuple[str, None, dict[str, object]]:
    """Emit the clean-room SM12x 8-warp (256-thread) 5-MMA KV-outer attention backward module.

    Returns ``(module_source, None, plan_dict)``.
    """
    if qkv_dtype not in ("bfloat16", "float16"):
        raise EmitError(
            "E-DTYPE",
            f"sm12x attn_bwd supports qkv_dtype in ('bfloat16', 'float16'), got {qkv_dtype!r}",
            Where.here(),
            "use qkv_dtype='bfloat16' or 'float16'",
        )
    is_f16 = qkv_dtype == "float16"
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    qkv_alias = "F16" if is_f16 else "BF16"
    d_val = int(head_dim)
    q_tile, kv_tile = sm12x_bwd_tile_shape(d_val)
    tile_shift = q_tile.bit_length() - 1
    atom_layout = (2, 4, 1) if d_val == 256 else (4, 2, 1)
    perm_mnk = (32, 32, 16) if d_val == 256 else (64, 32, 16)
    if score_bias_grad and not score_bias:
        raise EmitError(
            "E-ATTN-VARIANT",
            "sm12x attn_bwd: score_bias_grad=True requires score_bias=True",
            Where.here(),
            "pass score_bias=True alongside score_bias_grad=True",
        )
    win_val = int(window or 0)
    sc_val = float(softcap or 0.0)
    alibi_sc = float(alibi_scale or 1.0)
    if score_mod is not None:
        from ...score_mod import Const as _SmConst, emit_cute_expr, emit_cute_expr_pair, simplify_score_expr, trace_score_mod, uses_ops, uses_vars

        sm_expr, _ = simplify_score_expr(trace_score_mod(score_mod))
        sm_diff, _ = simplify_score_expr(sm_expr.diff_score())
        sm_diff_is_one = isinstance(sm_diff, _SmConst) and sm_diff.val == 1.0
        sm_vars = uses_vars(sm_expr) | uses_vars(sm_diff)
        sm_ops = uses_ops(sm_expr) | uses_ops(sm_diff)
    else:
        sm_expr = None
        sm_diff = None
        sm_diff_is_one = True
        sm_vars = frozenset()
        sm_ops = frozenset()

    if mask_mod is not None:
        from ...score_mod import emit_cute_cond, trace_mask_mod, uses_ops as _mm_ops, uses_vars as _mm_vars

        mm_cond = trace_mask_mod(mask_mod)
        sm_vars = sm_vars | _mm_vars(mm_cond)
        sm_ops = sm_ops | _mm_ops(mm_cond)
    else:
        mm_cond = None

    kname = name or f"sm12x_attn_bwd_d{d_val}"
    plan_info: dict[str, object] = {
        "family": "sm12x_attn_bwd",
        "target": str(target),
        "head_dim": d_val,
        "q_block_size": q_tile,
        "kv_block_size": kv_tile,
        "threads": 256,
        "warps": 8,
        "atom_layout": atom_layout,
        "nondet_dq": bool(nondet_dq),
        "causal": bool(causal),
        "window": win_val,
        "softcap": sc_val,
        "alibi": bool(alibi),
        "alibi_scale": alibi_sc,
        "score_mod": sm_expr.to_canonical_json() if sm_expr is not None else "",
        "block_mask": bool(block_mask),
        "mask_mod": mm_cond.to_canonical_json() if mm_cond is not None else "",
        "doc_mask": bool(doc_mask),
        "key_mask": bool(key_mask),
        "head_bias": bool(head_bias),
        "score_bias": bool(score_bias),
        "score_bias_grad": bool(score_bias_grad),
    }
    if is_f16:
        plan_info["qkv_dtype"] = qkv_dtype
    phash = hashlib.sha256(repr(sorted(plan_info.items())).encode("utf-8")).hexdigest()[:16]

    # Exact same flat C-ABI parameter order as SM10x attn_bwd main_bwd!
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
    call_args = ["q", "k", "v", "do", "lse_log2", "delta", "dq_accum", "dk", "dv"]
    if not nondet_dq:
        host_params.append("dq_sem: cute.Tensor")
        call_args.append("dq_sem")
    if block_mask:
        host_params.append("q_num_blocks: cute.Tensor")
        host_params.append("q_indices: cute.Tensor")
        call_args.extend(["q_num_blocks", "q_indices"])
        if not nondet_dq:
            host_params.append("q_sem_ranks: cute.Tensor")
            call_args.append("q_sem_ranks")
    if doc_mask:
        host_params.append("doc_id: cute.Tensor")
        call_args.append("doc_id")
    if key_mask:
        host_params.append("key_mask: cute.Tensor")
        call_args.append("key_mask")
    if head_bias:
        host_params.append("head_bias: cute.Tensor")
        call_args.append("head_bias")
    if score_bias:
        host_params.append("score_bias: cute.Tensor")
        call_args.append("score_bias")
    if score_bias_grad:
        host_params.append("d_score_bias: cute.Tensor")
        call_args.append("d_score_bias")
    host_params.extend([
        "batch_size: Int32",
        "t_len: Int32",
        "h_q: Int32",
        "h_kv: Int32",
        "sm_scale: Float32",
    ])
    call_args.extend(["batch_size", "t_len", "h_q", "h_kv", "sm_scale"])
    if block_mask:
        host_params.extend(["bm_b_stride: Int32", "bm_h_stride: Int32", "n_kv_blocks: Int32"])
        call_args.extend(["bm_b_stride", "bm_h_stride", "n_kv_blocks"])
    if score_bias:
        host_params.extend(["sb_b_div: Int32", "sb_b_stride: Int32", "sb_h_stride: Int32", "sb_q_stride: Int32"])
        call_args.extend(["sb_b_div", "sb_b_stride", "sb_h_stride", "sb_q_stride"])

    host_params_str = ", ".join(host_params)
    call_args_str = ", ".join(call_args)

    # cp.async 128-bit (8 BF16) loader geometry for 256 threads loading a (kv_tile, D) tile
    vecs_per_row = d_val // 8            # 8 (D=64), 16 (D=128), 32 (D=256)
    rows_per_pass = 256 // vecs_per_row  # 32 (D=64), 16 (D=128), 8 (D=256)
    load_passes = kv_tile // rows_per_pass  # 2 (D=64), 4 (D=128), 4 (D=256)
    vec_shift = vecs_per_row.bit_length() - 1

    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash=phash, nhash=phash).rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w(f"from cutlass import {qkv_ct}, Float32, Int32, Int64, Uint8, Uint64")
    w("from cutlass.cute.nvgpu import cpasync, warp")
    w("")
    w(f"BD = {d_val}")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w("")

    _emit_bwd_sm12x_ptx_helpers(
        w,
        nondet_dq=nondet_dq,
        emit_tanh=(sc_val > 0.0 or ("tanh" in sm_ops)),
        emit_lg2=("log2" in sm_ops),
        emit_score_bias_grad=score_bias_grad,
    )
    _mma.emit_smem_swizzle_layout(w, fn_name="_shared_layout", dynamic_width=(d_val == 256))
    _mma.emit_acc_rowcol_view(w, fn_name="_mn_view")
    _mma.emit_smem_transpose_view(w, fn_name="_transposed")

    # 128-bit cp.async G2S loader for a 4-D [B, H, T, D] BF16 tile -> (kv_tile, D) swizzled SMEM
    w("@cute.jit")
    w("def _load_tile_4d_g2s(src: cute.Tensor, dst: cute.Tensor, b: Int32, h: Int32, tile_idx: Int32, t_len: Int32, atom: cute.CopyAtom):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        if is_f16:
            w("src_t = cute.make_tensor(cute.recast_ptr(src.iterator, dtype=Float16), src.layout)")
        w(f"c_idx = tid & Int32({vecs_per_row - 1})")
        w(f"r_off = tid >> Int32({vec_shift})")
        w(f"for p in cutlass.range_constexpr({load_passes}):")
        with w.block():
            w(f"rr = Int32(p * {rows_per_pass}) + r_off")
            w(f"row_g = tile_idx * Int32({kv_tile}) + rr")
            w("dst_s = cute.local_tile(dst[rr, None], (8,), (c_idx,))")
            w("if row_g < t_len:")
            with w.block():
                src_v = "src_t" if is_f16 else "src"
                w(f"src_s = cute.local_tile({src_v}[b, h, row_g, None], (8,), (c_idx,))")
                w("cute.copy(atom, src_s, dst_s)")
            w("else:")
            with w.block():
                w(f"dst_s.fill({qkv_ct}(0.0))")
    w("")

    # Streaming SMEM x SMEM warp-MMA helper (allocates 1 K-slice of A and 1 K-slice of B -> 0 B stack!)
    w("@cute.jit")
    w("def _mma_ss(a: cute.Tensor, b: cute.Tensor, acc: cute.Tensor, tiled_mma: cute.TiledMma, a_trans: cutlass.Constexpr = False, b_trans: cutlass.Constexpr = False, b_nmat: cutlass.Constexpr = 4):")
    with w.block():
        w("tid, _, _ = cute.arch.thread_idx()")
        w("th = tiled_mma.get_slice(tid)")
        w(f"ca = cute.make_tiled_copy_A(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=a_trans, num_matrices=4), {qkv_ct}), tiled_mma)")
        w(f"cb = cute.make_tiled_copy_B(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=b_trans, num_matrices=b_nmat), {qkv_ct}), tiled_mma)")
        w("ta = ca.get_slice(tid)")
        w("tb = cb.get_slice(tid)")
        w("sa = ta.partition_S(a)")
        w("sb = tb.partition_S(b)")
        w("steps = cute.size(sa.shape[2])")
        w("a_k0 = cute.local_tile(a, (cute.size(a, mode=[0]), 16), (0, 0))")
        w("b_k0 = cute.local_tile(b, (cute.size(b, mode=[0]), 16), (0, 0))")
        w("ra0 = th.make_fragment_A(th.partition_A(a_k0))")
        w("rb0 = th.make_fragment_B(th.partition_B(b_k0))")
        w("rav0 = ta.retile(ra0)")
        w("rbv0 = tb.retile(rb0)")
        w("for ki in cutlass.range(steps, unroll=1):")
        with w.block():
            w("cute.copy(ca, sa[None, None, ki], rav0[None, None, 0])")
            w("cute.copy(cb, sb[None, None, ki], rbv0[None, None, 0])")
            w("cute.gemm(tiled_mma, acc, ra0[None, None, 0], rb0[None, None, 0], acc)")
    w("")

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({host_params_str}, mma32: cute.TiledMma):")
        with w.block():
            w("F32 = Float32")
            w(f"{qkv_alias} = {qkv_ct}")
            w("I32 = Int32")
            w("I64 = Int64")
            w("U64 = Uint64")
            if key_mask:
                w("U8 = Uint8")
            w("tid, _, _ = cute.arch.thread_idx()")
            w("h_blk, b_idx, kb = cute.arch.block_idx()")
            w("dk_h = cute.size(dk, mode=[1])")
            w("gqa_ratio = h_q // h_kv")
            w("is_hq_split = dk_h == h_q and h_q > h_kv")
            w("h_kv_idx = (h_blk // gqa_ratio) if is_hq_split else h_blk")
            w(f"atom_g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), {qkv_alias}, num_bits_per_copy=128)")
            w("allocator = cutlass.utils.SmemAllocator()")
            w(f"sK = allocator.allocate_tensor({qkv_alias}, _shared_layout({kv_tile}, {d_val}), byte_alignment=128)")
            w(f"sV = allocator.allocate_tensor({qkv_alias}, _shared_layout({kv_tile}, {d_val}), byte_alignment=128)")
            w(f"sQ = allocator.allocate_tensor({qkv_alias}, _shared_layout({q_tile}, {d_val}), byte_alignment=128)")
            w(f"sdO = allocator.allocate_tensor({qkv_alias}, _shared_layout({q_tile}, {d_val}), byte_alignment=128)")
            w(f"sW = allocator.allocate_tensor({qkv_alias}, _shared_layout({q_tile}, {kv_tile}), byte_alignment=128)")
            needs_spf = (sc_val > 0.0) or (not sm_diff_is_one)
            if needs_spf:
                w(f"sPf = allocator.allocate_tensor(F32, cute.make_layout(({q_tile}, {kv_tile}), stride=({kv_tile}, 1)), byte_alignment=128)")
            w(f"sLSE = allocator.allocate_tensor(F32, cute.make_layout(({q_tile},)), byte_alignment=16)")
            w(f"sDel = allocator.allocate_tensor(F32, cute.make_layout(({q_tile},)), byte_alignment=16)")
            if doc_mask:
                w(f"sDocK = allocator.allocate_tensor(I32, cute.make_layout(({kv_tile},)), byte_alignment=16)")
                w(f"sDocQ = allocator.allocate_tensor(I32, cute.make_layout(({q_tile},)), byte_alignment=16)")
            if key_mask:
                w(f"sKeyM = allocator.allocate_tensor(U8, cute.make_layout(({kv_tile},)), byte_alignment=16)")

            w("th = mma32.get_slice(tid)")
            w(f"s_shape = th.partition_shape_C(({q_tile}, {kv_tile}))")
            if d_val == kv_tile:
                w("d_shape = s_shape")
                w(f"s_coord = _mn_view(th.partition_C(cute.make_identity_tensor(({q_tile}, {kv_tile}))))")
                w("d_coord = s_coord")
            else:
                w(f"d_shape = th.partition_shape_C(({kv_tile}, {d_val}))")
                w(f"s_coord = _mn_view(th.partition_C(cute.make_identity_tensor(({q_tile}, {kv_tile}))))")
                w(f"d_coord = _mn_view(th.partition_C(cute.make_identity_tensor(({kv_tile}, {d_val}))))")
            w("row_count = cute.size(s_coord.shape[0])")
            w("col_count = cute.size(s_coord.shape[1])")
            w("d_row_count = cute.size(d_coord.shape[0])")
            w("d_col_count = cute.size(d_coord.shape[1])")
            w("acc_dk = cute.make_rmem_tensor(d_shape, F32)")
            w("acc_dv = cute.make_rmem_tensor(d_shape, F32)")
            w("acc_dk.fill(F32(0.0))")
            w("acc_dv.fill(F32(0.0))")

            # Load resident K and V tiles into SMEM once for this (b_idx, h_kv_idx, kb) CTA
            w("_load_tile_4d_g2s(k, sK, b_idx, h_kv_idx, kb, t_len, atom_g2s)")
            w("_load_tile_4d_g2s(v, sV, b_idx, h_kv_idx, kb, t_len, atom_g2s)")
            w("cute.arch.cp_async_commit_group()")
            if doc_mask:
                w(f"if tid < I32({kv_tile}):")
                with w.block():
                    w(f"kj_d = kb * I32({kv_tile}) + tid")
                    w("sDocK[tid] = doc_id[b_idx, kj_d] if kj_d < t_len else I32(-1)")
            if key_mask:
                w(f"if tid < I32({kv_tile}):")
                with w.block():
                    w(f"kj_m = kb * I32({kv_tile}) + tid")
                    w("sKeyM[tid] = key_mask[b_idx, kj_m] if kj_m < t_len else U8(0)")
            w("cute.arch.cp_async_wait_group(0)")
            w("cute.arch.barrier()")

            w("h_cur = h_blk if is_hq_split else (h_kv_idx * gqa_ratio)")
            w("h_cur_end = (h_blk + I32(1)) if is_hq_split else (h_cur + gqa_ratio)")
            if score_bias:
                w("sb_b = b_idx // sb_b_div")
                w("sb_b_off = I64(sb_b) * I64(sb_b_stride)")
                if score_bias_grad:
                    w("dsb_base = d_score_bias.iterator.toint()")
            if block_mask:
                w("bm_row = (b_idx * bm_b_stride + h_kv_idx * bm_h_stride) * n_kv_blocks + kb")
                w("n_q_steps = q_num_blocks[bm_row]")
            else:
                w(f"n_q_tiles = (t_len + I32({q_tile - 1})) // I32({q_tile})")
                if win_val > 0:
                    w(f"qb_limit = cutlass.min(n_q_tiles, (kb * I32({kv_tile}) + I32({win_val + q_tile - 2})) // I32({q_tile}) + I32(1))")
                else:
                    w("qb_limit = n_q_tiles")

            # Loop over GQA query heads sharing this KV head
            w("while h_cur < h_cur_end:")
            with w.block():
                if alibi:
                    w(f"alibi_neg_slope = _mul_rn(F32({-alibi_sc!r}), _ex2_hw(_div_rn(_mul_rn(F32(-8.0), F32(h_cur + I32(1))), F32(h_q))))")
                if head_bias:
                    w("hb_val = head_bias[h_cur]")
                if score_bias:
                    w("sb_bh_off = sb_b_off + I64(h_cur) * I64(sb_h_stride)")

                if block_mask:
                    w("q_step = I32(0)")
                    w("while q_step < n_q_steps:")
                else:
                    w("qb = kb" if causal else "qb = I32(0)")
                    w("while qb < qb_limit:")
                with w.block():
                    if block_mask:
                        w("qb_raw = q_indices[bm_row, q_step]")
                        w("qb = qb_raw & I32(0x7FFFFFFF)")
                        if not nondet_dq:
                            w("exp_rank = q_sem_ranks[bm_row, q_step]")
                    else:
                        if not nondet_dq:
                            if win_val > 0:
                                w(f"first_kb_num = qb * I32({q_tile}) - I32({win_val - 1})")
                                w(f"first_kb = (first_kb_num >> I32({tile_shift})) if first_kb_num > I32(0) else I32(0)")
                                w("exp_rank = kb - first_kb")
                            else:
                                w("exp_rank = kb")

                    # Refill sQ, sdO via cp.async + load sLSE, sDel (+ sDocQ)
                    w("_load_tile_4d_g2s(q, sQ, b_idx, h_cur, qb, t_len, atom_g2s)")
                    w("_load_tile_4d_g2s(do, sdO, b_idx, h_cur, qb, t_len, atom_g2s)")
                    w("cute.arch.cp_async_commit_group()")
                    w(f"if tid < I32({q_tile}):")
                    with w.block():
                        w(f"qi_s = qb * I32({q_tile}) + tid")
                        w("if qi_s < t_len:")
                        with w.block():
                            w("sLSE[tid] = lse_log2[b_idx, h_cur, qi_s]")
                            w("sDel[tid] = delta[b_idx, h_cur, qi_s]")
                            if doc_mask:
                                w("sDocQ[tid] = doc_id[b_idx, qi_s]")
                        w("else:")
                        with w.block():
                            w("sLSE[tid] = F32(0.0)")
                            w("sDel[tid] = F32(0.0)")
                            if doc_mask:
                                w("sDocQ[tid] = I32(-2)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.cp_async_wait_group(0)")
                        w("cute.arch.barrier()")

                    # MMA 1: S = Q @ K^T  (q_tile x kv_tile)
                    b_nmat_s = 2 if d_val == 256 else 4
                    w("acc_s = cute.make_rmem_tensor(s_shape, F32)")
                    w("acc_s.fill(F32(0.0))")
                    w(f"_mma_ss(sQ, sK, acc_s, mma32, False, False, {b_nmat_s})")
                    w("s_mat = _mn_view(acc_s)")

                    # Phase A (register-local): softmax P & d(f)/d(score); stage BF16(P) -> sW and F32(P*df) -> sPf
                    # acc_s is completely dead after this loop, freeing regs before dP = dO @ V^T!
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("qr_loc = s_coord[r, 0][0]")
                        w(f"qi = qb * I32({q_tile}) + qr_loc")
                        w("lse_r = sLSE[qr_loc]")
                        if doc_mask:
                            w("dq_r = sDocQ[qr_loc]")
                        if score_bias:
                            w("sb_row_off = sb_bh_off + I64(qi) * I64(sb_q_stride)")
                        w("for c in cutlass.range_constexpr(col_count):")
                        with w.block():
                            w("kc_loc = s_coord[r, c][1]")
                            w(f"kj = kb * I32({kv_tile}) + kc_loc")
                            if mm_cond is not None:
                                w("q_pos_mm_f = F32(qi)")
                                w("k_pos_mm_f = F32(kj)")
                                mm_lines, mm_res = emit_cute_cond(
                                    mm_cond,
                                    {
                                        "score": "s_mat[r, c]",
                                        "q_pos": "q_pos_mm_f",
                                        "k_pos": "k_pos_mm_f",
                                        "head": "F32(h_cur)",
                                        "h_q": "F32(h_q)",
                                        "head_bias": "hb_val" if head_bias else "F32(0.0)",
                                        "batch": "F32(b_idx)",
                                    },
                                    float_type="F32",
                                    prefix="_bmm",
                                    lg2_fn="_lg2_hw",
                                )
                                for ln in mm_lines:
                                    w(ln)
                                w(f"ok_e = (qi < t_len) & (kj < t_len) & ({mm_res})")
                            elif causal:
                                if win_val > 0:
                                    w(f"ok_e = (qi < t_len) & (kj < t_len) & (kj <= qi) & (kj >= qi - I32({win_val - 1}))")
                                else:
                                    w("ok_e = (qi < t_len) & (kj < t_len) & (kj <= qi)")
                            else:
                                if win_val > 0:
                                    w(f"ok_e = (qi < t_len) & (kj < t_len) & (kj >= qi - I32({win_val - 1}))")
                                else:
                                    w("ok_e = (qi < t_len) & (kj < t_len)")
                            if doc_mask:
                                w("ok_e = ok_e & (dq_r == sDocK[kc_loc])")
                            if key_mask:
                                w("ok_e = ok_e & (sKeyM[kc_loc] != U8(0))")

                            w("s_v = cutlass.select_(ok_e, s_mat[r, c] * sm_scale, F32(0.0))")
                            if score_bias:
                                w("sb_idx = sb_row_off + I64(kj)")
                                w("if ok_e:")
                                with w.block():
                                    w("s_v = s_v + score_bias[sb_idx]")
                            has_df = False
                            if sc_val > 0.0:
                                w(f"t_cap = _tanh_approx(s_v * F32({(1.0 / sc_val)!r}))")
                                w(f"s_v = F32({sc_val!r}) * t_cap")
                                w("df_v = F32(1.0) - (t_cap * t_cap)")
                                has_df = True
                            if alibi:
                                w("d_a = qi - kj")
                                if not causal:
                                    w("d_a = cutlass.select_(d_a < I32(0), -d_a, d_a)")
                                w("s_v = s_v + alibi_neg_slope * F32(d_a)")
                            if sm_expr is not None:
                                w("s_sm_in = s_v")
                                vmap = {
                                    "score": "s_sm_in",
                                    "q_pos": "F32(qi)",
                                    "k_pos": "F32(kj)",
                                    "head": "F32(h_cur)",
                                    "h_q": "F32(h_q)",
                                    "head_bias": "hb_val" if head_bias else "F32(0.0)",
                                    "batch": "F32(b_idx)",
                                }
                                if not sm_diff_is_one:
                                    sm_lines, sm_res, df_res, _ = emit_cute_expr_pair(
                                        sm_expr, sm_diff, vmap, float_type="F32", prefix="_bsm", lg2_fn="_lg2_hw"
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
                                        sm_expr, vmap, float_type="F32", prefix="_bsm", lg2_fn="_lg2_hw"
                                    )
                                    for ln in sm_lines:
                                        w(ln)
                                    w(f"s_v = {sm_res}")

                            w("p_val = cutlass.select_(ok_e, _ex2_hw(s_v * F32(LOG2_E) - lse_r), F32(0.0))")
                            w(f"sW[qr_loc, kc_loc] = {qkv_alias}(p_val)")
                            if needs_spf:
                                if has_df:
                                    w("sPf[qr_loc, kc_loc] = cutlass.select_(ok_e, p_val * df_v, F32(0.0))")
                                else:
                                    w("sPf[qr_loc, kc_loc] = p_val")

                    # MMA 3: dV += P^T @ dO (using sW == P)
                    w("cute.arch.barrier()")
                    w("_mma_ss(_transposed(sW), _transposed(sdO), acc_dv, mma32, True, True)")

                    # MMA 2: dP = dO @ V^T (q_tile x kv_tile; reads sdO & sV only, overlaps with MMA 3!)
                    w("acc_dp = cute.make_rmem_tensor(s_shape, F32)")
                    w("acc_dp.fill(F32(0.0))")
                    w(f"_mma_ss(sdO, sV, acc_dp, mma32, False, False, {b_nmat_s})")
                    w("dp_mat = _mn_view(acc_dp)")
                    w("cute.arch.barrier()")

                    # Phase B: dS = P * df * (dP - delta) -> stage BF16(dS) -> sW (+ optional fused FP32 dBias)
                    w("for r in cutlass.range_constexpr(row_count):")
                    with w.block():
                        w("qr_loc = s_coord[r, 0][0]")
                        w("del_r = sDel[qr_loc]")
                        if score_bias_grad:
                            w(f"qi_sb = qb * I32({q_tile}) + qr_loc")
                            w("sb_row_off_b = sb_bh_off + I64(qi_sb) * I64(sb_q_stride)")
                        w("for c in cutlass.range_constexpr(col_count):")
                        with w.block():
                            w("kc_loc = s_coord[r, c][1]")
                            if needs_spf:
                                w("pf_v = sPf[qr_loc, kc_loc]")
                            else:
                                w("pf_v = F32(sW[qr_loc, kc_loc])")
                            w("ds_val = pf_v * (dp_mat[r, c] - del_r)")
                            if score_bias_grad:
                                w(f"kj_sb = kb * I32({kv_tile}) + kc_loc")
                                w("if qi_sb < t_len and kj_sb < t_len and ds_val != F32(0.0):")
                                with w.block():
                                    w("_red_add_f32(U64(dsb_base + (sb_row_off_b + I64(kj_sb)) * I64(4)), ds_val)")
                            w(f"sW[qr_loc, kc_loc] = {qkv_alias}(ds_val)")
                    w("cute.arch.barrier()")
                    w("_mma_ss(_transposed(sW), _transposed(sQ), acc_dk, mma32, True, True)")
                    w("acc_dq = cute.make_rmem_tensor(d_shape, F32)")
                    w("acc_dq.fill(F32(0.0))")
                    w("_mma_ss(sW, _transposed(sK), acc_dq, mma32, False, True)")

                    # Accumulate dQ_tile into FP32 dq_accum (row-factored _mn_view; compute base ptrs locally so dead during MMAs 1-4)
                    w("dq_mat = _mn_view(acc_dq)")
                    w("dq_acc_base = dq_accum.iterator.toint()")
                    w("dq_s2 = I64(dq_accum.stride[2])")
                    w("dq_bh_off = I64(b_idx) * I64(dq_accum.stride[0]) + I64(h_cur) * I64(dq_accum.stride[1])")
                    if not nondet_dq:
                        w("sem_ptr = U64(dq_sem.iterator.toint() + (I64(b_idx) * I64(dq_sem.stride[0]) + I64(h_cur) * I64(dq_sem.stride[1]) + I64(qb)) * I64(4))")
                        w("if tid == I32(0):")
                        with w.block():
                            w("_sem_wait_eq(sem_ptr, exp_rank)")
                        w("cute.arch.barrier()")
                        w("for dr in cutlass.range_constexpr(d_row_count):")
                        with w.block():
                            w(f"qi_g = qb * I32({q_tile}) + d_coord[dr, 0][0]")
                            w("if qi_g < t_len:")
                            with w.block():
                                w("dq_row_b = dq_acc_base + (dq_bh_off + I64(qi_g) * dq_s2) * I64(4)")
                                w("for dc in cutlass.range_constexpr(0, d_col_count, 2):")
                                with w.block():
                                    w("dq_ptr = U64(dq_row_b + I64(d_coord[dr, dc][1]) * I64(4))")
                                    w("_add_cg_v2_f32(dq_ptr, dq_mat[dr, dc], dq_mat[dr, dc + 1])")
                        w("cute.arch.barrier()")
                        w("if tid == I32(0):")
                        with w.block():
                            w("_sem_release(sem_ptr, exp_rank + I32(1))")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.barrier()")
                    else:
                        w("for dr in cutlass.range_constexpr(d_row_count):")
                        with w.block():
                            w(f"qi_g = qb * I32({q_tile}) + d_coord[dr, 0][0]")
                            w("if qi_g < t_len:")
                            with w.block():
                                w("dq_row_b = dq_acc_base + (dq_bh_off + I64(qi_g) * dq_s2) * I64(4)")
                                w("for dc in cutlass.range_constexpr(d_col_count):")
                                with w.block():
                                    w("_red_add_f32(U64(dq_row_b + I64(d_coord[dr, dc][1]) * I64(4)), dq_mat[dr, dc])")
                        w("if cutlass.const_expr(not allow_racy):")
                        with w.block():
                            w("cute.arch.barrier()")

                    if block_mask:
                        w("q_step = q_step + I32(1)")
                    else:
                        w("qb = qb + I32(1)")
                w("h_cur = h_cur + I32(1)")

            # Epilogue: write dK (* sm_scale) and dV to global BF16/FP16 (row-factored)
            w("dk_mat = _mn_view(acc_dk)")
            w("dv_mat = _mn_view(acc_dv)")
            if is_f16:
                w("dk_out = cute.make_tensor(cute.recast_ptr(dk.iterator, dtype=F16), dk.layout)")
                w("dv_out = cute.make_tensor(cute.recast_ptr(dv.iterator, dtype=F16), dv.layout)")
            dk_s = "dk_out" if is_f16 else "dk"
            dv_s = "dv_out" if is_f16 else "dv"
            w("for dr in cutlass.range_constexpr(d_row_count):")
            with w.block():
                w(f"kj_g = kb * I32({kv_tile}) + d_coord[dr, 0][0]")
                w("if kj_g < t_len:")
                with w.block():
                    w("for dc in cutlass.range_constexpr(d_col_count):")
                    with w.block():
                        w("dd_e = d_coord[dr, dc][1]")
                        w(f"{dk_s}[b_idx, h_blk, kj_g, dd_e] = {qkv_alias}(dk_mat[dr, dc] * sm_scale)")
                        w(f"{dv_s}[b_idx, h_blk, kj_g, dd_e] = {qkv_alias}(dv_mat[dr, dc])")
        w("")
        w("@cute.jit")
        w(f"def host({host_params_str}, stream: cuda.CUstream):")
        with w.block():
            w("mma32 = cute.make_tiled_mma(")
            w(f"    warp.MmaF16BF16Op({qkv_ct}, Float32, (16, 8, 16)),")
            w(f"    {atom_layout!r},")
            w(f"    permutation_mnk={perm_mnk!r},")
            w(")")
            w(f"n_kv = (t_len + Int32({kv_tile - 1})) // Int32({kv_tile})")
            w("h_grid = cute.size(dk, mode=[1])")
            w("if n_kv > Int32(0) and h_grid > Int32(0) and batch_size > Int32(0):")
            with w.block():
                w(f"kernel({call_args_str}, mma32).launch(grid=[h_grid, batch_size, n_kv], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    return w.text(), None, plan_info


__all__ = [
    "SM12X_BWD_Q_TILE",
    "SM12X_BWD_KV_TILE",
    "SM12X_BWD_D256_Q_TILE",
    "SM12X_BWD_D256_KV_TILE",
    "SM12X_BWD_VALID_HEAD_DIMS",
    "sm12x_bwd_tile_shape",
    "emit_sm12x_attn_bwd_preprocess_module",
    "emit_sm12x_attn_bwd_dq_postprocess_module",
    "emit_sm12x_attn_bwd_module",
]
