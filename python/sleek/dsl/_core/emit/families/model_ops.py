# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""``model_ops`` family: shape-parametric BF16 transformer inference/decode primitives for ``sleek.models``.

Covers: ``embed_gather``, ``rms_norm``, ``rope_kv_write``, ``swiglu``, ``residual_add``, ``bf16_gemv``,
and ``argmax_step``. Pure Python (no ``cutlass`` / ``numpy`` / ``torch`` imports)."""

from __future__ import annotations

from .common import _args, _params, _slot_map
from .registry import FamilySpec, register
from ...lfam.model_ops import MODEL_OPS_DECL

def _example_ext_model_ops(prog, plan):
    return '{"R": rows, "C": cols, "R1": 1, "P1": 1, "V": 256, "N": 128, "N2": 256, "K": 128, "HQD": 576, "HKVD": 192, "MS": 128, "HD": 64, "MO": 64}'
def emit_model_ops(w, prog, plan, tensors, scalars):
    op = plan["model.op"]
    use_pdl = bool(plan.get("model.pdl", False))
    pdl_arg = ", use_pdl=True" if use_pdl else ""
    _sm = _slot_map(prog, plan)
    def _s(canon: str) -> str:
        return _sm.get(canon, canon)
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bx, by, _ = cute.arch.block_idx()")
            if op == "embed_gather":
                tok_n, tbl_n, out_n = _s("tokens"), _s("table"), _s("out")
                w("row, col = bx, by * I32(256) + tidx")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if row < t_len and col < cols:")
                with w.block():
                    w(f"tok = {tok_n}[row]")
                    w(f"{out_n}[row, col] = {tbl_n}[tok, col]")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op == "rms_norm":
                x_n, wt_n, out_n, eps_n = _s("x"), _s("weight"), _s("out"), _s("eps")
                w("row = bx")
                w("smem = cutlass.utils.SmemAllocator()")
                w("s_red = smem.allocate_tensor(F32, cute.make_layout(8), 16)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if row < t_len:")
                with w.block():
                    w("acc = F32(0.0)")
                    w("c = tidx")
                    w("while c < cols:")
                    with w.block():
                        w(f"v = F32({x_n}[row, c])")
                        w("acc = acc + v * v")
                        w("c = c + I32(256)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=16)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=8)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=4)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=2)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1)")
                    w("warp = tidx // I32(32)")
                    w("lane = tidx % I32(32)")
                    w("if lane == I32(0):")
                    with w.block():
                        w("s_red[warp] = acc")
                w("cute.arch.barrier()")
                w("if row < t_len:")
                with w.block():
                    w("tot = F32(0.0)")
                    w("for wi in cutlass.range_constexpr(8):")
                    with w.block():
                        w("tot = tot + s_red[wi]")
                    w(f"rstd = cute.math.rsqrt(tot / F32(cols) + {eps_n})")
                    w("c = tidx")
                    w("while c < cols:")
                    with w.block():
                        w(f"v = F32({x_n}[row, c]) * rstd")
                        w(f"{out_n}[row, c] = BF16(v * F32({wt_n}[c]))")
                        w("c = c + I32(256)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op == "rope_kv_write":
                w("row = bx")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if row < t_len:")
                with w.block():
                    w("pos = pos_dev[I32(0)] + row")
                    w("half = head_dim // I32(2)")
                    w("q_pairs, kv_pairs = h_q * half, h_kv * half")
                    w("idx = tidx")
                    w("while idx < q_pairs:")
                    with w.block():
                        w("h, p = idx // half, idx % half")
                        w("c_v, s_v = cos_sin[pos, p], cos_sin[pos, half + p]")
                        w("i0 = h * head_dim + (p if interleaved == I32(0) else p * I32(2))")
                        w("i1 = i0 + (half if interleaved == I32(0) else I32(1))")
                        w("x0, x1 = F32(q_in[row, i0]), F32(q_in[row, i1])")
                        w("q_out[row, i0] = BF16(x0 * c_v - x1 * s_v)")
                        w("q_out[row, i1] = BF16(x1 * c_v + x0 * s_v)")
                        w("idx = idx + I32(256)")
                    w("idx2 = tidx")
                    w("while idx2 < kv_pairs:")
                    with w.block():
                        w("h, p = idx2 // half, idx2 % half")
                        w("c_v, s_v = cos_sin[pos, p], cos_sin[pos, half + p]")
                        w("i0 = h * head_dim + (p if interleaved == I32(0) else p * I32(2))")
                        w("i1 = i0 + (half if interleaved == I32(0) else I32(1))")
                        w("k0, k1 = F32(k_in[row, i0]), F32(k_in[row, i1])")
                        w("k_cache[pos, i0] = BF16(k0 * c_v - k1 * s_v)")
                        w("k_cache[pos, i1] = BF16(k1 * c_v + k0 * s_v)")
                        w("v_cache[pos, i0] = v_in[row, i0]")
                        w("v_cache[pos, i1] = v_in[row, i1]")
                        w("idx2 = idx2 + I32(256)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op == "swiglu":
                g_n, u_n, out_n = _s("gate"), _s("up"), _s("out")
                w("row, col = bx, by * I32(256) + tidx")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if row < t_len and col < cols:")
                with w.block():
                    w(f"g, u = F32({g_n}[row, col]), F32({u_n}[row, col])")
                    w("silu = g / (F32(1.0) + cute.math.exp(-g))")
                    w(f"{out_n}[row, col] = BF16(silu * u)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op == "residual_add":
                a_n, b_n, out_n = _s("a"), _s("b"), _s("out")
                w("row, col = bx, by * I32(256) + tidx")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("if row < t_len and col < cols:")
                with w.block():
                    w(f"{out_n}[row, col] = BF16(F32({a_n}[row, col]) + F32({b_n}[row, col]))")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op in ("bf16_gemv", "rms_gemv", "rms_swiglu_gemv", "gemv_residual"):
                has_rms = op in ("rms_gemv", "rms_swiglu_gemv")
                is_swiglu = op == "rms_swiglu_gemv"
                has_res = op == "gemv_residual"
                x_n, rw_n, y_n, res_n, eps_n = _s("x"), _s("rms_w"), _s("y"), _s("residual"), _s("eps")
                w_name = _s("w_gu") if is_swiglu else _s("w")
                n_name = "inter_dim" if is_swiglu else "n_dim"
                w("I64 = cutlass.Int64")
                if has_rms:
                    w("warp, lane = tidx // I32(32), tidx % I32(32)")
                    w("smem = cutlass.utils.SmemAllocator()")
                    w("s_x = smem.allocate_tensor(BF16, cute.make_layout(4096), 16)")
                    # S2: match rms_norm_bf16's exact 256-thread sum-of-squares reduction order
                    # using 2 partial sums/thread -> s_red[0..7] summed in ascending 0..7 order.
                    w("s_red = smem.allocate_tensor(F32, cute.make_layout(8), 16)")
                    if use_pdl:
                        w("cute.arch.griddepcontrol_wait()")
                    w("sq0 = F32(0.0)")
                    w("c0 = tidx")
                    w("while c0 < k_dim:")
                    with w.block():
                        w(f"vx = F32({x_n}[I32(0), c0])")
                        w("sq0 = sq0 + vx * vx")
                        w("c0 = c0 + I32(256)")
                    w("sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=16)")
                    w("sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=8)")
                    w("sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=4)")
                    w("sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=2)")
                    w("sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=1)")
                    w("sq1 = F32(0.0)")
                    w("c1 = tidx + I32(128)")
                    w("while c1 < k_dim:")
                    with w.block():
                        w(f"vx = F32({x_n}[I32(0), c1])")
                        w("sq1 = sq1 + vx * vx")
                        w("c1 = c1 + I32(256)")
                    w("sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=16)")
                    w("sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=8)")
                    w("sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=4)")
                    w("sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=2)")
                    w("sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=1)")
                    w("if lane == I32(0):")
                    with w.block():
                        w("s_red[warp] = sq0")
                        w("s_red[warp + I32(4)] = sq1")
                    w("cute.arch.barrier()")
                    w("tot = F32(0.0)")
                    w("for wi in cutlass.range_constexpr(8):")
                    with w.block():
                        w("tot = tot + s_red[wi]")
                    w(f"rstd = cute.math.rsqrt(tot / F32(k_dim) + {eps_n})")
                    w("if k_dim <= I32(4096):")
                    with w.block():
                        w("c2 = tidx")
                        w("while c2 < k_dim:")
                        with w.block():
                            # Proposal 2.8 + S2: exact rms_norm_bf16 multiply and BF16 rounding
                            w(f"vn = F32({x_n}[I32(0), c2]) * rstd")
                            w(f"s_x[c2] = BF16(vn * F32({rw_n}[c2]))")
                            w("c2 = c2 + I32(128)")
                    w("cute.arch.barrier()")
                    w("row = bx * I32(4) + warp")
                else:
                    # 1 warp/CTA (32 threads), direct L1-cached x, 0 SMEM, 0 barrier (0 bit diffs!)
                    w("lane = tidx")
                    w("row = bx")
                    if use_pdl:
                        w("cute.arch.griddepcontrol_wait()")
                w(f"if row < {n_name}:")
                with w.block():
                    w("acc = F32(0.0)")
                    if is_swiglu:
                        w("acc_u = F32(0.0)")
                    w(f"w_base = {w_name}.iterator.toint()")
                    w(f"w_stride = I64({w_name}.stride[0])")
                    if has_rms:
                        w("vec_ok = (k_dim <= I32(4096)) & ((k_dim & I32(7)) == I32(0)) & ((I32(w_stride) & I32(7)) == I32(0))")
                    else:
                        w(f"x_base = {x_n}.iterator.toint()")
                        w("vec_ok = ((k_dim & I32(7)) == I32(0)) & ((I32(w_stride) & I32(7)) == I32(0))")
                    w("if vec_ok:")
                    with w.block():
                        w("k = lane * I32(8)")
                        w("while k < k_dim:")
                        with w.block():
                            if has_rms:
                                w("xv = cute.local_tile(s_x, (8,), (k >> I32(3),)).load().to(F32)")
                            else:
                                w("px = cute.make_ptr(BF16, x_base + I64(k) * I64(2), cute.AddressSpace.gmem, assumed_align=16)")
                                w("xv = cute.make_tensor(px, cute.make_layout((8,))).load().to(F32)")
                            w("pw = cute.make_ptr(BF16, w_base + (I64(row) * w_stride + I64(k)) * I64(2), cute.AddressSpace.gmem, assumed_align=16)")
                            w("wv = cute.make_tensor(pw, cute.make_layout((8,))).load().to(F32)")
                            w("acc = acc + (xv * wv).reduce(cute.ReductionOp.ADD, F32(0.0), 0)")
                            if is_swiglu:
                                w("pu = cute.make_ptr(BF16, w_base + (I64(row + inter_dim) * w_stride + I64(k)) * I64(2), cute.AddressSpace.gmem, assumed_align=16)")
                                w("uv = cute.make_tensor(pu, cute.make_layout((8,))).load().to(F32)")
                                w("acc_u = acc_u + (xv * uv).reduce(cute.ReductionOp.ADD, F32(0.0), 0)")
                            w("k = k + I32(256)")
                    w("else:")
                    with w.block():
                        w("k = lane")
                        w("while k < k_dim:")
                        with w.block():
                            if has_rms:
                                w(f"xk = F32(s_x[k]) if k_dim <= I32(4096) else F32(BF16((F32({x_n}[I32(0), k]) * rstd) * F32({rw_n}[k])))")
                            else:
                                w(f"xk = F32({x_n}[I32(0), k])")
                            w(f"acc = acc + xk * F32({w_name}[row, k])")
                            if is_swiglu:
                                w(f"acc_u = acc_u + xk * F32({w_name}[row + inter_dim, k])")
                            w("k = k + I32(32)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=16)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=8)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=4)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=2)")
                    w("acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1)")
                    if is_swiglu:
                        w("acc_u = acc_u + cute.arch.shuffle_sync_bfly(acc_u, offset=16)")
                        w("acc_u = acc_u + cute.arch.shuffle_sync_bfly(acc_u, offset=8)")
                        w("acc_u = acc_u + cute.arch.shuffle_sync_bfly(acc_u, offset=4)")
                        w("acc_u = acc_u + cute.arch.shuffle_sync_bfly(acc_u, offset=2)")
                        w("acc_u = acc_u + cute.arch.shuffle_sync_bfly(acc_u, offset=1)")
                    w("if lane == I32(0):")
                    with w.block():
                        if is_swiglu:
                            # Proposal 2.8: round gate & up to BF16 before SwiGLU to match 15-kernel path
                            w("gv = F32(BF16(acc))")
                            w("uv = F32(BF16(acc_u))")
                            w(f"{y_n}[I32(0), row] = BF16((gv / (F32(1.0) + cute.math.exp(-gv))) * uv)")
                        elif has_res:
                            w(f"{y_n}[I32(0), row] = BF16(F32({res_n}[I32(0), row]) + F32(BF16(acc)))")
                        else:
                            w(f"{y_n}[I32(0), row] = BF16(acc)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            elif op == "argmax_step":
                w("smem = cutlass.utils.SmemAllocator()")
                w("s_val = smem.allocate_tensor(F32, cute.make_layout(8), 16)")
                w("s_idx = smem.allocate_tensor(I32, cute.make_layout(8), 16)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w("best_v, best_i = F32(-1e38), I32(0)")
                w("c = tidx")
                w("while c < vocab_size:")
                with w.block():
                    w("v = F32(logits[I32(0), c])")
                    w("if v > best_v:")
                    with w.block():
                        w("best_v, best_i = v, c")
                    w("c = c + I32(256)")
                w("for off in cutlass.range_constexpr(5):")
                with w.block():
                    w("sh = I32(16) >> off")
                    w("ov = cute.arch.shuffle_sync_bfly(best_v, offset=sh)")
                    w("oi = cute.arch.shuffle_sync_bfly(best_i, offset=sh)")
                    w("take = (ov > best_v) | ((ov == best_v) & (oi < best_i))")
                    w("best_v = cutlass.select_(take, ov, best_v)")
                    w("best_i = cutlass.select_(take, oi, best_i)")
                w("warp, lane = tidx // I32(32), tidx % I32(32)")
                w("if lane == I32(0):")
                with w.block():
                    w("s_val[warp], s_idx[warp] = best_v, best_i")
                w("cute.arch.barrier()")
                w("if tidx == I32(0):")
                with w.block():
                    w("gv, gi = s_val[I32(0)], s_idx[I32(0)]")
                    w("for wi in cutlass.range_constexpr(1, 8):")
                    with w.block():
                        w("ov, oi = s_val[wi], s_idx[wi]")
                        w("take = (ov > gv) | ((ov == gv) & (oi < gi))")
                        w("gv = cutlass.select_(take, ov, gv)")
                        w("gi = cutlass.select_(take, oi, gi)")
                    w("p = pos_dev[I32(0)]")
                    w("cur_tok[I32(0)] = gi")
                    w("if p < max_out:")
                    with w.block():
                        w("out_tokens[p] = gi")
                    w("pos_dev[I32(0)] = p + I32(1)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            if op in ("embed_gather", "swiglu", "residual_add"):
                w("by = (cols + I32(255)) // I32(256)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[t_len, by, 1], block=[256, 1, 1], stream=stream{pdl_arg})")
            elif op in ("rms_norm", "rope_kv_write"):
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[t_len, 1, 1], block=[256, 1, 1], stream=stream{pdl_arg})")
            elif op in ("bf16_gemv", "gemv_residual"):
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[n_dim, 1, 1], block=[32, 1, 1], stream=stream{pdl_arg})")
            elif op == "rms_gemv":
                w("bx = (n_dim + I32(3)) // I32(4)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[bx, 1, 1], block=[128, 1, 1], stream=stream{pdl_arg})")
            elif op == "rms_swiglu_gemv":
                w("bx = (inter_dim + I32(3)) // I32(4)")
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[bx, 1, 1], block=[128, 1, 1], stream=stream{pdl_arg})")
            elif op == "argmax_step":
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[1, 1, 1], block=[256, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    w("")
def _describe_model_ops(prog, plan, site=None):
    op = plan["model.op"]
    if op in ("embed_gather", "residual_add"):
        return (
            f"interpreter eval_graph ({op}): exact bit-for-bit parity on wide-magnitude sweep "
            f"and partial widths (1001x768, 4096x3072, 8x576, 17x192)"
        )
    if op in ("rms_norm", "swiglu"):
        return (
            f"interpreter eval_graph ({op}): derived bound parity on wide-magnitude sweep "
            f"and partial widths (1001x768, 4096x3072, 8x576, 17x192)"
        )
    if op in ("bf16_gemv", "rms_gemv", "rms_swiglu_gemv", "gemv_residual"):
        return (
            f"interpreter eval_graph ({op}): derived bound parity on 1-row decode GEMV sweep "
            f"and partial widths (1x768x768, 1x3072x768, 1x37x192, 1x19x53; R1=1 fixed by decode GEMV contract)"
        )
    if op == "rope_kv_write":
        return f"interpreter eval_graph ({op}): float64/exact parity (8x576, 17x192)"
    return f"direct index check ({op}): exact argmax parity (V=4096)"
MODEL_OPS_SPEC = register(FamilySpec(
    decl=MODEL_OPS_DECL,
    emit_fn=emit_model_ops,
    explain_flow_fn=lambda plan: f"sleek.models BF16 transformer primitive ({plan['model.op']})",
    explain_launch_fn=lambda plan: f", {plan['threads']} threads per CTA",
    verify_shapes_fn=lambda prog, plan: ((16, 64), (32, 128)),
    example_ext_fn=_example_ext_model_ops,
    describe_fn=_describe_model_ops,
))
