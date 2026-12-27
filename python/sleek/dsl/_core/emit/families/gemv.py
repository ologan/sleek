# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""First-class CuTe BF16 small-batch GEMV family emitter.

Lowers declarative ``@sleek.dsl.kernel`` BF16 GEMV programs
``Y[M, N] = epilogue(X[M, K] @ W[N, K].T [+ bias])`` with:
  - ``gemv.b_tile in {1, 4, 8}`` (multi-token weight reuse),
  - ``gemv.warps_per_row in {1, 2, 4}`` (128T/CTA with deterministic SMEM warp-order reduction),
  - ``gemv.lanes_per_row in {8, 16, 32}`` (small-K sub-warp butterfly reduction),
  - ``gemv.v8_256b`` (SM10x 256-bit ``ld.global.nc.L2::256B.v8.b32`` fast path),
  - 128-bit ``ld.global.nc[.L2::256B].v4.b32`` inner K-loop + alignment-checked scalar fallback,
  - fused FP32 epilogues (``none``, ``relu2``, ``row_mul``, ``res_add``) and optional ``bias: BF16[N]``,
  - clean Blackwell PDL (unconditional entry ``griddepcontrol_wait`` + post-store ``griddepcontrol_launch_dependents``).

Pure Python (no ``cutlass`` / ``numpy`` / ``torch`` imports).
"""
from __future__ import annotations

from ...base import TARGETS, EmitError
from ...selection import match_gemv_dataflow
from .common import _args, _params

# Fused BF16x8 dot-product step: unpack 4 packed BF16x2 weight & activation pairs and accumulate 8 FMA.rn.f32.
_PTX_DOT8_BF16 = (
    "{ .reg .b32 _lo, _hi; .reg .f32 _xa, _xb, _wa, _wb, _a; "
    "mov.f32 _a, {$r8}; "
    "shl.b32 _lo, {$r0}, 16; and.b32 _hi, {$r0}, 0xFFFF0000; mov.b32 _wa, _lo; mov.b32 _wb, _hi; "
    "shl.b32 _lo, {$r4}, 16; and.b32 _hi, {$r4}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, _wa, _a; fma.rn.f32 _a, _xb, _wb, _a; "
    "shl.b32 _lo, {$r1}, 16; and.b32 _hi, {$r1}, 0xFFFF0000; mov.b32 _wa, _lo; mov.b32 _wb, _hi; "
    "shl.b32 _lo, {$r5}, 16; and.b32 _hi, {$r5}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, _wa, _a; fma.rn.f32 _a, _xb, _wb, _a; "
    "shl.b32 _lo, {$r2}, 16; and.b32 _hi, {$r2}, 0xFFFF0000; mov.b32 _wa, _lo; mov.b32 _wb, _hi; "
    "shl.b32 _lo, {$r6}, 16; and.b32 _hi, {$r6}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, _wa, _a; fma.rn.f32 _a, _xb, _wb, _a; "
    "shl.b32 _lo, {$r3}, 16; and.b32 _hi, {$r3}, 0xFFFF0000; mov.b32 _wa, _lo; mov.b32 _wb, _hi; "
    "shl.b32 _lo, {$r7}, 16; and.b32 _hi, {$r7}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, _wa, _a; fma.rn.f32 _a, _xb, _wb, _a; "
    "mov.f32 {$w0}, _a; }"
)

# Unpack two packed BF16x2 words (4 BF16s) into 4 FP32 registers (reused across b_tile > 1 tokens).
_PTX_UNPACK_BF16X4 = (
    "{ .reg .b32 _l0, _h0, _l1, _h1; "
    "shl.b32 _l0, {$r0}, 16; and.b32 _h0, {$r0}, 0xFFFF0000; mov.b32 {$w0}, _l0; mov.b32 {$w1}, _h0; "
    "shl.b32 _l1, {$r1}, 16; and.b32 _h1, {$r1}, 0xFFFF0000; mov.b32 {$w2}, _l1; mov.b32 {$w3}, _h1; }"
)

# Dot 8 pre-unpacked FP32 weights (r0..r7) with 4 packed BF16x2 activation words (r8..r11) into acc (r12).
_PTX_DOT8_F32W_BF16X = (
    "{ .reg .b32 _lo, _hi; .reg .f32 _xa, _xb, _a; "
    "mov.f32 _a, {$r12}; "
    "shl.b32 _lo, {$r8}, 16; and.b32 _hi, {$r8}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, {$r0}, _a; fma.rn.f32 _a, _xb, {$r1}, _a; "
    "shl.b32 _lo, {$r9}, 16; and.b32 _hi, {$r9}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, {$r2}, _a; fma.rn.f32 _a, _xb, {$r3}, _a; "
    "shl.b32 _lo, {$r10}, 16; and.b32 _hi, {$r10}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, {$r4}, _a; fma.rn.f32 _a, _xb, {$r5}, _a; "
    "shl.b32 _lo, {$r11}, 16; and.b32 _hi, {$r11}, 0xFFFF0000; mov.b32 _xa, _lo; mov.b32 _xb, _hi; "
    "fma.rn.f32 _a, _xa, {$r6}, _a; fma.rn.f32 _a, _xb, {$r7}, _a; "
    "mov.f32 {$w0}, _a; }"
)


def emit_gemv(w, prog, plan, tensors, scalars):
    """Emit a CuTe DSL BF16 GEMV kernel with wide nc/L2::256B loads, scalar fallback, and PDL."""
    binding = match_gemv_dataflow(prog)
    if binding is None:
        raise EmitError("E-FAMILY", f"{prog.name}: gemv emitter called on non-GEMV graph", prog.where, "check selection")

    bt = int(plan["gemv.b_tile"])
    wpr = int(plan["gemv.warps_per_row"])
    lpr = int(plan["gemv.lanes_per_row"])
    use_v8 = bool(plan["gemv.v8_256b"])
    use_pdl = bool(plan["gemv.pdl"])
    tgt_obj = TARGETS[plan["target"]]
    is_sm10x = tgt_obj.is_sm10x

    thr_per_row = wpr * lpr
    rows_per_cta = 128 // thr_per_row
    rows_shift = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}[rows_per_cta]
    lpr_shift = {8: 3, 16: 4, 32: 5}[lpr]
    lpr_mask = lpr - 1
    vec_k_stride = thr_per_row * 8
    vec_byte_stride = vec_k_stride * 2
    sc_k_stride = thr_per_row
    bfly_offs = (16, 8, 4, 2, 1) if lpr == 32 else ((8, 4, 2, 1) if lpr == 16 else (4, 2, 1))

    ld_w_v4_ptx = (
        "ld.global.nc.L2::256B.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
        if is_sm10x
        else "ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
    )
    ld_x_v4_ptx = "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
    ld_w_v8_ptx = "ld.global.nc.L2::256B.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];"
    ld_x_v8_ptx = "ld.global.L2::256B.v8.b32 {{$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7}}, [{$r0}];"

    x_n, w_n, y_n = binding.x, binding.w, binding.y
    bias_n, epi, evec_n = binding.bias, binding.epilogue, binding.evec
    pdl_kw = ", use_pdl=True" if use_pdl else ""

    w(f"B_TILE = {bt}")
    w(f"WARPS_PER_ROW = {wpr}")
    w(f"LANES_PER_ROW = {lpr}")
    w(f"ROWS_PER_CTA = {rows_per_cta}")
    w("")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("BF16 = cutlass.BFloat16")
            w("I32 = cutlass.Int32")
            w("U32 = cutlass.Uint32")
            w("U64 = cutlass.Uint64")
            if wpr > 1:
                w("smem = cutlass.utils.SmemAllocator()")
                w(f"s_red = smem.allocate_tensor(F32, cute.make_layout({4 * bt}), 16)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bx, by, _ = cute.arch.block_idx()")
            w("lane = tidx & I32(31)")
            w("warp = tidx >> I32(5)")
            w(f"m_dim = cute.size({x_n}, mode=[0])")
            w(f"k_dim = cute.size({x_n}, mode=[1])")
            w(f"n_dim = cute.size({w_n}, mode=[0])")

            # Thread-to-row mapping
            if lpr < 32:
                w(f"ridx = tidx >> I32({lpr_shift})")
                w(f"tir = tidx & I32({lpr_mask})")
                w(f"row = (bx << I32({rows_shift})) + ridx")
            elif wpr == 1:
                w("tir = lane")
                w("row = (bx << I32(2)) + warp")
            elif wpr == 2:
                w("ridx = warp >> I32(1)")
                w("sw = warp & I32(1)")
                w("tir = (sw << I32(5)) + lane")
                w("row = (bx << I32(1)) + ridx")
            else:  # wpr == 4
                w("sw = warp")
                w("tir = tidx")
                w("row = bx")

            bt_shift = {1: 0, 4: 2, 8: 3}[bt]
            w("m0 = by" if bt == 1 else f"m0 = by << I32({bt_shift})")
            w("if m0 < m_dim:")
            with w.block():
                # Hoist base pointers and byte strides
                w(f"x_base = U64({x_n}.iterator.toint())")
                w(f"w_base = U64({w_n}.iterator.toint())")
                w(f"x_stride_b = U64({x_n}.stride[0]) << U64(1)")
                w(f"w_stride_b = U64({w_n}.stride[0]) << U64(1)")
                w("x_row0 = x_base + U64(m0) * x_stride_b")
                for bi in range(bt):
                    w(f"acc{bi} = F32(0.0)")

                # Row guard: for wpr==1, lpr==32 (warp-uniform) and wpr==4 (CTA-uniform), wrap body directly.
                # For wpr==2 (must reach CTA barrier) or lpr<32 (must reach warp shuffle), guard K-loop & stores only.
                wrap_all = (wpr == 1 and lpr == 32) or (wpr == 4)

                def _emit_k_loops():
                    w("w_row = w_base + U64(row) * w_stride_b")
                    if use_v8:
                        w(
                            "v8_ok = ((k_dim & I32(15)) == I32(0)) "
                            "& ((I32(w_row & U64(31)) | I32(x_row0 & U64(31))) == I32(0))"
                        )
                        w("if v8_ok:")
                        with w.block():
                            w("k8 = tir << I32(4)")
                            w("off8 = U64(k8) << U64(1)")
                            w("wp8 = w_row + off8")
                            w("xp8 = x_row0 + off8")
                            w("while k8 < k_dim:")
                            with w.block():
                                w(
                                    f"w0, w1, w2, w3, w4, w5, w6, w7 = cute.arch.inline_ptx("
                                    f"{ld_w_v8_ptx!r}, write_only_types=[U32, U32, U32, U32, U32, U32, U32, U32], read_only_args=[wp8])"
                                )
                                w(
                                    f"x0, x1, x2, x3, x4, x5, x6, x7 = cute.arch.inline_ptx("
                                    f"{ld_x_v8_ptx!r}, write_only_types=[U32, U32, U32, U32, U32, U32, U32, U32], read_only_args=[xp8])"
                                )
                                w(
                                    f"acc0 = cute.arch.inline_ptx({_PTX_DOT8_BF16!r}, write_only_types=[F32], "
                                    "read_only_args=[w0, w1, w2, w3, x0, x1, x2, x3, acc0], has_side_effects=False)"
                                )
                                w(
                                    f"acc0 = cute.arch.inline_ptx({_PTX_DOT8_BF16!r}, write_only_types=[F32], "
                                    "read_only_args=[w4, w5, w6, w7, x4, x5, x6, x7, acc0], has_side_effects=False)"
                                )
                                w("wp8 = wp8 + U64(1024)")
                                w("xp8 = xp8 + U64(1024)")
                                w("k8 = k8 + I32(512)")
                        w("else:")
                        w.ind += 1

                    # 128-bit v4.b32 fast path + alignment-checked scalar fallback
                    stride_chk = " | I32(x_stride_b & U64(15))" if bt > 1 else ""
                    w(
                        "v4_ok = ((k_dim & I32(7)) == I32(0)) "
                        f"& ((I32(w_row & U64(15)) | I32(x_row0 & U64(15)){stride_chk}) == I32(0))"
                    )
                    w("if v4_ok:")
                    with w.block():
                        w("k = tir << I32(3)")
                        w("off_b = U64(k) << U64(1)")
                        w("wp = w_row + off_b")
                        w("xb = x_row0 + off_b")
                        w("while k < k_dim:")
                        with w.block():
                            w(
                                f"w0, w1, w2, w3 = cute.arch.inline_ptx("
                                f"{ld_w_v4_ptx!r}, write_only_types=[U32, U32, U32, U32], read_only_args=[wp])"
                            )
                            if bt == 1:
                                w(
                                    f"x0, x1, x2, x3 = cute.arch.inline_ptx("
                                    f"{ld_x_v4_ptx!r}, write_only_types=[U32, U32, U32, U32], read_only_args=[xb])"
                                )
                                w(
                                    f"acc0 = cute.arch.inline_ptx({_PTX_DOT8_BF16!r}, write_only_types=[F32], "
                                    "read_only_args=[w0, w1, w2, w3, x0, x1, x2, x3, acc0], has_side_effects=False)"
                                )
                            else:
                                w(
                                    f"fw0, fw1, fw2, fw3 = cute.arch.inline_ptx({_PTX_UNPACK_BF16X4!r}, "
                                    "write_only_types=[F32, F32, F32, F32], read_only_args=[w0, w1], has_side_effects=False)"
                                )
                                w(
                                    f"fw4, fw5, fw6, fw7 = cute.arch.inline_ptx({_PTX_UNPACK_BF16X4!r}, "
                                    "write_only_types=[F32, F32, F32, F32], read_only_args=[w2, w3], has_side_effects=False)"
                                )
                                w("xp = xb")
                                for bi in range(bt):
                                    if bi > 0:
                                        w("xp = xp + x_stride_b")
                                        w(f"if m0 + I32({bi}) < m_dim:")
                                        w.ind += 1
                                    w(
                                        f"x0, x1, x2, x3 = cute.arch.inline_ptx("
                                        f"{ld_x_v4_ptx!r}, write_only_types=[U32, U32, U32, U32], read_only_args=[xp])"
                                    )
                                    w(
                                        f"acc{bi} = cute.arch.inline_ptx({_PTX_DOT8_F32W_BF16X!r}, write_only_types=[F32], "
                                        f"read_only_args=[fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, x0, x1, x2, x3, acc{bi}], "
                                        "has_side_effects=False)"
                                    )
                                    if bi > 0:
                                        w.ind -= 1
                            w(f"wp = wp + U64({vec_byte_stride})")
                            w(f"xb = xb + U64({vec_byte_stride})")
                            w(f"k = k + I32({vec_k_stride})")
                    w("else:")
                    with w.block():
                        w("ks = tir")
                        w("while ks < k_dim:")
                        with w.block():
                            w(f"fw_s = F32({w_n}[row, ks])")
                            for bi in range(bt):
                                if bi > 0:
                                    w(f"if m0 + I32({bi}) < m_dim:")
                                    with w.block():
                                        w(f"acc{bi} = cute.math.fma(F32({x_n}[m0 + I32({bi}), ks]), fw_s, acc{bi})")
                                else:
                                    w(f"acc0 = cute.math.fma(F32({x_n}[m0, ks]), fw_s, acc0)")
                            w(f"ks = ks + I32({sc_k_stride})")
                    if use_v8:
                        w.ind -= 1

                def _emit_reduce_and_store():
                    # Warp/sub-warp butterfly reduction
                    for bi in range(bt):
                        if bi > 0:
                            w(f"if m0 + I32({bi}) < m_dim:")
                            w.ind += 1
                        for off in bfly_offs:
                            w(f"acc{bi} = acc{bi} + cute.arch.shuffle_sync_bfly(acc{bi}, offset={off})")
                        if bi > 0:
                            w.ind -= 1

                    # Deterministic SMEM cross-warp reduction (warp order 0..wpr-1)
                    if wpr > 1:
                        cond_st = "lane == I32(0)" if wrap_all else "(row < n_dim) & (lane == I32(0))"
                        w(f"if {cond_st}:")
                        with w.block():
                            w(f"s_base = warp * I32({bt})")
                            for bi in range(bt):
                                if bi > 0:
                                    w(f"if m0 + I32({bi}) < m_dim:")
                                    with w.block():
                                        w(f"s_red[s_base + I32({bi})] = acc{bi}")
                                else:
                                    w("s_red[s_base] = acc0")
                        w("cute.arch.barrier()")
                        win_cond = "(lane == I32(0)) & (sw == I32(0))" if wrap_all else "(row < n_dim) & (lane == I32(0)) & (sw == I32(0))"
                        w(f"if {win_cond}:")
                        with w.block():
                            for bi in range(bt):
                                if bi > 0:
                                    w(f"if m0 + I32({bi}) < m_dim:")
                                    w.ind += 1
                                for wi in range(1, wpr):
                                    w(f"acc{bi} = acc{bi} + s_red[(warp + I32({wi})) * I32({bt}) + I32({bi})]")
                                if bi > 0:
                                    w.ind -= 1
                            _emit_epilogue_and_store()
                    else:
                        win_cond = "tir == I32(0)" if wrap_all else "(row < n_dim) & (tir == I32(0))"
                        w(f"if {win_cond}:")
                        with w.block():
                            _emit_epilogue_and_store()

                def _emit_epilogue_and_store():
                    if bias_n is not None:
                        w(f"f_bias = F32({bias_n}[row])")
                    if epi == "row_mul":
                        w(f"f_evec = F32({evec_n}[row])")
                    for bi in range(bt):
                        m_expr = "m0" if bi == 0 else f"m0 + I32({bi})"
                        if bi > 0:
                            w(f"if {m_expr} < m_dim:")
                            w.ind += 1
                        if bias_n is not None:
                            w(f"acc{bi} = acc{bi} + f_bias")
                        if epi == "relu2":
                            w(f"acc{bi} = cute.arch.fmax(acc{bi}, F32(0.0))")
                            w(f"acc{bi} = acc{bi} * acc{bi}")
                        elif epi == "row_mul":
                            w(f"acc{bi} = acc{bi} * f_evec")
                        elif epi == "res_add":
                            w(f"acc{bi} = acc{bi} + F32({evec_n}[{m_expr}, row])")
                        w(f"{y_n}[{m_expr}, row] = BF16(acc{bi})")
                        if bi > 0:
                            w.ind -= 1

                if wrap_all:
                    w("if row < n_dim:")
                    with w.block():
                        _emit_k_loops()
                        _emit_reduce_and_store()
                else:
                    w("if row < n_dim:")
                    with w.block():
                        _emit_k_loops()
                    _emit_reduce_and_store()

            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")

        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w("I32 = cutlass.Int32")
            w(f"m_dim = cute.size({x_n}, mode=[0])")
            w(f"n_dim = cute.size({w_n}, mode=[0])")
            w(f"gx = (n_dim + I32({rows_per_cta - 1})) // I32({rows_per_cta})")
            w(f"gy = (m_dim + I32({bt - 1})) // I32({bt})")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[gx, gy, 1], block=[128, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")
    w("def example_args(m=1, n=256, k=256):")
    with w.block():
        w("import torch")
        w("from cutlass.cute.runtime import from_dlpack")
        w('ext = {"M": m, "N": n, "K": k}')
        w("def data(dims):")
        w("    x = torch.zeros(*[ext[d] for d in dims], dtype=torch.bfloat16)")
        w("    return from_dlpack(x, assumed_align=2).mark_layout_dynamic(leading_dim=len(dims) - 1)")
        w("return [")
        with w.block():
            for g in tensors:
                w(f"data({g.dims!r}),  # {g.name}")
        w("]")
    w("")
    w("")
