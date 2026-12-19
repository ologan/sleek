# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Batched 2-D transpose family.

One CTA per 32 x 32 tile per batch matrix (``block = [32, 8, 1]``, ``grid = [ceil(cols/32), ceil(rows/32), B]``),
using a bank-conflict-free ``(32, 33)`` shared-memory staging tile for 100% coalesced global loads and stores.
Optional per-batch FP32 divisor ``norm[b]`` is fused in registers on the write-out path."""

from __future__ import annotations

from .common import _args, _graph_stores, _params
from .registry import FamilySpec, register
from ...lfam.transpose import BATCHED_TRANSPOSE_DECL

def _transpose_node(prog):
    for st in _graph_stores(prog)[1]:
        if st.node.op == "batched_transpose":
            return st.node, st.out
    raise AssertionError("batched_transpose family without a batched_transpose store")
def emit_batched_transpose(w, prog, plan, tensors, scalars):
    inputs, stores, _, _ = _graph_stores(prog, plan)
    tn, out_t = next((st.node, st.out) for st in stores if st.node.op == "batched_transpose")
    src_name = tn.args[0].attr[1]
    rows_arg = tn.args[1]
    cols_arg = tn.args[2]
    norm_arg = tn.args[3] if len(tn.args) > 3 else None
    rows_name = scalars[rows_arg.attr].name
    cols_name = scalars[cols_arg.attr].name
    norm_name = norm_arg.attr[1] if norm_arg is not None else None
    out_name = out_t.name
    src_g = next(g for g in inputs if g.name == src_name)
    src_ct = f"cutlass.{src_g.dtype.cutlass}"
    out_ct = f"cutlass.{out_t.dtype.cutlass}"

    w("TILE = 32")
    w("BLOCK_Y = 8")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tx, ty, _ = cute.arch.thread_idx()")
            w("bx, by, b = cute.arch.block_idx()")
            w("smem = cutlass.memory.SmemAllocator()")
            w(f"sTile = smem.allocate_tensor({src_ct}, cute.make_layout((32, 33), stride=(33, 1)), byte_alignment=16)")
            w(f"r_lim = {rows_name}")
            w(f"c_lim = {cols_name}")
            w("c_in = bx * cutlass.Int32(32) + tx")
            w("r_base = by * cutlass.Int32(32) + ty")
            w("for k in cutlass.range_constexpr(4):")
            with w.block():
                w("r_in = r_base + cutlass.Int32(k * 8)")
                w("if r_in < r_lim and c_in < c_lim:")
                with w.block():
                    w(f"sTile[ty + cutlass.Int32(k * 8), tx] = {src_name}[b, r_in * c_lim + c_in]")
            w("cute.arch.sync_threads()")
            if norm_name is not None:
                w(f"denom = {norm_name}[b]")
            w("r_out = by * cutlass.Int32(32) + tx")
            w("c_base = bx * cutlass.Int32(32) + ty")
            w("for k in cutlass.range_constexpr(4):")
            with w.block():
                w("c_out = c_base + cutlass.Int32(k * 8)")
                w("if c_out < c_lim and r_out < r_lim:")
                with w.block():
                    if norm_name is not None:
                        w(f"val = (sTile[tx, ty + cutlass.Int32(k * 8)].to(cutlass.Float32) / denom).to({out_ct})")
                    else:
                        w(f"val = sTile[tx, ty + cutlass.Int32(k * 8)].to({out_ct})")
                    w(f"{out_name}[b, c_out * r_lim + r_out] = val")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"nb = cute.size({src_name}, mode=[0])")
            w(f"gx = ({cols_name} + cutlass.Int32(31)) // cutlass.Int32(32)")
            w(f"gy = ({rows_name} + cutlass.Int32(31)) // cutlass.Int32(32)")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[gx, gy, nb], block=[32, 8, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_batched_transpose(prog, plan):
    return ((2, 64 * 32), (4, 128 * 64))
BATCHED_TRANSPOSE_SPEC = register(FamilySpec(
    decl=BATCHED_TRANSPOSE_DECL,
    emit_fn=emit_batched_transpose,
    explain_flow_fn=lambda plan: "batched 32x32+1 smem transpose (coalesced reads & writes, optional / norm[b])",
    explain_launch_fn=lambda plan: ", 256 threads (32x8) per 32x32 tile",
    verify_shapes_fn=_verify_shapes_batched_transpose,
))
