# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""First-class standalone RoPE family (``rope``) in pure ``cute.arch``.

Rotates interleaved pairs ``(2p, 2p + 1)`` of ``x [M, C]`` (any row stride ``>= C``) using FP32
``cos, sin [T, H]`` tables (head width ``D = 2 * H``, ``C % D == 0``, ``M % T == 0``):

    ye = c * xe - s * xo
    yo = s * xe + c * xo

One FP32 rotation, rounded once to ``out``'s dtype (``float16`` / ``bfloat16`` / ``float32``).
Handles arbitrary even head width ``D >= 2`` (including ``D = 6, 32, 64, 128``), arbitrary
``M``, ``C``, ``T``, and both in-place (``out = x.view(float16)``) and out-of-place execution
in a single compiled kernel with zero host allocations."""

from __future__ import annotations

from .common import _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.rope import ROPE_DECL

def _rope_node(prog):
    for st in _free_stores(prog):
        nd = st.node
        if nd.op == "cast":
            nd = nd.args[0]
        if nd.op == "rope":
            return nd, st.out
    raise AssertionError("rope family without a rope store")
def emit_rope(w, prog, plan, tensors, scalars):
    node, out_g = _rope_node(prog)
    T_TH = plan["rope.threads"]
    x_name = node.args[0].attr[1]
    cos_name = "cos"
    sin_name = "sin"
    out_name = out_g.name
    out_ct = f"cutlass.{out_g.dtype.cutlass}"

    w(f"THREADS = {T_TH}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("idx = bidx * THREADS + tidx")
            w(f"M = cute.size({x_name}, mode=[0])")
            w(f"C = cute.size({x_name}, mode=[1])")
            w("pairs_per_row = C >> cutlass.Int32(1)")
            w("total = M * pairs_per_row")
            w("if idx < total:")
            with w.block():
                w("row = idx // pairs_per_row")
                w("pair = idx - row * pairs_per_row")
                w(f"T_len = cute.size({cos_name}, mode=[0])")
                w(f"H_len = cute.size({cos_name}, mode=[1])")
                w("pos = row % T_len")
                w("j = pair % H_len")
                w("col0 = pair << cutlass.Int32(1)")
                w(f"xe = {x_name}[row, col0].to(cutlass.Float32)")
                w(f"xo = {x_name}[row, col0 + cutlass.Int32(1)].to(cutlass.Float32)")
                w(f"c = {cos_name}[pos, j]")
                w(f"s = {sin_name}[pos, j]")
                w(f"ye = (c * xe - s * xo).to({out_ct})")
                w(f"yo = (s * xe + c * xo).to({out_ct})")
                w(f"{out_name}[row, col0] = ye")
                w(f"{out_name}[row, col0 + cutlass.Int32(1)] = yo")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"total = cute.size({x_name}, mode=[0]) * (cute.size({x_name}, mode=[1]) >> cutlass.Int32(1))")
            w(f"if total > cutlass.Int32(0):")
            with w.block():
                w(f"kernel({', '.join(g.name for g in tensors)}).launch("
                  "grid=[cute.ceil_div(total, THREADS), 1, 1], block=[THREADS, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
def _verify_shapes_rope(prog, plan):
    return [(16, 128), (256, 320), (8, 24)]
ROPE_SPEC = register(FamilySpec(
    decl=ROPE_DECL,
    emit_fn=emit_rope,
    explain_flow_fn=lambda plan: (
        "pure cute.arch interleaved-pair RoPE (BF16/F16/F32 -> F16/BF16/F32, in-place or out-of-place, "
        "arbitrary even head width D >= 2 and row stride >= ncols): one thread per pair reads (xe, xo) "
        "and (cos[row % T, pair % H], sin[row % T, pair % H]), rotates once in FP32, and stores (ye, yo)"
    ),
    explain_launch_fn=lambda plan: f", threads = {plan['rope.threads']}",
    verify_shapes_fn=_verify_shapes_rope,
))
