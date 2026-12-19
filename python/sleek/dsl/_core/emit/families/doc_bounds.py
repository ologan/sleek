# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Per-sequence document bounds emitter.

One CTA per sequence (block = ceil(T / 32) * 32, T <= 1024): warp-shuffle inclusive prefix max
(docstart) + warp-shuffle exclusive suffix min (docend) + 32-warp smem scan (2 barriers total,
256 bytes smem) + optional device-scalar attention window fold, stored as packed int64 (lo | hi << 32)."""

from __future__ import annotations

from .common import _args, _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.doc_bounds import DOC_BOUNDS_DECL, EOS_SEGMENTS_DECL

def _doc_bounds_node(prog):
    for st in _free_stores(prog):
        if st.node.op == "doc_bounds":
            return st.node, st.out
    raise AssertionError("doc_bounds family without a doc_bounds store")
def emit_doc_bounds(w, prog, plan, tensors, scalars):
    dn, out_t = _doc_bounds_node(prog)
    ids_name = dn.args[0].attr[1]
    eos_arg = dn.args[1]
    win_arg = dn.args[2]
    eos_expr = f"cutlass.Int64({scalars[eos_arg.attr].name})" if eos_arg.op == "param" else f"cutlass.Int64({int(eos_arg.attr)})"
    win_name = scalars[win_arg.attr].name
    out_name = out_t.name
    max_t = int(plan["doc_bounds.max_seq"])

    w(f"MAX_SEQ = {max_t}")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("seq, _, _ = cute.arch.block_idx()")
            w("wid = tid >> 5")
            w("lane = tid & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w("sMax = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)")
            w("sMin = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), byte_alignment=16)")
            w(f"t = cute.size({ids_name}, mode=[1])")
            w("nw = (t + cutlass.Int32(31)) >> cutlass.Int32(5)")
            w("first = cutlass.Int32(0)")
            w("after = t")
            w("if tid < t:")
            with w.block():
                w(f"if {ids_name}[seq, tid] == {eos_expr}:")
                with w.block():
                    w("first = tid")
                    w("after = tid")
            w("# 1. intra-warp inclusive prefix max and inclusive suffix min")
            for off in (1, 2, 4, 8, 16):
                w(f"u_{off} = cute.arch.shuffle_sync_up(first, {off})")
                w(f"if lane >= {off}:")
                with w.block():
                    w(f"first = cutlass.max(first, u_{off})")
                w(f"d_{off} = cute.arch.shuffle_sync_down(after, {off})")
                w(f"if lane + {off} < 32:")
                with w.block():
                    w(f"after = cutlass.min(after, d_{off})")
            w("if lane == 31:")
            with w.block():
                w("sMax[wid] = first")
            w("if lane == 0:")
            with w.block():
                w("sMin[wid] = after")
            w("cute.arch.sync_threads()")
            w("# 2. warp 0 scans the per-warp aggregates (up to 32 warps)")
            w("if wid == 0:")
            with w.block():
                w("wm = cutlass.Int32(0)")
                w("wn = t")
                w("if lane < nw:")
                with w.block():
                    w("wm = sMax[lane]")
                    w("wn = sMin[lane]")
                for off in (1, 2, 4, 8, 16):
                    w(f"wu_{off} = cute.arch.shuffle_sync_up(wm, {off})")
                    w(f"if lane >= {off}:")
                    with w.block():
                        w(f"wm = cutlass.max(wm, wu_{off})")
                    w(f"wd_{off} = cute.arch.shuffle_sync_down(wn, {off})")
                    w(f"if lane + {off} < 32:")
                    with w.block():
                        w(f"wn = cutlass.min(wn, wd_{off})")
                w("sMax[lane] = wm")
                w("sMin[lane] = wn")
            w("cute.arch.sync_threads()")
            w("# 3. combine warp prefix/suffix, fold optional window, store packed (lo, hi)")
            w("lo = first")
            w("if wid > 0:")
            with w.block():
                w("lo = cutlass.max(lo, sMax[wid - 1])")
            w("nxt_in_w = cute.arch.shuffle_sync_down(after, 1)")
            w("nxt_w = t")
            w("if wid + 1 < nw:")
            with w.block():
                w("nxt_w = sMin[wid + 1]")
            w("following = nxt_w")
            w("if lane < 31:")
            with w.block():
                w("following = cutlass.min(nxt_in_w, nxt_w)")
            w("hi = following - cutlass.Int32(1)")
            w(f"w_val = {win_name}[0]")
            w("if w_val > cutlass.Int32(0):")
            with w.block():
                w("lo = cutlass.max(lo, tid - w_val + cutlass.Int32(1))")
                w("hi = cutlass.min(hi, tid + w_val - cutlass.Int32(1))")
            w("if tid < t:")
            with w.block():
                w("packed = cutlass.Int64((cutlass.Uint64(cutlass.Uint32(hi)) << cutlass.Uint64(32)) | cutlass.Uint64(cutlass.Uint32(lo)))")
                w(f"{out_name}[seq, tid] = packed")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"s = cute.size({ids_name}, mode=[0])")
            w(f"t = cute.size({ids_name}, mode=[1])")
            w("nt = ((t + 31) // 32) * 32")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[s, 1, 1], block=[nt, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
DOC_BOUNDS_SPEC = register(FamilySpec(
    decl=DOC_BOUNDS_DECL,
    emit_fn=emit_doc_bounds,
    explain_flow_fn=lambda plan: (
        f"one CTA per sequence (block = ceil(T / 32) * 32, T <= {plan['doc_bounds.max_seq']}); "
        "intra-warp shuffle prefix-max and suffix-min, warp-0 scan over up to 32 warp aggregates (2 barriers, 256 B smem), "
        "optional device-scalar window fold, packed 64-bit store (lo | hi << 32)"
    ),
    explain_launch_fn=lambda plan: f", max_seq = {plan['doc_bounds.max_seq']}",
    verify_shapes_fn=lambda prog, plan: [(3, 137), (4, 256), (4, 1024)],
))
def emit_eos_segments(w, prog, plan, tensors, scalars):
    """Per-sequence inclusive integer EOS prefix sum: one 128-thread CTA per
    sequence walking 128-token tiles with warp-up scan + 4-warp smem totals (16 B smem), dynamic sequence length T."""
    en, out_t = next((st.node, st.out) for st in _free_stores(prog, plan) if st.node.op == "eos_segments")
    ids_name = en.args[0].attr[1]
    eos_arg = en.args[1]
    eos_expr = f"cutlass.Int64({scalars[eos_arg.attr].name})" if eos_arg.op == "param" else f"cutlass.Int64({int(eos_arg.attr)})"
    out_name = out_t.name

    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("seq, _, _ = cute.arch.block_idx()")
            w("warp = tid >> 5")
            w("lane = tid & 31")
            w("smem = cutlass.memory.SmemAllocator()")
            w("totals = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=4)")
            w(f"t = cute.size({ids_name}, mode=[1])")
            w("ntiles = (t + cutlass.Int32(127)) >> cutlass.Int32(7)")
            w("carry = cutlass.Int32(0)")
            w("for tile in cutlass.range(ntiles):")
            with w.block():
                w("pos = tile * cutlass.Int32(128) + tid")
                w("cnt = cutlass.Int32(0)")
                w("if pos < t:")
                with w.block():
                    w(f"cnt = ({ids_name}[seq, pos] == {eos_expr}).to(cutlass.Int32)")
                for off in (1, 2, 4, 8, 16):
                    w(f"prev_{off} = cute.arch.shuffle_sync_up(cnt, offset={off}, mask_and_clamp=0)")
                    w(f"if lane >= {off}:")
                    with w.block():
                        w(f"cnt = cnt + prev_{off}")
                w("if lane == 31:")
                with w.block():
                    w("totals[warp] = cnt")
                w("cute.arch.sync_threads()")
                w("pref = cutlass.Int32(0)")
                w("for earlier in cutlass.range_constexpr(4):")
                with w.block():
                    w("if warp > earlier:")
                    with w.block():
                        w("pref = pref + totals[earlier]")
                w("if pos < t:")
                with w.block():
                    w(f"{out_name}[seq, pos] = carry + pref + cnt")
                w("carry = carry + totals[0] + totals[1] + totals[2] + totals[3]")
                w("cute.arch.sync_threads()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"s = cute.size({ids_name}, mode=[0])")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[s, 1, 1], block=[THREADS, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
EOS_SEGMENTS_SPEC = register(FamilySpec(
    decl=EOS_SEGMENTS_DECL,
    emit_fn=emit_eos_segments,
    explain_flow_fn=lambda plan: (
        "one 128-thread CTA per sequence walking 128-token tiles: warp-up inclusive prefix sum of (ids == eos), "
        "4-warp smem totals (16 B), carry across tiles"
    ),
    explain_launch_fn=lambda plan: ", threads = 128",
    verify_shapes_fn=lambda prog, plan: [(3, 137), (4, 256), (4, 1024)],
))
