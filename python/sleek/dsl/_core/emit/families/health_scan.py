# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic integer health scan & merge families.

Two precompiled, model-independent kernels replacing per-model JIT compilation:
  - ``health_scan``: 256 threads/CTA, 8192 elements/CTA; each CTA reads ``block_meta[bx, 0..1]``
    ``(region_id, block_in_region)``, resolves spans via ``region_meta`` / ``span_table`` and the
    region's base address in ``ptrs[r]`` (BF16 or FP32), computes exact ``(count_bad, count_neg,
    first_bad, first_neg)`` with warp redux + fixed 8-warp SMEM merge into ``partials[bx, 0..3]``.
  - ``health_merge``: 32 threads/CTA (one warp per region); reduces ``partials[lo..hi, 0..3]``
    with ``(add, add, min, min)`` into ``output[r, 0..3]``."""

from __future__ import annotations

from .common import _args, _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.health_scan import HEALTH_MERGE_DECL, HEALTH_SCAN_DECL

HEALTH_CHUNK = 8192
HEALTH_SENTINEL = 2**31 - 1
def _find_store(prog, op):
    for st in _free_stores(prog):
        if st.node.op == op:
            return st.node, st.out
    raise AssertionError(f"{op} family without a {op} store")
def emit_health_scan(w, ir, plan, tensors, scalars):
    hn, out_t = _find_store(ir, "health_scan")
    bm_name = hn.args[0].attr[1]
    out_name = out_t.name
    w(f"CHUNK = {HEALTH_CHUNK}")
    w(f"SENTINEL = {HEALTH_SENTINEL}")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tx, _, _ = cute.arch.thread_idx()")
            w("bx, _, _ = cute.arch.block_idx()")
            w("I32 = cutlass.Int32")
            w("bad, negative, bad_at, negative_at = I32(0), I32(0), I32(SENTINEL), I32(SENTINEL)")
            w(f"reg = {bm_name}[bx, 0]")
            w(f"blk_in_reg = {bm_name}[bx, 1]")
            w("sp_beg = region_meta[reg * I32(4)]")
            w("sp_end = region_meta[reg * I32(4) + I32(1)]")
            w("is_bf16 = region_meta[reg * I32(4) + I32(2)]")
            w("check_neg = region_meta[reg * I32(4) + I32(3)]")
            w("base_addr = ptrs[reg]")
            w("for step in range(CHUNK // 256):")
            with w.block():
                w("logical = blk_in_reg * I32(CHUNK) + tx + step * I32(256)")
                w("sp = sp_beg")
                w("while sp < sp_end:")
                with w.block():
                    w("lo = span_table[sp * I32(3)]")
                    w("hi = span_table[sp * I32(3) + I32(1)]")
                    w("start = span_table[sp * I32(3) + I32(2)]")
                    w("if start <= logical and logical < start + (hi - lo):")
                    with w.block():
                        w("physical = logical - start + lo")
                        w("val = cutlass.Float32(0.0)")
                        w("if is_bf16 != I32(0):")
                        with w.block():
                            w("p16 = cute.make_ptr(cutlass.BFloat16, base_addr + cutlass.Int64(physical) * cutlass.Int64(2), cute.AddressSpace.gmem, assumed_align=2)")
                            w("val = cute.make_tensor(p16, cute.make_layout((1,)))[0].to(cutlass.Float32)")
                        w("else:")
                        with w.block():
                            w("p32 = cute.make_ptr(cutlass.Float32, base_addr + cutlass.Int64(physical) * cutlass.Int64(4), cute.AddressSpace.gmem, assumed_align=4)")
                            w("val = cute.make_tensor(p32, cute.make_layout((1,)))[0]")
                        w("if not cute.math.isfinite(val):")
                        with w.block():
                            w("bad += I32(1)")
                            w("bad_at = cute.min(bad_at, physical)")
                        w("if check_neg != I32(0):")
                        with w.block():
                            w("if val < cutlass.Float32(0.0):")
                            with w.block():
                                w("negative += I32(1)")
                                w("negative_at = cute.min(negative_at, physical)")
                    w("sp += I32(1)")
            w('bad = cute.arch.warp_redux_sync(bad, kind="add")')
            w('negative = cute.arch.warp_redux_sync(negative, kind="add")')
            w('bad_at = cute.arch.warp_redux_sync(bad_at, kind="min")')
            w('negative_at = cute.arch.warp_redux_sync(negative_at, kind="min")')
            w("smem = cutlass.memory.SmemAllocator()")
            w("shared = smem.allocate_tensor(I32, cute.make_layout((8, 4)), byte_alignment=16)")
            w("if (tx & 31) == 0:")
            with w.block():
                w("w_id = tx >> 5")
                w("shared[w_id, 0], shared[w_id, 1] = bad, negative")
                w("shared[w_id, 2], shared[w_id, 3] = bad_at, negative_at")
            w("cute.arch.sync_threads()")
            w("if tx == 0:")
            with w.block():
                w("cb, cn, fb, fn = I32(0), I32(0), I32(SENTINEL), I32(SENTINEL)")
                w("for warp in cutlass.range_constexpr(8):")
                with w.block():
                    w("cb += shared[warp, 0]")
                    w("cn += shared[warp, 1]")
                    w("fb = cute.min(fb, shared[warp, 2])")
                    w("fn = cute.min(fn, shared[warp, 3])")
                w(f"{out_name}[bx, 0], {out_name}[bx, 1] = cb, cn")
                w(f"{out_name}[bx, 2], {out_name}[bx, 3] = fb, fn")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"nb = cute.size({bm_name}, mode=[0])")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[nb, 1, 1], block=[256, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
def emit_health_merge(w, ir, plan, tensors, scalars):
    mn, out_t = _find_store(ir, "health_merge")
    br_name = mn.args[0].attr[1]
    out_name = out_t.name
    w(f"SENTINEL = {HEALTH_SENTINEL}")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tx, _, _ = cute.arch.thread_idx()")
            w("bx, _, _ = cute.arch.block_idx()")
            w("I32 = cutlass.Int32")
            w("bad, negative, bad_at, negative_at = I32(0), I32(0), I32(SENTINEL), I32(SENTINEL)")
            w(f"lo = {br_name}[bx, 0]")
            w(f"hi = {br_name}[bx, 1]")
            w("i = lo + tx")
            w("while i < hi:")
            with w.block():
                w("bad += partials[i, 0]")
                w("negative += partials[i, 1]")
                w("bad_at = cute.min(bad_at, partials[i, 2])")
                w("negative_at = cute.min(negative_at, partials[i, 3])")
                w("i += I32(32)")
            w('bad = cute.arch.warp_redux_sync(bad, kind="add")')
            w('negative = cute.arch.warp_redux_sync(negative, kind="add")')
            w('bad_at = cute.arch.warp_redux_sync(bad_at, kind="min")')
            w('negative_at = cute.arch.warp_redux_sync(negative_at, kind="min")')
            w("if tx == 0:")
            with w.block():
                w(f"{out_name}[bx, 0], {out_name}[bx, 1] = bad, negative")
                w(f"{out_name}[bx, 2], {out_name}[bx, 3] = bad_at, negative_at")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"nr = cute.size({br_name}, mode=[0])")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[nr, 1, 1], block=[32, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
HEALTH_SCAN_SPEC = register(FamilySpec(
    decl=HEALTH_SCAN_DECL,
    emit_fn=emit_health_scan,
    explain_flow_fn=lambda plan: "deterministic multi-region integer health scan (8192 elems/CTA, warp redux + 8-warp smem merge)",
    explain_launch_fn=lambda plan: ", 256 threads/CTA, 1 CTA per block_meta row",
    verify_shapes_fn=lambda prog, plan: ((4, 2), (12, 2)),
    example_ext_fn=lambda ir, plan: '{"R": rows, "C": cols, "P": 2, "RM": 8, "ST": 6, "Q": 4}',
))
HEALTH_MERGE_SPEC = register(FamilySpec(
    decl=HEALTH_MERGE_DECL,
    emit_fn=emit_health_merge,
    explain_flow_fn=lambda plan: "deterministic per-region health partial merge (add, add, min, min via warp redux)",
    explain_launch_fn=lambda plan: ", 32 threads/CTA, 1 warp per region",
    verify_shapes_fn=lambda prog, plan: ((4, 2), (9, 2)),
    example_ext_fn=lambda ir, plan: '{"R": rows, "C": cols, "P": 8, "Q": 4}',
))
