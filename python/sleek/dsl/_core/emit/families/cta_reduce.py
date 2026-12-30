# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Streamed and tiled CTA reduction emitters (CUB pilot DeviceReduce, mean_loss, delta_sum)."""
from __future__ import annotations

from ... import expr as _expr
from ...base import EmitError, dt
from .common import (
    _args,
    _check_unhandled_aux_2d,
    _graph_stores,
    _is_row_broadcast_2d,
    _leaf_names,
    _params,
    _row_read_expr,
    _size_hints_map,
)


def emit_cta_tile(w, prog, plan, tensors, scalars):
    """CUB pilot, steps 2a-2c (``reduce.tile`` + ``row.stream``): CUB-13.4's ``DeviceReduce`` for ``f32`` / ``i32`` / ``u32``
    sum, min and max, one CTA per row (single-tile) or CTA b strip-mining tiles b, b + G, ... (two-phase ``reduce.ctas``).
    Uses a flat 1-D unit-stride CuTe layout (no 2-D row-stride arithmetic), guards the tail loop on full-tile multiples,
    folds ``f32`` sum by CUB's ``ThreadReduceBinaryTree``, uses CUB's ``cuda::minimum`` / ``maximum`` (``fmin`` / ``fmax``,
    NaN loses to a number) for ``f32`` min / max, and uses hardware ``warp_redux_sync`` for ``i32`` / ``u32``."""
    vec, nt, tile = plan["reduce.vec"], plan["row.threads"], plan["reduce.tile"]
    inputs, stores, colreds, reds = _graph_stores(prog, plan)
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores] + [cr.node for cr in colreds], size_hints, prog.where)
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints))]
    if vec not in (1, 2, 4, 8) or tile % vec:
        raise EmitError("E-PIN", "reduce.tile: reduce.vec 1, 2, 4 or 8 dividing it", prog.where, "reduce.vec 2, reduce.tile 16")
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("R", "C")]
    if len(reds) != 1 or reds[0].op not in ("rsum", "rmin", "rmax") or len(full_in) != 1 \
            or any(st.sf is not None for st in stores) \
            or colreds or any(st.node.kind != "row" for st in stores):
        raise EmitError("E-FAMILY", "reduce.tile: one sum / min / max of one input, row values stored", prog.where,
                        "ex.sum(x), ex.min(x) or ex.max(x) of a single input")
    leaf = reds[0].args[0]
    if leaf.op == "cast" and leaf.args and leaf.args[0].op == "in":
        leaf = leaf.args[0]
    if leaf.op != "in" or leaf.attr[1] != full_in[0].name:
        raise EmitError("E-FAMILY", "reduce.tile reduces the input itself (an elementwise transform is not built)",
                        reds[0].where, "ex.sum(x), ex.min(x) or ex.max(x)")
    g = full_in[0]
    if g.dtype not in (dt.f32, dt.i32, dt.u32):
        raise EmitError("E-DTYPE", f"reduce.tile on {g.dtype}: f32, i32 or u32 only", prog.where, "F32, I32 or U32")
    rop = reds[0].op
    ct = f"cutlass.{g.dtype.cutlass}"
    is_f32 = g.dtype == dt.f32
    use_tree = is_f32 and rop == "rsum"
    ident = {
        (dt.f32, "rsum"): "cutlass.Float32(float('-0.0'))",
        (dt.f32, "rmin"): "cutlass.Float32(float('nan'))",
        (dt.f32, "rmax"): "cutlass.Float32(float('nan'))",
        (dt.i32, "rsum"): "cutlass.Int32(0)",
        (dt.i32, "rmin"): "cutlass.Int32(2147483647)",
        (dt.i32, "rmax"): "cutlass.Int32(-2147483648)",
        (dt.u32, "rsum"): "cutlass.Uint32(0)",
        (dt.u32, "rmin"): "cutlass.Uint32(4294967295)",
        (dt.u32, "rmax"): "cutlass.Uint32(0)",
    }[(g.dtype, rop)]
    redux_kind = {
        (dt.i32, "rsum"): "add", (dt.i32, "rmin"): "min", (dt.i32, "rmax"): "max",
        (dt.u32, "rsum"): "add", (dt.u32, "rmin"): "umin", (dt.u32, "rmax"): "umax",
    }.get((g.dtype, rop))

    def comb(a, b):
        if rop == "rsum":
            return f"{a} + {b}"
        if is_f32:
            return f"cute.arch.f{'min' if rop == 'rmin' else 'max'}({a}, {b})"
        cmp = "<" if rop == "rmin" else ">"
        return f"{ct}(cutlass.select_({b} {cmp} {a}, {b}, {a}))"

    row_out = [(st.node, st.out) for st in stores]
    names = _leaf_names(prog, "row", lambda gg: f"ld_{gg.name}", inputs=inputs)
    ckw = {"scalar_rows": True}
    vl = tile // vec
    cta = bool(plan.get("reduce.ctas"))
    part = next((st.out for st in stores if st.out.cta), None)
    w(f"THREADS = {nt}")
    w(f"WARPS = {nt // 32}")
    w(f"VEC = {vec}  # reduce.vec: adjacent elements a thread loads at a time")
    w(f"TILE_ITEMS = {tile}  # reduce.tile: items a thread folds per tile")
    w(f"TILE = THREADS * TILE_ITEMS")
    w("")
    if use_tree:
        w("")
        w("def _tree(vals):")
        w("    \"\"\"CUB's ThreadReduceBinaryTree over the thread's items (trace time): pairs at stride 1, 2, 4, ... left to right.\"\"\"")
        w("    arr = list(vals)")
        w("    step = 1")
        w("    while step < len(arr):")
        w("        for a in range(0, len(arr) - step, 2 * step):")
        w("            arr[a] = arr[a] + arr[a + step]")
        w("        step *= 2")
        w("    return arr[0]")
        w("")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            if cta:
                w("bid, _, _ = cute.arch.block_idx()")
                w("row = 0              # one row: the CTAs strip-mine it")
            else:
                w("row, _, _ = cute.arch.block_idx()")
            w("warp, lane = tidx // 32, tidx % 32")
            w("smem = cutlass.utils.SmemAllocator()")
            w(f"sRed = smem.allocate_tensor({ct}, cute.make_layout((WARPS,)), byte_alignment=4)")
            for sg in scalars:
                if sg.kind == "dscalar":
                    w(f"{sg.name}_dv = {sg.name}[0]  # a device scalar: one FP32 read when the kernel runs")
            w(f"n = cute.size({g.name}, mode=[1])")
            w(f"s_{g.name} = cute.make_tensor({g.name}.iterator, cute.make_layout((n,), stride=(1,)))  # flat 1-D unit-stride view (no 2-D row stride)")
            w(f"g_{g.name} = cute.zipped_divide(s_{g.name}, (VEC,))")
            w("ntile = n // TILE")
            w(f"acc = {ident}")
            if cta:
                w(f"nb = cute.size({part.name}, mode=[0])         # the CTAs: CTA b takes the tiles b, b + nb, ...")

            def load_tile(chunk_base, first_tile):
                if use_tree:
                    its = "its0" if first_tile else "its1"
                    w(f"{its} = []")
                    w(f"for j in cutlass.range_constexpr({vl}):")
                    with w.block():
                        w(f"rx = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(g_{g.name}[None, {chunk_base} + j * THREADS + tidx], rx)")
                        w(f"lv = rx.load().to({ct})")
                        w("for k in cutlass.range_constexpr(VEC):")
                        w(f"    {its}.append(lv[k])")
                    w(f"acc = _tree({its})" if first_tile else f"acc = _tree([acc] + {its})")
                else:
                    w(f"for j in cutlass.range_constexpr({vl}):")
                    with w.block():
                        w(f"rx = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(g_{g.name}[None, {chunk_base} + j * THREADS + tidx], rx)")
                        w(f"lv = rx.load().to({ct})")
                        w("for k in cutlass.range_constexpr(VEC):")
                        if first_tile:
                            w("    if cutlass.const_expr(j == 0 and k == 0):")
                            w("        acc = lv[k]")
                            w("    else:")
                            w(f"        acc = {comb('acc', 'lv[k]')}")
                        else:
                            w(f"    acc = {comb('acc', 'lv[k]')}")

            if not cta:
                w("if n <= THREADS:                               # fast path for small vectors & 2nd-phase partials (<= 256/512)")
                with w.block():
                    w("if tidx < n:")
                    w(f"    acc = s_{g.name}[tidx].to({ct})")
                w("else:")
                ctx_main = w.block()
                ctx_main.__enter__()
            else:
                ctx_main = None
            w("if bid < ntile:                               # the thread's first tile seeds the accumulator" if cta else
              "if ntile > 0:                                 # the thread's first tile seeds the accumulator")
            with w.block():
                load_tile(f"bid * (THREADS * {vl})" if cta else "0", True)
                w("for t in cutlass.range(bid + nb, ntile, nb):" if cta else "for t in cutlass.range(1, ntile):")
                with w.block():
                    load_tile(f"t * (THREADS * {vl})", False)
            w("base = ntile * TILE")
            if cta:                                      # the partial tile (after the full ones) belongs to CTA ntile % nb
                w("if base < n and bid == ntile % nb:")
            else:
                w("if base < n:")
            with w.block():
                w("for j in cutlass.range_constexpr(TILE_ITEMS):   # the tail: one element at a time")
                with w.block():
                    w("i = base + j * THREADS + tidx")
                    w("if i < n:")
                    w(f"    v_t = s_{g.name}[i].to({ct})")
                    w(f"    acc = {comb('acc', 'v_t')}")
            if ctx_main is not None:
                ctx_main.__exit__(None, None, None)
            if redux_kind is not None:
                w(f"tp0 = {ct}(cute.arch.warp_redux_sync(acc, kind={redux_kind!r}))")
            else:
                w("tp0 = acc")
                for off in (1, 2, 4, 8, 16):
                    w(f"tp0 = {comb('tp0', f'cute.arch.shuffle_sync_bfly(tp0, offset={off})')}")
            w("if lane == 0:")
            w("    sRed[warp] = tp0")
            w("cute.arch.sync_threads()")
            w("if tidx == 0:")
            memo = {}
            with w.block():
                for rg in row_in:
                    w(f"rv_{rg.name} = {_row_read_expr(rg, size_hints)}")
                w("tot0 = sRed[0]")
                w("for wi in cutlass.range_constexpr(1, WARPS):")
                w("    v_w = sRed[wi]")
                w(f"    tot0 = {comb('tot0', 'v_w')}")
                memo[id(reds[0])] = "tot0"
                for nd, o in row_out:
                    lines, val = _expr.emit_tensorssa_lines(nd, names, memo, "r", **ckw)
                    for ln in lines:
                        w(ln)
                    w(f"{o.name}[{'bid' if o.cta else 'row'}] = ({val}).to({o.name}.element_type)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size({part.name if cta else g.name}, mode=[0]), 1, 1], block=[THREADS, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")


def emit_cta_stream(w, prog, plan, tensors, scalars):
    """W3: one CTA per row, the row streamed (``row.threads`` + ``row.stream``): any row length, nothing kept, row outputs only.  Thread t adds the
    chunks t, t + THREADS, ... of ``reduce.vec`` elements in turn (each chunk reduced by ``TensorSSA.reduce``, or with ``reduce.slots`` every
    element into its own accumulator and the accumulators then combined pairwise: (a0 + a1) + (a2 + a3)); a warp butterfly
    (``reduce.butterfly``); one slot per warp in shared memory; thread 0 adds the slots in warp order from zero."""
    vec, cols, bfly, nt = plan["reduce.vec"], plan["row.cols"], plan["reduce.butterfly"], plan["row.threads"]
    slots = bool(plan.get("reduce.slots"))
    inputs, stores, colreds, reds = _graph_stores(prog, plan)
    if vec not in (1, 2, 4, 8) or (slots and vec == 1) or (cols is not None and cols % vec):
        raise EmitError("E-PIN", f"row.stream: reduce.vec 1, 2, 4 or 8 (reduce.slots needs 2 or more), row.cols a multiple of it", prog.where, "reduce.vec 4")
    if any(st.sf is not None for st in stores) or colreds or any(st.node.kind != "row" for st in stores):
        raise EmitError("E-FAMILY", "a streamed row program stores row values only", prog.where, "row.threads without row.stream")
    for r in reds:
        if r.op != "rsum":
            raise EmitError("E-FAMILY", f"{r.op} in a streamed row program: rsum", r.where, "ex.sum")
    offs = [16, 8, 4, 2, 1] if bfly == "down" else [1, 2, 4, 8, 16]
    rc = plan.get("row.contract")
    ckw = {"contract": str(rc).split("+")[0], "contract_sub": str(rc).endswith("+sub"), "scalar_rows": True} if rc else {"scalar_rows": True}
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("R", "C")]
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores] + [cr.node for cr in colreds], size_hints, prog.where)
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints))]
    row_out = [(st.node, st.out) for st in stores]
    first = full_in[0]
    names = _leaf_names(prog, "row", lambda g: f"ld_{g.name}", inputs=inputs)
    w(f"THREADS = {nt}")
    w(f"WARPS = {nt // 32}")
    w(f"VEC = {vec}  # elements per thread per chunk")
    w(f"BUTTERFLY = {tuple(offs)}  # reduce.butterfly {bfly!r}")
    if cols is not None:
        w(f"COLS = {cols}  # row.cols: the row length, compiled in")
    w("")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("row, _, _ = cute.arch.block_idx()")
            w("warp, lane = tidx // 32, tidx % 32")
            w("smem = cutlass.utils.SmemAllocator()")
            w(f"sRed = smem.allocate_tensor(cutlass.Float32, cute.make_layout(({max(len(reds), 1)} * WARPS,)), byte_alignment=4)")
            for g in scalars:
                if g.kind == "dscalar":
                    w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
            for g in row_in:
                w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
            for g in full_in:
                if vec == 1:                                 # the row as a vector: its elements are read in place
                    # the whole tensor as a vector of unit stride, indexed by the row's offset (32-bit, once) plus the chunk: the address is one
                    # signed 32-bit index times the element size plus a loop-invariant pointer (as a hand kernel's flat vector), not a 64-bit
                    # row-stride product re-added for every load.  Needs rows * row stride below 2^31 elements.
                    w(f"off_{g.name} = cute.crd2idx((row, 0), {g.name}.layout).to(cutlass.Int32)")
                    w(f"rr_{g.name} = cute.make_tensor({g.name}.iterator, cute.make_layout(cute.size({g.name})))")
                else:
                    w(f"g_{g.name} = cute.zipped_divide({g.name}[row, None], (VEC,))")
            nch = f"COLS // VEC" if cols is not None else f"cute.size({first.name}, mode=[1]) // VEC"
            memo = {}
            pair_reds = (vec == 2 and not slots and reds
                         and all(r.args[0].op in ("even", "odd") and r.args[0].args[0].op == "in" for r in reds))
            if pair_reds:
                for k in range(len(reds)):
                    w(f"acc{k} = cutlass.Float32(0.0)")
                w(f"for chunk in cutlass.range(tidx, {nch}, THREADS):")
                with w.block():
                    for g in full_in:
                        w(f"rx_{g.name} = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(g_{g.name}[None, chunk], rx_{g.name})")
                    for k, r in enumerate(reds):
                        gn = r.args[0].args[0].attr[1]
                        idx = 0 if r.args[0].op == "even" else 1
                        w(f"acc{k} = acc{k} + rx_{gn}[{idx}].to(cutlass.Float32)")
                for k in range(len(reds)):
                    w(f"tp{k} = acc{k}")
                    for off in offs:
                        w(f"tp{k} = tp{k} + cute.arch.shuffle_sync_bfly(tp{k}, offset={off})")
                    w("if lane == 0:")
                    w(f"    sRed[{k} * WARPS + warp] = tp{k}")
            else:
                for k, r in enumerate(reds):
                    if slots:
                        w(f"acc{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                        w(f"acc{k}.fill(0.0)")
                    else:
                        w(f"acc{k} = cutlass.Float32(0.0)")
                    w(f"for chunk in cutlass.range(tidx, {nch}, THREADS):")
                    with w.block():
                        for g in full_in:
                            if vec == 1:                         # one element: read it where it is
                                w(f"ld_{g.name} = rr_{g.name}[off_{g.name} + chunk]")
                                continue
                            w(f"rx_{g.name} = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(g_{g.name}[None, chunk], rx_{g.name})")
                            w(f"ld_{g.name} = rx_{g.name}.load()")
                        lines, val = _expr.emit_tensorssa_lines(r.args[0], names, {}, "p", **ckw)
                        for ln in lines:
                            w(ln)
                        if slots:
                            w("for e in cutlass.range_constexpr(VEC):")
                            w(f"    acc{k}[e] = acc{k}[e] + ({val})[e]")
                        elif vec > 1:
                            w(f"acc{k} = acc{k} + ({val}).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)")
                        else:
                            w(f"acc{k} = acc{k} + {val}")
                    if slots:                                    # the accumulators combined pairwise: ((a0 + a1) + (a2 + a3)) for four
                        terms = [f"acc{k}[{e}]" for e in range(vec)]
                        while len(terms) > 1:
                            terms = [f"({terms[i]} + {terms[i + 1]})" for i in range(0, len(terms), 2)]
                        w(f"tp{k} = {terms[0]}")
                    else:
                        w(f"tp{k} = acc{k}")
                    for off in offs:
                        w(f"tp{k} = tp{k} + cute.arch.shuffle_sync_bfly(tp{k}, offset={off})")
                    w("if lane == 0:")
                    w(f"    sRed[{k} * WARPS + warp] = tp{k}")
            w("cute.arch.sync_threads()")
            w("if tidx == 0:                                 # thread 0 adds the warps' slots in order and stores")
            with w.block():
                for k, r in enumerate(reds):
                    w(f"tot{k} = cutlass.Float32(0.0)")
                    w("for wi in cutlass.range_constexpr(WARPS):")
                    w(f"    tot{k} = tot{k} + sRed[{k} * WARPS + wi]")
                    memo[id(r)] = f"tot{k}"
                for nd, o in row_out:
                    lines, val = _expr.emit_tensorssa_lines(nd, names, memo, "r", **ckw)
                    for ln in lines:
                        w(ln)
                    w(f"{o.name}[row{'' if o.column < 0 else f', {o.column}'}] = ({val}).to({o.name}.element_type)")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size({first.name}, mode=[0]), 1, 1], block=[THREADS, 1, 1], stream=stream)")
        w("")
        w("return host")
    w("")
    w("")
