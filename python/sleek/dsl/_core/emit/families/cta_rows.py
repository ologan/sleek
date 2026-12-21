# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CTA-per-row family emitter (xent, margins, mixture_loss, value_embed_mix_update)."""
from __future__ import annotations

from ... import expr as _expr
from ...base import EmitError, dt
from .common import _args, _graph_stores, _leaf_names, _params


def emit_cta_rows(w, prog, plan, tensors, scalars):
    """W2: one CTA per row (``row.threads``).  The row is read once into packed registers, chunk ``tidx + THREADS * i`` of ``VEC``
    elements each; every reduction in turn takes its thread's partial over the chunks, a warp butterfly, one slot per warp in
    shared memory and a serial combine in warp order, the next reduction's arguments reading the earlier totals; the row
    values follow, the row outputs are stored by thread 0, and a last pass maps the kept chunks into the full-size outputs.
    Every store comes after the last barrier, every read of the inputs before the first: a program may write over its input."""
    vec, cols, bfly = plan["reduce.vec"], plan["row.cols"], plan["reduce.butterfly"]
    nt = plan["row.threads"]
    inputs, stores, colreds, reds = _graph_stores(prog, plan)
    if cols is None or vec not in (4, 8) or (cols // vec) % nt:
        raise EmitError("E-PIN", f"row.threads {nt}: needs row.cols fixed, reduce.vec 4 or 8 and the row's {cols // vec if cols else '?'} chunks "
                        "a multiple of the threads", prog.where, "pin row.cols, reduce.vec 8 and a row.threads dividing the chunks")
    if any(st.sf is not None for st in stores) or colreds:
        raise EmitError("E-FAMILY", "an MX8 output or a column sum in a CTA-per-row program is not built", prog.where,
                        "one warp per row (drop row.threads)")
    offs = [16, 8, 4, 2, 1] if bfly == "down" else [1, 2, 4, 8, 16]
    rc = plan.get("row.contract")
    ckw = {"contract": str(rc).split("+")[0], "contract_sub": str(rc).endswith("+sub"), "scalar_rows": True} if rc else {"scalar_rows": True}
    for r in reds:
        if r.op not in ("rsum", "rmean", "rmax", "rmin"):
            raise EmitError("E-FAMILY", f"{r.op} in a CTA-per-row program: rsum, rmean, rmax or rmin", r.where, "ex.sum / ex.mean / ex.max / ex.min")
    rootnodes = [st.node for st in stores]
    allnodes = _expr.nodes_of(rootnodes)
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("R", "C")]
    col_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("C",)]
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("R",)]
    full_out = [(st.node, st.out) for st in stores if st.node.kind == "full"]
    row_out = [(st.node, st.out) for st in stores if st.node.kind == "row"]
    first = full_in[0]
    names = _leaf_names(prog, "row", lambda g: f"ld_{g.name}", inputs=inputs)
    names["%colidx"] = "colv.load()"
    for g in row_in:
        if g.dtype.name in ("int32", "int64"):
            names[g.name] = f"rv_{g.name}"
    w(f"THREADS = {nt}")
    w(f"WARPS = {nt // 32}")
    w(f"VEC = {vec}  # elements per thread per chunk")
    w(f"BUTTERFLY = {tuple(offs)}  # reduce.butterfly {bfly!r}")
    w(f"COLS = {cols}  # row.cols: the row length, compiled in")
    w(f"CHUNKS = {cols // vec}")
    w(f"ITERS = {cols // vec // nt}  # chunks per thread")
    w("")
    w("")
    opname = {"rsum": ("cutlass.Float32(0.0)", "{a} + {b}", "ADD"), "rmean": ("cutlass.Float32(0.0)", "{a} + {b}", "ADD"),
              "rmax": ("cutlass.Float32(float('-inf'))", "cute.arch.fmax({a}, {b})", "MAX"),
              "rmin": ("cutlass.Float32(float('inf'))", "cute.arch.fmin({a}, {b})", "MIN")}
    uses_col = any(n.op == "colidx" for n in allnodes)

    def ready(n, memo):
        """A row value whose reductions are all in ``memo``."""
        return all(id(m) in memo for m in _expr.nodes_of(n) if m.op in _expr.ROWRED)

    def row_values(memo):
        for n in allnodes:
            if n.kind == "row" and n.op not in _expr.LEAVES and n.op not in _expr.ROWRED and id(n) not in memo and ready(n, memo) \
                    and any(m.op in _expr.ROWRED for m in _expr.nodes_of(n)):     # a value of no reduction is written where it is used
                lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                for ln in lines:
                    w(ln)

    def chunk_head():
        w("chunk = tidx + THREADS * i")
        for j in range(len(segnodes)):
            w(f"seg{j} = segs{j}[i].load()")
        for g in full_in:
            w(f"ld_{g.name} = k_{g.name}[i].load()")
        for g in col_in:
            w(f"ld_{g.name} = k_{g.name}[i].load()")
        if uses_col:
            w("colv = cute.make_rmem_tensor((VEC,), cutlass.Int32)")
            w("for e in cutlass.range_constexpr(VEC):")
            w("    colv[e] = chunk * VEC + e")

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("row, _, _ = cute.arch.block_idx()")
            w("warp, lane = tidx // 32, tidx % 32")
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_wait()")
            w("smem = cutlass.utils.SmemAllocator()")
            w(f"sRed = smem.allocate_tensor(cutlass.Float32, cute.make_layout(({max(len(reds), 1)} * WARPS,)), byte_alignment=4)")
            segnodes = []
            for n in allnodes:                              # W2: a segment sum of the row, one per source
                if n.op == "segsum" and all(n is not m for m in segnodes):
                    segnodes.append(n)
            seg_of = {id(n): f"seg{j}" for j, n in enumerate(segnodes)}
            has_rat = any(n.op == "rat" for n in allnodes)
            def _emit_row_scalars():
                for g in scalars:
                    if g.kind == "dscalar":
                        w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
                for g in row_in:
                    w(f"rv_{g.name} = {g.name}[row].to(cutlass.Int32)" if g.dtype in (dt.i32, dt.i64) else f"rv_{g.name} = {g.name}[row]")
            memo = {}
            if not segnodes or has_rat:
                _emit_row_scalars()
                for n in allnodes:                              # an element read at an index, before any barrier
                    if n.op == "rat":
                        lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                        for ln in lines:
                            w(ln)
            if segnodes:
                if any(len(n.args) > 1 for n in segnodes):
                    raise EmitError("E-EXPR-SEG", "ex.segsum with an init in a CTA-per-row program: not built", prog.where, "ex.segsum(x)")
                off0 = next(g for g in inputs if g.seg).seg[0]
                w(f"seg_lo = {off0}[row].to(cutlass.Int32)")
                w(f"seg_hi = {off0}[row + 1].to(cutlass.Int32)")
                w("if seg_lo < seg_hi:       # an absent row keeps its in-place outputs, zeros the rest")
                w.ind += 1
            for g in full_in:
                w(f"g_{g.name} = cute.zipped_divide({g.name}[row, None], (VEC,))")
                w(f"k_{g.name} = []")
            for g in col_in:
                w(f"g_{g.name} = cute.zipped_divide({g.name}, (VEC,))")
                w(f"k_{g.name} = []")
            # Fuse ex.segsum sources that share (offsets, pos) into one loop over p (loads pos[p] once, bit-identical order).
            seg_groups = []
            for j, n in enumerate(segnodes):
                src = n.args[0].attr[1]
                gs = next(g for g in inputs if g.name == src)
                w(f"segs{j} = []")
                grp_hit = next((g for g in seg_groups if g[0] == gs.seg), None)
                if grp_hit is None:
                    seg_groups.append((gs.seg, [(j, src)]))
                else:
                    grp_hit[1].append((j, src))
            for (offs_name, pos_name), members in seg_groups:
                w("for i in cutlass.range_constexpr(ITERS):")
                with w.block():
                    for j, _ in members:
                        for ej in range(vec):
                            w(f"sa{j}_{ej} = cutlass.Float32(0.0)")
                    lo_v = "seg_lo" if offs_name == off0 else f"{offs_name}[row].to(cutlass.Int32)"
                    hi_v = "seg_hi" if offs_name == off0 else f"{offs_name}[row + 1].to(cutlass.Int32)"
                    w(f"for p in cutlass.range({lo_v}, {hi_v}):")
                    with w.block():
                        w(f"prow = {pos_name}[p].to(cutlass.Int32)")
                        for j, src in members:
                            w(f"rs{j} = cute.make_rmem_tensor((VEC,), {src}.element_type)")
                            w(f"cute.autovec_copy(cute.zipped_divide({src}[prow, None], (VEC,))[None, tidx + THREADS * i], rs{j})")
                            w(f"rv{j} = rs{j}.load().to(cutlass.Float32)")
                            for ej in range(vec):
                                w(f"sa{j}_{ej} = sa{j}_{ej} + rv{j}[{ej}]")
                    for j, _ in members:
                        w(f"sacc{j} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                        for ej in range(vec):
                            w(f"sacc{j}[{ej}] = sa{j}_{ej}")
                        w(f"segs{j}.append(sacc{j})")
            if segnodes and not has_rat:
                _emit_row_scalars()
            for n in segnodes:
                memo[id(n)] = seg_of[id(n)]
            w("for i in cutlass.range_constexpr(ITERS):")
            with w.block():
                for g in full_in:
                    w(f"rx_{g.name} = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                    w(f"cute.autovec_copy(g_{g.name}[None, tidx + THREADS * i], rx_{g.name})")
                    w(f"k_{g.name}.append(rx_{g.name})")
                for g in col_in:
                    w(f"rx_{g.name} = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")
                    w(f"cute.autovec_copy(g_{g.name}[None, tidx + THREADS * i], rx_{g.name})")
                    w(f"k_{g.name}.append(rx_{g.name})")
            row_values(memo)
            pending = list(enumerate(reds))
            while pending:                                  # the reductions that wait for no other one share one barrier
                level = [(k, r) for k, r in pending if ready(r.args[0], memo)]
                assert level, "a reduction that waits for itself"
                pending = [(k, r) for k, r in pending if (k, r) not in level]
                for k, r in level:
                    init, comb, red = opname[r.op]
                    w(f"acc{k} = {init}")
                    w("for i in cutlass.range_constexpr(ITERS):")
                    with w.block():
                        chunk_head()
                        cm = dict(memo)
                        lines, val = _expr.emit_tensorssa_lines(r.args[0], names, cm, "p", **ckw)
                        for ln in lines:
                            w(ln)
                        w(f"acc{k} = " + comb.format(a=f"acc{k}", b=f"({val}).reduce(cute.ReductionOp.{red}, {init}, 0)"))
                    for off in offs:
                        w(f"acc{k} = " + comb.format(a=f"acc{k}", b=f"cute.arch.shuffle_sync_bfly(acc{k}, offset={off})"))
                    w("if lane == 0:")
                    w(f"    sRed[{k} * WARPS + warp] = acc{k}")
                w("cute.arch.sync_threads()")
                for k, r in level:
                    init, comb, red = opname[r.op]
                    w(f"tot{k} = sRed[{k} * WARPS]")
                    w("for wi in cutlass.range_constexpr(1, WARPS):")
                    w(f"    tot{k} = " + comb.format(a=f"tot{k}", b=f"sRed[{k} * WARPS + wi]"))
                    if r.op == "rmean":
                        w(f"tot{k} = tot{k} * cutlass.Float32({(1.0 / float(cols))!r})")
                    memo[id(r)] = f"tot{k}"
                row_values(memo)
            row_values(memo)
            for nd, o in row_out:
                lines, val = _expr.emit_tensorssa_lines(nd, names, memo, "r", **ckw)
                for ln in lines:
                    w(ln)
                w("if tidx == 0:")
                w(f"    {o.name}[row{'' if o.column < 0 else f', {o.column}'}] = ({val}).to({o.name}.element_type)")
            if full_out:
                w("for i in cutlass.range_constexpr(ITERS):")
                with w.block():
                    chunk_head()
                    cm = dict(memo)
                    for nd, o in full_out:
                        lines, val = _expr.emit_tensorssa_lines(nd, names, cm, "t", **ckw)
                        for ln in lines:
                            w(ln)
                        w(f"ro_{o.name} = cute.make_rmem_tensor((VEC,), {o.name}.element_type)")
                        w(f"ro_{o.name}.store(({val}).to({o.name}.element_type))")
                        w(f"cute.autovec_copy(ro_{o.name}, cute.zipped_divide({o.name}[row, None], (VEC,))[None, chunk])")
            if segnodes:
                w.ind -= 1
                w("else:")
                with w.block():
                    w("pass")
                    plain = [(nd, o) for nd, o in row_out + full_out if o.name not in {a for a, _ in prog.inplace}]
                    if any(nd.kind == "full" for nd, o in plain):
                        raise EmitError("E-EXPR-SEG", "an absent row's full-size output that is not in place: not built", prog.where,
                                        "an in-place output")
                    w("if tidx == 0:")
                    with w.block():
                        w("pass")
                        for nd, o in plain:
                            w(f"{o.name}[row{'' if o.column < 0 else f', {o.column}'}] = cutlass.Float32(0.0).to({o.name}.element_type)")
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            pdl_kw = ", use_pdl=True" if plan.get("pdl") else ""
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size({first.name}, mode=[0]), 1, 1], block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")
