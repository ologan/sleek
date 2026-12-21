# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Map family emitters: elementwise maps, row-image MX8 quantisers, and column-image MX8 quantisers."""
from __future__ import annotations

from ... import expr as _expr
from ...base import EmitError, dt
from .common import _args, _graph_stores, _leaf_names, _params


def _mx_fmt_info(dtype):
    if dtype == dt.e5m2:
        return "RCP57344", "1.0 / 57344.0", "False", True
    return "RCP448", "1.0 / 448.0", "True", False


def _emit_mx_rescale(w, b_var, sc_var, is_e5m2, ind=""):
    if is_e5m2:
        pfx = sc_var.replace("[", "_").replace("]", "")
        w(f"{ind}{pfx}_u8 = cutlass.Uint8((cutlass.Uint32(254) - {b_var}) & cutlass.Uint32(0xFF))")
        w(f"{ind}{pfx}_e8 = cute.make_rmem_tensor((1,), cutlass.Uint8)")
        w(f"{ind}{pfx}_e8[0] = {pfx}_u8")
        w(f"{ind}{sc_var} = cute.arch.fmin(cute.recast_tensor({pfx}_e8, cutlass.Float8E8M0FNU)[0].to(cutlass.Float32), cutlass.Float32(3.4028234663852886e+38))")
    else:
        w(f"{ind}{sc_var} = cutlass.select_({b_var} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),   # every code the E4M3 NaN")
        w(f"{ind}                          (cutlass.Uint32(254) - {b_var}) << 23).bitcast(cutlass.Float32)")


def emit_map_cols(w, prog, plan, tensors, scalars):
    """The column image. Four lanes per (32-row block, 8 adjacent columns), 8 rows each: a lane
    loads its rows' 8 columns (16 B), evaluates the values, takes the per-column maxima, meets its three neighbours in two
    butterfly steps, derives the 8 scales, stores its own rows' codes (8 B) and, the
    first lane, the 8 scale bytes at the 128 x 4 blocked offset of (column, row block)."""
    inputs, stores, _, _ = _graph_stores(prog, plan)
    has_e4m3 = any(st.sf is not None and st.out.dtype == dt.e4m3 for st in stores)
    has_e5m2 = any(st.sf is not None and st.out.dtype == dt.e5m2 for st in stores)
    if has_e4m3:
        w("RCP448 = cutlass.Float32(1.0 / 448.0)  # the MX8 rule: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448)))")
    if has_e5m2:
        w("RCP57344 = cutlass.Float32(1.0 / 57344.0)  # MX8-E5M2: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/57344)))")
    w("LANES = 4  # col.lanes: lanes per (32-row block, 8 columns), 8 rows each")
    mc = plan.get("map.cols")
    if mc is not None:
        w(f"GROUPS = {mc // 8}  # map.cols: compiled-in column groups")
    w("")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            first = next(g for g in inputs if g.role == "input" and g.dims == ("R", "C"))
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("idx = bidx * THREADS + tidx")
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_wait()")
            for g in scalars:
                if g.kind == "dscalar":
                    w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
            w(f"c_rows = cute.size({first.name}, mode=[0])")
            w("groups = GROUPS" if mc is not None else "groups = cute.size(" + first.name + ", mode=[1]) // 8")
            w("if idx < (c_rows // 32) * groups * LANES:")
            with w.block():
                w("c_lane = idx & 3")
                w("c_g = idx >> 2")
                w("rb = c_g // groups")
                w("cg = c_g - rb * groups")
                w("rk = (c_rows // 32 + 3) // 4")
                w("row0 = rb * 32 + c_lane * 8")
                w("grp = cg")
                for g in inputs:
                    if g.role == "input" and g.kind == "data" and g.dims == ("R", "C"):
                        w(f"sg_{g.name} = {g.name}.stride[0] // 8")
                        w(f"g_{g.name} = cute.zipped_divide(cute.make_tensor({g.name}.iterator, cute.make_layout((c_rows * {g.name}.stride[0],), stride=(1,))), (8,))")
                for st in stores:
                    o = st.out
                    w(f"sg_{o.name} = {o.name}.stride[0] // 8")
                    w(f"g_{o.name} = cute.zipped_divide(cute.make_tensor({o.name}.iterator, cute.make_layout((c_rows * {o.name}.stride[0],), stride=(1,))), (8,))")
                    w(f"rf_{o.name} = []")
                    w(f"am_{o.name} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                    w("for e in cutlass.range_constexpr(8):")
                    w(f"    am_{o.name}[e] = cutlass.Float32(0.0)")
                w("for r in cutlass.range_constexpr(8):")
                with w.block():
                    w("row = row0 + r")
                    for g in inputs:
                        if g.role != "input" or g.kind != "data":
                            continue
                        if g.dims == ("R", "C"):
                            w(f"rx_{g.name} = cute.make_rmem_tensor((8,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(g_{g.name}[None, row * sg_{g.name} + grp], rx_{g.name})")
                        elif g.dims == ("C",):
                            w(f"rx_{g.name} = cute.make_rmem_tensor((8,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(cute.zipped_divide({g.name}, (8,))[None, grp], rx_{g.name})")
                        else:
                            w(f"rv_{g.name} = {g.name}[row]")
                    names = _leaf_names(prog, "map", lambda g: f"rx_{g.name}.load()", inputs=inputs)
                    memo = {}
                    ckw = ({"contract": str(plan["map.contract"]).split("+")[0], "contract_sub": str(plan["map.contract"]).endswith("+sub"), "scalar_rows": True}
                           if plan.get("map.contract") else {})
                    for st in stores:
                        o = st.out
                        lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "t", **ckw)
                        for ln in lines:
                            w(ln)
                        w(f"rt_{o.name} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                        w(f"rt_{o.name}.store(({val}){'' if st.node.dtype == dt.f32 else '.to(cutlass.Float32)'})")
                        rcp_nm, _, nan_s, _ = _mx_fmt_info(o.dtype)
                        w(f"for e in cutlass.range_constexpr(8):")
                        w(f"    am_{o.name}[e] = cute.arch.fmax(am_{o.name}[e], cute.math.absf(rt_{o.name}[e]), nan={nan_s})")
                        w(f"rf_{o.name}.append(rt_{o.name})")
                for st in stores:
                    o, sf = st.out, st.sf
                    n = o.name
                    rcp_nm, _, nan_s, is_e5m2 = _mx_fmt_info(o.dtype)
                    w("for e in cutlass.range_constexpr(8):")
                    w("    for off in (1, 2):")
                    w(f"        am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.arch.shuffle_sync_bfly(am_{n}[e], offset=off), nan={nan_s})")
                    w(f"sb_{n} = []")
                    w(f"rs_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                    w("for e in cutlass.range_constexpr(8):")
                    with w.block():
                        w(f"b = cutlass.Uint32(cutlass.Float8E8M0FNU(am_{n}[e] * {rcp_nm}).bitcast(cutlass.Uint8))")
                        _emit_mx_rescale(w, "b", f"rs_{n}[e]", is_e5m2)
                        w(f"sb_{n}.append(b)")
                    w("for r in cutlass.range_constexpr(8):")
                    with w.block():
                        w(f"rq_{n} = cute.make_rmem_tensor((8,), {n}.element_type)")
                        w(f"rq_{n}.store((rf_{n}[r].load() * rs_{n}.load()).to({n}.element_type))")
                        w(f"cute.autovec_copy(rq_{n}, g_{n}[None, (row0 + r) * sg_{n} + grp])")
                    w("if c_lane == 0:")
                    with w.block():
                        w("for e in cutlass.range_constexpr(8):")
                        with w.block():
                            w("mn = cg * 8 + e")
                            w(f"{sf.name}[((mn // 128) * rk + rb // 4) * 512 + (mn % 32) * 16 + ((mn // 32) % 4) * 4 + rb % 4] = "
                              f"sb_{n}[e].to(cutlass.Uint8)")
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"total = (cute.size({first.name}, mode=[0]) // 32) * (cute.size({first.name}, mode=[1]) // 8) * LANES")
            pdl_kw = ", use_pdl=True" if plan.get("pdl") else ""
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.ceil_div(total, THREADS), 1, 1], "
              f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")


def emit_map(w, prog, plan, tensors, scalars):
    e = plan["elems_per_thread"]
    inputs, stores, _, _ = _graph_stores(prog, plan)
    has_e4m3 = any(st.sf is not None and st.out.dtype == dt.e4m3 for st in stores)
    has_e5m2 = any(st.sf is not None and st.out.dtype == dt.e5m2 for st in stores)
    if has_e4m3:
        w("RCP448 = cutlass.Float32(1.0 / 448.0)  # the MX8 rule: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448)))")
    if has_e5m2:
        w("RCP57344 = cutlass.Float32(1.0 / 57344.0)  # MX8-E5M2: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/57344)))")
    w(f"ELEMS = {e}  # elements per thread (one row's contiguous group)")
    mc = plan.get("map.cols")
    if mc is not None:
        w(f"GROUPS = {mc // e}  # map.cols: compiled-in groups per row")
    w("")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            first = next((g for g in inputs if g.role == "input" and g.dims == ("R", "C")), None)
            if first is not None:
                rows_x, cols_x = f"cute.size({first.name}, mode=[0])", f"cute.size({first.name}, mode=[1])"
            elif any(g.seg for g in inputs):          # W2: only a segmented source: the rows are its segments
                sg = next(g for g in inputs if g.seg)
                rows_x, cols_x = f"(cute.size({sg.seg[0]}, mode=[0]) - 1)", f"cute.size({sg.name}, mode=[1])"
            elif any(g.gather for g in inputs):       # W2: only a gathered table: the rows are its index vector's
                gath = next(g for g in inputs if g.gather)
                rows_x, cols_x = f"cute.size({gath.gather}, mode=[0])", f"cute.size({gath.name}, mode=[1])"
            else:                                        # outer-product map (1-D row/col inputs -> 2-D output)
                out0 = stores[0].out
                rows_x, cols_x = f"cute.size({out0.name}, mode=[0])", f"cute.size({out0.name}, mode=[1])"
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("idx = bidx * THREADS + tidx")
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_wait()")
            for g in scalars:
                if g.kind == "dscalar":
                    w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
            w("groups = GROUPS" if mc is not None else f"groups = {cols_x} // ELEMS")
            w(f"if idx < {rows_x} * groups:")
            with w.block():
                w("row = idx // groups")
                w("grp = idx - row * groups")
                skip = next((g for g in inputs if g.seg), None) if any(
                    n.op == "segsum" and len(n.args) > 1 for st in stores for n in _expr.nodes_of(st.node)) else None
                if skip is not None:                     # W2: ex.segsum(x, init): an empty segment is neither read nor written
                    if not prog.inplace:
                        raise EmitError("E-EXPR-SEG", "ex.segsum with an init and an output that is not in place", prog.where,
                                        'kernel(..., inplace={"out": "init"}): an empty segment leaves the output as it is')
                    w(f"seg_lo = {skip.seg[0]}[row].to(cutlass.Int32)")
                    w(f"seg_hi = {skip.seg[0]}[row + 1].to(cutlass.Int32)")
                    w("if seg_lo < seg_hi:")
                    w.ind += 1
                for g in inputs:
                    if g.role != "input" or g.kind != "data":
                        continue
                    if g.seg or g.dims in (("R1",), ("S",)):  # W2: read by ex.segsum's loop, not loaded per element group
                        continue
                    if g.gather:                                 # W2: the table's row the index vector names
                        w(f"tok_{g.name} = {g.gather}[row].to(cutlass.Int32)")
                        w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(cute.zipped_divide({g.name}[tok_{g.name}, None], (ELEMS,))[None, grp], rx_{g.name})")
                    elif g.dims == ("R", "C"):
                        w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(cute.zipped_divide({g.name}[row, None], (ELEMS,))[None, grp], "
                          f"rx_{g.name})")
                    elif g.dims == ("C",):
                        w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                        w(f"cute.autovec_copy(cute.zipped_divide({g.name}, (ELEMS,))[None, grp], rx_{g.name})")
                    elif len(g.dims) == 2 and g.dims[1].startswith(("Q", "K")):
                        continue
                    else:
                        w(f"rv_{g.name} = {g.name}[row]")
                scalar_nofma = (plan.get("elems_per_thread") == 1 and plan.get("compile.fmad") is False)
                names = _leaf_names(prog, "map", lambda g: (f"rx_{g.name}[0]" if scalar_nofma else f"rx_{g.name}.load()"), inputs=inputs)
                if skip is not None:
                    names["%seg_lo"], names["%seg_hi"] = "seg_lo", "seg_hi"
                if any(n.op == "colidx" for st in stores for n in _expr.nodes_of(st.node)):
                    w("colv = cute.make_rmem_tensor((ELEMS,), cutlass.Int32)")
                    w("for ci in cutlass.range_constexpr(ELEMS):")
                    with w.block():
                        w("colv[ci] = grp * cutlass.Int32(ELEMS) + cutlass.Int32(ci)")
                    names["%colidx"] = "colv[0]" if scalar_nofma else "colv.load()"
                if any(n.op == "rowmod" for st in stores for n in _expr.nodes_of(st.node)):
                    w(f"rv_rowmod = cutlass.Int32(row % {cols_x})")
                    names["%rowmod"] = "rv_rowmod"
                memo = {}
                for st in stores:
                    o, sf = st.out, st.sf
                    lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "t", contract=str(plan.get("map.contract")).split("+")[0] if plan.get("map.contract") else None,
                                                             contract_sub=str(plan.get("map.contract")).endswith("+sub"), scalar_rows=True, nofma=scalar_nofma)
                    for ln in lines:
                        w(ln)
                    if sf is None:
                        w(f"ro_{o.name} = cute.make_rmem_tensor((ELEMS,), {o.name}.element_type)")
                        if scalar_nofma:
                            w(f"ro_{o.name}[0] = ({val}).to({o.name}.element_type)")
                        else:
                            w(f"ro_{o.name}.store(({val}).to({o.name}.element_type))")
                        w(f"cute.autovec_copy(ro_{o.name}, cute.zipped_divide({o.name}[row, None], (ELEMS,))"
                          f"[None, grp])")
                    else:
                        emit_mx8_block(w, o, sf, val, st.node)
                if skip is not None:
                    w.ind -= 1
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"total = {rows_x} * ({cols_x} // ELEMS)")
            pdl_kw = ", use_pdl=True" if plan.get("pdl") else ""
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.ceil_div(total, THREADS), 1, 1], "
              f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")


def emit_mx8_block(w, o, sf, val, node):
    """One 32-element block of a row: its maximum, E8M0 scale byte (blocked 128x4 or flat 2-D) and codes."""
    rcp_nm, _, nan_s, is_e5m2 = _mx_fmt_info(o.dtype)
    if node.dtype == dt.f32:
        w(f"rf_{o.name} = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)")
        w(f"rf_{o.name}.store({val})")
    else:                                # a 16-bit value (an input, or round_to): quantised as it is, widened exactly
        w(f"rf_{o.name} = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)")
        w(f"rf_{o.name}.store(({val}).to(cutlass.Float32))")
    w("a = cutlass.Float32(0.0)")
    w(f"for i in cutlass.range_constexpr(ELEMS):")
    w(f"    a = cute.arch.fmax(a, cute.math.absf(rf_{o.name}[i]), nan={nan_s})")
    w(f"b = cutlass.Uint32(cutlass.Float8E8M0FNU(a * {rcp_nm}).bitcast(cutlass.Uint8))")
    _emit_mx_rescale(w, "b", "rescale", is_e5m2)
    w(f"rq_{o.name} = cute.make_rmem_tensor((ELEMS,), {o.name}.element_type)")
    w(f"rq_{o.name}.store((rf_{o.name}.load() * rescale).to({o.name}.element_type))")
    w(f"cute.autovec_copy(rq_{o.name}, cute.zipped_divide({o.name}[row, None], (ELEMS,))[None, grp])")
    if getattr(sf, "sf_layout", "cutlass_128x4") == "flat_2d":
        w(f"{sf.name}[row * groups + grp] = b.to(cutlass.Uint8)")
    else:
        w("tiles = (groups + 3) // 4")
        w(f"{sf.name}[((row // 128) * tiles + grp // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + grp % 4] = "
          "b.to(cutlass.Uint8)")
