# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Map family emitters: elementwise maps, row-image MX8 quantisers, and column-image MX8 quantisers."""
from __future__ import annotations

from ... import expr as _expr
from ...base import EmitError, dt
from .common import (
    _args,
    _check_unhandled_aux_2d,
    _graph_stores,
    _is_aux_2d_input,
    _is_row_broadcast_2d,
    _leaf_names,
    _params,
    _row_read_expr,
    _size_hints_map,
)


def _mx_fmt_info(dtype):
    if dtype == dt.e5m2:
        return "RCP57344", "1.0 / 57344.0", "False", True
    return "RCP448", "1.0 / 448.0", "True", False


def _emit_mx_rescale(w, b_var, sc_var, is_e5m2, ind=""):
    if is_e5m2:
        import re
        pfx = re.sub(r"[^A-Za-z0-9_]+", "_", sc_var).strip("_")
        w(f"{ind}{pfx}_u8 = cutlass.Uint8((cutlass.Uint32(254) - {b_var}) & cutlass.Uint32(0xFF))")
        w(f"{ind}{pfx}_e8 = cute.make_rmem_tensor((1,), cutlass.Uint8)")
        w(f"{ind}{pfx}_e8[0] = {pfx}_u8")
        w(f"{ind}{sc_var} = cute.arch.fmin(cute.recast_tensor({pfx}_e8, cutlass.Float8E8M0FNU)[0].to(cutlass.Float32), cutlass.Float32(3.4028234663852886e+38))")
    else:
        w(f"{ind}{sc_var} = cutlass.select_({b_var} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),   # every code the E4M3 NaN")
        w(f"{ind}                          (cutlass.Uint32(254) - {b_var}) << 23).bitcast(cutlass.Float32)")


def _ptx_bf16x4_vec(fmt: str) -> str:
    return (
        "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs01, rs23; .reg .b16 h0, h1; "
        "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
        "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
        "mov.b64 rs01, {{$r2}, {$r3}}; mov.b64 rs23, {{$r4}, {$r5}}; "
        "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
        "mul.rn.f32x2 p0, p0, rs01; mul.rn.f32x2 p1, p1, rs23; "
        "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h0, f1, f0; "
        f"cvt.rn.satfinite.{fmt}x2.f32 h1, f3, f2; "
        "mov.b32 {$w0}, {h0, h1}; }"
    )


def emit_map_cols(w, prog, plan, tensors, scalars):
    """The column image. Four lanes per (32-row block, 8 adjacent columns), 8 rows each: a lane
    loads its rows' 8 columns (16 B), evaluates the values, takes the per-column maxima, meets its three neighbours in two
    butterfly steps, derives the 8 scales, stores the 8 scale bytes (lane 0) at the 128 x 4 blocked offset of
    (column, row block) and its own rows' codes (8 B) using 64-bit byte-pointer indexing."""
    inputs, stores, _, _ = _graph_stores(prog, plan)
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores], size_hints, prog.where)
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
            w(f"c_rows = cute.size({first.name}, mode=[0])")
            w("groups = GROUPS" if mc is not None else f"groups = cute.size({first.name}, mode=[1]) >> 3")
            w("n_work = cutlass.Int64(c_rows >> 5) * cutlass.Int64(groups) * cutlass.Int64(LANES)")
            w("if cutlass.Int64(idx) < n_work:")
            with w.block():
                w("c_lane = idx & 3")
                w("c_g = idx >> 2")
                w("rb = cutlass.Int32(cutlass.Uint32(c_g) // cutlass.Uint32(groups))")
                w("cg = c_g - rb * groups")
                w("rk = ((c_rows >> 5) + 3) >> 2")
                w("row0 = (rb << 5) + (c_lane << 3)")
                w("grp = cg")
                for g in inputs:
                    if g.role != "input" or g.kind != "data":
                        continue
                    elem_b = max(1, g.dtype.width // 8)
                    if g.dims == ("R", "C"):
                        w(f"s0b_{g.name} = cutlass.Int64({g.name}.stride[0]) * cutlass.Int64({elem_b})")
                        w(f"p0_{g.name} = {g.name}.iterator.toint() + (cutlass.Int64(row0) * cutlass.Int64({g.name}.stride[0]) + (cutlass.Int64(grp) << cutlass.Int64(3))) * cutlass.Int64({elem_b})")
                if plan.get("pdl"):
                    w("cute.arch.griddepcontrol_wait()")
                for g in scalars:
                    if g.kind == "dscalar":
                        w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
                for g in inputs:
                    if g.role != "input" or g.kind != "data" or g.dims != ("C",):
                        continue
                    elem_b = max(1, g.dtype.width // 8)
                    align_g = min(16, 8 * elem_b)
                    w(f"rx_{g.name} = cute.make_rmem_tensor((8,), {g.name}.element_type)")
                    w(
                        f"cute.autovec_copy(cute.make_tensor(cute.make_ptr({g.name}.element_type, "
                        f"{g.name}.iterator.toint() + (cutlass.Int64(grp) << cutlass.Int64(3)) * cutlass.Int64({elem_b}), "
                        f"cutlass.AddressSpace.gmem, assumed_align={align_g}), cute.make_layout((8,))), rx_{g.name})"
                    )
                store_bf16 = {st.out.name: (st.node.dtype == dt.bf16) for st in stores}
                for st in stores:
                    o = st.out
                    if store_bf16[o.name]:
                        w(f"rf_u_{o.name} = cute.make_rmem_tensor((32,), cutlass.Uint32)")
                        w(f"am_{o.name} = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                    else:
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
                            elem_b = max(1, g.dtype.width // 8)
                            align_g = min(16, 8 * elem_b)
                            w(f"rx_{g.name} = cute.make_rmem_tensor((8,), {g.name}.element_type)")
                            w(
                                f"cute.autovec_copy(cute.make_tensor(cute.make_ptr({g.name}.element_type, "
                                f"p0_{g.name} + cutlass.Int64(r) * s0b_{g.name}, "
                                f"cutlass.AddressSpace.gmem, assumed_align={align_g}), cute.make_layout((8,))), rx_{g.name})"
                            )
                        elif g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints):
                            w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
                    names = _leaf_names(prog, "map", lambda g: f"rx_{g.name}.load()", inputs=inputs)
                    memo = {}
                    ckw = ({"contract": str(plan["map.contract"]).split("+")[0], "contract_sub": str(plan["map.contract"]).endswith("+sub"), "scalar_rows": True}
                           if plan.get("map.contract") else {"scalar_rows": True})
                    for st in stores:
                        o = st.out
                        n = o.name
                        rcp_nm, _, nan_s, is_e5m2 = _mx_fmt_info(o.dtype)
                        if store_bf16[n]:
                            max_ptx = "max.bf16x2 {$w0}, {$r0}, {$r1};" if is_e5m2 else "max.NaN.bf16x2 {$w0}, {$r0}, {$r1};"
                            if st.node.op == "in" and st.node.attr[1] in {g.name for g in inputs if g.dims in (("R", "C"), ("C",))}:
                                src_rx = f"rx_{st.node.attr[1]}"
                            else:
                                lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "t", **ckw)
                                for ln in lines:
                                    w(ln)
                                w(f"rt_{n} = cute.make_rmem_tensor((8,), cutlass.BFloat16)")
                                w(f"rt_{n}.store({val})")
                                src_rx = f"rt_{n}"
                            w(f"ru_{n} = cute.recast_tensor({src_rx}, cutlass.Uint32)")
                            w("for p in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"v_p = ru_{n}[p]")
                                w(f"rf_u_{n}[r * 4 + p] = v_p")
                                w("a_p = v_p & cutlass.Uint32(0x7FFF7FFF)")
                                w("if r == 0:")
                                with w.block():
                                    if is_e5m2:
                                        w(f"am_{n}[p] = cute.arch.inline_ptx('{{ .reg .b32 z; mov.b32 z, 0; max.bf16x2 {{$w0}}, z, {{$r0}}; }}', write_only_types=[cutlass.Uint32], read_only_args=[a_p])")
                                    else:
                                        w(f"am_{n}[p] = a_p")
                                w("else:")
                                with w.block():
                                    w(f"am_{n}[p] = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am_{n}[p], a_p])")
                        else:
                            lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "t", **ckw)
                            for ln in lines:
                                w(ln)
                            w(f"rt_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                            w(f"rt_{n}.store(({val}){'' if st.node.dtype == dt.f32 else '.to(cutlass.Float32)'})")
                            w("for e in cutlass.range_constexpr(8):")
                            w(f"    am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.math.absf(rt_{n}[e]), nan={nan_s})")
                            w(f"rf_{n}.append(rt_{n})")
                w(
                    "sf_base = (cutlass.Int64(cg >> 4) * cutlass.Int64(rk) + cutlass.Int64(rb >> 2)) * cutlass.Int64(512) "
                    "+ cutlass.Int64(((cg & 3) << 7) + (((cg >> 2) & 3) << 2) + (rb & 3))"
                )
                for st in stores:
                    o, sf = st.out, st.sf
                    n = o.name
                    rcp_nm, _, nan_s, is_e5m2 = _mx_fmt_info(o.dtype)
                    if store_bf16[n]:
                        fmt = "e5m2" if is_e5m2 else "e4m3"
                        max_ptx = "max.bf16x2 {$w0}, {$r0}, {$r1};" if is_e5m2 else "max.NaN.bf16x2 {$w0}, {$r0}, {$r1};"
                        ptx_vec = _ptx_bf16x4_vec(fmt)
                        w("for p in cutlass.range_constexpr(4):")
                        with w.block():
                            w("for off in (1, 2):")
                            with w.block():
                                w(f"am_{n}[p] = cute.arch.inline_ptx({max_ptx!r}, write_only_types=[cutlass.Uint32], read_only_args=[am_{n}[p], cute.arch.shuffle_sync_bfly(am_{n}[p], offset=off)])")
                        w(f"bp_{n} = cute.make_rmem_tensor((4,), cutlass.Uint16)")
                        w("for p in cutlass.range_constexpr(4):")
                        with w.block():
                            w(f"s_lo = (am_{n}[p] << cutlass.Uint32(16)).bitcast(cutlass.Float32) * {rcp_nm}")
                            w(f"s_hi = (am_{n}[p] & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32) * {rcp_nm}")
                            w(f"bp_{n}[p] = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint16], read_only_args=[s_hi, s_lo])")
                        w("if c_lane == 0:")
                        with w.block():
                            w(f"sf_t_{n} = cute.make_tensor(cute.make_ptr(cutlass.Uint8, {sf.name}.iterator.toint() + sf_base, cutlass.AddressSpace.gmem), cute.make_layout((128,)))")
                            w("for p in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"bp_v = cutlass.Uint32(bp_{n}[p])")
                                w(f"sf_t_{n}[(p * 2) * 16] = (bp_v & cutlass.Uint32(0xFF)).to(cutlass.Uint8)")
                                w(f"sf_t_{n}[(p * 2 + 1) * 16] = (bp_v >> cutlass.Uint32(8)).to(cutlass.Uint8)")
                        w(f"rs_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                        w("for p in cutlass.range_constexpr(4):")
                        with w.block():
                            w(f"bp_p = cutlass.Uint32(bp_{n}[p])")
                            w("b_lo = bp_p & cutlass.Uint32(0xFF)")
                            w("b_hi = bp_p >> cutlass.Uint32(8)")
                            _emit_mx_rescale(w, "b_lo", f"rs_{n}[p * 2]", is_e5m2)
                            _emit_mx_rescale(w, "b_hi", f"rs_{n}[p * 2 + 1]", is_e5m2)
                        w(f"s0b_{n} = cutlass.Int64({n}.stride[0])")
                        w(f"p0_{n} = {n}.iterator.toint() + cutlass.Int64(row0) * s0b_{n} + (cutlass.Int64(grp) << cutlass.Int64(3))")
                        w("for r in cutlass.range_constexpr(8):")
                        with w.block():
                            w(f"rq_u_{n} = cute.make_rmem_tensor((2,), cutlass.Uint32)")
                            w(
                                f"rq_u_{n}[0] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], "
                                f"read_only_args=[rf_u_{n}[r * 4], rf_u_{n}[r * 4 + 1], rs_{n}[0], rs_{n}[1], rs_{n}[2], rs_{n}[3]])"
                            )
                            w(
                                f"rq_u_{n}[1] = cute.arch.inline_ptx({ptx_vec!r}, write_only_types=[cutlass.Uint32], "
                                f"read_only_args=[rf_u_{n}[r * 4 + 2], rf_u_{n}[r * 4 + 3], rs_{n}[4], rs_{n}[5], rs_{n}[6], rs_{n}[7]])"
                            )
                            w(
                                f"cute.autovec_copy(cute.recast_tensor(rq_u_{n}, {n}.element_type), "
                                f"cute.make_tensor(cute.make_ptr({n}.element_type, p0_{n} + cutlass.Int64(r) * s0b_{n}, "
                                f"cutlass.AddressSpace.gmem, assumed_align=8), cute.make_layout((8,))))"
                            )
                    else:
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
                        w("if c_lane == 0:")
                        with w.block():
                            w(f"sf_t_{n} = cute.make_tensor(cute.make_ptr(cutlass.Uint8, {sf.name}.iterator.toint() + sf_base, cutlass.AddressSpace.gmem), cute.make_layout((128,)))")
                            w("for e in cutlass.range_constexpr(8):")
                            w(f"    sf_t_{n}[e * 16] = sb_{n}[e].to(cutlass.Uint8)")
                        w(f"s0b_{n} = cutlass.Int64({n}.stride[0])")
                        w(f"p0_{n} = {n}.iterator.toint() + cutlass.Int64(row0) * s0b_{n} + (cutlass.Int64(grp) << cutlass.Int64(3))")
                        w("for r in cutlass.range_constexpr(8):")
                        with w.block():
                            w(f"rq_{n} = cute.make_rmem_tensor((8,), {n}.element_type)")
                            w(f"rq_{n}.store((rf_{n}[r].load() * rs_{n}.load()).to({n}.element_type))")
                            w(
                                f"cute.autovec_copy(rq_{n}, cute.make_tensor(cute.make_ptr({n}.element_type, "
                                f"p0_{n} + cutlass.Int64(r) * s0b_{n}, cutlass.AddressSpace.gmem, assumed_align=8), cute.make_layout((8,))))"
                            )
            if plan.get("pdl"):
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"total = cutlass.Int64(cute.size({first.name}, mode=[0]) >> 5) * cutlass.Int64(cute.size({first.name}, mode=[1]) >> 3) * cutlass.Int64(LANES)")
            w("grid_x = cutlass.Int32((total + cutlass.Int64(THREADS - 1)) // cutlass.Int64(THREADS))")
            pdl_kw = ", use_pdl=True" if plan.get("pdl") else ""
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[grid_x, 1, 1], "
              f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")


def _emit_map_tail(w, prog, plan, tensors, scalars, inputs, stores, e, rows_x, cols_x, use_clamp):
    """Emit map kernel with 128-bit aligned vectorized full groups + predicated scalar tail / strided-view fallback."""
    if any(st.sf is not None for st in stores) or any(g.seg for g in inputs):
        raise EmitError("E-FAMILY", "map.tail with MX8 outputs or segmented inputs: not built", prog.where, "drop map.tail")
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores], size_hints, prog.where)
    w("I32 = cutlass.Int32")
    w("U64 = cutlass.Uint64")
    w("tidx, _, _ = cute.arch.thread_idx()")
    w("bidx, _, _ = cute.arch.block_idx()")
    w("idx = bidx * THREADS + tidx")
    if plan.get("pdl"):
        w("cute.arch.griddepcontrol_wait()")
    for g in scalars:
        if g.kind == "dscalar":
            w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
    w(f"nrows = {rows_x}")
    w(f"ncols = {cols_x}")
    w("groups = (ncols + I32(ELEMS - 1)) // I32(ELEMS)")
    w("if idx < nrows * groups:")
    with w.block():
        w("row = idx // groups")
        w("grp = idx - row * groups")
        w("col0 = grp * I32(ELEMS)")
        # Hoist per-row inputs & gather indices (with optional OOB [0, V) clamp)
        vec_tensors = []
        for g in inputs:
            if g.role != "input" or g.kind != "data":
                continue
            if g.gather:
                w(f"tok_{g.name} = {g.gather}[row].to(I32)")
                if use_clamp:
                    w(f"tok_{g.name} = cutlass.select_((tok_{g.name} < I32(0)) | (tok_{g.name} >= cute.size({g.name}, mode=[0])), I32(0), tok_{g.name})")
                vec_tensors.append((g, "gather"))
            elif g.dims == ("R", "C"):
                vec_tensors.append((g, "full"))
            elif g.dims == ("C",):
                vec_tensors.append((g, "col"))
            elif _is_row_broadcast_2d(g, size_hints):
                w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
            elif _is_aux_2d_input(g) or (len(g.dims) == 2 and g.dims[1].startswith(("Q", "K"))):
                continue
            else:
                w(f"rv_{g.name} = {g.name}[row]")
        for st in stores:
            vec_tensors.append((st.out, "out"))

        # Compute base byte pointers at (row, col0) for alignment check & 128-bit aligned vectorized path
        align_checks = []
        for g, kind in vec_tensors:
            elem_b = max(1, g.dtype.width // 8)
            align_g = min(16, e * elem_b)
            if kind == "gather":
                w(f"p_{g.name} = U64({g.name}.iterator.toint()) + (U64(tok_{g.name}) * U64({g.name}.stride[0]) + U64(col0)) * U64({elem_b})")
            elif kind in ("full", "out"):
                w(f"p_{g.name} = U64({g.name}.iterator.toint()) + (U64(row) * U64({g.name}.stride[0]) + U64(col0)) * U64({elem_b})")
            else:
                w(f"p_{g.name} = U64({g.name}.iterator.toint()) + U64(col0) * U64({elem_b})")
            if align_g > 1:
                align_checks.append(f"I32(p_{g.name} & U64({align_g - 1}))")

        align_expr = " | ".join(align_checks) if align_checks else "I32(0)"
        w(f"vec_ok = ((col0 + I32(ELEMS)) <= ncols) & (({align_expr}) == I32(0))")
        has_colidx = any(n.op == "colidx" for st in stores for n in _expr.nodes_of(st.node))
        has_rowmod = any(n.op == "rowmod" for st in stores for n in _expr.nodes_of(st.node))
        if has_rowmod:
            w("rv_rowmod = I32(row % ncols)")

        contract = str(plan.get("map.contract")).split("+")[0] if plan.get("map.contract") else None
        contract_sub = str(plan.get("map.contract")).endswith("+sub") if plan.get("map.contract") else False

        # Fast 128-bit vectorized full-group branch
        w("if vec_ok:")
        with w.block():
            for g, kind in vec_tensors:
                if kind == "out":
                    continue
                elem_b = max(1, g.dtype.width // 8)
                align_g = min(16, e * elem_b)
                w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                w(
                    f"cute.autovec_copy(cute.make_tensor(cute.make_ptr({g.name}.element_type, p_{g.name}, "
                    f"cutlass.AddressSpace.gmem, assumed_align={align_g}), cute.make_layout((ELEMS,))), rx_{g.name})"
                )
            names_v = _leaf_names(prog, "map", lambda g: f"rx_{g.name}.load()", inputs=inputs)
            if has_colidx:
                w("colv = cute.make_rmem_tensor((ELEMS,), I32)")
                w("for ci in cutlass.range_constexpr(ELEMS):")
                with w.block():
                    w("colv[ci] = col0 + I32(ci)")
                names_v["%colidx"] = "colv.load()"
            if has_rowmod:
                names_v["%rowmod"] = "rv_rowmod"
            memo_v = {}
            for st in stores:
                o = st.out
                elem_b = max(1, o.dtype.width // 8)
                align_g = min(16, e * elem_b)
                lines, val = _expr.emit_tensorssa_lines(
                    st.node, names_v, memo_v, "t",
                    contract=contract, contract_sub=contract_sub, scalar_rows=True,
                )
                for ln in lines:
                    w(ln)
                w(f"ro_{o.name} = cute.make_rmem_tensor((ELEMS,), {o.name}.element_type)")
                w(f"ro_{o.name}.store(({val}).to({o.name}.element_type))")
                w(
                    f"cute.autovec_copy(ro_{o.name}, cute.make_tensor(cute.make_ptr({o.name}.element_type, p_{o.name}, "
                    f"cutlass.AddressSpace.gmem, assumed_align={align_g}), cute.make_layout((ELEMS,))))"
                )

        # Predicated scalar tail / unaligned strided-view branch (rolled loop keeps I-cache & regs tiny)
        w("else:")
        with w.block():
            w("ti = I32(0)")
            w("while ti < I32(ELEMS):")
            with w.block():
                w("c_idx = col0 + ti")
                w("if c_idx < ncols:")
                with w.block():
                    for g, kind in vec_tensors:
                        if kind == "out":
                            continue
                        if kind == "gather":
                            w(f"sc_{g.name} = {g.name}[tok_{g.name}, c_idx]")
                        elif kind == "full":
                            w(f"sc_{g.name} = {g.name}[row, c_idx]")
                        else:
                            w(f"sc_{g.name} = {g.name}[c_idx]")
                    names_s = _leaf_names(prog, "map", lambda g: f"sc_{g.name}", inputs=inputs)
                    if has_colidx:
                        names_s["%colidx"] = "c_idx"
                    if has_rowmod:
                        names_s["%rowmod"] = "rv_rowmod"
                    memo_s = {}
                    for st in stores:
                        o = st.out
                        lines, val = _expr.emit_tensorssa_lines(
                            st.node, names_s, memo_s, "s",
                            contract=contract, contract_sub=contract_sub, scalar_rows=True, scalar_all=True,
                        )
                        for ln in lines:
                            w(ln)
                        w(f"{o.name}[row, c_idx] = ({val}).to({o.name}.element_type)")
                w("ti = ti + I32(1)")
    if plan.get("pdl"):
        w("cute.arch.griddepcontrol_launch_dependents()")


def emit_map(w, prog, plan, tensors, scalars):
    e = plan["elems_per_thread"]
    use_tail = bool(plan.get("map.tail"))
    use_clamp = bool(plan.get("map.clamp_index"))
    inputs, stores, _, _ = _graph_stores(prog, plan)
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, [st.node for st in stores], size_hints, prog.where)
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
            if use_tail:
                _emit_map_tail(w, prog, plan, tensors, scalars, inputs, stores, e, rows_x, cols_x, use_clamp)
            else:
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
                            if use_clamp:
                                w(f"tok_{g.name} = cutlass.select_((tok_{g.name} < cutlass.Int32(0)) | (tok_{g.name} >= cute.size({g.name}, mode=[0])), cutlass.Int32(0), tok_{g.name})")
                            w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(cute.zipped_divide({g.name}[tok_{g.name}, None], (ELEMS,))[None, grp], rx_{g.name})")
                        elif g.dims == ("R", "C"):
                            w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(cute.zipped_divide({g.name}[row, None], (ELEMS,))[None, grp], "
                              f"rx_{g.name})")
                        elif g.dims == ("C",):
                            w(f"rx_{g.name} = cute.make_rmem_tensor((ELEMS,), {g.name}.element_type)")
                            w(f"cute.autovec_copy(cute.zipped_divide({g.name}, (ELEMS,))[None, grp], rx_{g.name})")
                        elif _is_row_broadcast_2d(g, size_hints):
                            w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
                        elif _is_aux_2d_input(g) or (len(g.dims) == 2 and g.dims[1].startswith(("Q", "K"))):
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
            if use_tail:
                w(f"total = {rows_x} * (({cols_x} + cutlass.Int32(ELEMS - 1)) // cutlass.Int32(ELEMS))")
            else:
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
