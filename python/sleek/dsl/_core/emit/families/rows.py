# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Warp-per-row family emitter (row and reduction programs, column sums, MX8 staged column images, batched rows)."""
from __future__ import annotations

from ... import expr as _expr
from ...base import TARGETS, EmitError
from .common import (
    _ForLoop,
    _Same,
    _args,
    _check_unhandled_aux_2d,
    _graph_stores,
    _is_row_broadcast_2d,
    _leaf_names,
    _params,
    _row_read_expr,
    _size_hints_map,
)


def _add_rn(a: str, b: str) -> str:
    """Emit an explicit non-contractable IEEE FP32 add.rn.f32."""
    return f"cute.arch.inline_ptx('add.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}])"


_PTX_BF16X4_SCALAR_E4M3X4 = (
    "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs2; .reg .b16 h0, h1; "
    "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
    "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
    "mov.b64 rs2, {{$r2}, {$r2}}; "
    "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
    "mul.rn.f32x2 p0, p0, rs2; mul.rn.f32x2 p1, p1, rs2; "
    "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
    "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0; "
    "cvt.rn.satfinite.e4m3x2.f32 h1, f3, f2; "
    "mov.b32 {$w0}, {h0, h1}; }"
)

_PTX_BF16X4_VEC_E4M3X4 = (
    "{ .reg .b32 f0, f1, f2, f3; .reg .b64 p0, p1, rs01, rs23; .reg .b16 h0, h1; "
    "shl.b32 f0, {$r0}, 16; and.b32 f1, {$r0}, 0xFFFF0000; "
    "shl.b32 f2, {$r1}, 16; and.b32 f3, {$r1}, 0xFFFF0000; "
    "mov.b64 rs01, {{$r2}, {$r3}}; mov.b64 rs23, {{$r4}, {$r5}}; "
    "mov.b64 p0, {f0, f1}; mov.b64 p1, {f2, f3}; "
    "mul.rn.f32x2 p0, p0, rs01; mul.rn.f32x2 p1, p1, rs23; "
    "mov.b64 {f0, f1}, p0; mov.b64 {f2, f3}, p1; "
    "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0; "
    "cvt.rn.satfinite.e4m3x2.f32 h1, f3, f2; "
    "mov.b32 {$w0}, {h0, h1}; }"
)


def _emit_vec_reduce_tree(w, val_expr: str, vec: int, op_kind: str, tag: str) -> str:
    """Emit a canonical balanced pairwise binary tree over a ``vec``-element FP32 TensorSSA value."""
    rv = f"_vrt_{tag}"
    w(f"{rv} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
    w(f"{rv}.store({val_expr})")
    cur = [f"{rv}[{e}]" for e in range(vec)]
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for p in range(0, len(cur) - 1, 2):
            nm = f"_vr_{tag}_{lvl}_{p}"
            if op_kind == "ADD":
                w(f"{nm} = {_add_rn(cur[p], cur[p + 1])}")
            elif op_kind == "MAX":
                w(f"{nm} = cute.arch.fmax({cur[p]}, {cur[p + 1]})")
            else:
                w(f"{nm} = cute.arch.fmin({cur[p]}, {cur[p + 1]})")
            nxt.append(nm)
        if len(cur) & 1:
            nxt.append(cur[-1])
        cur = nxt
        lvl += 1
    return cur[0]


def _emit_scalar_stack_init(w, prefix: str, nslots: int):
    for b in range(nslots):
        w(f"{prefix}_{b} = cutlass.Float32(0.0)")


def _emit_scalar_stack_push(w, prefix: str, nbits: int, idx_expr: str, val_expr: str, tag: str):
    """Register-only nested if/else carry-chain push into ``prefix_0..prefix_{max(1,nbits)-1}``.

    Average branch depth is < 2 regardless of ``nbits`` (50% exit at b=0, 25% at b=1, 12.5% at b=2),
    zero dynamic indexing, zero local-memory spills.
    """
    if nbits == 0:
        w(f"{prefix}_0 = {val_expr}")
        return
    w(f"_vc_{tag} = {val_expr}")

    def _nest(b: int):
        if b == nbits - 1:
            w(f"if (({idx_expr} >> {b}) & 1) != 0:")
            with w.block():
                w(f"{prefix}_{b} = {_add_rn(f'{prefix}_{b}', f'_vc_{tag}')}")
            w("else:")
            with w.block():
                w(f"{prefix}_{b} = _vc_{tag}")
            return
        w(f"if (({idx_expr} >> {b}) & 1) == 0:")
        with w.block():
            w(f"{prefix}_{b} = _vc_{tag}")
        w("else:")
        with w.block():
            w(f"_vc_{tag} = {_add_rn(f'{prefix}_{b}', f'_vc_{tag}')}")
            _nest(b + 1)

    _nest(0)


def _emit_scalar_stack_drain(w, prefix: str, nbits: int, full_n: int | None, cnt_expr: str, dst_var: str, tag: str):
    """Drain set bits of ``cnt_expr`` from LSB to MSB into ``dst_var`` (left + right)."""
    if nbits == 0:
        w(f"{dst_var} = {prefix}_0 if {cnt_expr} > 0 else cutlass.Float32(0.0)")
        return
    w(f"{dst_var} = cutlass.Float32(0.0)")
    if full_n is not None:
        w(f"if {cnt_expr} == {full_n}:")
        with w.block():
            w(f"{dst_var} = {prefix}_{nbits - 1}")
        w("else:")
        ctx = w.block()
    else:
        ctx = _Same()
    with ctx:
        w(f"_hs_{tag} = cutlass.Int32(0)")
        for b in range(nbits):
            w(f"if (({cnt_expr} >> {b}) & 1) != 0:")
            with w.block():
                w(f"if _hs_{tag} == 0:")
                with w.block():
                    w(f"{dst_var} = {prefix}_{b}")
                w("else:")
                with w.block():
                    w(f"{dst_var} = {_add_rn(f'{prefix}_{b}', dst_var)}")
                w(f"_hs_{tag} = cutlass.Int32(1)")


def _emit_merge_loop_8x(w, pg_name: str, base_expr: str, cnt_expr: str, prefix: str, tag: str, *, hoist_stride: bool = False):
    """Unrolled 8-way balanced tree + nested carry-chain over ``[base_expr .. base_expr + cnt_expr)``.

    Computes the exact same canonical balanced binary tree as pushing every element individually,
    at ~0.25 branches/element instead of 20 (zero branches for 7 of every 8 partials).
    """
    _emit_scalar_stack_init(w, prefix, 20)
    w(f"_n8_{tag} = {cnt_expr} >> 3")
    if hoist_stride:
        w(f"_st_{tag} = {pg_name}.stride[0]")
        w(f"_st8_{tag} = _st_{tag} << 3")
        w(f"_pg_f_{tag} = cute.make_tensor({pg_name}.iterator, cute.make_layout(cute.size({pg_name})))")
        w(f"_off_{tag} = {base_expr} * _st_{tag} + col")
        w(f"for _bi_{tag} in cutlass.range(_n8_{tag}, unroll=1):")
    else:
        w(f"for _bi_{tag} in range(_n8_{tag}):")
    with w.block():
        if hoist_stride:
            w(f"_a01_{tag} = {_add_rn(f'_pg_f_{tag}[_off_{tag}]', f'_pg_f_{tag}[_off_{tag} + _st_{tag}]')}")
            w(f"_o2_{tag} = _off_{tag} + (_st_{tag} << 1)")
            w(f"_a23_{tag} = {_add_rn(f'_pg_f_{tag}[_o2_{tag}]', f'_pg_f_{tag}[_o2_{tag} + _st_{tag}]')}")
            w(f"_o4_{tag} = _off_{tag} + (_st_{tag} << 2)")
            w(f"_a45_{tag} = {_add_rn(f'_pg_f_{tag}[_o4_{tag}]', f'_pg_f_{tag}[_o4_{tag} + _st_{tag}]')}")
            w(f"_o6_{tag} = _o4_{tag} + (_st_{tag} << 1)")
            w(f"_a67_{tag} = {_add_rn(f'_pg_f_{tag}[_o6_{tag}]', f'_pg_f_{tag}[_o6_{tag} + _st_{tag}]')}")
            w(f"_off_{tag} = _off_{tag} + _st8_{tag}")
        else:
            w(f"_p0_{tag} = {base_expr} + (_bi_{tag} << 3)")
            w(f"_a01_{tag} = {_add_rn(f'{pg_name}[_p0_{tag}, col]', f'{pg_name}[_p0_{tag} + 1, col]')}")
            w(f"_a23_{tag} = {_add_rn(f'{pg_name}[_p0_{tag} + 2, col]', f'{pg_name}[_p0_{tag} + 3, col]')}")
            w(f"_a45_{tag} = {_add_rn(f'{pg_name}[_p0_{tag} + 4, col]', f'{pg_name}[_p0_{tag} + 5, col]')}")
            w(f"_a67_{tag} = {_add_rn(f'{pg_name}[_p0_{tag} + 6, col]', f'{pg_name}[_p0_{tag} + 7, col]')}")
        w(f"_q03_{tag} = {_add_rn(f'_a01_{tag}', f'_a23_{tag}')}")
        w(f"_q47_{tag} = {_add_rn(f'_a45_{tag}', f'_a67_{tag}')}")
        w(f"_oct_{tag} = {_add_rn(f'_q03_{tag}', f'_q47_{tag}')}")
        # Push aligned 8-element subtree directly at levels 3..19 (indices _bi_tag = 0, 1, ...)
        def _nest8(b: int):
            slot = b + 3
            if slot == 19:
                w(f"if ((_bi_{tag} >> {b}) & 1) != 0:")
                with w.block():
                    w(f"{prefix}_{slot} = {_add_rn(f'{prefix}_{slot}', f'_oct_{tag}')}")
                w("else:")
                with w.block():
                    w(f"{prefix}_{slot} = _oct_{tag}")
                return
            w(f"if ((_bi_{tag} >> {b}) & 1) == 0:")
            with w.block():
                w(f"{prefix}_{slot} = _oct_{tag}")
            w("else:")
            with w.block():
                w(f"_oct_{tag} = {_add_rn(f'{prefix}_{slot}', f'_oct_{tag}')}")
                _nest8(b + 1)
        _nest8(0)
    w(f"_rem_{tag} = {cnt_expr} & 7")
    w(f"if _rem_{tag} > 0:")
    with w.block():
        if hoist_stride:
            w(f"for _ri_{tag} in range(_rem_{tag}):")
            with w.block():
                _emit_scalar_stack_push(w, prefix, 3, f"_ri_{tag}", f"_pg_f_{tag}[_off_{tag}]", f"{tag}r")
                w(f"_off_{tag} = _off_{tag} + _st_{tag}")
        else:
            w(f"_rbase_{tag} = {base_expr} + (_n8_{tag} << 3)")
            w(f"for _ri_{tag} in range(_rem_{tag}):")
            with w.block():
                _emit_scalar_stack_push(w, prefix, 3, f"_ri_{tag}", f"{pg_name}[_rbase_{tag} + _ri_{tag}, col]", f"{tag}r")


def _emit_canonical_merge(w, pg_name: str, og_name: str, c_lim: str, part_stride: int, merge_slices: int,
                          is_colmean: bool, totals: list, k: int, *, hoist_stride: bool = False, use_pdl: bool = False):
    """Emit canonical balanced-binary-tree merge kernel over ``valid_parts = ceil(rows / part_stride)`` partials."""
    tt = "".join(f", {o.name}_part: cute.Tensor, {o.name}: cute.Tensor" for _, o in totals) if k == 0 else ""
    w("")
    w("@cute.kernel")
    w(f"def merge{k}({pg_name}: cute.Tensor, {og_name}: cute.Tensor{tt}, parts: cutlass.Int32, rows: cutlass.Int32):")
    with w.block():
        w("tx, ty, _ = cute.arch.thread_idx()")
        w("bidx, _, _ = cute.arch.block_idx()")
        w("col = bidx * MERGE_COLS + tx")
        if use_pdl:
            w("cute.arch.griddepcontrol_wait()")
        w(f"valid_parts = (rows + {part_stride - 1}) // {part_stride}")
        w("if valid_parts > parts:")
        with w.block():
            w("valid_parts = parts")
        single_slice = merge_slices == 1
        if not single_slice:
            w("smem = cutlass.utils.SmemAllocator()")
            w("sRed = smem.allocate_tensor(cutlass.Float32, cute.make_layout((MERGE_SLICES, MERGE_COLS)), byte_alignment=16)")
        w("total = cutlass.Float32(0.0)")
        if single_slice:
            w(f"if col < {c_lim}:")
            with w.block():
                _emit_merge_loop_8x(w, pg_name, "cutlass.Int32(0)", "valid_parts", "_ms", "m1", hoist_stride=hoist_stride)
                _emit_scalar_stack_drain(w, "_ms", 20, None, "valid_parts", "total", "m1d")
                if is_colmean:
                    w("total = total / cutlass.Float32(rows)")
                w(f"{og_name}[col] = total.to({og_name}.element_type)")
        else:
            ms_bits = (merge_slices - 1).bit_length()
            w("q_sl = (valid_parts + MERGE_SLICES - 1) // MERGE_SLICES")
            w("sl_chunk = cutlass.Int32(1)")
            w("while sl_chunk < q_sl:")
            with w.block():
                w("sl_chunk = sl_chunk << 1")
            w("g0 = ty * sl_chunk")
            w("g1 = cutlass.min(valid_parts, g0 + sl_chunk)")
            w("gcnt = g1 - g0")
            w("if gcnt < 0:")
            with w.block():
                w("gcnt = cutlass.Int32(0)")
            w(f"if col < {c_lim} and gcnt > 0:")
            with w.block():
                _emit_merge_loop_8x(w, pg_name, "g0", "gcnt", "_ms", "ms", hoist_stride=hoist_stride)
                _emit_scalar_stack_drain(w, "_ms", 20, None, "gcnt", "total", "msd")
            w("sRed[ty, tx] = total")
            w("cute.arch.sync_threads()")
            w(f"if ty == 0 and col < {c_lim}:")
            with w.block():
                w("scnt = (valid_parts + sl_chunk - 1) // sl_chunk")
                w("if scnt > MERGE_SLICES:")
                with w.block():
                    w("scnt = cutlass.Int32(MERGE_SLICES)")
                _emit_scalar_stack_init(w, "_fs", max(1, ms_bits))
                w("for _si in range(scnt):")
                with w.block():
                    _emit_scalar_stack_push(w, "_fs", ms_bits, "_si", "sRed[_si, tx]", "fs")
                _emit_scalar_stack_drain(w, "_fs", ms_bits, merge_slices, "scnt", "acc", "fsd")
                if is_colmean:
                    w("acc = acc / cutlass.Float32(rows)")
                w(f"{og_name}[col] = acc.to({og_name}.element_type)")
        if k == 0:
            for ti, (_, o) in enumerate(totals):
                w("if bidx == 0 and tx == 0 and ty == 0:")
                with w.block():
                    _emit_scalar_stack_init(w, f"_ts{ti}", 20)
                    w("for _g in range(valid_parts):")
                    with w.block():
                        _emit_scalar_stack_push(w, f"_ts{ti}", 20, "_g", f"{o.name}_part[_g]", f"tm{ti}")
                    _emit_scalar_stack_drain(w, f"_ts{ti}", 20, None, "valid_parts", "tsum", f"tmd{ti}")
                    w(f"{o.name}[0] = tsum")
        if use_pdl:
            w("cute.arch.griddepcontrol_launch_dependents()")


def emit_rows(w, prog, plan, tensors, scalars):
    """One warp per row.  Pass 1 loads the inputs the reductions read, chunk by chunk, and combines each lane's
    chunks into its accumulators; the butterflies; the row values (lane 0 stores the row outputs).  Pass 2 (a row
    program) maps the row: the reductions' inputs from registers when the row is kept, everything else loaded.
    With the row length compiled in (row.cols) both passes unroll over ITERS chunks per lane: each chunk's register
    tile is allocated before its bounds test (a partial last pass), so the kept row is a list built at trace time."""
    fam = plan["family"]
    vec, cols, bfly = plan["reduce.vec"], plan["row.cols"], plan["reduce.butterfly"]
    contract = plan["reduce.contract"]
    serial = plan.get("reduce.serial") is True
    rc = plan.get("row.contract")
    ckw = {"contract": str(rc).split("+")[0], "contract_sub": str(rc).endswith("+sub"), "scalar_rows": True} if rc else {"scalar_rows": True}
    kept = fam == "row" and plan["row.kept"]
    inputs, stores, colreds, reds = _graph_stores(prog, plan)
    colcols = bool(colreds) and plan.get("colred.partial") == "cols"      # W3: the CTA's warps split the columns of the same rows
    dyn_colcols = colcols and cols is None
    col_tile = int(plan.get("colred.col_tile") or 0) if dyn_colcols else 0
    if colreds and cols is None and not dyn_colcols:
        raise EmitError("E-FAMILY", "a column sum needs the row length compiled in (row.cols): its accumulators are per chunk of the "
                        "row", prog.where, "pin row.cols")
    if dyn_colcols and (vec != 1 or plan.get("colred.whole") or bool(stores and any(st.out.total for st in stores))):
        raise EmitError("E-FAMILY", "dynamic-width colred.partial 'cols' requires reduce.vec == 1, no totals, and colred.whole == False",
                        prog.where, "pin reduce.vec 1")
    offs = [16, 8, 4, 2, 1] if bfly == "down" else [1, 2, 4, 8, 16]
    cw = plan["rows_per_cta"] if colcols else 1
    if colcols and (reds or any(cr.node.kind != "full" for cr in colreds)):
        raise EmitError("E-FAMILY", "colred.partial 'cols': a program of column sums only (no row reduction)", prog.where, "colred.partial 'warp' or 'cta'")
    lanechunk = "lane + 32 * (warp + CW * i)" if colcols else "lane + 32 * i"
    totals = [(st.node, st.out) for st in stores if st.out.total]
    if totals and not colcols:
        raise EmitError("E-FAMILY", "a total (F32[T].total) is summed beside a column sum: pin colred.partial 'cols'", prog.where,
                        "colred.partial 'cols' and a column sum in the program")
    tail = cols is not None and (cols // vec) % (32 * cw) != 0
    mx_rows = [(st.node, st.out, st.sf) for st in stores if st.sf is not None and st.sf.along == "C"]
    mx_cols = [(st.node, st.out, st.sf) for st in stores if st.sf is not None and st.sf.along == "R"]
    mx_out = mx_rows + mx_cols
    _tgt_obj = TARGETS.get(plan.get("target", ""))
    is_blackwell = _tgt_obj is not None and (_tgt_obj.is_sm10x or _tgt_obj.is_sm12x)
    use_pdl = bool(plan.get("pdl"))
    pdl_kw = ", use_pdl=True" if use_pdl else ""
    sm100_mx_colred = is_blackwell and bool(mx_cols) and bool(colreds) and not colcols
    bw_mx_vec = is_blackwell and bool(mx_out) and not colcols
    if sm100_mx_colred:
        kept = False
    rpw = plan.get("row.rows_per_warp") or plan.get("colred.rows_per_warp") or 1
    rowloop = bool(colreds) or rpw > 1
    rpw_bits = (rpw - 1).bit_length() if rpw > 1 else 0
    rpw_slots = max(1, rpw_bits)
    part_stride = rpw if plan.get("colred.partial") in ("warp", "cols") else plan["rows_per_cta"] * rpw
    if mx_out and (cols is None or tail or vec != 8):
        raise EmitError("E-FAMILY", "an MX8 output of a row program needs row.cols with whole passes (a multiple of 256) and "
                        "reduce.vec 8: four lanes hold a 32-element block", prog.where, "pin row.cols 768, reduce.vec 8")
    if mx_cols and plan["rows_per_cta"] * rpw != 32:
        raise EmitError("E-PIN", f"a column image: a CTA owns 32 rows, rows_per_cta {plan['rows_per_cta']} x rows per warp {rpw} "
                        "is not 32", prog.where, "pin rows_per_cta and row.rows_per_warp (or colred.rows_per_warp) with product 32")
    w(f"ROWS_PER_CTA = {plan['rows_per_cta']}")
    w(f"VEC = {vec}  # elements per lane per chunk (reduce.vec)")
    w(f"BUTTERFLY = {tuple(offs)}  # reduce.butterfly {bfly!r}")
    if rowloop:
        w(f"RPW = {rpw}  # rows each warp walks in turn")
    if mx_cols:
        w(f"COL_ROUNDS = {-(-4 * (cols // vec) // plan['threads'])}  # rounds of the column image's 4 * CHUNKS work items over the CTA's threads")
    if mx_out:
        w("RCP448 = cutlass.Float32(1.0 / 448.0)  # the MX8 rule: E8M0 = cvt.rp.ue8m0(fl32(amax * fl32(1/448)))")
    if colreds:
        w(f"MERGE_COLS, MERGE_SLICES = {plan['colred.merge_cols']}, {plan['colred.merge_slices']}  # the second launch")
    if dyn_colcols and col_tile > 0:
        w(f"COL_TILE = {col_tile}  # colred.col_tile: columns per CTA tile")
    if cols is not None:
        w(f"COLS = {cols}  # row.cols: the row length, compiled in")
        w(f"CHUNKS = {cols // vec}")
        if colcols:
            w(f"CW = {cw}  # colred.partial 'cols': the CTA's warps split the columns")
        w(f"ITERS = {-(-(cols // vec) // (32 * cw))}  # chunks per lane")
    w("")
    w("")
    rootnodes = [st.node for st in stores]
    allnodes = _expr.nodes_of(rootnodes)
    multi_red = any(r.op in ("rmax", "rmin") for r in reds) or any(
        m.op in _expr.ROWRED for r in reds for m in _expr.nodes_of(r.args[0])
    )
    if multi_red and not rc:
        ckw = {"scalar_rows": True}
    if vec == 1:
        ckw = {**ckw, "scalar_all": True}
    first = next(g for g in inputs if g.role == "input" and g.dims == ("R", "C"))
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims in (("R", "C"), ("C",))]
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, rootnodes + [cr.node for cr in colreds], size_hints, prog.where)
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints))]
    red_reads = {n.attr[1] for r in reds for n in _expr.nodes_of(r) if n.op in ("in", "col")}
    red_in = [g for g in full_in if g.name in red_reads]
    full_out = [(st.node, st.out) for st in stores if st.node.kind == "full" and st.sf is None]
    mx_col_dx_map: dict[str, str] = {}
    if (
        sm100_mx_colred
        and cols is not None
        and cols % 256 == 0
        and vec == 8
        and plan["rows_per_cta"] == 4
        and rpw == 8
        and plan.get("colred.partial") == "warp"
    ):
        for _v, _o, _sf in mx_cols:
            _m_dx = next((fo.name for _nd, fo in full_out if _nd == _v and fo.dtype.name == "bfloat16"), None)
            if _m_dx is not None:
                mx_col_dx_map[_o.name] = _m_dx
    sm100_dx_col_q = bool(mx_col_dx_map) and len(mx_col_dx_map) == len(mx_cols)
    sm100_sdga = sm100_dx_col_q and rpw_bits == 3 and len(colreds) == 1 and (cols <= 1024)
    sm100_unroll_p1 = sm100_sdga and (cols is not None) and (cols <= 768) and not multi_red and not tail and bool(reds)
    keep_in = list(red_in) if kept else []
    map_reads = {n.attr[1] for nd, _ in full_out + [(cr.node, None) for cr in colreds] + [(nd, None) for nd, _, _ in mx_out]
                 for n in _expr.nodes_of(nd) if n.op in ("in", "col")}
    names = _leaf_names(prog, fam, lambda g: f"ld_{g.name}", inputs=inputs)
    if vec == 1:
        names["%colidx"] = "cutlass.Int32(chunk)"
    if multi_red:
        for g in row_in:
            if g.dtype.name in ("int32", "int64"):
                names[g.name] = f"rv_{g.name}"
    ncols = "COLS" if cols is not None else f"cute.size({first.name}, mode=[1])"

    def tile(g):
        w(f"rx_{g.name} = cute.make_rmem_tensor((VEC,), {g.name}.element_type)")

    def load(g):
        w(f"cute.autovec_copy(g_{g.name}[None, chunk], rx_{g.name})")

    def value(g, src=None):
        src = src or f"rx_{g.name}"
        w(f"ld_{g.name} = {src}.load()" if vec > 1 else f"ld_{g.name} = {src}[0]")

    def accumulate():
        cm = {}
        for i, r in enumerate(reds):
            arg = r.args[0]
            if serial:                  # W1: the lane's elements one at a time, in order
                ops = arg.args if arg.op == "mul" and contract == "fma" else (arg,)
                tiles = []
                for k, o in enumerate(ops):
                    lines, x = _expr.emit_tensorssa_lines(o, names, cm, "p", **ckw)
                    for ln in lines:
                        w(ln)
                    if x not in [t[0] for t in tiles]:
                        w(f"rs{i}_{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                        w(f"rs{i}_{k}.store({x})")
                    tiles.append((x, f"rs{i}_{k}"))
                if len(tiles) == 2 and tiles[0][0] == tiles[1][0]:
                    tiles[1] = tiles[0]
                w("for e in cutlass.range_constexpr(VEC):")
                with w.block():
                    if len(tiles) == 2:
                        w(f"acc{i} = cute.math.fma({tiles[0][1]}[e], {tiles[1][1]}[e], acc{i})")
                    else:
                        w(f"acc{i} = acc{i} + {tiles[0][1]}[e]")
            elif vec == 1 and contract == "fma" and arg.op == "mul":
                la, x = _expr.emit_tensorssa_lines(arg.args[0], names, cm, "p")
                lb, y = _expr.emit_tensorssa_lines(arg.args[1], names, cm, "p")
                for ln in la + lb:
                    w(ln)
                w(f"acc{i} = cute.math.fma({x}, {y}, acc{i})")
            else:
                lines, val = _expr.emit_tensorssa_lines(arg, names, cm, "p", **ckw)
                for ln in lines:
                    w(ln)
                if vec > 1:
                    sred = _emit_vec_reduce_tree(w, val, vec, "ADD", f"a{i}")
                    w(f"acc{i} = {_add_rn(f'acc{i}', sred)}")
                else:
                    w(f"acc{i} = acc{i} + {val}")

    def store_full(memo):
        cm = dict(memo)
        for k, cr in enumerate(colreds):         # canonical balanced binary-tree column sum
            node = cr.node
            lines, val = _expr.emit_tensorssa_lines(node, names, cm, "c", **ckw)
            for ln in lines:
                w(ln)
            if rpw_bits == 0:
                if vec > 1:
                    w(f"dga{k}_0[i].store({val})")
                else:
                    w(f"dga{k}_0[i][0] = {val}")
            elif vec > 1:
                w(f"_vc_c{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                w(f"_vc_c{k}.store({val})")
                if sm100_sdga:
                    # Stage dga0_0 and dga0_1 in SMEM (24 KiB for C=768) and dga0_2 directly in dgamma_part[gwarp]
                    # so dga0 uses 0 persistent registers while total SMEM stays 30 KiB (<= 32 KiB, 7 CTAs/SM on B200).
                    w("if ((r >> 0) & 1) == 0:")
                    with w.block():
                        w(f"cute.autovec_copy(_vc_c{k}, sDga{k}_0_w[None, chunk])")
                    w("else:")
                    with w.block():
                        w(f"_rs0_c{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                        w(f"cute.autovec_copy(sDga{k}_0_w[None, chunk], _rs0_c{k})")
                        w("for _e in cutlass.range_constexpr(VEC):")
                        with w.block():
                            w(f"_vc_c{k}[_e] = {_add_rn(f'_rs0_c{k}[_e]', f'_vc_c{k}[_e]')}")
                        w("if ((r >> 1) & 1) == 0:")
                        with w.block():
                            w(f"cute.autovec_copy(_vc_c{k}, sDga{k}_1_w[None, chunk])")
                        w("else:")
                        with w.block():
                            w(f"_rs1_c{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                            w(f"cute.autovec_copy(sDga{k}_1_w[None, chunk], _rs1_c{k})")
                            w("for _e in cutlass.range_constexpr(VEC):")
                            with w.block():
                                w(f"_vc_c{k}[_e] = {_add_rn(f'_rs1_c{k}[_e]', f'_vc_c{k}[_e]')}")
                            w("if ((r >> 2) & 1) != 0:")
                            with w.block():
                                w(f"_rs2_c{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                                w(f"cute.autovec_copy(g_dgp{k}_w[None, chunk], _rs2_c{k})")
                                w("for _e in cutlass.range_constexpr(VEC):")
                                with w.block():
                                    w(f"_rs2_c{k}[_e] = {_add_rn(f'_rs2_c{k}[_e]', f'_vc_c{k}[_e]')}")
                                w(f"cute.autovec_copy(_rs2_c{k}, g_dgp{k}_w[None, chunk])")
                            w("else:")
                            with w.block():
                                w(f"cute.autovec_copy(_vc_c{k}, g_dgp{k}_w[None, chunk])")
                else:
                    def _nest_vec(b: int):
                        if b == rpw_bits - 1:
                            w(f"if ((r >> {b}) & 1) != 0:")
                            with w.block():
                                w("for _e in cutlass.range_constexpr(VEC):")
                                with w.block():
                                    w(f"dga{k}_{b}[i][_e] = {_add_rn(f'dga{k}_{b}[i][_e]', f'_vc_c{k}[_e]')}")
                            w("else:")
                            with w.block():
                                w(f"dga{k}_{b}[i].store(_vc_c{k}.load())")
                            return
                        w(f"if ((r >> {b}) & 1) == 0:")
                        with w.block():
                            w(f"dga{k}_{b}[i].store(_vc_c{k}.load())")
                        w("else:")
                        with w.block():
                            w("for _e in cutlass.range_constexpr(VEC):")
                            with w.block():
                                w(f"_vc_c{k}[_e] = {_add_rn(f'dga{k}_{b}[i][_e]', f'_vc_c{k}[_e]')}")
                            _nest_vec(b + 1)
                    _nest_vec(0)
            else:
                w(f"_vc_c{k} = {val}")
                def _nest_sc(b: int):
                    if b == rpw_bits - 1:
                        w(f"if ((r >> {b}) & 1) != 0:")
                        with w.block():
                            w(f"dga{k}_{b}[i][0] = {_add_rn(f'dga{k}_{b}[i][0]', f'_vc_c{k}')}")
                        w("else:")
                        with w.block():
                            w(f"dga{k}_{b}[i][0] = _vc_c{k}")
                        return
                    w(f"if ((r >> {b}) & 1) == 0:")
                    with w.block():
                        w(f"dga{k}_{b}[i][0] = _vc_c{k}")
                    w("else:")
                    with w.block():
                        w(f"_vc_c{k} = {_add_rn(f'dga{k}_{b}[i][0]', f'_vc_c{k}')}")
                        _nest_sc(b + 1)
                _nest_sc(0)
        for nd, o in full_out:
            lines, val = _expr.emit_tensorssa_lines(nd, names, cm, "t", **ckw)
            for ln in lines:
                w(ln)
            if vec > 1:
                w(f"ro_{o.name} = cute.make_rmem_tensor((VEC,), {o.name}.element_type)")
                w(f"ro_{o.name}.store(({val}).to({o.name}.element_type))")
                if sm100_sdga:
                    w(f"cute.autovec_copy(ro_{o.name}, g_out_{o.name}[None, chunk])")
                else:
                    w(f"cute.autovec_copy(ro_{o.name}, cute.zipped_divide({o.name}[row, None], (VEC,))[None, chunk])")
            else:
                w(f"{o.name}[row, chunk] = ({val}).to({o.name}.element_type)")
        mx_row_abs_by_nd: dict[object, str] = {}
        mx_row_ry_by_nd: dict[object, str] = {}
        for nd, o, sf in mx_out:                              # W1: the MX images of a BF16-rounded row value
            n = o.name
            if sf.along == "R" and sm100_sdga and nd in mx_row_abs_by_nd:
                src_n = mx_row_abs_by_nd[nd]
                w(f"_sam_b_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                w(f"cute.autovec_copy(sam_{n}_w[None, chunk], _sam_b_{n})")
                w(f"_sam_u_{n} = cute.recast_tensor(_sam_b_{n}, cutlass.Uint32)")
                for _j in range(4):
                    w(f"_sam_u_{n}[{_j}] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_sam_u_{n}[{_j}], _u{_j}_{src_n}])")
                w(f"cute.autovec_copy(_sam_b_{n}, sam_{n}_w[None, chunk])")
                continue
            if sf.along == "R" and not sm100_dx_col_q and nd in mx_row_ry_by_nd:
                src_n = mx_row_ry_by_nd[nd]
                w(f"cute.autovec_copy(ry_{src_n}, cute.zipped_divide(sy_{n}[local_row, None], (VEC,))[None, chunk ^ ((local_row // 8) * 2)])")
                continue
            lines, val = _expr.emit_tensorssa_lines(nd, names, cm, "m", **ckw)
            for ln in lines:
                w(ln)
            w(f"ry_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
            w(f"ry_{n}.store({val})")
            if sf.along == "R":                              # the column image is coded from the staged rows
                if sm100_dx_col_q:
                    w(f"ru_{n} = cute.recast_tensor(ry_{n}, cutlass.Uint32)")
                    if sm100_sdga:
                        w(f"_sam_b_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                        w(f"_sam_u_{n} = cute.recast_tensor(_sam_b_{n}, cutlass.Uint32)")
                        w("if r == 0:")
                        with w.block():
                            w("for _j in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"_sam_u_{n}[_j] = ru_{n}[_j] & cutlass.Uint32(0x7FFF7FFF)")
                        w("else:")
                        with w.block():
                            w(f"cute.autovec_copy(sam_{n}_w[None, chunk], _sam_b_{n})")
                            w("for _j in cutlass.range_constexpr(4):")
                            with w.block():
                                w(f"_ax_{n} = ru_{n}[_j] & cutlass.Uint32(0x7FFF7FFF)")
                                w(f"_sam_u_{n}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_sam_u_{n}[_j], _ax_{n}])")
                        w(f"cute.autovec_copy(_sam_b_{n}, sam_{n}_w[None, chunk])")
                    else:
                        w("for _j in cutlass.range_constexpr(4):")
                        with w.block():
                            w(f"_ax_{n} = ru_{n}[_j] & cutlass.Uint32(0x7FFF7FFF)")
                            w(f"amw_{n}[i][_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[amw_{n}[i][_j], _ax_{n}])")
                else:
                    w(f"cute.autovec_copy(ry_{n}, cute.zipped_divide(sy_{n}[local_row, None], (VEC,))[None, chunk ^ ((local_row // 8) * 2)])")
                continue
            mx_row_ry_by_nd[nd] = n
            if sm100_dx_col_q or bw_mx_vec:
                w(f"ru_{n} = cute.recast_tensor(ry_{n}, cutlass.Uint32)")
                w(f"_u0_{n} = ru_{n}[0] & cutlass.Uint32(0x7FFF7FFF)")
                w(f"_u1_{n} = ru_{n}[1] & cutlass.Uint32(0x7FFF7FFF)")
                w(f"_u2_{n} = ru_{n}[2] & cutlass.Uint32(0x7FFF7FFF)")
                w(f"_u3_{n} = ru_{n}[3] & cutlass.Uint32(0x7FFF7FFF)")
                mx_row_abs_by_nd[nd] = n
                w(f"_m01_{n} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_u0_{n}, _u1_{n}])")
                w(f"_m23_{n} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_u2_{n}, _u3_{n}])")
                w(f"_mp_{n} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_m01_{n}, _m23_{n}])")
                w("for off in (1, 2):")
                with w.block():
                    w(f"_mp_{n} = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_mp_{n}, cute.arch.shuffle_sync_bfly(_mp_{n}, offset=off)])")
                w(f"am_{n} = cute.arch.fmax((_mp_{n} << cutlass.Uint32(16)).bitcast(cutlass.Float32), (_mp_{n} & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32), nan=True)")
            else:
                w(f"am_{n} = cutlass.Float32(0.0)")
                w("for e in cutlass.range_constexpr(VEC):     # four consecutive lanes hold one 32-element block; NaN-propagating")
                w(f"    am_{n} = cute.arch.fmax(am_{n}, cute.math.absf(ry_{n}[e].to(cutlass.Float32)), nan=True)")
                w("for off in (1, 2):")
                w(f"    am_{n} = cute.arch.fmax(am_{n}, cute.arch.shuffle_sync_bfly(am_{n}, offset=off), nan=True)")
            w(f"b_{n} = cutlass.Uint32(cutlass.Float8E8M0FNU(am_{n} * RCP448).bitcast(cutlass.Uint8))")
            w(f"rs_{n} = cutlass.select_(b_{n} == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),   # every code the E4M3 NaN")
            w(f"                         (cutlass.Uint32(254) - b_{n}) << 23).bitcast(cutlass.Float32)")
            w(f"rq_{n} = cute.make_rmem_tensor((VEC,), {n}.element_type)")
            if (sm100_dx_col_q or bw_mx_vec) and o.dtype.name == "float8_e4m3fn":
                w(f"rqu_{n} = cute.recast_tensor(rq_{n}, cutlass.Uint32)")
                w(f"rqu_{n}[0] = cute.arch.inline_ptx({_PTX_BF16X4_SCALAR_E4M3X4!r}, write_only_types=[cutlass.Uint32], read_only_args=[ru_{n}[0], ru_{n}[1], rs_{n}])")
                w(f"rqu_{n}[1] = cute.arch.inline_ptx({_PTX_BF16X4_SCALAR_E4M3X4!r}, write_only_types=[cutlass.Uint32], read_only_args=[ru_{n}[2], ru_{n}[3], rs_{n}])")
            else:
                w(f"rq_{n}.store((ry_{n}.load().to(cutlass.Float32) * rs_{n}).to({n}.element_type))")
            if sm100_sdga or bw_mx_vec:
                if o.dtype.name == "float8_e4m3fn":
                    # Widen qr store from 64-bit STG.64 (8 B/lane) to 128-bit STG.128 (16 B/even lane)
                    # and pack 4 consecutive qr_sf scale bytes into 32-bit STG.32 (lanes 0, 16).
                    w(f"_q2_{n} = cute.arch.shuffle_sync_bfly(rqu_{n}[0], offset=1)")
                    w(f"_q3_{n} = cute.arch.shuffle_sync_bfly(rqu_{n}[1], offset=1)")
                    w("if (lane & 1) == 0:")
                    with w.block():
                        w(f"rq16_{n} = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                        w(f"rq16_{n}[0] = rqu_{n}[0]")
                        w(f"rq16_{n}[1] = rqu_{n}[1]")
                        w(f"rq16_{n}[2] = _q2_{n}")
                        w(f"rq16_{n}[3] = _q3_{n}")
                        w(f"cute.autovec_copy(cute.recast_tensor(rq16_{n}, {n}.element_type), g_mx16_{n}[None, chunk >> 1])")
                    w(f"_sf01_{n} = b_{n} | (cute.arch.shuffle_sync_bfly(b_{n}, offset=4) << cutlass.Uint32(8))")
                    w(f"_sf03_{n} = _sf01_{n} | (cute.arch.shuffle_sync_bfly(_sf01_{n}, offset=8) << cutlass.Uint32(16))")
                    w("if (lane & 15) == 0:")
                    with w.block():
                        w(f"_sfd32_{n} = cute.make_tensor(cute.recast_ptr({sf.name}.iterator, dtype=cutlass.Uint32), cute.make_layout(cute.size({sf.name}) // 4))")
                        w(f"_sfd32_{n}[(qr_sf_row_base >> 2) + ((chunk >> 4) * 128)] = _sf03_{n}")
                else:
                    w(f"cute.autovec_copy(rq_{n}, g_mx_{n}[None, chunk])")
                    w("if lane % 4 == 0:")
                    w(f"    {sf.name}[qr_sf_row_base + ((chunk >> 4) * 512) + ((chunk >> 2) & 3)] = b_{n}.to(cutlass.Uint8)")
            else:
                w(f"cute.autovec_copy(rq_{n}, cute.zipped_divide({n}[row, None], (VEC,))[None, chunk])")
                w("if lane % 4 == 0:")
                w(f"    {sf.name}[((row // 128) * (COLS // 128) + (chunk // 4) // 4) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + (chunk // 4) % 4] = "
                  f"b_{n}.to(cutlass.Uint8)")

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        if dyn_colcols:
            w("@cute.kernel")
            w(f"def kernel({_params(tensors, scalars)}):")
            with w.block():
                w("tidx, _, _ = cute.arch.thread_idx()")
                w("bidx, bidy, _ = cute.arch.block_idx()" if col_tile > 0 else "bidx, _, _ = cute.arch.block_idx()")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w(f"nrows = cute.size({first.name}, mode=[0])")
                w(f"ncols_v = cute.size({first.name}, mode=[1])")
                w("row_start = bidx * RPW")
                w("row_end = cutlass.min(row_start + RPW, nrows)")
                w("rcnt = row_end - row_start")
                w("if rcnt < 0:")
                with w.block():
                    w("rcnt = cutlass.Int32(0)")
                if col_tile > 0:
                    w("col_base = bidy * COL_TILE")
                    w("col_end = cutlass.min(col_base + COL_TILE, ncols_v)")
                    w("col = col_base + tidx")
                    w("while col < col_end:")
                else:
                    w("col = tidx")
                    w("while col < ncols_v:")
                with w.block():
                    for k in range(len(colreds)):
                        _emit_scalar_stack_init(w, f"_ds{k}", rpw_slots)
                    w("for _ri in range(rcnt):")
                    with w.block():
                        w("row = row_start + _ri")
                        for g in scalars:
                            if g.kind == "dscalar":
                                w(f"{g.name}_dv = {g.name}[0]")
                        for g in row_in:
                            w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
                        for g in full_in:
                            w(f"ld_{g.name} = {g.name}[row, col]" if g.dims == ("R", "C") else f"ld_{g.name} = {g.name}[col]")
                        cm = {}
                        for k, cr in enumerate(colreds):
                            lines, val = _expr.emit_tensorssa_lines(cr.node, names, cm, "c", **ckw)
                            for ln in lines:
                                w(ln)
                            _emit_scalar_stack_push(w, f"_ds{k}", rpw_bits, "_ri", val, f"d{k}")
                    for k, cr in enumerate(colreds):
                        pg = cr.part
                        _emit_scalar_stack_drain(w, f"_ds{k}", rpw_bits, rpw, "rcnt", f"acc{k}", f"dd{k}")
                        w(f"{pg.name}[bidx, col] = acc{k}")
                    w("col = col + THREADS")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            for k, cr in enumerate(colreds):
                og, pg = cr.out, cr.part
                _emit_canonical_merge(w, pg.name, og.name, f"cute.size({og.name}, mode=[0])",
                                      rpw, plan["colred.merge_slices"], og.name in prog.colmean, [], k, use_pdl=use_pdl)
            w("")
            w("@cute.jit")
            w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
            with w.block():
                if col_tile > 0:
                    w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.ceil_div(cute.size({first.name}, mode=[0]), RPW), cute.ceil_div(cute.size({first.name}, mode=[1]), COL_TILE), 1], "
                      f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
                else:
                    w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.ceil_div(cute.size({first.name}, mode=[0]), RPW), 1, 1], "
                      f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
                for k, cr in enumerate(colreds):
                    og, pg = cr.out, cr.part
                    w(f"merge{k}({pg.name}, {og.name}, cute.size({pg.name}, mode=[0]), cute.size({first.name}, mode=[0])).launch("
                      f"grid=[cute.ceil_div(cute.size({og.name}, mode=[0]), MERGE_COLS), 1, 1], "
                      f"block=[MERGE_COLS, MERGE_SLICES, 1], stream=stream{pdl_kw})")
            w("")
            w("return host")
            w("")
            w("")
            return
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, bidy, _ = cute.arch.block_idx()" if prog.batch else "bidx, _, _ = cute.arch.block_idx()")
            w("warp, lane = tidx // 32, tidx % 32")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            if prog.batch:                                 # batched rows: CTA (row m, block of ROWS_PER_CTA entries); a warp's entry is sliced off every tensor
                if rowloop:
                    raise EmitError("E-FAMILY", "batched rows with several rows a warp: not built", prog.where, "row.rows_per_warp 1")
                w(f"nbatch = cute.size({first.name}, mode=[0])")
                w("lb = bidy * ROWS_PER_CTA + warp")
                w("lc = cutlass.min(lb, nbatch - 1)         # a warp past the batch reads (and does nothing with) the last entry")
                alias = dict(prog.inplace)                 # an in-place output is its input (the host checks it is one tensor): one slice
                for g in tensors:
                    if g.batch and g.name in alias:
                        w(f"{g.name} = {alias[g.name]}")
                    elif g.batch:
                        w(f"{g.name} = {g.name}[lc, None, None]" if len(g.dims) == 2 else f"{g.name} = {g.name}[lc, None]")
            if mx_cols or (colreds and plan.get("colred.partial") not in ("warp", "cols")):
                w("smem = cutlass.utils.SmemAllocator()")
            for _, o, sf in mx_cols:                     # W1: the CTA's 32 rows of the BF16 value, for the column image
                if sm100_dx_col_q:
                    w(f"sam_{o.name} = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((ROWS_PER_CTA, COLS), stride=(COLS, 1)), byte_alignment=16)")
                else:
                    w(f"sy_{o.name} = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((32, COLS), stride=(COLS, 1)), byte_alignment=16)")
            if sm100_sdga:
                for k in range(len(colreds)):
                    w(f"sDga{k}_0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((ROWS_PER_CTA, COLS), stride=(COLS, 1)), byte_alignment=16)")
                    w(f"sDga{k}_1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((ROWS_PER_CTA, COLS), stride=(COLS, 1)), byte_alignment=16)")
            if colreds and plan.get("colred.partial") not in ("warp", "cols"):
                for k in range(len(colreds)):
                    w(f"sDg{k} = smem.allocate_tensor(cutlass.Float32, cute.make_layout((ROWS_PER_CTA, COLS)), byte_alignment=16)")
            if sm100_dx_col_q:
                if sm100_sdga:
                    w(f"nrows_h = cute.size({first.name}, mode=[0])")
                    w("gwarp_h = bidx * ROWS_PER_CTA + warp")
                    w("row_base_h = gwarp_h * RPW")
                    for k, cr in enumerate(colreds):
                        pg = cr.part
                        w(f"sDga{k}_0_w = cute.zipped_divide(sDga{k}_0[warp, None], (VEC,))")
                        w(f"sDga{k}_1_w = cute.zipped_divide(sDga{k}_1[warp, None], (VEC,))")
                        w(f"g_dgp{k}_w = cute.zipped_divide({pg.name}[gwarp_h, None], (VEC,))")
                    for g in full_in:
                        if g.dims != ("R", "C"):
                            w(f"g_{g.name} = cute.zipped_divide({g.name}, (VEC,))")
                    for _, o, _sf in mx_cols:
                        w(f"sam_{o.name}_w = cute.zipped_divide(sam_{o.name}[warp, None], (VEC,))")
                        w(f"_z_{o.name} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                        w(f"_z_{o.name}.fill(cutlass.BFloat16(0.0))")
                        w("for i in cutlass.range(ITERS, unroll=1):")
                        with w.block():
                            w("chunk = lane + 32 * i")
                            w(f"cute.autovec_copy(_z_{o.name}, sam_{o.name}_w[None, chunk])")
                else:
                    for _, o, _sf in mx_cols:
                        w(f"amw_{o.name} = []")
                    w("for i in cutlass.range_constexpr(ITERS):")
                    with w.block():
                        for _, o, _sf in mx_cols:
                            w(f"_aw_{o.name} = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                            w(f"_aw_{o.name}.fill(cutlass.Uint32(0))")
                            w(f"amw_{o.name}.append(_aw_{o.name})")
            if colreds and not sm100_sdga:               # per-lane binary-tree stack slots across the warp's rows
                for k in range(len(colreds)):
                    for b in range(rpw_slots):
                        w(f"dga{k}_{b} = []")
                w("for i in cutlass.range_constexpr(ITERS):")
                with w.block():
                    for k in range(len(colreds)):
                        for b in range(rpw_slots):
                            w(f"a{k}_{b} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                            w(f"a{k}_{b}.fill(0.0)")
                            w(f"dga{k}_{b}.append(a{k}_{b})")
            for k in range(len(totals)):                 # binary-tree stack for CTA total
                _emit_scalar_stack_init(w, f"tot{k}", rpw_slots)
            _r_unroll = 1 if sm100_sdga else (plan.get("colred.unroll", 0) if colcols else 0)
            with (_ForLoop(w, "r", "RPW", _r_unroll) if rowloop else _Same()):
                if prog.batch:
                    w(f"row = cutlass.select_(lb < nbatch, bidx, cute.size({first.name}, mode=[0]))")
                elif sm100_sdga:
                    w("row = row_base_h + r")
                else:
                    w(("row = bidx * RPW + r" if colcols else "row = (bidx * ROWS_PER_CTA + warp) * RPW + r") if rowloop else "row = bidx * ROWS_PER_CTA + warp")
                if mx_cols:
                    w("local_row = warp * RPW + r")
                whole = bool(plan.get("colred.whole"))
                if not whole:
                    w("if row < nrows_h:" if sm100_sdga else f"if row < cute.size({first.name}, mode=[0]):")
                with (_Same() if whole else w.block()):
                    for g in scalars:
                        if g.kind == "dscalar":
                            w(f"{g.name}_dv = {g.name}[0]  # a device scalar: one FP32 read when the kernel runs")
                    row_only_out = multi_red and not (full_out or mx_out or colreds or totals)
                    for g in full_in:
                        if sm100_sdga and g.dims != ("R", "C"):
                            continue
                        src = f"{g.name}[row, None]" if g.dims == ("R", "C") else g.name
                        if not (multi_red and vec == 1 and row_only_out):
                            w(f"g_{g.name} = cute.zipped_divide({src}, (VEC,))")
                    if sm100_sdga:
                        for _nd, o in full_out:
                            w(f"g_out_{o.name} = cute.zipped_divide({o.name}[row, None], (VEC,))")
                    if sm100_sdga or bw_mx_vec:
                        for _nd, o, _sf in mx_rows:
                            if o.dtype.name == "float8_e4m3fn":
                                w(f"g_mx16_{o.name} = cute.zipped_divide({o.name}[row, None], (16,))")
                            else:
                                w(f"g_mx_{o.name} = cute.zipped_divide({o.name}[row, None], (VEC,))")
                        if mx_rows:
                            w("qr_sf_row_base = (row // 128) * (COLS // 128) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4")
                    red_row_reads = {n.attr[1] for r in reds for n in _expr.nodes_of(r) if n.op == "row"} if row_only_out else set()
                    red_rats = {id(n) for r in reds for n in _expr.nodes_of(r) if n.op == "rat"} if row_only_out else set()
                    for g in row_in:
                        if row_only_out and g.name not in red_row_reads:
                            continue
                        if multi_red and g.dtype.name in ("int32", "int64"):
                            w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}.to(cutlass.Int32)")
                        else:
                            w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
                    if kept:
                        for g in keep_in:
                            w(f"k_{g.name} = []")
                    if multi_red:
                        opname = {
                            "rsum": ("cutlass.Float32(0.0)", "{a} + {b}", "ADD"),
                            "rmean": ("cutlass.Float32(0.0)", "{a} + {b}", "ADD"),
                            "rmax": ("cutlass.Float32(float('-inf'))", "cute.arch.fmax({a}, {b})", "MAX"),
                            "rmin": ("cutlass.Float32(float('inf'))", "cute.arch.fmin({a}, {b})", "MIN"),
                        }
                        memo = {}
                        for n in allnodes:
                            if n.op == "rat" and (not row_only_out or id(n) in red_rats):
                                lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                                for ln in lines:
                                    w(ln)

                        def _ready(n):
                            return all(id(m) in memo for m in _expr.nodes_of(n) if m.op in _expr.ROWRED)

                        def _emit_ready_rows(only_for_pending=False):
                            need = {id(m) for _, r in pending for m in _expr.nodes_of(r.args[0])} if only_for_pending else None
                            for n in allnodes:
                                if (n.kind == "row" and n.op not in _expr.LEAVES and n.op not in _expr.ROWRED
                                        and id(n) not in memo and _ready(n)
                                        and (need is None or id(n) in need)
                                        and any(m.op in _expr.ROWRED for m in _expr.nodes_of(n))):
                                    lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                                    for ln in lines:
                                        w(ln)

                        if cols is None and vec == 1:
                            w(f"ncols_v = cute.size({first.name}, mode=[1])")
                        pending = list(enumerate(reds))
                        first_pass = True
                        loaded_kept: set[str] = set()
                        while pending:
                            level = [(k, r) for k, r in pending if _ready(r.args[0])]
                            assert level, "a reduction that waits for itself"
                            pending = [(k, r) for k, r in pending if (k, r) not in level]
                            for k, r in level:
                                init, comb, red = opname[r.op]
                                w(f"acc{k} = {init}")
                            level_reads = {n.attr[1] for _, r in level for n in _expr.nodes_of(r) if n.op in ("in", "col")}
                            level_in = [g for g in full_in if g.name in level_reads]
                            if cols is not None:
                                w("for i in cutlass.range_constexpr(ITERS):")
                                with w.block():
                                    w(f"chunk = {lanechunk}")
                                    if first_pass and kept:
                                        for g in red_in:
                                            tile(g)
                                            w(f"k_{g.name}.append(rx_{g.name})")
                                    if tail:
                                        w("if chunk < CHUNKS:")
                                    with (w.block() if tail else _Same()):
                                        for g in level_in:
                                            if kept and g in red_in:
                                                if g.name in loaded_kept:
                                                    value(g, f"k_{g.name}[i]")
                                                elif vec == 1:
                                                    w(f"ld_{g.name} = {g.name}[row, chunk]" if g.dims == ("R", "C") else f"ld_{g.name} = {g.name}[chunk]")
                                                    w(f"k_{g.name}[i][0] = ld_{g.name}")
                                                else:
                                                    w(f"cute.autovec_copy(g_{g.name}[None, chunk], k_{g.name}[i])")
                                                    value(g, f"k_{g.name}[i]")
                                            elif vec == 1:
                                                w(f"ld_{g.name} = {g.name}[row, chunk]" if g.dims == ("R", "C") else f"ld_{g.name} = {g.name}[chunk]")
                                            else:
                                                tile(g)
                                                load(g)
                                                value(g)
                                        cm = dict(memo)
                                        for k, r in level:
                                            init, comb, red = opname[r.op]
                                            lines, val = _expr.emit_tensorssa_lines(r.args[0], names, cm, "p", **ckw)
                                            for ln in lines:
                                                w(ln)
                                            if vec > 1:
                                                rhs = _emit_vec_reduce_tree(w, val, vec, red, f"m{k}")
                                                w(f"acc{k} = {_add_rn(f'acc{k}', rhs)}" if red == "ADD"
                                                  else f"acc{k} = " + comb.format(a=f"acc{k}", b=rhs))
                                            else:
                                                w(f"acc{k} = " + comb.format(a=f"acc{k}", b=val))
                                if kept:
                                    for g in level_in:
                                        if g in red_in:
                                            loaded_kept.add(g.name)
                            else:
                                if vec == 1:
                                    w("for chunk in cutlass.range(lane, ncols_v, 32, unroll=4):")
                                else:
                                    w(f"for chunk in cutlass.range(lane, {ncols} // VEC, 32):")
                                with w.block():
                                    for g in level_in:
                                        if vec == 1:
                                            w(f"ld_{g.name} = {g.name}[row, chunk]" if g.dims == ("R", "C") else f"ld_{g.name} = {g.name}[chunk]")
                                        else:
                                            tile(g)
                                            load(g)
                                            value(g)
                                    cm = dict(memo)
                                    for k, r in level:
                                        init, comb, red = opname[r.op]
                                        lines, val = _expr.emit_tensorssa_lines(r.args[0], names, cm, "p", **ckw)
                                        for ln in lines:
                                            w(ln)
                                        if vec > 1:
                                            rhs = _emit_vec_reduce_tree(w, val, vec, red, f"d{k}")
                                            w(f"acc{k} = {_add_rn(f'acc{k}', rhs)}" if red == "ADD"
                                              else f"acc{k} = " + comb.format(a=f"acc{k}", b=rhs))
                                        else:
                                            w(f"acc{k} = " + comb.format(a=f"acc{k}", b=val))
                            first_pass = False
                            for k, r in level:
                                init, comb, _ = opname[r.op]
                                for off in offs:
                                    w(f"acc{k} = " + comb.format(a=f"acc{k}", b=f"cute.arch.shuffle_sync_bfly(acc{k}, offset={off})"))
                                if r.op == "rmean":
                                    w(f"acc{k} = acc{k} / cutlass.Float32({ncols})")
                                memo[id(r)] = f"acc{k}"
                            if pending:
                                _emit_ready_rows(only_for_pending=True)
                            elif not row_only_out:
                                _emit_ready_rows(only_for_pending=False)
                    else:
                        for i in range(len(reds)):
                            w(f"acc{i} = cutlass.Float32(0.0)")
                        # pass 1: the reductions
                        if colcols or not reds:
                            pass                                   # a program of column sums only: no reduction
                        elif cols is not None:
                            if sm100_mx_colred and not sm100_unroll_p1:
                                w("for i in cutlass.range(ITERS, unroll=1):")
                            else:
                                w("for i in cutlass.range_constexpr(ITERS):")
                            with w.block():
                                w(f"chunk = {lanechunk}")
                                for g in red_in:
                                    tile(g)
                                    if g in keep_in:
                                        w(f"k_{g.name}.append(rx_{g.name})")
                                if tail:
                                    w("if chunk < CHUNKS:")
                                with (w.block() if tail else _Same()):
                                    for g in red_in:
                                        load(g)
                                        value(g)
                                    accumulate()
                        else:
                            w(f"for chunk in cutlass.range(lane, {ncols} // VEC, 32):")
                            with w.block():
                                for g in red_in:
                                    tile(g)
                                    load(g)
                                    value(g)
                                accumulate()
                        memo = {}
                        for i, r in enumerate(reds):
                            for off in offs:                       # unrolled: one shuffle per offset, in order
                                w(f"acc{i} = acc{i} + cute.arch.shuffle_sync_bfly(acc{i}, offset={off})")
                            if r.op == "rmean":
                                w(f"acc{i} = acc{i} / cutlass.Float32({ncols})")
                            memo[id(r)] = f"acc{i}"
                    # the row values: every row-shaped node a store reads, once per row
                    if row_only_out:
                        w("if lane == 0:")
                        with w.block():
                            for g in row_in:
                                if g.name not in red_row_reads:
                                    if g.dtype.name in ("int32", "int64"):
                                        w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}.to(cutlass.Int32)")
                                    else:
                                        w(f"rv_{g.name} = {_row_read_expr(g, size_hints)}")
                            for n in allnodes:
                                if n.op == "rat" and id(n) not in memo:
                                    lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                                    for ln in lines:
                                        w(ln)
                            for st in stores:
                                o = st.out
                                lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "r", **ckw)
                                for ln in lines:
                                    w(ln)
                                if o.parity >= 0:
                                    w(f"if row % 2 == {o.parity}:")
                                    w(f"    {o.name}[row // 2] = ({val}).to({o.name}.element_type)")
                                else:
                                    w(f"{o.name}[row{'' if o.column < 0 else f', {o.column}'}] = ({val}).to({o.name}.element_type)")
                    else:
                        for st in stores:
                            for n in _expr.nodes_of(st.node):
                                if n.kind == "row" and n.op not in _expr.LEAVES and id(n) not in memo:
                                    lines, _ = _expr.emit_tensorssa_lines(n, names, memo, "r", **ckw)
                                    for ln in lines:
                                        w(ln)
                        for st in stores:
                            o = st.out
                            if o.total:
                                lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "r", **ckw)
                                k = [x.name for _, x in totals].index(o.name)
                                w("if warp == 0 and lane == 0:")
                                with w.block():
                                    for ln in lines:
                                        w(ln)
                                    _emit_scalar_stack_push(w, f"tot{k}", rpw_bits, "r", val, f"t{k}")
                            elif st.node.kind == "row":
                                lines, val = _expr.emit_tensorssa_lines(st.node, names, memo, "r", **ckw)
                                for ln in lines:
                                    w(ln)
                                w("if lane == 0:")
                                if o.parity >= 0:
                                    w(f"    if row % 2 == {o.parity}:")
                                    w(f"        {o.name}[row // 2] = ({val}).to({o.name}.element_type)")
                                else:
                                    w(f"    {o.name}[row{'' if o.column < 0 else f', {o.column}'}] = ({val}).to({o.name}.element_type)")
                    # pass 2: the map over the row
                    if full_out or mx_out or colreds:
                        fresh = [g for g in full_in if g.name in map_reads and not (g in keep_in)]
                        reused = [g for g in red_in if (g in keep_in) and g.name in map_reads]
                        if cols is not None:
                            if sm100_sdga:
                                w("for i in cutlass.range(ITERS, unroll=1):")
                            else:
                                w("for i in cutlass.range_constexpr(ITERS):")
                            with w.block():
                                w(f"chunk = {lanechunk}")
                                if tail:
                                    w("if chunk < CHUNKS:")
                                with (w.block() if tail else _Same()):
                                    for g in reused:
                                        value(g, f"k_{g.name}[i]")
                                    for g in fresh:
                                        tile(g)
                                        load(g)
                                        value(g)
                                    store_full(memo)
                        else:
                            w(f"for chunk in cutlass.range(lane, {ncols} // VEC, 32):")
                            with w.block():
                                for g in fresh:
                                    tile(g)
                                    load(g)
                                    value(g)
                                store_full(memo)

            if sm100_dx_col_q and not sm100_sdga:
                # Flush per-warp BF16 column amax into sam_* before dgamma_part drain so amw_* registers retire early.
                for _, o, _sf in mx_cols:
                    n = o.name
                    w("for i in cutlass.range_constexpr(ITERS):")
                    with w.block():
                        w("chunk = lane + 32 * i")
                        w(f"cute.autovec_copy(cute.recast_tensor(amw_{n}[i], cutlass.BFloat16), cute.zipped_divide(sam_{n}[warp, None], (VEC,))[None, chunk])")
            if colreds:
                w(f"_nrows_cr = cute.size({first.name}, mode=[0])")
                w(f"_base_cr = {'bidx * RPW' if colcols else '(bidx * ROWS_PER_CTA + warp) * RPW'}")
                w("_rcnt_cr = cutlass.min(RPW, _nrows_cr - _base_cr)")
                w("if _rcnt_cr < 0:")
                with w.block():
                    w("_rcnt_cr = cutlass.Int32(0)")
            if colreds and plan.get("colred.partial") in ("warp", "cols"):     # one partial row per warp (per CTA for 'cols'): canonical binary-tree drain
                w("gwarp = bidx" if colcols else "gwarp = bidx * ROWS_PER_CTA + warp")
                for k, cr in enumerate(colreds):
                    pg = cr.part
                    if sm100_mx_colred and rpw_bits > 0 and vec > 1 and not tail:
                        if sm100_sdga:
                            # When _rcnt_cr == 8, r=7 already wrote the exact canonical tree sum to dgamma_part[gwarp].
                            w(f"if _rcnt_cr != {rpw}:")
                            with w.block():
                                w("for i in cutlass.range(ITERS, unroll=1):")
                                with w.block():
                                    w(f"chunk = {lanechunk}")
                                    w(f"_rd0_{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                                    w(f"_rd1_{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                                    w(f"_rd2_{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                                    w(f"_ro_{k} = cute.make_rmem_tensor((VEC,), cutlass.Float32)")
                                    w(f"cute.autovec_copy(sDga{k}_0_w[None, chunk], _rd0_{k})")
                                    w(f"cute.autovec_copy(sDga{k}_1_w[None, chunk], _rd1_{k})")
                                    w(f"if ((_rcnt_cr >> 2) & 1) != 0:")
                                    with w.block():
                                        w(f"cute.autovec_copy(g_dgp{k}_w[None, chunk], _rd2_{k})")
                                    w("for j in cutlass.range_constexpr(VEC):")
                                    with w.block():
                                        w(f"_wd{k}_0 = _rd0_{k}[j]")
                                        w(f"_wd{k}_1 = _rd1_{k}[j]")
                                        w(f"_wd{k}_2 = _rd2_{k}[j]")
                                        _emit_scalar_stack_drain(w, f"_wd{k}", rpw_bits, None, "_rcnt_cr", f"_wo{k}", f"wd{k}")
                                        w(f"_ro_{k}[j] = _wo{k}")
                                    w(f"cute.autovec_copy(_ro_{k}, g_dgp{k}_w[None, chunk])")
                        else:
                            w(f"if _rcnt_cr == {rpw}:")
                            with w.block():
                                w("for i in cutlass.range_constexpr(ITERS):")
                                with w.block():
                                    w(f"chunk = {lanechunk}")
                                    w(f"cute.autovec_copy(dga{k}_{rpw_bits - 1}[i], cute.zipped_divide({pg.name}[gwarp, None], (VEC,))[None, chunk])")
                            w("else:")
                            with w.block():
                                w("for i in cutlass.range_constexpr(ITERS):")
                                with w.block():
                                    w(f"chunk = {lanechunk}")
                                    w("for j in cutlass.range_constexpr(VEC):")
                                    with w.block():
                                        for b in range(rpw_slots):
                                            w(f"_wd{k}_{b} = dga{k}_{b}[i][j]")
                                        _emit_scalar_stack_drain(w, f"_wd{k}", rpw_bits, None, "_rcnt_cr", f"_wo{k}", f"wd{k}")
                                        w(f"{pg.name}[gwarp, chunk * VEC + j] = _wo{k}")
                    else:
                        w("for i in cutlass.range_constexpr(ITERS):")
                        with w.block():
                            w(f"chunk = {lanechunk}")
                            if tail:
                                w("if chunk < CHUNKS:")
                            with (w.block() if tail else _Same()):
                                w("for j in cutlass.range_constexpr(VEC):")
                                with w.block():
                                    if rpw_bits == 0:
                                        w(f"{pg.name}[gwarp, chunk * VEC + j] = dga{k}_0[i][j] if _rcnt_cr > 0 else cutlass.Float32(0.0)")
                                    else:
                                        for b in range(rpw_slots):
                                            w(f"_wd{k}_{b} = dga{k}_{b}[i][j]")
                                        _emit_scalar_stack_drain(w, f"_wd{k}", rpw_bits, rpw, "_rcnt_cr", f"_wo{k}", f"wd{k}")
                                        w(f"{pg.name}[gwarp, chunk * VEC + j] = _wo{k}")
                for k, (_, o) in enumerate(totals):      # canonical binary-tree drain for CTA total
                    w("if warp == 0 and lane == 0:")
                    with w.block():
                        _emit_scalar_stack_drain(w, f"tot{k}", rpw_bits, rpw, "_rcnt_cr", f"_to{k}", f"td{k}")
                        w(f"{o.name}_part[bidx] = _to{k}")
            elif colreds:                                # the warps' sums meet in shared memory and fold via canonical binary tree
                for k in range(len(colreds)):
                    w("for i in cutlass.range_constexpr(ITERS):")
                    with w.block():
                        w("chunk = lane + 32 * i")
                        if tail:
                            w("if chunk < CHUNKS:")
                        with (w.block() if tail else _Same()):
                            w("for j in cutlass.range_constexpr(VEC):")
                            with w.block():
                                if rpw_bits == 0:
                                    w(f"sDg{k}[warp, chunk * VEC + j] = dga{k}_0[i][j] if _rcnt_cr > 0 else cutlass.Float32(0.0)")
                                else:
                                    for b in range(rpw_slots):
                                        w(f"_cd{k}_{b} = dga{k}_{b}[i][j]")
                                    _emit_scalar_stack_drain(w, f"_cd{k}", rpw_bits, rpw, "_rcnt_cr", f"_co{k}", f"cd{k}")
                                    w(f"sDg{k}[warp, chunk * VEC + j] = _co{k}")
                w("cute.arch.sync_threads()")
                rpc = int(plan["rows_per_cta"])
                rpc_bits = (rpc - 1).bit_length() if rpc > 1 else 0
                rpc_slots = max(1, rpc_bits)
                w("_cta_rows = _nrows_cr - bidx * (ROWS_PER_CTA * RPW)")
                w("if _cta_rows < 0:")
                with w.block():
                    w("_cta_rows = cutlass.Int32(0)")
                w("_wcnt = cutlass.min(ROWS_PER_CTA, (_cta_rows + RPW - 1) // RPW)")
                w("for col in range(tidx, COLS, ROWS_PER_CTA * 32):")
                with w.block():
                    for k, cr in enumerate(colreds):
                        pg = cr.part
                        _emit_scalar_stack_init(w, f"_ws{k}", rpc_slots)
                        w("for ww in range(_wcnt):")
                        with w.block():
                            _emit_scalar_stack_push(w, f"_ws{k}", rpc_bits, "ww", f"sDg{k}[ww, col]", f"ws{k}")
                        _emit_scalar_stack_drain(w, f"_ws{k}", rpc_bits, rpc, "_wcnt", f"tot{k}", f"wsd{k}")
                        w(f"{pg.name}[bidx, col] = tot{k}")
            if mx_cols:                                  # W1: the column image from the staged rows: four lanes per 8 columns
                if sm100_dx_col_q:
                    # Per-warp BF16 column amax already flushed into sam_* (6 KiB SMEM for C=768 vs 48 KiB sy_qc);
                    # quantize dx -> qc with coalesced STG.128 (16 FP8 bytes/lane, 2 rows/warp at a time).
                    w("cute.arch.sync_threads()")
                    w(f"c_rows = cute.size({first.name}, mode=[0])")
                    w("rk = (c_rows // 32 + 3) // 4")
                    w("hw = lane >> 4")
                    w("hl = lane & 15")
                    w("w_grp = warp * 2 + hw")
                    for _v, o, sf in mx_cols:
                        n = o.name
                        dx_name = mx_col_dx_map[n]
                        w("for _ci in cutlass.range(ITERS, unroll=1):")
                        with w.block():
                            w("c16 = _ci * 16 + hl")
                            w(f"_am_acc_{n} = cute.make_rmem_tensor((16,), cutlass.BFloat16)")
                            w(f"_am_tmp_{n} = cute.make_rmem_tensor((16,), cutlass.BFloat16)")
                            w(f"cute.autovec_copy(cute.zipped_divide(sam_{n}[0, None], (16,))[None, c16], _am_acc_{n})")
                            w(f"_au_acc_{n} = cute.recast_tensor(_am_acc_{n}, cutlass.Uint32)")
                            w(f"_au_tmp_{n} = cute.recast_tensor(_am_tmp_{n}, cutlass.Uint32)")
                            w("for _w in cutlass.range_constexpr(1, 4):")
                            with w.block():
                                w(f"cute.autovec_copy(cute.zipped_divide(sam_{n}[_w, None], (16,))[None, c16], _am_tmp_{n})")
                                w("for _j in cutlass.range_constexpr(8):")
                                with w.block():
                                    w(f"_au_acc_{n}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[_au_acc_{n}[_j], _au_tmp_{n}[_j]])")
                            w(f"rs16_{n} = cute.make_rmem_tensor((16,), cutlass.Float32)")
                            w(f"b_s0_{n} = cutlass.Uint32(0)")
                            w(f"b_s1_{n} = cutlass.Uint32(0)")
                            w("for _j in cutlass.range_constexpr(8):")
                            with w.block():
                                w(f"_mf = _au_acc_{n}[_j]")
                                w("_s_lo = (_mf << cutlass.Uint32(16)).bitcast(cutlass.Float32) * RCP448")
                                w("_s_hi = (_mf & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32) * RCP448")
                                w("_bp = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Uint16], read_only_args=[_s_hi, _s_lo])")
                                w("_b_lo = cutlass.Uint32(_bp) & cutlass.Uint32(0xFF)")
                                w("_b_hi = cutlass.Uint32(_bp) >> cutlass.Uint32(8)")
                                w(f"rs16_{n}[2 * _j] = cutlass.select_(_b_lo == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - _b_lo) << 23).bitcast(cutlass.Float32)")
                                w(f"rs16_{n}[2 * _j + 1] = cutlass.select_(_b_hi == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - _b_hi) << 23).bitcast(cutlass.Float32)")
                                w(f"b_s0_{n} = cutlass.select_(w_grp == cutlass.Int32(_j), _b_lo, b_s0_{n})")
                                w(f"b_s1_{n} = cutlass.select_(w_grp == cutlass.Int32(_j), _b_hi, b_s1_{n})")
                            w("mn0 = c16 * 16 + w_grp * 2")
                            w(f"qc_sf_i0_{n} = ((mn0 // 128) * rk + bidx // 4) * 512 + (mn0 % 32) * 16 + ((mn0 // 32) % 4) * 4 + bidx % 4")
                            w(f"{sf.name}[qc_sf_i0_{n}] = b_s0_{n}.to(cutlass.Uint8)")
                            w(f"{sf.name}[qc_sf_i0_{n} + 16] = b_s1_{n}.to(cutlass.Uint8)")
                            w(f"rb16_{n} = cute.make_rmem_tensor((16,), cutlass.BFloat16)")
                            w(f"rq16_{n} = cute.make_rmem_tensor((16,), {n}.element_type)")
                            if o.dtype.name == "float8_e4m3fn":
                                w(f"rbu16_{n} = cute.recast_tensor(rb16_{n}, cutlass.Uint32)")
                                w(f"rqu16_{n} = cute.recast_tensor(rq16_{n}, cutlass.Uint32)")
                            else:
                                w(f"rs16_ld_{n} = rs16_{n}.load()")
                            w("for _rp in cutlass.range(4, unroll=2):")
                            with w.block():
                                w(f"q_row_{n} = bidx * 32 + warp * 8 + _rp * 2 + hw")
                                w(f"if q_row_{n} < c_rows:")
                                with w.block():
                                    w(f"cute.autovec_copy(cute.zipped_divide({dx_name}[q_row_{n}, None], (16,))[None, c16], rb16_{n})")
                                    if o.dtype.name == "float8_e4m3fn":
                                        for _q4 in range(4):
                                            w(f"rqu16_{n}[{_q4}] = cute.arch.inline_ptx({_PTX_BF16X4_VEC_E4M3X4!r}, write_only_types=[cutlass.Uint32], read_only_args=[rbu16_{n}[{2 * _q4}], rbu16_{n}[{2 * _q4 + 1}], rs16_{n}[{4 * _q4}], rs16_{n}[{4 * _q4 + 1}], rs16_{n}[{4 * _q4 + 2}], rs16_{n}[{4 * _q4 + 3}]])")
                                    else:
                                        w(f"rq16_{n}.store((rb16_{n}.load().to(cutlass.Float32) * rs16_ld_{n}).to({n}.element_type))")
                                    w(f"cute.autovec_copy(rq16_{n}, cute.zipped_divide({n}[q_row_{n}, None], (16,))[None, c16])")
                else:
                    stream_mx_cols = sm100_mx_colred
                    w("cute.arch.sync_threads()")
                    w(f"c_rows = cute.size({first.name}, mode=[0])")
                    w("rk = (c_rows // 32 + 3) // 4")
                    if stream_mx_cols or bw_mx_vec:
                        w("for kr in cutlass.range(COL_ROUNDS, unroll=1):")
                    else:
                        w("for kr in cutlass.range_constexpr(COL_ROUNDS):")
                    with w.block():
                        w("ctid = kr * THREADS + tidx")
                        w("if ctid < CHUNKS * 4:")
                        with w.block():
                            w("cq = ctid % 4")
                            w("cg = ctid // 4")
                            for v, o, sf in mx_cols:
                                n = o.name
                                if bw_mx_vec and o.dtype.name == "float8_e4m3fn":
                                    w(f"am_u_{n} = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                                    w(f"am_u_{n}.fill(cutlass.Uint32(0))")
                                    w(f"rb_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                                    w(f"rbu_tmp_{n} = cute.recast_tensor(rb_{n}, cutlass.Uint32)")
                                    w("for cr in cutlass.range(8, unroll=4):")
                                    with w.block():
                                        w(f"cute.autovec_copy(cute.zipped_divide(sy_{n}[cq * 8 + cr, None], (VEC,))[None, cg ^ (cq * 2)], rb_{n})")
                                        w("for _j in cutlass.range_constexpr(4):")
                                        with w.block():
                                            w(f"_ax = rbu_tmp_{n}[_j] & cutlass.Uint32(0x7FFF7FFF)")
                                            w(f"am_u_{n}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[am_u_{n}[_j], _ax])")
                                    w("for _j in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w("for off in (1, 2):")
                                        with w.block():
                                            w(f"am_u_{n}[_j] = cute.arch.inline_ptx('max.NaN.bf16x2 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Uint32], read_only_args=[am_u_{n}[_j], cute.arch.shuffle_sync_bfly(am_u_{n}[_j], offset=off)])")
                                    w(f"rs_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w("mn_base = cg * 8")
                                    w(f"qc_sf_base_{n} = ((mn_base // 128) * rk + bidx // 4) * 512 + (mn_base % 32) * 16 + ((mn_base // 32) % 4) * 4 + bidx % 4")
                                    w("for _j in cutlass.range_constexpr(4):")
                                    with w.block():
                                        w(f"_mf = am_u_{n}[_j]")
                                        w("_s_lo = (_mf << cutlass.Uint32(16)).bitcast(cutlass.Float32) * RCP448")
                                        w("_s_hi = (_mf & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32) * RCP448")
                                        w("_bp = cute.arch.inline_ptx('cvt.rp.ue8m0x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Uint16], read_only_args=[_s_hi, _s_lo])")
                                        w("_b_lo = cutlass.Uint32(_bp) & cutlass.Uint32(0xFF)")
                                        w("_b_hi = cutlass.Uint32(_bp) >> cutlass.Uint32(8)")
                                        w(f"rs_{n}[2 * _j] = cutlass.select_(_b_lo == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - _b_lo) << 23).bitcast(cutlass.Float32)")
                                        w(f"rs_{n}[2 * _j + 1] = cutlass.select_(_b_hi == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000), (cutlass.Uint32(254) - _b_hi) << 23).bitcast(cutlass.Float32)")
                                        w("if cq == 0:")
                                        with w.block():
                                            w(f"{sf.name}[qc_sf_base_{n} + (2 * _j) * 16] = _b_lo.to(cutlass.Uint8)")
                                            w(f"{sf.name}[qc_sf_base_{n} + (2 * _j + 1) * 16] = _b_hi.to(cutlass.Uint8)")
                                    w("for cr in cutlass.range(8, unroll=4):")
                                    with w.block():
                                        w(f"cute.autovec_copy(cute.zipped_divide(sy_{n}[cq * 8 + cr, None], (VEC,))[None, cg ^ (cq * 2)], rb_{n})")
                                        w(f"_q0 = cute.arch.inline_ptx({_PTX_BF16X4_VEC_E4M3X4!r}, write_only_types=[cutlass.Uint32], read_only_args=[rbu_tmp_{n}[0], rbu_tmp_{n}[1], rs_{n}[0], rs_{n}[1], rs_{n}[2], rs_{n}[3]])")
                                        w(f"_q1 = cute.arch.inline_ptx({_PTX_BF16X4_VEC_E4M3X4!r}, write_only_types=[cutlass.Uint32], read_only_args=[rbu_tmp_{n}[2], rbu_tmp_{n}[3], rs_{n}[4], rs_{n}[5], rs_{n}[6], rs_{n}[7]])")
                                        w("_q2 = cute.arch.shuffle_sync_bfly(_q0, offset=4)")
                                        w("_q3 = cute.arch.shuffle_sync_bfly(_q1, offset=4)")
                                        w("if (lane & 4) == 0:")
                                        with w.block():
                                            w(f"rq16_{n} = cute.make_rmem_tensor((4,), cutlass.Uint32)")
                                            w(f"rq16_{n}[0] = _q0")
                                            w(f"rq16_{n}[1] = _q1")
                                            w(f"rq16_{n}[2] = _q2")
                                            w(f"rq16_{n}[3] = _q3")
                                            w(f"cute.autovec_copy(cute.recast_tensor(rq16_{n}, {n}.element_type), cute.zipped_divide({n}[bidx * 32 + cq * 8 + cr, None], (16,))[None, cg >> 1])")
                                elif stream_mx_cols:
                                    w(f"am_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w(f"am_{n}.fill(0.0)")
                                    w(f"rb_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                                    w(f"rt_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w("for cr in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"cute.autovec_copy(cute.zipped_divide(sy_{n}[cq * 8 + cr, None], (VEC,))[None, cg ^ (cq * 2)], rb_{n})")
                                        w(f"rt_{n}.store(rb_{n}.load().to(cutlass.Float32))")
                                        w("for e in cutlass.range_constexpr(8):")
                                        w(f"    am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.math.absf(rt_{n}[e]), nan=True)")
                                    w("for e in cutlass.range_constexpr(8):")
                                    w("    for off in (1, 2):")
                                    w(f"        am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.arch.shuffle_sync_bfly(am_{n}[e], offset=off), nan=True)")
                                    w(f"rs_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w("for e in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"b = cutlass.Uint32(cutlass.Float8E8M0FNU(am_{n}[e] * RCP448).bitcast(cutlass.Uint8))")
                                        w(f"rs_{n}[e] = cutlass.select_(b == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),   # every code the E4M3 NaN")
                                        w("                         (cutlass.Uint32(254) - b) << 23).bitcast(cutlass.Float32)")
                                        w("if cq == 0:")
                                        with w.block():
                                            w("mn = cg * 8 + e")
                                            w(f"{sf.name}[((mn // 128) * rk + bidx // 4) * 512 + (mn % 32) * 16 + ((mn // 32) % 4) * 4 + bidx % 4] = "
                                              "b.to(cutlass.Uint8)")
                                    w(f"rq_{n} = cute.make_rmem_tensor((8,), {n}.element_type)")
                                    w("for cr in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"cute.autovec_copy(cute.zipped_divide(sy_{n}[cq * 8 + cr, None], (VEC,))[None, cg ^ (cq * 2)], rb_{n})")
                                        w(f"rq_{n}.store((rb_{n}.load().to(cutlass.Float32) * rs_{n}.load()).to({n}.element_type))")
                                        w(f"cute.autovec_copy(rq_{n}, cute.zipped_divide({n}[bidx * 32 + cq * 8 + cr, None], (VEC,))[None, cg])")
                                else:
                                    w(f"rf_{n} = []")
                                    w(f"am_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w(f"am_{n}.fill(0.0)")
                                    w("for cr in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"rb_{n} = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)")
                                        w(f"cute.autovec_copy(cute.zipped_divide(sy_{n}[cq * 8 + cr, None], (VEC,))[None, cg ^ (cq * 2)], rb_{n})")
                                        w(f"rt_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                        w(f"rt_{n}.store(rb_{n}.load().to(cutlass.Float32))")
                                        w(f"rf_{n}.append(rt_{n})")
                                        w("for e in cutlass.range_constexpr(8):")
                                        w(f"    am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.math.absf(rt_{n}[e]), nan=True)")
                                    w("for e in cutlass.range_constexpr(8):")
                                    w("    for off in (1, 2):")
                                    w(f"        am_{n}[e] = cute.arch.fmax(am_{n}[e], cute.arch.shuffle_sync_bfly(am_{n}[e], offset=off), nan=True)")
                                    w(f"sb_{n} = []")
                                    w(f"rs_{n} = cute.make_rmem_tensor((8,), cutlass.Float32)")
                                    w("for e in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"b = cutlass.Uint32(cutlass.Float8E8M0FNU(am_{n}[e] * RCP448).bitcast(cutlass.Uint8))")
                                        w(f"rs_{n}[e] = cutlass.select_(b == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),   # every code the E4M3 NaN")
                                        w("                         (cutlass.Uint32(254) - b) << 23).bitcast(cutlass.Float32)")
                                        w(f"sb_{n}.append(b)")
                                    w("for cr in cutlass.range_constexpr(8):")
                                    with w.block():
                                        w(f"rq_{n} = cute.make_rmem_tensor((8,), {n}.element_type)")
                                        w(f"rq_{n}.store((rf_{n}[cr].load() * rs_{n}.load()).to({n}.element_type))")
                                        w(f"cute.autovec_copy(rq_{n}, cute.zipped_divide({n}[bidx * 32 + cq * 8 + cr, None], (VEC,))[None, cg])")
                                    w("if cq == 0:")
                                    with w.block():
                                        w("for e in cutlass.range_constexpr(8):")
                                        with w.block():
                                            w("mn = cg * 8 + e")
                                            w(f"{sf.name}[((mn // 128) * rk + bidx // 4) * 512 + (mn % 32) * 16 + ((mn // 32) % 4) * 4 + bidx % 4] = "
                                              f"sb_{n}[e].to(cutlass.Uint8)")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        for k, cr in enumerate(colreds):
            og, pg = cr.out, cr.part
            c_lim = f"cute.size({og.name}, mode=[0])" if cols is None else "COLS"
            _emit_canonical_merge(w, pg.name, og.name, c_lim, part_stride, plan["colred.merge_slices"],
                                  og.name in prog.colmean, totals, k, hoist_stride=is_blackwell, use_pdl=use_pdl)
        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            if prog.batch:
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.size({first.name}, mode=[1]), cute.ceil_div(cute.size({first.name}, mode=[0]), ROWS_PER_CTA), 1], "
                  f"block=[THREADS, 1, 1], stream=stream{pdl_kw})")
            else:
                w(f"kernel({_args(tensors, scalars)}).launch(grid=[cute.ceil_div(cute.size({first.name}, mode=[0]), "
                  f"{'RPW' if colcols else 'ROWS_PER_CTA * RPW' if rowloop else 'ROWS_PER_CTA'}), 1, 1], block=[THREADS, 1, 1], stream=stream{pdl_kw})")
            for k, cr in enumerate(colreds):
                og, pg = cr.out, cr.part
                tt = "".join(f", {o.name}_part, {o.name}" for _, o in totals) if k == 0 else ""
                c_grid = f"cute.size({og.name}, mode=[0])" if cols is None else "COLS"
                w(f"merge{k}({pg.name}, {og.name}{tt}, cute.size({pg.name}, mode=[0]), cute.size({first.name}, mode=[0])).launch(grid=[cute.ceil_div({c_grid}, MERGE_COLS), 1, 1], "
                  f"block=[MERGE_COLS, MERGE_SLICES, 1], stream=stream{pdl_kw})")
        w("")
        w("return host")
    w("")
    w("")
