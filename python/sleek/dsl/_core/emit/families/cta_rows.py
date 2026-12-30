# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CTA-per-row family emitter (xent, margins, mixture_loss, value_embed_mix_update)."""
from __future__ import annotations

from typing import Any

from ... import expr as _expr
from ...base import TARGETS, EmitError, dt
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

_PTX_UNPACK_BF16X4 = (
    "{ .reg .b32 _l0, _h0, _l1, _h1; "
    "shl.b32 _l0, {$r0}, 16; and.b32 _h0, {$r0}, 0xFFFF0000; mov.b32 {$w0}, _l0; mov.b32 {$w1}, _h0; "
    "shl.b32 _l1, {$r1}, 16; and.b32 _h1, {$r1}, 0xFFFF0000; mov.b32 {$w2}, _l1; mov.b32 {$w3}, _h1; }"
)

_PTX_PACK_BF16X4 = (
    "{ cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0}; "
    "cvt.rn.bf16x2.f32 {$w1}, {$r3}, {$r2}; }"
)

_PTX_LD_NC_BF16 = (
    "{ .reg .b16 _h; ld.global.nc.u16 _h, [{$r0}]; cvt.f32.bf16 {$w0}, _h; }"
)

_PTX_LD_BF16 = (
    "{ .reg .b16 _h; ld.global.u16 _h, [{$r0}]; cvt.f32.bf16 {$w0}, _h; }"
)

_PTX_ST_BF16 = (
    "{ .reg .b16 _h; cvt.rn.bf16.f32 _h, {$r1}; st.global.u16 [{$r0}], _h; }"
)


def _has_rowred(nd) -> bool:
    return any(m.op in _expr.ROWRED for m in _expr.nodes_of(nd))


def _data_leafs(nd) -> set[str]:
    return {m.attr[1] for m in _expr.nodes_of(nd) if m.op in ("in", "col")}


def _collect_pass1_cut(post_outs, pass1_leafs: set[str]):
    """Find maximal Pass-1 full subexpressions referenced by Pass-2 outputs (deduplicated by canonical form)."""
    cached: list = []
    by_canon: dict[str, int] = {}

    def walk(n):
        if n.kind == "full" and not _has_rowred(n):
            lfs = _data_leafs(n)
            if lfs and lfs <= pass1_leafs:
                c = _expr.canonical(n)
                if c not in by_canon:
                    by_canon[c] = len(cached)
                    cached.append(n)
                return
        for a in n.args:
            walk(a)

    for nd, _ in post_outs:
        walk(nd)
    return cached, by_canon


def _pass2_needed_inputs(post_outs, cache_by_canon: dict[str, int]) -> set[str]:
    """Collect data leaf names that Pass 2 still must load after replacing cached Pass-1 expressions."""
    need: set[str] = set()

    def walk(n):
        if n.kind == "full" and not _has_rowred(n):
            if _expr.canonical(n) in cache_by_canon:
                return
        if n.op in ("in", "col"):
            need.add(n.attr[1])
            return
        for a in n.args:
            walk(a)

    for nd, _ in post_outs:
        walk(nd)
    return need


def _seed_canon_memo(root, memo: dict, canon_to_var: dict[str, str]):
    """Populate ``memo[id(node)]`` for every node in ``root`` whose canonical form is already bound."""
    for n in _expr.nodes_of(root):
        if id(n) not in memo:
            c = _expr.canonical(n)
            if c in canon_to_var:
                memo[id(n)] = canon_to_var[c]


def _emit_cta_rows_dynamic(w, prog, plan, tensors, scalars, inputs, stores, reds):
    """Dynamic-D (``row.cols=None``) 1-pass register-cached CTA-per-row & 3-D grouped norm emitter.

    Supports:
      1. 2-D ``v4.b32`` 2x-unrolled register-cached fast path (``D <= 16 * THREADS``, ``D % 8 == 0``,
         16B-aligned) with SM10x ``ld.global.nc.L2::256B.v4.b32`` on 1-D weights/gamma/beta,
      2. Pass-1 pre-reduction side-effect output stores (e.g. ``out_res``) + maximal Pass-1 intermediate
         register caching across ``bar.sync`` (zero reload of ``x``/``y``/``gate`` or recomputation of ``silu(z)``),
      3. Grouped 3-D row reductions ``[R, G, GS]`` with ``[G, GS]`` weights (``grid=(G, R, 1)``,
         1-pass register cache for ``GS <= 2 * THREADS``),
      4. Automatic scalar fallback for arbitrary/unaligned ``D`` or ``GS``,
      5. Clean Blackwell PDL (unconditional entry ``griddepcontrol_wait`` + post-store ``launch_dependents``).
    """
    nt = int(plan["row.threads"])
    warps = nt // 32
    bfly = plan["reduce.butterfly"]
    offs = [16, 8, 4, 2, 1] if bfly == "down" else [1, 2, 4, 8, 16]
    rc = plan.get("row.contract")
    ckw = {
        "contract": str(rc).split("+")[0] if rc else None,
        "contract_sub": bool(rc and str(rc).endswith("+sub")),
        "scalar_rows": True,
        "scalar_all": True,
    }
    use_pdl = bool(plan.get("pdl"))
    pdl_kw = ", use_pdl=True" if use_pdl else ""
    tgt_obj = TARGETS[plan["target"]]
    is_sm10x = tgt_obj.is_sm10x

    for r in reds:
        if r.op not in ("rsum", "rmean", "rmax", "rmin"):
            raise EmitError("E-FAMILY", f"{r.op} in a CTA-per-row program: rsum, rmean, rmax or rmin", r.where, "ex.sum / ex.mean / ex.max / ex.min")

    rootnodes = [st.node for st in stores]
    allnodes = _expr.nodes_of(rootnodes)
    is_grouped = any(g.role == "input" and g.kind == "data" and len(g.dims) == 3 for g in inputs)
    full_dims = ("R", "G", "C") if is_grouped else ("R", "C")
    col_dims_set = {("G", "C"), ("C",)} if is_grouped else {("C",)}
    row_dims_set = {("R", "G"), ("R",)} if is_grouped else {("R",)}

    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, rootnodes, size_hints, prog.where)
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == full_dims]
    col_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims in col_dims_set]
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims in row_dims_set or (not is_grouped and _is_row_broadcast_2d(g, size_hints)))]
    full_out = [(st.node, st.out) for st in stores if st.node.kind == "full"]
    row_out = [(st.node, st.out) for st in stores if st.node.kind == "row"]
    first = full_in[0]

    # Partition full outputs: Pass-1 outputs (independent of row reductions) vs Pass-2 outputs.
    inplace_in_names = {i_nm for _, i_nm in prog.inplace}
    pre_red_outs = [(nd, o) for nd, o in full_out if not _has_rowred(nd)]
    post_red_outs = [(nd, o) for nd, o in full_out if _has_rowred(nd)]

    pass1_leafs = (
        {m.attr[1] for r in reds for m in _expr.nodes_of(r.args[0]) if m.op in ("in", "col")}
        | {m.attr[1] for nd, _ in pre_red_outs for m in _expr.nodes_of(nd) if m.op in ("in", "col")}
    )
    cached_exprs, cache_by_canon = _collect_pass1_cut(post_red_outs, pass1_leafs)
    pass2_need = _pass2_needed_inputs(post_red_outs, cache_by_canon)

    # Guard against overwriting an inplace input in Pass 1 if Pass 2 still directly reads it.
    if any(o.name in inplace_in_names and i_nm in pass2_need for _, o in pre_red_outs for o_nm, i_nm in prog.inplace if o_nm == o.name):
        pre_red_outs = []
        post_red_outs = list(full_out)
        pass1_leafs = {m.attr[1] for r in reds for m in _expr.nodes_of(r.args[0]) if m.op in ("in", "col")}
        cached_exprs, cache_by_canon = _collect_pass1_cut(post_red_outs, pass1_leafs)
        pass2_need = _pass2_needed_inputs(post_red_outs, cache_by_canon)

    # Identify pre_red_outs whose BF16-rounded value (or cast(f32, round(x, bf16))) is reused by reductions/cache.
    pre_out_by_canon: dict[str, tuple[Any, Any]] = {}
    pre_f32_canon_to_out: dict[str, Any] = {}
    for nd_p, o_p in pre_red_outs:
        pre_out_by_canon[_expr.canonical(nd_p)] = (nd_p, o_p)
        if o_p.dtype == dt.bf16:
            # Map both f32(round_to(inner, bf16)) and bare round_to(inner, bf16) -> o_p
            if nd_p.op == "round" and nd_p.dtype == dt.bf16:
                f32_wrap = _expr.Node("cast", [nd_p], dt.f32, nd_p.kind, dt.f32.cutlass, None)
                pre_f32_canon_to_out[_expr.canonical(f32_wrap)] = o_p

    uses_col = any(n.op == "colidx" for n in allnodes)
    has_rat = any(n.op == "rat" for n in allnodes)
    has_seg = any(n.op == "segsum" for n in allnodes)
    all_bf16 = (
        all(g.dtype == dt.bf16 for g in full_in + col_in)
        and all(o.dtype == dt.bf16 for _, o in full_out)
    )
    can_vec4 = (
        (not is_grouped)
        and all_bf16
        and (not uses_col)
        and (not has_rat)
        and (not has_seg)
        and len(reds) == 1
        and len(cached_exprs) <= 2
    )
    can_grp_fast = (
        is_grouped
        and all_bf16
        and (not uses_col)
        and (not has_rat)
        and (not has_seg)
        and len(reds) == 1
        and len(cached_exprs) <= 2
    )

    ld_v4_ptx = "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
    ld_nc_v4_ptx = (
        "ld.global.nc.L2::256B.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
        if is_sm10x
        else "ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
    )
    st_v4_ptx = "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};"

    opname = {
        "rsum": ("F32(0.0)", "{a} + {b}"),
        "rmean": ("F32(0.0)", "{a} + {b}"),
        "rmax": ("F32(float('-inf'))", "cute.arch.fmax({a}, {b})"),
        "rmin": ("F32(float('inf'))", "cute.arch.fmin({a}, {b})"),
    }

    def ready(n, memo):
        return all(id(m) in memo for m in _expr.nodes_of(n) if m.op in _expr.ROWRED)

    def _emit_row_values(memo, base_names):
        for n in allnodes:
            if (
                n.kind == "row"
                and n.op not in _expr.LEAVES
                and n.op not in _expr.ROWRED
                and id(n) not in memo
                and ready(n, memo)
                and any(m.op in _expr.ROWRED for m in _expr.nodes_of(n))
            ):
                lines, _ = _expr.emit_tensorssa_lines(n, base_names, memo, "r", **ckw)
                for ln in lines:
                    w(ln)

    def _emit_red_accum(k: int, r, acc_var: str, local_names: dict, local_memo: dict, tag: str):
        arg = r.args[0]
        if r.op in ("rsum", "rmean") and arg.op == "mul" and len(arg.args) == 2:
            la, xa = _expr.emit_tensorssa_lines(arg.args[0], local_names, local_memo, f"p{tag}a", **ckw)
            lb, xb = _expr.emit_tensorssa_lines(arg.args[1], local_names, local_memo, f"p{tag}b", **ckw)
            for ln in la + lb:
                w(ln)
            w(f"{acc_var} = cute.math.fma({xa}, {xb}, {acc_var})")
        else:
            lines, val = _expr.emit_tensorssa_lines(arg, local_names, local_memo, f"p{tag}", **ckw)
            for ln in lines:
                w(ln)
            _, comb = opname[r.op]
            w(f"{acc_var} = " + comb.format(a=acc_var, b=val))

    def _emit_cta_reduce(k: int, r, acc_var: str, tot_var: str):
        _, comb = opname[r.op]
        for off in offs:
            w(f"{acc_var} = " + comb.format(a=acc_var, b=f"cute.arch.shuffle_sync_bfly({acc_var}, offset={off})"))
        w("if lane == I32(0):")
        with w.block():
            w(f"sRed[I32({k * warps}) + warp] = {acc_var}")
        w("cute.arch.barrier()")
        w(f"{tot_var} = sRed[I32({k * warps})]")
        w("for wi in cutlass.range_constexpr(1, WARPS):")
        with w.block():
            w(f"{tot_var} = " + comb.format(a=tot_var, b=f"sRed[I32({k * warps}) + wi]"))
        if r.op == "rmean":
            w(f"{tot_var} = {tot_var} / F32(cols_dim)")

    def _emit_row_outputs(memo, base_names):
        for nd, o in row_out:
            lines, val = _expr.emit_tensorssa_lines(nd, base_names, memo, "ro", **ckw)
            for ln in lines:
                w(ln)
            w("if tidx == I32(0):")
            with w.block():
                if is_grouped:
                    w(f"{o.name}[row, g_idx] = ({val}).to({o.name}.element_type)")
                else:
                    w(f"{o.name}[row{'' if o.column < 0 else f', {o.column}'}] = ({val}).to({o.name}.element_type)")

    w(f"THREADS = {nt}")
    w(f"WARPS = {warps}")
    w(f"BUTTERFLY = {tuple(offs)}  # reduce.butterfly {bfly!r}")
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
            w("smem = cutlass.utils.SmemAllocator()")
            w(f"sRed = smem.allocate_tensor(F32, cute.make_layout({max(len(reds), 1) * warps}), 16)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("tidx, _, _ = cute.arch.thread_idx()")
            if is_grouped:
                w("g_idx, row, _ = cute.arch.block_idx()")
            else:
                w("row, _, _ = cute.arch.block_idx()")
            w("warp = tidx >> I32(5)")
            w("lane = tidx & I32(31)")
            w(f"nrows = cute.size({first.name}, mode=[0])")
            if is_grouped:
                w(f"ngroups = cute.size({first.name}, mode=[1])")
                w(f"cols_dim = cute.size({first.name}, mode=[2])")
                w("if (g_idx < ngroups) & (row < nrows) & (cols_dim > I32(0)):")
            else:
                w(f"cols_dim = cute.size({first.name}, mode=[1])")
                w("if (row < nrows) & (cols_dim > I32(0)):")
            with w.block():
                # Hoist device scalars and per-row scalars
                base_names = _leaf_names(prog, "row", lambda g: f"ld_{g.name}", inputs=inputs)
                for g in scalars:
                    if g.kind == "dscalar":
                        w(f"{g.name}_dv = {g.name}[0]")
                for g in row_in:
                    idx_s = "row, g_idx" if g.dims == ("R", "G") else ("row, 0" if _is_row_broadcast_2d(g, size_hints) else "row")
                    if g.dtype in (dt.i32, dt.i64):
                        w(f"rv_{g.name} = {g.name}[{idx_s}].to(I32)")
                        base_names[g.name] = f"rv_{g.name}"
                    else:
                        w(f"rv_{g.name} = {g.name}[{idx_s}]")

                # ---------------------------------------------------------------- Fast Path 1: 2-D v4.b32 1-pass reg-cached (D <= 16*THREADS)
                if can_vec4:
                    p1_full = [g for g in full_in if g.name in pass1_leafs]
                    p1_col = [g for g in col_in if g.name in pass1_leafs]
                    p2_full = [g for g in full_in if g.name in pass2_need]
                    p2_col = [g for g in col_in if g.name in pass2_need]
                    all_2d_ptrs = full_in + [o for _, o in full_out]

                    for g in all_2d_ptrs:
                        w(f"p_{g.name} = U64({g.name}.iterator.toint()) + ((U64(row) * U64({g.name}.stride[0])) << U64(1))")
                    for g in col_in:
                        w(f"p_{g.name} = U64({g.name}.iterator.toint())")

                    align_terms = [f"I32(p_{g.name} & U64(15))" for g in all_2d_ptrs + col_in]
                    align_expr = " | ".join(align_terms) if align_terms else "I32(0)"
                    w(
                        f"vec_ok = (cols_dim <= I32({16 * nt})) & ((cols_dim & I32(7)) == I32(0)) "
                        f"& (({align_expr}) == I32(0))"
                    )
                    w("if vec_ok:")
                    with w.block():
                        w("d0 = tidx << I32(3)")
                        w("p0 = d0 < cols_dim")
                        w(f"p1 = (d0 + I32({8 * nt})) < cols_dim")
                        w("bo0 = U64(tidx) << U64(4)")
                        w(f"bo1 = bo0 + U64({16 * nt})")
                        w("acc0 = F32(0.0)")
                        for ci in range(len(cached_exprs)):
                            for vi in (0, 1):
                                for e in range(8):
                                    w(f"c{ci}_{vi}_{e} = F32(0.0)")

                        def _emit_v4_load_unpack(g, ptr_expr: str, is_col: bool, pfx: str):
                            ld_ptx = ld_nc_v4_ptx if is_col else ld_v4_ptx
                            w(
                                f"{pfx}_w0, {pfx}_w1, {pfx}_w2, {pfx}_w3 = cute.arch.inline_ptx("
                                f"{ld_ptx!r}, write_only_types=[U32, U32, U32, U32], read_only_args=[{ptr_expr}])"
                            )
                            w(
                                f"{pfx}_0, {pfx}_1, {pfx}_2, {pfx}_3 = cute.arch.inline_ptx("
                                f"{_PTX_UNPACK_BF16X4!r}, write_only_types=[F32, F32, F32, F32], "
                                f"read_only_args=[{pfx}_w0, {pfx}_w1], has_side_effects=False)"
                            )
                            w(
                                f"{pfx}_4, {pfx}_5, {pfx}_6, {pfx}_7 = cute.arch.inline_ptx("
                                f"{_PTX_UNPACK_BF16X4!r}, write_only_types=[F32, F32, F32, F32], "
                                f"read_only_args=[{pfx}_w2, {pfx}_w3], has_side_effects=False)"
                            )

                        # Pass 1: 2x unrolled chunks
                        r0 = reds[0]
                        for vi, pred, bo in ((0, "p0", "bo0"), (1, "p1", "bo1")):
                            w(f"if {pred}:")
                            with w.block():
                                for g in p1_full:
                                    _emit_v4_load_unpack(g, f"p_{g.name} + {bo}", False, f"v{vi}_{g.name}")
                                for g in p1_col:
                                    _emit_v4_load_unpack(g, f"p_{g.name} + {bo}", True, f"v{vi}_{g.name}")

                                # Evaluate per-element pre_red_outs first so BF16 rounding is shared with cache & red!
                                pre_rounded_vars: dict[int, dict[str, str]] = {e: {} for e in range(8)}
                                for pi, (nd_p, o_p) in enumerate(pre_red_outs):
                                    # If nd_p is round_to(inner, bf16), evaluate inner in FP32, pack via cvt.rn.bf16x2, store, unpack!
                                    inner_nd = nd_p.args[0] if (nd_p.op == "round" and nd_p.dtype == dt.bf16) else nd_p
                                    out_vals = []
                                    for e in range(8):
                                        lnames = dict(base_names)
                                        for g in p1_full + p1_col:
                                            lnames[g.name] = f"v{vi}_{g.name}_{e}"
                                        lmemo: dict = {}
                                        lines, val = _expr.emit_tensorssa_lines(inner_nd, lnames, lmemo, f"pr{vi}_{pi}_{e}", **ckw)
                                        for ln in lines:
                                            w(ln)
                                        out_vals.append(val)
                                    w(
                                        f"pk{vi}_{pi}_0, pk{vi}_{pi}_1 = cute.arch.inline_ptx({_PTX_PACK_BF16X4!r}, "
                                        f"write_only_types=[U32, U32], read_only_args=[{out_vals[0]}, {out_vals[1]}, {out_vals[2]}, {out_vals[3]}], has_side_effects=False)"
                                    )
                                    w(
                                        f"pk{vi}_{pi}_2, pk{vi}_{pi}_3 = cute.arch.inline_ptx({_PTX_PACK_BF16X4!r}, "
                                        f"write_only_types=[U32, U32], read_only_args=[{out_vals[4]}, {out_vals[5]}, {out_vals[6]}, {out_vals[7]}], has_side_effects=False)"
                                    )
                                    w(
                                        f"cute.arch.inline_ptx({st_v4_ptx!r}, write_only_types=[], "
                                        f"read_only_args=[p_{o_p.name} + {bo}, pk{vi}_{pi}_0, pk{vi}_{pi}_1, pk{vi}_{pi}_2, pk{vi}_{pi}_3])"
                                    )
                                    if nd_p.op == "round" and nd_p.dtype == dt.bf16:
                                        w(
                                            f"rf{vi}_{pi}_0, rf{vi}_{pi}_1, rf{vi}_{pi}_2, rf{vi}_{pi}_3 = cute.arch.inline_ptx("
                                            f"{_PTX_UNPACK_BF16X4!r}, write_only_types=[F32, F32, F32, F32], "
                                            f"read_only_args=[pk{vi}_{pi}_0, pk{vi}_{pi}_1], has_side_effects=False)"
                                        )
                                        w(
                                            f"rf{vi}_{pi}_4, rf{vi}_{pi}_5, rf{vi}_{pi}_6, rf{vi}_{pi}_7 = cute.arch.inline_ptx("
                                            f"{_PTX_UNPACK_BF16X4!r}, write_only_types=[F32, F32, F32, F32], "
                                            f"read_only_args=[pk{vi}_{pi}_2, pk{vi}_{pi}_3], has_side_effects=False)"
                                        )
                                        f32_wrap = _expr.Node("cast", [nd_p], dt.f32, nd_p.kind, dt.f32.cutlass, None)
                                        c_f32 = _expr.canonical(f32_wrap)
                                        for e in range(8):
                                            pre_rounded_vars[e][c_f32] = f"rf{vi}_{pi}_{e}"

                                for e in range(8):
                                    lnames = dict(base_names)
                                    for g in p1_full + p1_col:
                                        lnames[g.name] = f"v{vi}_{g.name}_{e}"
                                    lmemo = {}
                                    canon_map = dict(pre_rounded_vars[e])
                                    for ci, cnd in enumerate(cached_exprs):
                                        c_key = _expr.canonical(cnd)
                                        if c_key in canon_map:
                                            w(f"c{ci}_{vi}_{e} = {canon_map[c_key]}")
                                        else:
                                            _seed_canon_memo(cnd, lmemo, canon_map)
                                            lines, val = _expr.emit_tensorssa_lines(cnd, lnames, lmemo, f"ce{vi}_{ci}_{e}", **ckw)
                                            for ln in lines:
                                                w(ln)
                                            w(f"c{ci}_{vi}_{e} = {val}")
                                        canon_map[c_key] = f"c{ci}_{vi}_{e}"
                                    _seed_canon_memo(r0.args[0], lmemo, canon_map)
                                    _emit_red_accum(0, r0, "acc0", lnames, lmemo, f"v{vi}_{e}")

                        # CTA reduction & row values (e.g. rstd)
                        _emit_cta_reduce(0, r0, "acc0", "tot0")
                        v_memo = {id(r0): "tot0"}
                        _emit_row_values(v_memo, base_names)
                        _emit_row_outputs(v_memo, base_names)

                        # Pass 2: load ONLY Pass-2 inputs, read cached Pass-1 intermediates from registers, store!
                        if post_red_outs:
                            for vi, pred, bo in ((0, "p0", "bo0"), (1, "p1", "bo1")):
                                w(f"if {pred}:")
                                with w.block():
                                    for g in p2_full:
                                        _emit_v4_load_unpack(g, f"p_{g.name} + {bo}", False, f"w{vi}_{g.name}")
                                    for g in p2_col:
                                        _emit_v4_load_unpack(g, f"p_{g.name} + {bo}", True, f"w{vi}_{g.name}")
                                    for oi, (nd_o, o_out) in enumerate(post_red_outs):
                                        out_vals = []
                                        for e in range(8):
                                            lnames = dict(base_names)
                                            for g in p2_full + p2_col:
                                                lnames[g.name] = f"w{vi}_{g.name}_{e}"
                                            lmemo = dict(v_memo)
                                            canon_map = {_expr.canonical(cnd): f"c{ci}_{vi}_{e}" for ci, cnd in enumerate(cached_exprs)}
                                            _seed_canon_memo(nd_o, lmemo, canon_map)
                                            lines, val = _expr.emit_tensorssa_lines(nd_o, lnames, lmemo, f"po{vi}_{oi}_{e}", **ckw)
                                            for ln in lines:
                                                w(ln)
                                            out_vals.append(val)
                                        w(
                                            f"op{vi}_{oi}_0, op{vi}_{oi}_1 = cute.arch.inline_ptx({_PTX_PACK_BF16X4!r}, "
                                            f"write_only_types=[U32, U32], read_only_args=[{out_vals[0]}, {out_vals[1]}, {out_vals[2]}, {out_vals[3]}], has_side_effects=False)"
                                        )
                                        w(
                                            f"op{vi}_{oi}_2, op{vi}_{oi}_3 = cute.arch.inline_ptx({_PTX_PACK_BF16X4!r}, "
                                            f"write_only_types=[U32, U32], read_only_args=[{out_vals[4]}, {out_vals[5]}, {out_vals[6]}, {out_vals[7]}], has_side_effects=False)"
                                        )
                                        w(
                                            f"cute.arch.inline_ptx({st_v4_ptx!r}, write_only_types=[], "
                                            f"read_only_args=[p_{o_out.name} + {bo}, op{vi}_{oi}_0, op{vi}_{oi}_1, op{vi}_{oi}_2, op{vi}_{oi}_3])"
                                        )
                    w("else:")
                    w.ind += 1

                # ---------------------------------------------------------------- Fast Path 2: Grouped 3-D 1-pass reg-cached (GS <= 2*THREADS)
                if can_grp_fast:
                    p1_full = [g for g in full_in if g.name in pass1_leafs]
                    p1_col = [g for g in col_in if g.name in pass1_leafs]
                    p2_full = [g for g in full_in if g.name in pass2_need]
                    p2_col = [g for g in col_in if g.name in pass2_need]
                    for g in full_in + [o for _, o in full_out]:
                        w(
                            f"pg_{g.name} = U64({g.name}.iterator.toint()) "
                            f"+ ((U64(row) * U64({g.name}.stride[0]) + U64(g_idx) * U64({g.name}.stride[1])) << U64(1))"
                        )
                    for g in col_in:
                        if g.dims == ("G", "C"):
                            w(f"pg_{g.name} = U64({g.name}.iterator.toint()) + ((U64(g_idx) * U64({g.name}.stride[0])) << U64(1))")
                        else:
                            w(f"pg_{g.name} = U64({g.name}.iterator.toint())")

                    w(f"if cols_dim <= I32({2 * nt}):")
                    with w.block():
                        w("p0 = tidx < cols_dim")
                        w(f"p1 = (tidx + I32({nt})) < cols_dim")
                        w("bo0 = U64(tidx) << U64(1)")
                        w(f"bo1 = bo0 + U64({2 * nt})")
                        w("acc0 = F32(0.0)")
                        for ci in range(len(cached_exprs)):
                            w(f"gc{ci}_0 = F32(0.0)")
                            w(f"gc{ci}_1 = F32(0.0)")
                        r0 = reds[0]
                        for vi, pred, bo in ((0, "p0", "bo0"), (1, "p1", "bo1")):
                            w(f"if {pred}:")
                            with w.block():
                                lnames = dict(base_names)
                                for g in p1_full:
                                    w(f"gld{vi}_{g.name} = cute.arch.inline_ptx({_PTX_LD_BF16!r}, write_only_types=[F32], read_only_args=[pg_{g.name} + {bo}])")
                                    lnames[g.name] = f"gld{vi}_{g.name}"
                                for g in p1_col:
                                    w(f"gld{vi}_{g.name} = cute.arch.inline_ptx({_PTX_LD_NC_BF16!r}, write_only_types=[F32], read_only_args=[pg_{g.name} + {bo}])")
                                    lnames[g.name] = f"gld{vi}_{g.name}"
                                lmemo = {}
                                canon_map: dict[str, str] = {}
                                for pi, (nd_p, o_p) in enumerate(pre_red_outs):
                                    lines, val = _expr.emit_tensorssa_lines(nd_p, lnames, lmemo, f"gp{vi}_{pi}", **ckw)
                                    for ln in lines:
                                        w(ln)
                                    w(f"cute.arch.inline_ptx({_PTX_ST_BF16!r}, write_only_types=[], read_only_args=[pg_{o_p.name} + {bo}, ({val}).to(F32)])")
                                for ci, cnd in enumerate(cached_exprs):
                                    _seed_canon_memo(cnd, lmemo, canon_map)
                                    lines, val = _expr.emit_tensorssa_lines(cnd, lnames, lmemo, f"gce{vi}_{ci}", **ckw)
                                    for ln in lines:
                                        w(ln)
                                    w(f"gc{ci}_{vi} = {val}")
                                    canon_map[_expr.canonical(cnd)] = f"gc{ci}_{vi}"
                                _seed_canon_memo(r0.args[0], lmemo, canon_map)
                                _emit_red_accum(0, r0, "acc0", lnames, lmemo, f"g{vi}")

                        _emit_cta_reduce(0, r0, "acc0", "tot0")
                        g_memo = {id(r0): "tot0"}
                        _emit_row_values(g_memo, base_names)
                        _emit_row_outputs(g_memo, base_names)

                        if post_red_outs:
                            for vi, pred, bo in ((0, "p0", "bo0"), (1, "p1", "bo1")):
                                w(f"if {pred}:")
                                with w.block():
                                    lnames = dict(base_names)
                                    for g in p2_full:
                                        w(f"gw{vi}_{g.name} = cute.arch.inline_ptx({_PTX_LD_BF16!r}, write_only_types=[F32], read_only_args=[pg_{g.name} + {bo}])")
                                        lnames[g.name] = f"gw{vi}_{g.name}"
                                    for g in p2_col:
                                        w(f"gw{vi}_{g.name} = cute.arch.inline_ptx({_PTX_LD_NC_BF16!r}, write_only_types=[F32], read_only_args=[pg_{g.name} + {bo}])")
                                        lnames[g.name] = f"gw{vi}_{g.name}"
                                    for oi, (nd_o, o_out) in enumerate(post_red_outs):
                                        lmemo = dict(g_memo)
                                        canon_map = {_expr.canonical(cnd): f"gc{ci}_{vi}" for ci, cnd in enumerate(cached_exprs)}
                                        _seed_canon_memo(nd_o, lmemo, canon_map)
                                        lines, val = _expr.emit_tensorssa_lines(nd_o, lnames, lmemo, f"gpo{vi}_{oi}", **ckw)
                                        for ln in lines:
                                            w(ln)
                                        w(f"cute.arch.inline_ptx({_PTX_ST_BF16!r}, write_only_types=[], read_only_args=[pg_{o_out.name} + {bo}, ({val}).to(F32)])")
                    w("else:")
                    w.ind += 1

                # ---------------------------------------------------------------- Arbitrary-D / Unaligned Scalar Fallback
                def _idx_expr(g, c_var: str) -> str:
                    if g.dims == ("R", "G", "C"):
                        return f"{g.name}[row, g_idx, {c_var}]"
                    if g.dims == ("G", "C"):
                        return f"{g.name}[g_idx, {c_var}]"
                    if g.dims == ("R", "C"):
                        return f"{g.name}[row, {c_var}]"
                    return f"{g.name}[{c_var}]"

                sc_memo: dict = {}
                _emit_row_values(sc_memo, base_names)
                pending = list(enumerate(reds))
                first_level = True
                while pending:
                    level = [(k, r) for k, r in pending if ready(r.args[0], sc_memo)]
                    assert level, "a reduction that waits for itself"
                    pending = [(k, r) for k, r in pending if (k, r) not in level]
                    lvl_in_names = {m.attr[1] for _, r in level for m in _expr.nodes_of(r.args[0]) if m.op in ("in", "col")}
                    if first_level:
                        lvl_in_names |= {m.attr[1] for nd, _ in pre_red_outs for m in _expr.nodes_of(nd) if m.op in ("in", "col")}
                    for k, r in level:
                        init, _ = opname[r.op]
                        w(f"sc_acc{k} = {init}")
                    w("c = tidx")
                    w("while c < cols_dim:")
                    with w.block():
                        lnames = dict(base_names)
                        if uses_col:
                            lnames["%colidx"] = "c"
                        for g in full_in + col_in:
                            if g.name in lvl_in_names:
                                w(f"ld_{g.name} = {_idx_expr(g, 'c')}")
                        lmemo = dict(sc_memo)
                        if first_level:
                            for pi, (nd_p, o_p) in enumerate(pre_red_outs):
                                lines, val = _expr.emit_tensorssa_lines(nd_p, lnames, lmemo, f"spr{pi}", **ckw)
                                for ln in lines:
                                    w(ln)
                                w(f"{_idx_expr(o_p, 'c')} = ({val}).to({o_p.name}.element_type)")
                        for k, r in level:
                            _emit_red_accum(k, r, f"sc_acc{k}", lnames, lmemo, f"s{k}")
                        w("c = c + I32(THREADS)")
                    for k, r in level:
                        _emit_cta_reduce(k, r, f"sc_acc{k}", f"sc_tot{k}")
                        sc_memo[id(r)] = f"sc_tot{k}"
                    _emit_row_values(sc_memo, base_names)
                    first_level = False

                _emit_row_outputs(sc_memo, base_names)
                if post_red_outs:
                    # On scalar fallback, if a post-red expr reads f32(r) where r was stored to out_res in Pass 1,
                    # reload out_res directly instead of reloading x, y, gate!
                    sc_canon_reload: dict[str, Any] = {}
                    for c_key, o_p in pre_f32_canon_to_out.items():
                        if o_p.name not in {o2.name for _, o2 in post_red_outs}:
                            sc_canon_reload[c_key] = o_p
                    p2_sc_need = _pass2_needed_inputs(post_red_outs, sc_canon_reload)
                    w("c2 = tidx")
                    w("while c2 < cols_dim:")
                    with w.block():
                        lnames = dict(base_names)
                        if uses_col:
                            lnames["%colidx"] = "c2"
                        for g in full_in + col_in:
                            if g.name in p2_sc_need:
                                w(f"ld_{g.name} = {_idx_expr(g, 'c2')}")
                        canon_vars: dict[str, str] = {}
                        for ri, (c_key, o_p) in enumerate(sc_canon_reload.items()):
                            w(f"re_{ri} = F32({_idx_expr(o_p, 'c2')})")
                            canon_vars[c_key] = f"re_{ri}"
                        for oi, (nd_o, o_out) in enumerate(post_red_outs):
                            lmemo = dict(sc_memo)
                            _seed_canon_memo(nd_o, lmemo, canon_vars)
                            lines, val = _expr.emit_tensorssa_lines(nd_o, lnames, lmemo, f"spo{oi}", **ckw)
                            for ln in lines:
                                w(ln)
                            w(f"{_idx_expr(o_out, 'c2')} = ({val}).to({o_out.name}.element_type)")
                        w("c2 = c2 + I32(THREADS)")

                if can_vec4:
                    w.ind -= 1
                if can_grp_fast:
                    w.ind -= 1

            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")

        w("")
        w("@cute.jit")
        w(f"def host({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            if is_grouped:
                w(
                    f"kernel({_args(tensors, scalars)}).launch("
                    f"grid=[cute.size({first.name}, mode=[1]), cute.size({first.name}, mode=[0]), 1], "
                    f"block=[THREADS, 1, 1], stream=stream{pdl_kw})"
                )
            else:
                w(
                    f"kernel({_args(tensors, scalars)}).launch("
                    f"grid=[cute.size({first.name}, mode=[0]), 1, 1], "
                    f"block=[THREADS, 1, 1], stream=stream{pdl_kw})"
                )
        w("")
        w("return host")
    w("")
    w("")
    if is_grouped:
        w("def example_args(rows=8, groups=8, cols=384):")
        with w.block():
            w("import torch")
            w("from cutlass.cute.runtime import from_dlpack")
            w('ext = {"R": rows, "G": groups, "C": cols}')
            w("def data(dims, dtype):")
            w("    x = torch.zeros(*[ext[d] for d in dims], dtype=dtype)")
            w("    return from_dlpack(x, assumed_align=2).mark_layout_dynamic(leading_dim=len(dims) - 1)")
            w("return [")
            with w.block():
                tdt = {"bfloat16": "torch.bfloat16", "float16": "torch.float16", "float32": "torch.float32", "int32": "torch.int32"}
                for g in inputs:
                    if g.role == "scalar_in":
                        w(f"{0 if g.dtype.is_int else 1e-5},  # {g.name}")
                    else:
                        w(f"data({g.dims!r}, {tdt[g.dtype.name]}),  # {g.name}")
            w("]")
        w("")
        w("")


def emit_cta_rows(w, prog, plan, tensors, scalars):
    """W2: one CTA per row (``row.threads``).  Fixed ``row.cols`` keeps the unrolled register-tile path;
    dynamic ``row.cols=None`` uses the 1-pass register-cached ``v4.b32`` / grouped 3-D emitter."""
    vec, cols, bfly = plan["reduce.vec"], plan["row.cols"], plan["reduce.butterfly"]
    nt = plan["row.threads"]
    inputs, stores, colreds, reds = _graph_stores(prog, plan)
    if any(st.sf is not None for st in stores) or colreds:
        raise EmitError("E-FAMILY", "an MX8 output or a column sum in a CTA-per-row program is not built", prog.where,
                        "one warp per row (drop row.threads)")
    if cols is None:
        return _emit_cta_rows_dynamic(w, prog, plan, tensors, scalars, inputs, stores, reds)
    if vec not in (4, 8) or (cols // vec) % nt:
        raise EmitError("E-PIN", f"row.threads {nt}: needs reduce.vec 4 or 8 and the row's {cols // vec} chunks "
                        "a multiple of the threads", prog.where, "pin row.cols, reduce.vec 8 and a row.threads dividing the chunks")
    offs = [16, 8, 4, 2, 1] if bfly == "down" else [1, 2, 4, 8, 16]
    rc = plan.get("row.contract")
    ckw = {"contract": str(rc).split("+")[0], "contract_sub": str(rc).endswith("+sub"), "scalar_rows": True} if rc else {"scalar_rows": True}
    for r in reds:
        if r.op not in ("rsum", "rmean", "rmax", "rmin"):
            raise EmitError("E-FAMILY", f"{r.op} in a CTA-per-row program: rsum, rmean, rmax or rmin", r.where, "ex.sum / ex.mean / ex.max / ex.min")
    rootnodes = [st.node for st in stores]
    allnodes = _expr.nodes_of(rootnodes)
    size_hints = _size_hints_map(prog)
    _check_unhandled_aux_2d(inputs, rootnodes, size_hints, prog.where)
    full_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("R", "C")]
    col_in = [g for g in inputs if g.role == "input" and g.kind == "data" and g.dims == ("C",)]
    row_in = [g for g in inputs if g.role == "input" and g.kind == "data" and (g.dims == ("R",) or _is_row_broadcast_2d(g, size_hints))]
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
                    re = _row_read_expr(g, size_hints)
                    w(f"rv_{g.name} = {re}.to(cutlass.Int32)" if g.dtype in (dt.i32, dt.i64) else f"rv_{g.name} = {re}")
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
