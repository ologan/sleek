# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reverse mode over the expression tree: the
derivative of a traced expression is another tree.  Pure Python.

    vjp(root, wrt, dy)      the tree of d(sum(root * dy)) / d(wrt)

The backward tree recomputes the forward values it needs (nothing is saved between passes).  Every
gradient is FP32 (rule 1 of the dtype rule): the store rounds it once.  The rules (torch's, where
torch defines one):

- add, sub, mul, div, neg, exp, log, sqrt, rsqrt, tanh: calculus; erf: 2/sqrt(pi) exp(-x^2);
- abs: sign(x), and 0 at 0; min/max: the gradient goes to the winner, split in half at a tie;
- where: to the branch taken (the condition gets none), carrying the branch guard down into each
  branch's local derivatives so unselected invalid values (e.g. ``where(x > 0, sqrt(x), 0)`` at
  ``x < 0``) never leak NaN into the gradient; a comparison has none (piecewise constant);
- cast (a widening, exact): the gradient itself; bcast: itself;
- a row sum: the gradient to every element of the row; a row mean: divided by the row length (ncols);
  a row max/min: split equally among all elements equal to the extremum (consistent with elementwise
  min/max and torch's amax/amin, important for BF16/FP8 ties);
- a sum over everything: the scalar gradient to every element; a mean: divided by numel;
- a row value used elementwise gets the row sum of its gradient.

No derivative, with the reason:

- round (round_to): piecewise constant, so zero almost everywhere; a straight-through gradient is a
  modelling choice the program should write;
- a max/min over everything, and scalar operations above a reduction over everything: the backward
  kernel would need the forward reduction's value (fuse's templates have no such input).
"""
from __future__ import annotations

from .base import EmitError, Where, dt
from .expr import COMPARE, Node, Proxy, ex, nodes_of

ERF_SLOPE = 1.1283791670955126            # 2 / sqrt(pi)

# The nodes with no derivative, and why (vjp raises E-GRAD naming the reason; tests/dsl/test_tree.py).
NO_DERIVATIVE = {
    "round": "it is piecewise constant (zero almost everywhere); a straight-through gradient is a modelling choice "
             "the program should write",
    "all_max": "the backward kernel would need the forward value",
    "all_min": "the backward kernel would need the forward value",
    **{op: "a block reduction is a GEMM epilogue's stored output (L2), not a value of a traced function" for op in
       ("blocks", "col_blocks", "bsum", "bmax", "blse", "brstd", "bcolsum", "spread", "pick")},
    # L2 step 3a
    **{op: "a fast approximation: its derivative is not the exact function's (a backward writes ex.cos_approx / "
           "ex.sin_approx itself, reusing the forward's sine and cosine)"
       for op in ("sin_approx", "cos_approx")},
    **{op: "a GEMM epilogue's column pairs, not a value of a traced function" for op in ("even", "odd", "interleave", "pack_pairs")},
    # W2
    **{op: "a fast approximation (ex2.approx / lg2.approx / tanh.approx): its derivative is not the exact function's (a backward writes "
           "its own)" for op in ("exp2", "ex2_approx_ftz", "log2", "lg2_approx", "tanh_approx")},
    **{op: f"ex.{op} derivative is not built (fixed cross-entropy writes its own backward)"
       for op in ("log1p", "expm1", "mul_rn")},
    **{op: "an index read or a segment sum of a program without a product (W2), not a value of a traced function"
       for op in ("segsum", "rat", "rowsel")},
    "scan": "prefix scan derivative is not built",
    "select": "stream compaction derivative is not built",
    "select_count": "stream compaction count derivative is not built",
    "doc_bounds": "document bounds scan is integer metadata with no gradient",
    "eos_segments": "EOS segment scan is integer metadata with no gradient",
    **{op: f"CUB pilot step 5 ({op}) derivative is not built"
       for op in ("rle", "ntr", "rbk", "sbk", "ubk", "three_way", "out_slot")},
    "histogram": "histogram produces integer bin counts with no gradient",
    "radix_sort": "radix_sort produces a permutation with no gradient",
    "batched_topk": "batched_topk produces a top-k selection with no gradient",
    "segmented_radix_sort": "segmented_radix_sort produces a segmented permutation with no gradient",
    "batched_dual_quantize": "batched_dual_quantize produces FP8 quantized codes with no gradient",
    "batched_transpose": "batched_transpose derivative is not built",
    "health_scan": "health_scan produces integer diagnostics with no gradient",
    "health_merge": "health_merge produces integer diagnostics with no gradient",
    "half_lo": "ex.split_halves(x)[0] splits fused gate/up columns in decode GEMV; training graphs use explicit backward rules",
    "half_hi": "ex.split_halves(x)[1] splits fused gate/up columns in decode GEMV; training graphs use explicit backward rules",
}
# The nodes whose derivative is zero (no gradient flows through them), and why.
ZERO_DERIVATIVE = {
    **{op: "a comparison is piecewise constant: where's condition gets no gradient" for op in COMPARE},
    **{op: "a leaf: the gradient stops here" for op in ("in", "row", "col", "lit", "param", "ncols", "numel", "aux", "colidx", "rowmod")},
}


def _P(n):
    return Proxy(n)


def _none(op, why):
    return EmitError("E-GRAD", f"no derivative of {op}: {why}", Where.here(), "write the backward explicitly")


def _local(n: Node, g: Proxy):
    """[(argument node, its contribution)] for node n with upstream gradient g."""
    op, a = n.op, n.args
    if op == "add":
        return [(a[0], g), (a[1], g)]
    if op == "sub":
        return [(a[0], g), (a[1], -g)]
    if op == "mul":
        return [(a[0], g * _P(a[1])), (a[1], g * _P(a[0]))]
    if op == "div":
        return [(a[0], g / _P(a[1])), (a[1], -(g * _P(n)) / _P(a[1]))]
    if op == "fma":                                   # L2 step 3a: x y + z, one rounding
        return [(a[0], g * _P(a[1])), (a[1], g * _P(a[0])), (a[2], g)]
    if op == "neg":
        return [(a[0], -g)]
    if op == "abs":
        x = _P(a[0])
        return [(a[0], ex.where(x > 0.0, g, ex.where(x < 0.0, -g, 0.0)))]
    if op == "exp":
        return [(a[0], g * _P(n))]
    if op == "log":
        return [(a[0], g / _P(a[0]))]
    if op == "sqrt":
        return [(a[0], g / (_P(n) * 2.0))]
    if op == "rsqrt":
        y = _P(n)
        return [(a[0], g * -0.5 * y * y * y)]
    if op == "tanh":
        y = _P(n)
        return [(a[0], g * (1.0 - y * y))]
    if op == "erf":
        x = _P(a[0])
        return [(a[0], g * (ERF_SLOPE * ex.exp(-(x * x))))]
    if op in ("max", "min"):
        x, y = _P(a[0]), _P(a[1])
        wins = (x > y) if op == "max" else (x < y)
        loses = (x < y) if op == "max" else (x > y)
        half = g * 0.5
        return [(a[0], ex.where(wins, g, ex.where(x == y, half, 0.0))), (a[1], ex.where(loses, g, ex.where(x == y, half, 0.0)))]
    if op == "where":
        c = _P(a[0])
        return [(a[1], ex.where(c, g, 0.0)), (a[2], ex.where(c, 0.0, g))]
    if op in ("cast", "bcast", "rsum", "all_sum"):
        return [(a[0], g)]
    if op == "rmean":
        return [(a[0], g / _P(Node("ncols", (), dt.f32, "scalar")))]
    if op == "all_mean":
        return [(a[0], g / _P(Node("numel", (), dt.f32, "scalar")))]
    if op in ("rmax", "rmin"):
        eq = _P(a[0]) == _P(n)
        ties = ex.sum(ex.where(eq, 1.0, 0.0), axis=-1)
        return [(a[0], ex.where(eq, g / ties, 0.0))]
    if op == "round":
        raise _none("round_to", NO_DERIVATIVE[op])
    if op in NO_DERIVATIVE:
        raise _none(op, NO_DERIVATIVE[op])
    if op in ("all_max", "all_min"):
        raise _none(f"{op[4:]} over everything", NO_DERIVATIVE[op])
    if op in ZERO_DERIVATIVE:
        return []
    raise _none(op, "not in the derivative's table")


def _fit(c: Proxy, target: Node) -> Proxy:
    k = c.node.kind
    if target.kind == "row" and k == "full":
        return ex.sum(c, axis=-1)                     # a row value used along the row: the row sum of its gradient
    if target.kind == "scalar" and k != "scalar":
        raise _none("a reduction over everything used elementwise", "the backward kernel would need the forward "
                    "reduction's value")
    return c


def _apply_guard(val: Proxy, guard: tuple[tuple[Proxy, bool], ...] | None) -> Proxy:
    """Mask a local gradient contribution by active ``where`` branch conditions after local differentiation.

    Prevents unselected branches from leaking NaN/Inf (e.g. ``where(x > 0, sqrt(x), 0)`` at ``x < 0``
    computes ``0 / NaN = NaN`` inside ``sqrt``'s local derivative; applying the guard afterward
    selects ``0.0`` cleanly without altering IEEE semantics on active lanes).
    """
    if not guard:
        return val
    out = val
    for cond, pol in guard:
        # Guard must broadcast cleanly with out's kind (skip if out is a row/scalar reduction of a full guard)
        if cond.node.kind == "full" and out.node.kind != "full":
            continue
        out = ex.where(cond, out, 0.0) if pol else ex.where(cond, 0.0, out)
    return out


def _merge_guard(
    existing: tuple[tuple[Proxy, bool], ...] | None,
    incoming: tuple[tuple[Proxy, bool], ...] | None,
) -> tuple[tuple[Proxy, bool], ...] | None:
    """Conservative intersection of active branch guards across multiple consumers of a node."""
    if existing is None or incoming is None:
        return None
    inc_keys = {(id(c.node), pol) for c, pol in incoming}
    common = tuple((c, pol) for c, pol in existing if (id(c.node), pol) in inc_keys)
    return common if common else None


def _project_guard_for_child(
    guard: tuple[tuple[Proxy, bool], ...] | None,
    child_kind: str,
) -> tuple[tuple[Proxy, bool], ...] | None:
    """Project full-tensor branch guards onto row-level guards when crossing into a row-shaped child.

    For ``where(c_full, sqrt(row_sum(x)), 0)``: a row-shaped value is active on a row iff ANY lane
    of ``c_full`` in that row selects the branch (``row_sum(where(c_full, 1, 0)) > 0``). Masking
    row-level derivatives by that row-any predicate eliminates NaN leaks on rows where ``c_full`` is
    everywhere False, without altering active rows. Scalar (``all_sum``) reductions cannot be guarded
    by a full/row condition inside Sleek's row template and remain unguarded (documented boundary).
    """
    if not guard:
        return None
    if child_kind == "full":
        return guard
    if child_kind == "row":
        out = []
        for cond, pol in guard:
            if cond.node.kind == "full":
                row_any = ex.sum(ex.where(cond, 1.0, 0.0) if pol else ex.where(cond, 0.0, 1.0), axis=-1) > 0.0
                out.append((row_any, True))
            elif cond.node.kind in ("row", "scalar"):
                out.append((cond, pol))
        return tuple(out) if out else None
    # child_kind == "scalar": only scalar guards apply directly
    out = tuple((c, pol) for c, pol in guard if c.node.kind == "scalar")
    return out if out else None


def vjp(root: Proxy, wrt: Proxy, dy) -> Proxy:
    """The tree of d(sum(root * dy)) / d(wrt).  ``dy``: a traced value shaped as the result (a run-time
    scalar for a reduction over everything)."""
    order = nodes_of(root.node)
    dep = set()
    for n in order:
        if n is wrt.node or any(id(a) in dep for a in n.args):
            dep.add(id(n))
    if id(root.node) not in dep:
        raise EmitError("E-GRAD", "the result does not depend on that argument", Where.here(),
                        "differentiate with respect to an argument the result reads")
    if not isinstance(dy, Proxy):
        raise EmitError("E-GRAD", "dy must be traced (a tensor shaped as the result, or a Python number for a "
                        "reduction over everything)", Where.here(), "pass dy as an argument of the call")
    g0 = ex.f32(dy)                                   # the upstream gradient enters arithmetic: FP32 (rule 1)
    adj = {id(root.node): g0}
    guards: dict[int, tuple[tuple[Proxy, bool], ...] | None] = {id(root.node): None}
    for n in reversed(order):
        g = adj.get(id(n))
        if g is None or id(n) not in dep:
            continue
        gn = guards.get(id(n))
        for idx, (a, c) in enumerate(_local(n, g)):
            if id(a) not in dep:
                continue
            c = _apply_guard(c, gn)
            c = _fit(c, a)
            adj[id(a)] = c if id(a) not in adj else adj[id(a)] + c
            if n.op == "where":
                cond = _P(n.args[0])
                branch_step = (cond, idx == 0)
                raw_child_g = (gn or ()) + (branch_step,)
            else:
                raw_child_g = gn
            child_g = _project_guard_for_child(raw_child_g, a.kind)
            if id(a) not in guards:
                guards[id(a)] = child_g
            else:
                guards[id(a)] = _merge_guard(guards[id(a)], child_g)
    r = adj[id(wrt.node)]
    if r.node.kind != wrt.node.kind:
        r = _P(Node("bcast", (r.node,), r.dtype, wrt.node.kind, wrt.node.kind))
    return r


def epilogue_vjp(root: Proxy, wrt: Proxy, dy: Proxy) -> Proxy:
    """Derive a VJP expression tree and validate that every emitted op is legal inside a GEMM epilogue.

    Enables Level-2 static autograd: attaching a derived backward activation (e.g. ``relu2`` ->
    ``d_acc``) directly to a GEMM backward program's epilogue with zero intermediate DRAM traffic.
    """
    from .expr import NO_EPILOGUE
    tree = vjp(root, wrt, dy)
    for n in nodes_of(tree.node):
        if n.op in NO_EPILOGUE:
            raise EmitError(
                "E-GRAD",
                f"derived VJP uses {n.op!r}, which cannot fuse into a GEMM epilogue ({NO_EPILOGUE[n.op]})",
                Where.here(),
                "materialize the backward in a free-family program or attach a hand-written StepGraph Block backward",
            )
    return tree
