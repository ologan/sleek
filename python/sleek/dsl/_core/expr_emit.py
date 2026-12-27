# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Expression scalar evaluation, CuTe DSL TensorSSA emission, and readable infix formatting.

Pure Python (Layer 3): imports only standard library and ``base`` at module load time, with
on-demand lookups into ``expr`` for op tables and DAG traversal helpers.
"""
from __future__ import annotations

import math
import struct

from .base import EmitError, dt


# ------------------------------------------------------------------------------ values on Python floats
def _f32(v):
    """Round a Python float to float32 (nearest even); overflow gives a signed infinity."""
    try:
        return struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _bf16(v):
    """Round a float32 value to BF16 (nearest even), as the interpreter's ``bf16_bits``."""
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    if math.isnan(v):
        return v
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f16(v):
    try:
        return struct.unpack("<e", struct.pack("<e", v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _scalar_div(x, y):
    if y == 0:
        if x == 0 or math.isnan(x):
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)
    return x / y


def _scalar_unary(op, x):
    try:
        if op in ("log", "log2", "lg2_approx") and x == 0:
            return -math.inf
        if op == "rsqrt":
            return math.inf if x == 0 else 1.0 / math.sqrt(x)
        if op == "exp2_poly":
            k = math.floor(x)
            f = x - k
            c0, c1, c2, c3 = 1.0, 0.695424378, 0.226307675, 0.0782679692
            poly = ((c3 * f + c2) * f + c1) * f + c0
            return math.ldexp(poly, int(k))
        if op == "ex2_approx_ftz":
            xf = _f32(float(x))
            if math.isfinite(xf) and abs(xf) < 2.0 ** -126:
                xf = math.copysign(0.0, xf)
            rv = _f32(2.0 ** xf)
            if math.isfinite(rv) and abs(rv) < 2.0 ** -126:
                return math.copysign(0.0, rv)
            return rv
        if op == "rcp_approx":
            xf = _f32(float(x))
            if not math.isfinite(xf):
                return math.nan if math.isnan(xf) else math.copysign(0.0, xf)
            if abs(xf) < 2.0 ** -126:
                return math.copysign(math.inf, xf)
            rv = _f32(1.0 / xf)
            if math.isfinite(rv) and abs(rv) < 2.0 ** -126:
                return math.copysign(0.0, rv)
            return rv
        return {"erf": math.erf, "exp": math.exp, "log": math.log, "log1p": math.log1p, "expm1": math.expm1,
                "sqrt": math.sqrt, "tanh": math.tanh, "tanh_approx": math.tanh,
                "sin_approx": math.sin, "cos_approx": math.cos, "exp2": lambda v: 2.0 ** v,
                "log2": math.log2, "lg2_approx": math.log2}[op](x)
    except OverflowError:
        return math.inf
    except ValueError:
        return math.nan


def _scalar_fma(x, y, c):
    """fl32(x y + c) rounded once, in pure Python: the exact sum (fractions), rounded to odd in float64, then to float32
    (correct: 53 >= 2 * 24 + 2), as interp.fma32."""
    from fractions import Fraction
    if not all(math.isfinite(t) for t in (x, y, c)):
        return x * y + c
    exact = Fraction(x) * Fraction(y) + Fraction(c)
    f = float(exact)
    if Fraction(f) != exact and math.isfinite(f) and (struct.unpack("<q", struct.pack("<d", f))[0] & 1) == 0:
        f = math.nextafter(f, math.inf if exact > Fraction(f) else -math.inf)
    return f


def min_max(op, x, y):
    """IEEE minimumNumber / maximumNumber on Python floats: a NaN operand loses, -0 < +0."""
    if math.isnan(x):
        return y
    if math.isnan(y):
        return x
    if x == y == 0:
        return x + y if op == "max" else -((-x) + (-y))
    return min(x, y) if op == "min" else max(x, y)


_CMP = {"lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "eq": lambda a, b: a == b, "ne": lambda a, b: a != b}


def scalar_value(node, env, memo):
    """Evaluate the tree on scalars in pure Python, rounding to float32 after every operation as the
    interpreter's exact mode does (sleek/dsl/oracle/interp.py; transcendental functions in float64, then
    rounded).  ``env``: input name -> float.  Used by the plan to evaluate an epilogue at a zero
    accumulator without NumPy; tests/test_interp.py checks it against the interpreter on every
    program."""
    from . import expr as _expr
    if id(node) in memo:
        return memo[id(node)]
    a = [scalar_value(x, env, memo) for x in node.args]
    op = node.op
    if op == "in":
        v = env[node.attr[1]]
    elif op == "lit":
        v = node.attr
    elif op == "cast":
        v = a[0]
    elif op == "round":
        v = _bf16(a[0]) if node.dtype == dt.bf16 else _f16(a[0])
    elif op == "add":
        v = a[0] + a[1]
    elif op == "sub":
        v = a[0] - a[1]
    elif op in ("mul", "mul_rn"):
        v = a[0] * a[1]
    elif op == "div":
        v = _scalar_div(a[0], a[1])
    elif op == "abs":
        v = abs(a[0])
    elif op == "neg":
        v = -a[0]
    elif op in ("erf", "exp", "log", "log1p", "expm1", "sqrt", "tanh", "tanh_approx", "rsqrt", "sin_approx", "cos_approx", "exp2", "ex2_approx_ftz", "log2", "lg2_approx", "exp2_poly", "rcp_approx"):
        v = _scalar_unary(op, a[0])
    elif op == "fma":
        v = _scalar_fma(*a)
    elif op in ("even", "odd"):                        # a scalar's columns are all the same value
        v = a[0]
    elif op == "interleave":
        if not (a[0] == a[1] or (math.isnan(a[0]) and math.isnan(a[1]))):
            raise EmitError("E-INTERP", "ex.interleave of two different values has no one scalar value", node.where,
                            "evaluate it per column pair (the interpreter)")
        v = a[0]
    elif op in ("min", "max"):
        v = min_max(op, a[0], a[1])
    elif op in _expr.COMPARE:
        memo[id(node)] = _CMP[op](a[0], a[1])
        return memo[id(node)]
    elif op == "where":
        v = a[1] if a[0] else a[2]
    else:
        raise EmitError("E-INTERP", f"no scalar evaluation of {op}", node.where,
                        "elementwise operations of the inputs (a reduction or a run-time scalar has none)")
    v = _f32(float(v))
    memo[id(node)] = v
    return v


# ------------------------------------------------------------------------------ the GEMM epilogue's text
_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_CMPOP = {"lt": "<", "le": "<=", "eq": "==", "ne": "!="}
_CALL = {"erf": "cute.math.erf({})", "abs": "cute.math.absf({})", "exp": "cute.math.exp({})",
         "log": "cute.math.log({})", "log1p": "cute.math.log1p({})", "expm1": "cute.math.expm1({})",
         "sqrt": "cute.math.sqrt({})", "rsqrt": "cute.math.rsqrt({})",
         "tanh": "cute.math.tanh({})", "neg": "(-{})",
         "sin_approx": "cute.math.sin({}, fastmath=True)", "cos_approx": "cute.math.cos({}, fastmath=True)",
         "exp2": "cute.math.exp2({}, fastmath=True)", "log2": "cute.math.log2({}, fastmath=True)"}
_CALL2 = {"min": "cute.math.min({}, {})", "max": "cute.math.max({}, {})"}
_APPROX_INLINE_PTX = {
    "rcp_approx": "rcp.approx.ftz.f32 {$w0}, {$r0};",
    "tanh_approx": "tanh.approx.f32 {$w0}, {$r0};",
    "ex2_approx_ftz": "ex2.approx.ftz.f32 {$w0}, {$r0};",
    "lg2_approx": "lg2.approx.f32 {$w0}, {$r0};",
}
_EMITS = ("add/sub/mul/div/min/max/comparisons/where/erf/abs/exp/log/sqrt/rsqrt/tanh/tanh_approx/neg/cast/round_to/"
          "fma/sin_approx/cos_approx/ex2_approx_ftz/lg2_approx/pairs/interleave")


def _emit_lit(v):
    return repr(v) if math.isfinite(v) else f"float({repr(v)!r})"       # -inf: float('-inf'), not a name


def _emit_full(v, like):
    """A literal where a CuTe DSL function takes only tensors (cute.math.min/max, cute.where): an FP32 TensorSSA of
    the shape of ``like`` (an operand, or the condition: every value of an epilogue has the fragment's shape)."""
    return f"cute.full_like({like}, {_emit_lit(v)}, cutlass.Float32)"


def _emit_args(args, ref, like):
    """The operands of a function that takes only tensors: a literal becomes a full tensor like ``like``."""
    return [_emit_full(a.attr, like) if a.op == "lit" else ref(a) for a in args]


def zero_tie(n):
    """Whether min/max node ``n`` can meet a tie of zeros: both operands may be zeros (no operand is a nonzero
    literal)."""
    return not any(a.op == "lit" and a.attr != 0.0 for a in n.args)


def min_max_fix(op, m, a, b):
    """min/max is IEEE minimumNumber / maximumNumber (a NaN loses, -0 < +0).  The device's min/max (``m``, from
    cute.math.min/max) ignores a NaN but, at a tie of opposite zeros, returns either zero
    ([ev:minmax-zero-sign]): where the result is a zero and the operands are equal, the ordered zero is a + b
    (max) or -((-a) + (-b)) (min) -- exact, as every addition of zeros is.  Text, for CuTe DSL TensorSSA."""
    z = f"{a} + {b}" if op == "max" else f"-((-({a})) + (-({b})))"
    return f"cute.where({m} == 0.0, cute.where({a} == {b}, {z}, {m}), {m})"


def emit_tensorssa(root, names):
    """CuTe DSL text of the expression; ``names`` maps an input leaf's name -> variable name.  Python's
    left-to-right association is reproduced (``0.5 * x * y`` stays ``(0.5 * x) * y``)."""
    def go(n, top=False):
        if n.op in ("in", "row", "col"):        # L2: a row / column vector arrives broadcast to the fragment's shape
            return names[n.attr[1]]
        if n.op == "lit":
            return _emit_lit(n.attr)
        if n.op in ("cast", "round"):
            return f"{go(n.args[0])}.to(cutlass.{n.attr})"
        if n.op in _INFIX:
            left, right = n.args
            ltxt = go(left)
            if left.op in _INFIX and not (left.op in ("add", "sub") and n.op in ("mul", "div")):
                ltxt = ltxt[1:-1] if ltxt.startswith("(") and ltxt.endswith(")") else ltxt
            s = f"{ltxt} {_INFIX[n.op]} {go(right)}"
            return s if top else f"({s})"
        if n.op in _CALL:
            return _CALL[n.op].format(go(n.args[0], True))
        if n.op in _APPROX_INLINE_PTX:
            ptx_inst = _APPROX_INLINE_PTX[n.op]
            arg_txt = go(n.args[0], True)
            if n.args[0].op == "lit":
                arg_txt = f"cutlass.Float32({arg_txt})"
            return (
                f"cute.arch.inline_ptx({ptx_inst!r}, "
                f"write_only_types=[cutlass.Float32], read_only_args=[{arg_txt}], has_side_effects=False)"
            )
        if n.op in _CALL2:
            other = next(go(a, True) for a in n.args if a.op != "lit")
            m = _CALL2[n.op].format(*_emit_args(n.args, lambda a: go(a, True), other))
            return min_max_fix(n.op, m, *(go(a, True) for a in n.args)) if zero_tie(n) else m
        if n.op in _CMPOP:
            a, b, sym = n.args[0], n.args[1], _CMPOP[n.op]
            if a.op == "lit" and b.op != "lit":
                a, b, sym = b, a, {"<": ">", "<=": ">="}.get(sym, sym)
            s = f"{go(a)} {sym} {go(b)}"
            return s if top else f"({s})"
        if n.op == "where":
            c = go(n.args[0], True)
            return "cute.where({}, {}, {})".format(c, *_emit_args(n.args[1:], lambda a: go(a, True), c))
        raise EmitError("E-EXPR-EMIT", f"no CuTe DSL spelling for {n.op} in a GEMM epilogue", n.where,
                        f"use {_EMITS}")
    return go(root, True)


#: How a GEMM epilogue's addition with a product operand is emitted: the plan field ``epilogue.<i>.contract`` (as
#: ``reduce.contract`` is for a reduction).  Each such addition is one ``cute.math.fma`` (fma.rn: one rounding): "left" fuses its
#: left product operand (the right one when only the right is a product), "right" its right product operand (the left one when
#: only the left is).  The other operand is computed and rounded on its own.  "left" is the contraction ptxas made of the
#: separate multiply and add ([ev:epilogue-contraction]).  A subtraction with a product operand is not fused by the plan: the
#: compiler may still contract it (interp.exact_reproducible says so).
CONTRACT = ("left", "right")


def fused_operand(n, rule):
    """The index of the product operand that addition ``n`` fuses under ``rule`` (CONTRACT), or None: ``n`` is no addition
    with a product operand, or ``rule`` is None (the plan fixes no contraction)."""
    if rule is None or n.op != "add":
        return None
    prods = [i for i, a in enumerate(n.args) if a.op == "mul"]
    if not prods:
        return None
    if rule not in CONTRACT:
        raise ValueError(f"contraction rule {rule!r}: one of {CONTRACT}")
    return prods[0] if rule == "left" else prods[-1]


def contractions(root, rule="left"):
    """{id(addition): the index of its fused product operand} for every addition of ``root`` with a product operand."""
    from . import expr as _expr
    return {id(n): k for n in _expr.nodes_of(root) if (k := fused_operand(n, rule)) is not None}


def _scalar_node(n, rows=False):
    """Whether node ``n`` is a scalar in a GEMM epilogue (a literal, a run-time scalar, or made of them only); ``rows``: in a program
    without a product a row operand or row reduction is one too (a ``Float32`` per row)."""
    from . import expr as _expr
    return n.op in ("lit", "param") or (rows and (n.op == "row" or n.op in _expr.ROWRED)) or (
        n.op not in ("in", "row", "col", "spread") and bool(n.args) and all(_scalar_node(a, rows) for a in n.args))


def emit_tensorssa_lines(root, names, memo=None, prefix="t", contract=None, pair=None, contract_sub=False, scalar_rows=False, scalar_all=False, nofma=False):
    """The expression as one line per tree node -- each interior node printed once, as a named
    temporary ``t<k>`` (in evaluation order, children first), so the text shows the sharing the tree has:
    a node used twice is computed once.  Returns (lines, the root's name).  Leaves stay inline.
    A program without a product: ``names`` also maps a row or column leaf's name and a
    run-time scalar (``%param<slot>``); ``memo`` (node id -> name, shared between calls) holds the values
    already computed (a row's reductions, its row values), and ``prefix`` names this call's temporaries.  ``contract``: the
    plan's ``epilogue.<i>.contract`` (CONTRACT): each addition with a product operand is one ``cute.math.fma``, its scalar
    operands made full tensors (cute.math.fma takes no scalar beside a tensor); None: the infix text (the compiler's choice).
    ``pair`` (L2 step 3a): the pair loop's element index text (``"2 * i"``): the lines are scalar code over register tensors
    (``names``), ex.pairs' even / odd read ``x[2 * i]`` / ``x[2 * i + 1]``, a row value ``r[2 * i]`` (the pair's row)."""
    from . import expr as _expr
    lines = []
    memo = {} if memo is None else memo

    def ref(n):
        key = n.attr[1] if n.op in ("in", "row", "col") else f"%param{n.attr}" if n.op == "param" else \
            "%colidx" if n.op == "colidx" else "%rowmod" if n.op == "rowmod" else \
            f"%pre:{_expr.canonical(n.args[0])}" if n.op == "spread" else None
        if key is not None:
            if key not in names:          # a GEMM epilogue names only its full-size inputs
                raise EmitError("E-EXPR-EMIT", f"no CuTe DSL spelling for {n.op} in a GEMM epilogue: "
                                f"{_expr.NO_EPILOGUE.get(n.op, '')}", n.where, f"use {_EMITS}")
            if pair is not None and n.op == "row":
                return f"{names[key]}[{pair}]"
            return names[key]
        if n.op == "lit":
            return _emit_lit(n.attr)
        if id(n) in memo:
            return memo[id(n)]
        k = fused_operand(n, contract)
        if k is not None:
            prod, other = n.args[k], n.args[1 - k]
            ops = [prod.args[0], prod.args[1], other] if k == 0 else [other, prod.args[0], prod.args[1]]
            txts = {id(o): ref(o) for o in ops}                       # the operands in the infix text's order
            ops = [prod.args[0], prod.args[1], other]
            like = next((txts[id(o)] for o in ops if not _scalar_node(o, scalar_rows)), None)
            if like is None:
                args = [f"cutlass.Float32({o.attr!r})" if o.op == "lit" else txts[id(o)] for o in ops]
            else:
                args = [txts[id(o)] if not _scalar_node(o, scalar_rows) else _emit_full(o.attr, like) if o.op == "lit"
                        else f"cute.full_like({like}, {txts[id(o)]}, cutlass.Float32)" for o in ops]
            txt = f"cute.math.fma({', '.join(args)})"
        elif contract_sub and contract is not None and n.op == "sub" and n.args[0].op == "mul":
            # W1: `a * b - c` as one fma(a, b, -c) (a map's contraction, `map.contract` "...+sub"): the left product fused
            prod, other = n.args
            ops = [prod.args[0], prod.args[1], other]
            txts = {id(o): ref(o) for o in ops}
            like = next((txts[id(o)] for o in ops if not _scalar_node(o, scalar_rows)), None)
            args = [f"cutlass.Float32({o.attr!r})" if o.op == "lit" and like is None else
                    txts[id(o)] if not _scalar_node(o, scalar_rows) else _emit_full(o.attr, like) if o.op == "lit"
                    else f"cute.full_like({like}, {txts[id(o)]}, cutlass.Float32)" for o in ops]
            args[2] = f"(-{args[2]})"
            txt = f"cute.math.fma({', '.join(args)})"
        elif n.op == "fma":
            txts = [ref(o) for o in n.args]
            if pair is not None:                       # scalars in the pair loop: numbers stay numbers
                txt = f"cute.math.fma({', '.join(txts)})"
            else:
                like = next((t for o, t in zip(n.args, txts) if not _scalar_node(o, scalar_rows)), None)
                txt = "cute.math.fma({})".format(", ".join(
                    t if not _scalar_node(o, scalar_rows) else _emit_full(o.attr, like) if o.op == "lit"
                    else f"cute.full_like({like}, {t}, cutlass.Float32)" for o, t in zip(n.args, txts)))
        elif n.op == "interleave":                     # written by the emitter's pair loop, at the top of the tree only
            raise EmitError("E-EXPR-PAIR", "ex.interleave inside an expression: L2 step 3a stores it as it is (a rounding "
                            "of it aside), in the pair loop", n.where, "return {...: F16(ex.interleave(u, v))}")
        elif n.op == "pack_pairs":
            raise EmitError("E-EXPR-PAIR", "ex.pack_pairs inside an expression: stored via .paired(...) at the top of the tree",
                            n.where, "return {...: BF16.paired(ex.pack_pairs(u, v))}")
        elif n.op in ("even", "odd"):
            leaf, to = (n.args[0].args[0], n.args[0].attr) if n.args[0].op == "cast" else (n.args[0], None)
            if pair is None:
                # R29b CODA: paired [M, 2N] epilogue input already unpacked into {name}_even / {name}_odd vectors!
                if leaf.op == "in" and leaf.kind == "paired":
                    pkey = f"{leaf.attr[1]}_{n.op}"
                    if pkey in names:
                        txt = f"{names[pkey]}" + (f".to(cutlass.{to})" if to else "")
                    else:
                        raise EmitError("E-EXPR-PAIR", f"paired input {leaf.attr[1]!r} has no unpacked {n.op} vector", n.where,
                                        "declare the input with .paired()")
                else:
                    raise EmitError("E-EXPR-PAIR", "ex.pairs outside the pair loop", n.where, "store ex.interleave(u, v)")
            else:
                if leaf.op not in ("in", "col", "spread"):
                    raise EmitError("E-EXPR-PAIR", f"ex.pairs of a computed value ({leaf.op}): the pairs are the accumulator's "
                                    "or a column vector's (L2 step 3a)", n.where, "ex.pairs(acc), ex.pairs(column_vector)")
                txt = f"{ref(leaf)}[{pair if n.op == 'even' else pair + ' + 1'}]" + (f".to(cutlass.{to})" if to else "")
        elif n.op == "segsum":                         # W2: the segment's rows added one after another, in order
            src = names[f"%seg:{n.args[0].attr[1]}"]
            offs, pos, tab, el = src
            acc = f"t{len(memo)}"
            lines.append(f"{acc}_r = cute.make_rmem_tensor((ELEMS,), cutlass.Float32)")
            if len(n.args) > 1:
                lines.append(f"{acc}_init = {ref(n.args[1])}.to(cutlass.Float32)")
                lines.append("for ej in cutlass.range_constexpr(ELEMS):")
                lines.append(f"    {acc}_r[ej] = {acc}_init[ej]")
            else:
                lines.append("for ej in cutlass.range_constexpr(ELEMS):")
                lines.append(f"    {acc}_r[ej] = cutlass.Float32(0.0)")
            lo_v, hi_v = names.get("%seg_lo"), names.get("%seg_hi")
            if lo_v is None:
                lo_v, hi_v = f"{acc}_lo", f"{acc}_hi"
                lines.append(f"{lo_v} = {offs}[row].to(cutlass.Int32)")
                lines.append(f"{hi_v} = {offs}[row + 1].to(cutlass.Int32)")
            lines.extend([f"for p in cutlass.range({lo_v}, {hi_v}):",
                          f"    rs = cute.make_rmem_tensor((ELEMS,), {el})",
                          f"    cute.autovec_copy(cute.zipped_divide({tab}[{pos}[p].to(cutlass.Int32), None], (ELEMS,))[None, grp], rs)",
                          f"    rv = rs.load().to(cutlass.Float32)",
                          f"    for ej in cutlass.range_constexpr(ELEMS):",
                          f"        {acc}_r[ej] = {acc}_r[ej] + rv[ej]",
                          f"{acc} = {acc}_r.load()"])
            memo[id(n)] = acc
            return acc
        elif n.op == "rowsel":                         # W3: the row's parity chooses
            sel = [f"cutlass.Float32({_emit_lit(a.attr)})" if a.op == "lit" else ref(a) for a in n.args]
            txt = f"cutlass.select_(row % 2 == 0, {sel[0]}, {sel[1]})"
        elif n.op == "rat":                            # W2: the input's element at the row's index, read as the row starts
            ct = "cutlass.Int32" if n.dtype in (dt.i32, dt.i64) else "cutlass.Float32"
            txt = f"{n.args[0].attr[1]}[row, {n.attr if len(n.args) == 1 else ref(n.args[1])}].to({ct})"
        elif n.op in ("cast", "round"):
            txt = f"{ref(n.args[0])}.to(cutlass.{n.attr})"
        elif n.op == "mul_rn":
            a_t = f"cutlass.Float32({_emit_lit(n.args[0].attr)})" if n.args[0].op == "lit" else ref(n.args[0])
            b_t = f"cutlass.Float32({_emit_lit(n.args[1].attr)})" if n.args[1].op == "lit" else ref(n.args[1])
            txt = f"cute.math.mul({a_t}, {b_t}, rounding=cute.math.RoundingMode.NEAREST_EVEN)"
        elif n.op in _INFIX:
            a_txt, b_txt = ref(n.args[0]), ref(n.args[1])
            if nofma and n.dtype == dt.f32 and n.op in ("add", "sub", "mul"):
                a_arg = f"cutlass.Float32({a_txt})" if n.args[0].op == "lit" else a_txt
                b_arg = f"cutlass.Float32({b_txt})" if n.args[1].op == "lit" else b_txt
                txt = (f"cute.arch.inline_ptx('{n.op}.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', "
                       f"write_only_types=[cutlass.Float32], read_only_args=[{a_arg}, {b_arg}])")
            else:
                txt = f"{a_txt} {_INFIX[n.op]} {b_txt}"
        elif n.op == "exp2_poly":
            # Sleek endpoint-pinned Remez cubic for 2^x = 2^k * P(x - k), k = floor(x)
            xv = ref(n.args[0])
            is_sc = _scalar_node(n.args[0], scalar_rows) or (pair is not None) or scalar_all
            coeffs = tuple(
                struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]
                for h in (n.attr if isinstance(n.attr, (tuple, list)) and len(n.attr) == 4
                          else ("0x3f800000", "0x3f320755", "0x3e67bd33", "0x3da04af5"))
            )
            c0, c1, c2, c3 = coeffs
            nm_p = f"{prefix}{len(memo)}"
            lines.append(f"{nm_p}_k = cute.math.floor({xv})")
            lines.append(f"{nm_p}_f = {xv} - {nm_p}_k")
            if is_sc:
                lines.append(f"{nm_p}_p = cute.math.fma(cutlass.Float32({c3!r}), {nm_p}_f, cutlass.Float32({c2!r}))")
                lines.append(f"{nm_p}_p = cute.math.fma({nm_p}_p, {nm_p}_f, cutlass.Float32({c1!r}))")
                lines.append(f"{nm_p}_p = cute.math.fma({nm_p}_p, {nm_p}_f, cutlass.Float32({c0!r}))")
            else:
                lines.append(f"{nm_p}_p = cute.math.fma(cute.full_like({nm_p}_f, {c3!r}, cutlass.Float32), {nm_p}_f, cute.full_like({nm_p}_f, {c2!r}, cutlass.Float32))")
                lines.append(f"{nm_p}_p = cute.math.fma({nm_p}_p, {nm_p}_f, cute.full_like({nm_p}_f, {c1!r}, cutlass.Float32))")
                lines.append(f"{nm_p}_p = cute.math.fma({nm_p}_p, {nm_p}_f, cute.full_like({nm_p}_f, {c0!r}, cutlass.Float32))")
            lines.append(f"{nm_p} = {nm_p}_p * cute.math.exp2({nm_p}_k, fastmath=True)")
            memo[id(n)] = nm_p
            return nm_p
        elif n.op in _APPROX_INLINE_PTX:
            # Pure inline PTX fast-approx unary ops (has_side_effects=False, 0 B stack)
            ptx_inst = _APPROX_INLINE_PTX[n.op]
            xv = ref(n.args[0])
            is_sc = _scalar_node(n.args[0], scalar_rows) or (pair is not None) or scalar_all
            nm_r = f"{prefix}{len(memo)}"
            if is_sc:
                x_arg = f"cutlass.Float32({xv})" if n.args[0].op == "lit" else xv
                lines.append(
                    f"{nm_r} = cute.arch.inline_ptx({ptx_inst!r}, "
                    f"write_only_types=[cutlass.Float32], read_only_args=[{x_arg}], has_side_effects=False)"
                )
            else:
                lines.append(f"{nm_r}_r = cute.make_rmem_tensor({xv}.shape, cutlass.Float32)")
                lines.append(f"{nm_r}_r.store({xv})")
                lines.append(f"for _ri in cutlass.range_constexpr(cute.size({nm_r}_r)):")
                lines.append(
                    f"    {nm_r}_r[_ri] = cute.arch.inline_ptx({ptx_inst!r}, "
                    f"write_only_types=[cutlass.Float32], read_only_args=[{nm_r}_r[_ri]], has_side_effects=False)"
                )
                lines.append(f"{nm_r} = {nm_r}_r.load()")
            memo[id(n)] = nm_r
            return nm_r
        elif n.op in _CALL:
            txt = _CALL[n.op].format(ref(n.args[0]))
        elif n.op in _CALL2:
            if scalar_rows and n.kind == "row" and all(a.kind in ("row", "scalar") for a in n.args):
                if n.dtype in (dt.i32, dt.u32):              # CUB 2c: integer min/max of row/scalar values
                    a_txt, b_txt = ref(n.args[0]), ref(n.args[1])
                    cmp = "<" if n.op == "min" else ">"
                    txt = f"cutlass.{n.dtype.cutlass}(cutlass.select_({b_txt} {cmp} {a_txt}, {b_txt}, {a_txt}))"
                else:                                        # W2/CUB: two float row/scalar values: the hardware's fmax / fmin
                    txt = "cute.arch.f{}({})".format(n.op, ", ".join(f"cutlass.Float32({_emit_lit(a.attr)})" if a.op == "lit" else ref(a)
                                                                      for a in n.args))
            else:
                other = next(ref(a) for a in n.args if a.op != "lit")
                txt = _CALL2[n.op].format(*_emit_args(n.args, ref, other))
                if zero_tie(n):                              # the device's min/max, then the ordered zero at a tie
                    m = f"t{len(memo)}_m"
                    lines.append(f"{m} = {txt}")
                    lit = next((a for a in n.args if a.op == "lit"), None)
                    if n.op == "min" and lit is not None:
                        # min with a zero literal: the ordered zero is the other operand (+0) or the literal (-0), a
                        # select (the arithmetic form lost the sign of zero beside a literal on the device;
                        # evidence/minmax-zero-sign.md)
                        z = other if math.copysign(1.0, lit.attr) > 0 else _emit_full(lit.attr, other)
                        txt = f"cute.where({m} == 0.0, cute.where({other} == 0.0, {z}, {m}), {m})"
                    else:
                        txt = min_max_fix(n.op, m, *(ref(a) for a in n.args))
        elif n.op in _CMPOP:
            a, b, sym = n.args[0], n.args[1], _CMPOP[n.op]
            if a.op == "lit" and b.op != "lit":           # the traced value on the left: x > 0.0, not 0.0 < x
                a, b, sym = b, a, {"<": ">", "<=": ">="}.get(sym, sym)
            txt = f"{ref(a)} {sym} {ref(b)}"
        elif n.op == "where" and (scalar_all or (scalar_rows and n.kind == "row")):      # W3: a scalar choice: cutlass.select_
            txt = "cutlass.select_({}, {}, {})".format(ref(n.args[0]), *(f"cutlass.Float32({_emit_lit(a.attr)})" if a.op == "lit" else ref(a)
                                                                         for a in n.args[1:]))
        elif n.op == "where":
            c = ref(n.args[0])
            w_args = [
                _emit_full(a.attr, c) if a.op == "lit" else
                (f"cute.full_like({c}, {ref(a)}, cutlass.Float32)" if scalar_rows and n.kind == "full" and a.kind in ("row", "scalar") else ref(a))
                for a in n.args[1:]
            ]
            txt = "cute.where({}, {}, {})".format(c, *w_args)
        else:
            raise EmitError("E-EXPR-EMIT", f"no CuTe DSL spelling for {n.op} in a GEMM epilogue", n.where,
                            f"use {_EMITS}")
        name = f"{prefix}{len(memo)}"
        memo[id(n)] = name
        lines.append(f"{name} = {txt}")
        return name
    return lines, ref(root)


# ------------------------------------------------------------------------------ readable text
_PREC = {"add": 1, "sub": 1, "mul": 2, "div": 2}


def infix(root, scalars=None):
    """Readable text of the tree (explain(), the core program's text): Python-like, with the program's
    own function names (f32, round_to, abs, erf, ex.where, ...) and the fewest parentheses that keep the
    tree.  A widening the tree made where a 16-/8-bit value entered arithmetic prints as the f32(x) it is.
    ``scalars``: the run-time scalars' names by slot (a program without a product); else ``param<k>``."""
    from . import expr as _expr

    def lit(v):
        if not math.isfinite(v):                      # L2: -inf (an excluded column) prints as Python spells it
            return f"float({repr(float(v))!r})"
        return repr(float(v)) if float(v) != int(v) or abs(v) >= 1e6 else f"{float(v):g}" + (
            ".0" if float(v) == int(v) else "")

    def go(n, parent=0, right=False):
        if n.op in ("in", "row", "col"):
            return n.attr[1]
        if n.op == "lit":
            return lit(n.attr)
        if n.op == "param":
            return scalars[n.attr] if scalars else f"param{n.attr}"
        if n.op in ("ncols", "numel", "aux"):
            return n.op
        if n.op == "cast":
            return f"f32({go(n.args[0])})"
        if n.op == "round":
            return f"round_to({go(n.args[0])}, {_expr._short(n.dtype)})"
        if n.op in _INFIX:
            p = _PREC[n.op]
            s = f"{go(n.args[0], p)} {_INFIX[n.op]} {go(n.args[1], p, True)}"
            return f"({s})" if p < parent or (p == parent and right) else s
        if n.op in _CMPOP:
            a, b, sym = n.args[0], n.args[1], _CMPOP[n.op]
            if a.op == "lit" and b.op != "lit":           # print 0.0 < x as x > 0.0
                a, b, sym = b, a, {"<": ">", "<=": ">="}.get(sym, sym)
            s = f"{go(a, 1)} {sym} {go(b, 1)}"
            return f"({s})" if parent > 0 else s
        if n.op == "neg":
            return f"-{go(n.args[0], 3)}"
        if n.op in ("min", "max"):
            return f"ex.{n.op}({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "where":
            return "ex.where({}, {}, {})".format(*(go(a) for a in n.args))
        if n.op in _expr.REDUCTIONS:
            fn, axis = (n.op[4:], "None") if n.op.startswith("all_") else (n.op[1:], "-1")
            return f"ex.{fn}({go(n.args[0])}, axis={axis})"
        if n.op == "blocks":
            return f"ex.blocks({go(n.args[0])}, {n.attr})"
        if n.op == "col_blocks":
            return f"ex.col_blocks({go(n.args[0])}, {n.attr})"
        if n.op == "brstd":
            return f"ex.block_rstd({go(n.args[0])}, eps={n.attr[1]!r})"
        if n.op == "spread":
            return f"ex.spread({go(n.args[0])})"
        if n.op == "bcolsum":
            return f"ex.sum({go(n.args[0])}, axis=0)"
        if n.op in _expr.BLOCKRED:
            return f"ex.{ {'lse': 'logsumexp'}.get(n.op[1:], n.op[1:]) }({go(n.args[0])}, axis=-1)"
        if n.op == "pack_pairs":
            return f"ex.pack_pairs({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "pick":
            return f"ex.pick({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "segsum":
            return "ex.segsum({})".format(", ".join(go(a) for a in n.args))
        if n.op == "scan":
            op_s, inc_s = n.attr
            parts = [go(n.args[0]), repr(op_s)] + ([go(n.args[1])] if len(n.args) > 1 else [])
            return f"ex.scan({', '.join(parts)}, inclusive={inc_s!r})"
        if n.op == "select":
            mode_s, pred_s = n.attr
            if mode_s == "unique":
                return f"ex.select({go(n.args[0])}, mode='unique')"
            if pred_s == "flagged":
                return f"ex.select({go(n.args[0])}, flags={go(n.args[1])}, mode={mode_s!r})"
            return f"ex.select({go(n.args[0])}, {pred_s!r}, {go(n.args[1])}, mode={mode_s!r})"
        if n.op == "select_count":
            return f"ex.select_count({go(n.args[0])})"
        if n.op == "doc_bounds":
            return f"ex.doc_bounds({go(n.args[0])}, {go(n.args[1])}, {go(n.args[2])})"
        if n.op == "eos_segments":
            return f"ex.eos_segments({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "rle":
            return f"ex.rle({go(n.args[0])})[0]"
        if n.op == "ntr":
            return f"ex.non_trivial_runs({go(n.args[0])})[0]"
        if n.op == "rbk":
            return f"ex.reduce_by_key({go(n.args[0])}, {go(n.args[1])}, {n.attr!r})[0]"
        if n.op == "sbk":
            op_s, inc_s = n.attr
            parts = [go(n.args[0]), go(n.args[1]), repr(op_s)] + ([go(n.args[2])] if len(n.args) > 2 else [])
            return f"ex.scan_by_key({', '.join(parts)}, inclusive={inc_s!r})"
        if n.op == "ubk":
            return f"ex.unique_by_key({go(n.args[0])}, {go(n.args[1])})[0]"
        if n.op == "three_way":
            p1, p2 = n.attr
            return f"ex.partition_three_way({go(n.args[0])}, {p1!r}, {go(n.args[1])}, {p2!r}, {go(n.args[2])})[0]"
        if n.op == "out_slot":
            return f"{go(n.args[0])}.{n.attr}"
        if n.op == "histogram":
            return f"ex.histogram_even({go(n.args[0])}, {go(n.args[1])}, {go(n.args[2])})"
        if n.op == "radix_sort":
            parts = [go(a) for a in n.args]
            return f"ex.radix_sort({', '.join(parts)}, descending={bool(n.attr)!r})"
        if n.op == "batched_topk":
            lg, vm = n.attr
            parts = [go(n.args[0]), go(n.args[1])]
            if vm == "pairs" and len(n.args) > 2:
                parts.append(f"values={go(n.args[2])}")
            elif vm == "index":
                parts.append("indices=True")
            return f"ex.batched_topk({', '.join(parts)}, largest={bool(lg)!r})"
        if n.op == "segmented_radix_sort":
            parts = [go(a) for a in n.args]
            return f"ex.segmented_radix_sort({', '.join(parts)}, descending={bool(n.attr)!r})"
        if n.op == "batched_dual_quantize":
            return f"ex.batched_dual_quantize({go(n.args[0])})[0]"
        if n.op == "bcast":
            return go(n.args[0], parent, right)
        if n.op in ("exp", "log", "log1p", "expm1", "sqrt", "rsqrt", "tanh", "tanh_approx", "sin_approx", "cos_approx", "exp2", "ex2_approx_ftz", "log2", "lg2_approx", "exp2_poly", "rcp_approx"):
            return f"ex.{n.op}({go(n.args[0])})"
        if n.op == "mul_rn":
            return f"ex.mul_rn({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "colidx":
            return "ex.column()"
        if n.op == "rowmod":
            return "ex.row_mod_cols()"
        if n.op == "batched_transpose":
            return f"ex.batched_transpose({', '.join(go(a) for a in n.args)})"
        if n.op == "health_scan":
            return f"ex.health_scan({go(n.args[0])})"
        if n.op == "health_merge":
            return f"ex.health_merge({go(n.args[0])})"
        if n.op == "causal_mask":
            if len(n.args) == 3:
                return f"ex.causal_mask({go(n.args[0])}, {go(n.args[1])}, {go(n.args[2])})"
            return f"ex.causal_mask({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "row_softmax":
            if n.attr is not None:
                return f"ex.row_softmax({go(n.args[0])}, order=SoftmaxOrder({n.attr.canonical_text()}))"
            return f"ex.row_softmax({go(n.args[0])})"
        if n.op == "row_softmax_lse":
            return f"lse({go(n.args[0])})"
        if n.op == "attention" and isinstance(n.attr, tuple):
            op_s, so = n.attr
            return f"ex.attention({go(n.args[0])}, {op_s!r}, softmax_order=SoftmaxOrder({so.canonical_text()}))"
        if n.op in ("muon_arena", "windowed_pointer", "anvil_bank", "dion_bank", "attention", "model_op"):
            return f"ex.{n.op}({go(n.args[0])}, {n.attr!r})"
        if n.op == "rat":
            return f"ex.at({go(n.args[0])}, {n.attr if len(n.args) == 1 else go(n.args[1])})"
        if n.op == "rowsel":
            return f"ex.row_select({go(n.args[0])}, {go(n.args[1])})"
        if n.op == "fma":
            return "ex.fma({}, {}, {})".format(*(go(a) for a in n.args))
        if n.op in ("even", "odd"):                       # ex.pairs(x)[0] / [1]
            return f"ex.pairs({go(n.args[0])})[{0 if n.op == 'even' else 1}]"
        if n.op in ("half_lo", "half_hi"):
            return f"ex.split_halves({go(n.args[0])})[{0 if n.op == 'half_lo' else 1}]"
        if n.op == "interleave":
            return f"ex.interleave({go(n.args[0])}, {go(n.args[1])})"
        return f"{n.op}({go(n.args[0])})"
    return go(root)
