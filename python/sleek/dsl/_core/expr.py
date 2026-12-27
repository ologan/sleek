# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The expression tree: the one tree a GEMM epilogue (``p.epilogue``, the math form) and ``fuse`` trace
into.

A traced function becomes a DAG of ``Node`` records (op, args, dtype, kind, attr, where); ``kind`` is
``full`` (one value per element), ``row`` (one value per row, broadcast along the last axis) or
``scalar``.

- Leaves: ``in`` (a full-size input, attr (k, name)), ``row`` (a row operand, attr (k, name)), ``col`` (a
  column vector of a program without a product, one value per column broadcast along the rows: kind ``full``,
  attr (k, name); ), ``lit``
  (a Python number), ``param`` (a run-time scalar of ``fuse``, slot k: not in the key), and three leaves
  no user spells -- ``ncols`` and ``numel`` (made by the derivative of a mean) and ``aux`` (the element
  count of ``fuse``'s two-pass reduction).
- Elementwise: unary ``neg abs exp log sqrt rsqrt tanh erf``; binary ``add sub mul div min max``;
  comparisons ``lt le eq ne`` (a boolean: ``a > b`` is the node ``b < a`` and ``a >= b`` is ``b <= a``;
  ``==`` and ``!=`` hold their operands in canonical order -- one node for each comparison however it is
  spelled, because Python may call either operand's method: the math form's parameters are a subclass
  of the traced value, whose reflected comparison Python calls first); ``where``; ``cast`` (widening to FP32 only); ``round``
  (``round_to``: the one written rounding); ``bcast`` (a row or scalar value used at every element:
  made by the derivative only).
- Reductions: ``rsum rmax rmin rmean`` over the last axis (a row value) and ``all_sum all_max all_min
  all_mean`` over everything (a scalar).  A GEMM epilogue refuses them (E-FAMILY): its one reduction is
  the abs-max tap.

The dtype rule, enforced as the tree is built:

1. Float arithmetic is FP32.  A 16- or 8-bit float value widens to FP32 where it enters arithmetic
   (an operation, a comparison, a ``where`` branch, a reduction), without being written: the tree
   records the same ``cast`` node ``f32(x)`` makes, so ``x * 1.5`` and ``f32(x) * 1.5`` are one tree,
   one key and one kernel, and ``infix`` (``explain``) prints the widening as ``f32(x)``.
2. A Python number is an FP32 constant, rounded to FP32 once when traced, whatever the dtype of the
   value it meets.  A run-time scalar (``ex.param``) is FP32 too.
3. The only rounding not written is the store's, to the output's dtype.  Every other is ``round_to``;
   a narrowing ``cast`` raises (E-EXPR-ROUND2) and names ``round_to``.
4. No promotion chooses an output dtype: a GEMM program declares each output; ``fuse`` stores in its
   float inputs' shared dtype or ``out=``.
5. Integers and booleans: the stricter of the two former trees' rules.  An integer or scale value in
   arithmetic or a cast raises (E-EXPR-DTYPE); a comparison's result is a condition of ``where`` and
   nothing else (E-EXPR-BOOL); a traced value has no truth value (E-EXPR-BOOL).

Pure Python.  ``canonical`` is the plan hash's text of a tree, ``infix`` its readable text,
``emit_tensorssa_lines`` its CuTe DSL text over TensorSSA values (the GEMM epilogue's printing rule),
``scalar_value`` its value on Python floats; the interpreter (sleek/dsl/_oracle/interp.py) has each
node's exact and bound rule, and sleek/dsl/_core/grad.py its derivative.
"""
from __future__ import annotations

import math
import struct
import threading

from .base import DType, EmitError, Where, dt

UNARY = ("neg", "abs", "exp", "log", "log1p", "expm1", "sqrt", "rsqrt", "tanh", "tanh_approx", "erf", "sin_approx", "cos_approx", "exp2", "ex2_approx_ftz", "log2", "lg2_approx", "exp2_poly", "rcp_approx")
BINARY = ("add", "sub", "mul", "mul_rn", "div", "min", "max")
COMPARE = ("lt", "le", "eq", "ne")                  # a > b and a >= b trace as b < a and b <= a
ROWRED = ("rsum", "rmax", "rmin", "rmean")
ALLRED = ("all_sum", "all_max", "all_min", "all_mean")
REDUCTIONS = ROWRED + ALLRED
# L2 (notes/l2/epilogue-reductions.md): a GEMM epilogue's reduction over fixed column blocks, one value per (row, block),
# stored as it is (a sink, not an epilogue value): ex.sum / ex.max over ex.blocks(x, n)
BLOCKRED = ("bsum", "bmax", "blse", "brstd", "bcolsum")
PICK = ("pick",)                                     # L2: the value at the column a row's index names (stored as it is)
# L2 step 3a (notes/l2/epilogue-reductions.md): a GEMM epilogue's column pairs (2j, 2j + 1): even / odd of a full-size value
# (the accumulator, a column vector) are values on the pair grid (kind "pair"), interleave(u, v) stores two of them back;
# R29b CODA: pack_pairs(u, v) packs two full-grid values into an interleaved 2N output (SwiGLU backward)
PAIRS = ("even", "odd", "interleave", "pack_pairs")
LEAVES = ("in", "row", "col", "lit", "param", "ncols", "numel", "aux", "colidx", "rowmod")
OPS = LEAVES + UNARY + BINARY + COMPARE + ("where", "fma", "cast", "round", "bcast") + REDUCTIONS + ("blocks", "col_blocks") + BLOCKRED + ("spread",) + PICK \
    + PAIRS + ("half_lo", "half_hi", "segsum", "rat", "rowsel", "scan", "select", "select_count", "doc_bounds", "eos_segments",
               "rle", "ntr", "rbk", "sbk", "ubk", "three_way", "out_slot", "histogram", "radix_sort",
               "batched_topk", "segmented_radix_sort", "batched_dual_quantize", "grouped_matmul", "rope",
               "batched_transpose", "health_scan", "health_merge",
               "muon_arena", "windowed_pointer", "anvil_bank", "dion_bank")

# The nodes no spelling makes, and what makes each (every other node has a spelling: tests/dsl/test_tree.py).
INTERNAL = {
    "ncols": "the derivative of a row mean (grad.vjp): the row length it divides by",
    "numel": "the derivative of a mean over everything (grad.vjp): the element count it divides by",
    "bcast": "the derivative (grad.vjp): a row or scalar gradient of a full-size argument, spread over it",
    "aux": "fuse's two-pass reduction (fuse._fuse.split_all, serialised only): the element count a mean's second pass "
           "divides by",
    "exp2_poly": "OPT_CONTRACT('fast_exp') rewrite (rewrite.py): degree-3 Remez FMA polynomial approximation of exp2",
    "rcp_approx": "OPT_CONTRACT('fast_rcp') rewrite (rewrite.py): approximate reciprocal rcp.approx.ftz.f32 (rel_err <= 2^-22)",
}


class OpaqueCall:
    """Typed opaque kernel invocation returned directly from ``@kernel``.

    Declares real input/output tensors and structured attributes as data, with zero dummy driver
    tensor and zero dummy MapOp/StoreOp.
    """
    __slots__ = ("kind", "op_name", "role", "attrs", "inputs", "out_specs", "where")

    def __init__(self, kind: str, op_name: str, role: str, attrs: dict, inputs: tuple, out_specs: tuple, where=None):
        self.kind = kind
        self.op_name = op_name
        self.role = role
        self.attrs = dict(attrs)
        self.inputs = tuple(inputs)
        self.out_specs = tuple(out_specs)  # tuple of (out_name, Spec)
        self.where = where


class Node:
    __slots__ = ("op", "args", "dtype", "kind", "attr", "where")

    def __init__(self, op, args, dtype, kind, attr=None, where=None):
        self.op, self.args, self.dtype, self.kind, self.attr = op, tuple(args), dtype, kind, attr
        self.where = where

    def __repr__(self):
        return f"Node({self.op}, {self.dtype}, {self.kind}, {self.attr!r})"


def _round_f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


# ------------------------------------------------------------------------------ tracing state
# fuse traces on every call: inside its trace a node records no source line (Where.here() reads the
# stack), and run-time scalars (ex.param) take slots.  Errors still name the user's line.
_state = threading.local()


def _stack():
    s = getattr(_state, "stack", None)
    if s is None:
        s = _state.stack = []
    return s


class Trace:
    """A ``fuse`` trace in progress: its run-time scalars (at most ``maxp``: the templates' slots)."""

    def __init__(self, maxp=None):
        self.params: list = []
        self.maxp = maxp

    def __enter__(self):
        _stack().append(self)
        return self

    def __exit__(self, *exc):
        _stack().pop()

    def param(self, value):
        if self.maxp is not None and len(self.params) >= self.maxp:
            raise EmitError("E-EXPR-TYPE", f"more than {self.maxp} run-time scalars: fuse's templates take "
                            f"{self.maxp}", Where.here(), "write the others as Python numbers (literals)")
        self.params.append(float(value))
        return Proxy(Node("param", (), dt.f32, "scalar", len(self.params) - 1))


def _here():
    return None if _stack() else Where.here()


# ------------------------------------------------------------------------------ the dtype rule
_BOOL_FIX = "ex.where(condition, a, b) selects by a comparison; ex.where(condition, 1.0, 0.0) is its value"


def _bool_error(what):
    return EmitError("E-EXPR-BOOL", f"{what} of a comparison's result: a comparison is a condition of "
                     "ex.where and nothing else", Where.here(), _BOOL_FIX)


def _widen(n, what):
    """The node ``n`` as it enters arithmetic (rule 1): itself if FP32, else the widening cast node --
    the very node ``f32(x)`` makes."""
    d = n.dtype
    if d == dt.f32:
        return n
    if d == dt.bool:
        raise _bool_error(what)
    if not d.is_float:
        raise EmitError("E-EXPR-DTYPE", f"{what} on a {d} value: the tree's arithmetic is on floats",
                        Where.here(), "pass the value as a float tensor (bf16, f16 or f32)")
    return Node("cast", (n,), dt.f32, n.kind, dt.f32.cutlass, _here())


def _operand(v, what):
    if isinstance(v, Proxy):
        return _widen(v.node, what)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise EmitError("E-EXPR-TYPE", f"{type(v).__name__} {v!r} in an expression", Where.here(),
                        "use a Python number or a traced value")
    return Node("lit", (), dt.f32, "scalar", _round_f32(float(v)), _here())


def _no_blocks(nodes, what):
    """Blocks (ex.blocks) are reduced, and a block reduction is stored as it is (L2 step 1): no arithmetic on either."""
    for n in nodes:
        if n.kind == "picked":
            raise EmitError("E-EXPR-PICK", f"{what} of ex.pick(...): a pick is stored as it is", Where.here(),
                            "store ex.pick(x, index) directly; compute x first")
        if n.kind in ("blocked", "block", "col_blocked", "col_block"):
            raise EmitError("E-EXPR-BLOCK", f"{what} of {'ex.blocks(...)' if n.kind in ('blocked', 'col_blocked') else 'a block reduction'}: "
                            "a block reduction is stored as it is", Where.here(),
                            "store ex.sum(ex.blocks(x, n), axis=-1) or ex.sum(ex.col_blocks(x, m), axis=0) directly; compute x first")


def _kind(*nodes):
    _no_blocks(nodes, "arithmetic")
    ks = {n.kind for n in nodes}
    if "pair" in ks:
        if "full" in ks:
            raise EmitError("E-EXPR-PAIR", "arithmetic of a value on the pair grid (ex.pairs) with a full-size value: a column "
                            "pair is one element of the pair grid", Where.here(),
                            "take ex.pairs(x) of the full-size value too, or ex.interleave(u, v) first")
        return "pair"
    return "full" if "full" in ks else "row" if "row" in ks else "scalar"


_SWAP = {"gt": "lt", "ge": "le"}


def _binary(op, x, y):
    if not isinstance(x, Proxy) and not isinstance(y, Proxy):
        raise EmitError("E-EXPR-CONST", f"{op} of Python numbers only", Where.here(), "compute it in Python")
    if op in _SWAP:                                  # a > b is b < a: one node, whichever operand's method Python calls
        op, x, y = _SWAP[op], y, x
    if op in ("eq", "ne") and isinstance(x, Proxy) and isinstance(y, Proxy) and x.dtype in (dt.i32, dt.i64) and y.dtype in (dt.i32, dt.i64) \
            and "colidx" in (x.node.op, y.node.op):
        a, b = x.node, y.node                        # W2: two integers compare as integers (a column index with a row's target)
        if canonical(b) < canonical(a):
            a, b = b, a
        return Proxy(Node(op, (a, b), dt.bool, _kind(a, b), None, _here()))
    if op in ("add", "sub", "mul", "min", "max") + COMPARE:
        p_int = (x if (isinstance(x, Proxy) and x.dtype in (dt.i32, dt.u32)) else
                 y if (isinstance(y, Proxy) and y.dtype in (dt.i32, dt.u32)) else None)
        if p_int is not None:
            other = y if p_int is x else x
            if isinstance(other, Proxy) and other.dtype == p_int.dtype:
                a, b = x.node, y.node
            elif isinstance(other, int) and not isinstance(other, bool):
                lit = Node("lit", (), p_int.dtype, "scalar", int(other), _here())
                a, b = (x.node, lit) if p_int is x else (lit, y.node)
            else:
                a = b = None
            if a is not None:
                if op in ("eq", "ne") and canonical(b) < canonical(a):
                    a, b = b, a
                return Proxy(Node(op, (a, b), dt.bool if op in COMPARE else p_int.dtype, _kind(a, b), None, _here()))
    a, b = _operand(x, op), _operand(y, op)
    if op in ("eq", "ne") and canonical(b) < canonical(a):
        a, b = b, a                                  # a == b is b == a: the operands in canonical order
    return Proxy(Node(op, (a, b), dt.bool if op in COMPARE else dt.f32, _kind(a, b), None, _here()))


def _unary(op, x):
    if not isinstance(x, Proxy):
        raise EmitError("E-EXPR-CONST", f"{op} of a Python number", Where.here(),
                        "compute it in Python and write the number")
    _no_blocks((x.node,), op)
    if op in ("neg", "abs") and x.dtype == dt.i32:
        return Proxy(Node(op, (x.node,), dt.i32, x.node.kind, None, _here()))
    a = _widen(x.node, op)
    return Proxy(Node(op, (a,), dt.f32, a.kind, None, _here()))


_NAMES = {**{d.name: d for d in (dt.f32, dt.bf16, dt.f16, dt.e4m3, dt.e5m2, dt.e2m1, dt.i32, dt.u32, dt.i64, dt.e8m0)},
          **{"f32": dt.f32, "bf16": dt.bf16, "f16": dt.f16, "i32": dt.i32, "u32": dt.u32, "i64": dt.i64}}


def _dtype_of(d):
    """A DType, or its name ("bfloat16", "bf16"), or an object with such a ``name`` (a Sleek or torch dtype)."""
    if isinstance(d, DType):
        return d
    name = d if isinstance(d, str) else getattr(d, "name", None) or str(d).replace("torch.", "")
    if name in _NAMES:
        return _NAMES[name]
    raise EmitError("E-EXPR-TYPE", f"dtype {d!r}: the tree's float dtypes are float32, bfloat16, float16 (and "
                    "8-bit floats as inputs)", Where.here(), "dt.f32, dt.bf16 or dt.f16")


def _short(d):
    return {v: k for k, v in vars(dt).items() if isinstance(v, DType)}.get(d, d.name)


class Proxy:
    """A traced value; Python operators build nodes; truth values are refused."""
    __slots__ = ("node",)
    __array_priority__ = 1000            # NumPy scalars defer to the traced value's operators

    def __init__(self, node):
        self.node = node

    @property
    def dtype(self):
        return self.node.dtype

    def __bool__(self):
        raise EmitError("E-EXPR-BOOL", "a traced value has no truth value: a Python if or a conditional "
                        "expression cannot branch on it", Where.here(),
                        "select with ex.where(x > 0.0, a, b), or write the choice as arithmetic, e.g. relu(x) "
                        "from the standard library (0.5 * (x + abs(x)))")

    __add__ = lambda s, o: _binary("add", s, o)       # noqa: E731
    __radd__ = lambda s, o: _binary("add", o, s)      # noqa: E731
    __sub__ = lambda s, o: _binary("sub", s, o)       # noqa: E731
    __rsub__ = lambda s, o: _binary("sub", o, s)      # noqa: E731
    __mul__ = lambda s, o: _binary("mul", s, o)       # noqa: E731
    __rmul__ = lambda s, o: _binary("mul", o, s)      # noqa: E731
    __truediv__ = lambda s, o: _binary("div", s, o)   # noqa: E731
    __rtruediv__ = lambda s, o: _binary("div", o, s)  # noqa: E731
    __lt__ = lambda s, o: _binary("lt", s, o)         # noqa: E731
    __le__ = lambda s, o: _binary("le", s, o)         # noqa: E731
    __gt__ = lambda s, o: _binary("gt", s, o)         # noqa: E731
    __ge__ = lambda s, o: _binary("ge", s, o)         # noqa: E731

    def __eq__(self, o):                              # a traced comparison (as NumPy's); identity is `is`
        return _binary("eq", self, o)

    def __ne__(self, o):
        return _binary("ne", self, o)

    __hash__ = object.__hash__

    def __neg__(self):
        return _unary("neg", self)

    def __matmul__(self, other):
        if hasattr(other, "_chain_matmul"):
            return other._chain_matmul(self)
        raise EmitError("E-FAMILY", "a product of a computed value: the kernel family is one product of two "
                        "inputs, an elementwise epilogue over its accumulator, taps and stores", Where.here(),
                        "split it into two programs (one product each)")

    __rmatmul__ = __matmul__

    def _reduction(self, *a, **k):
        raise EmitError("E-FAMILY", "a reduction that is not a tap: the epilogue is elementwise; the only "
                        "reduction is an abs-max tap", Where.here(), "absmax(value) as an output (a tap)")

    sum = max = min = mean = _reduction

    def __abs__(self):
        return _unary("abs", self)

    def __and__(self, o):
        if not (isinstance(o, Proxy) and self.dtype == dt.bool and o.dtype == dt.bool):
            raise EmitError("E-EXPR-TYPE", "bitwise '&' is only defined on boolean ex expressions", Where.here(),
                            "combine comparisons like (v > 0) & (v < 10)")
        return ex.where(self, ex.where(o, 1.0, 0.0), 0.0) != 0.0

    def __or__(self, o):
        if not (isinstance(o, Proxy) and self.dtype == dt.bool and o.dtype == dt.bool):
            raise EmitError("E-EXPR-TYPE", "bitwise '|' is only defined on boolean ex expressions", Where.here(),
                            "combine comparisons like (v < 0) | (v > 10)")
        return ex.where(self, 1.0, ex.where(o, 1.0, 0.0)) != 0.0

    def __invert__(self):
        if self.dtype != dt.bool:
            raise EmitError("E-EXPR-TYPE", "unary '~' is only defined on boolean ex expressions", Where.here(),
                            "negate a comparison like ~(v == 0)")
        return ex.where(self, 0.0, 1.0) != 0.0

    def __pow__(self, p):
        if p in (1, 2, 3, 4) and not isinstance(p, bool):
            r = self
            for _ in range(int(p) - 1):
                r = r * self
            return r
        raise EmitError("E-EXPR-POW", f"x ** {p!r}: only integer powers 1-4", Where.here(),
                        "multiply it out (x * x * x), or use an integer power 1-4")


def _reduce(op, x, axis, keepdims):
    if not isinstance(x, Proxy):
        raise EmitError("E-EXPR-CONST", f"ex.{op} of a Python number", Where.here(), "compute it in Python")
    if x.node.kind == "blocked":
        if axis != -1 or isinstance(axis, bool):
            raise EmitError("E-EXPR-AXIS", f"ex.{op} of ex.blocks(...) with axis={axis!r}: a block is reduced along "
                            "its columns (-1)", Where.here(), f"ex.{op}(ex.blocks(x, n), axis=-1)")
        if op not in ("sum", "max", "lse"):
            raise EmitError("E-EXPR-BLOCK", f"ex.{op} over blocks: a block's sum, max or logsumexp", Where.here(),
                            f"ex.sum(ex.blocks(x, n), axis=-1), ex.max(...) or ex.logsumexp(...)")
        return Proxy(Node("b" + op, (x.node,), dt.f32, "block", x.node.attr, _here()))
    if x.node.kind == "col_blocked":
        if axis != 0 or isinstance(axis, bool):
            raise EmitError("E-EXPR-AXIS", f"ex.{op} of ex.col_blocks(...) with axis={axis!r}: a column block is reduced "
                            "along its rows (0)", Where.here(), f"ex.sum(ex.col_blocks(x, m), axis=0)")
        if op != "sum":
            raise EmitError("E-EXPR-BLOCK", f"ex.{op} over col_blocks: only sum is built", Where.here(),
                            "ex.sum(ex.col_blocks(x, m), axis=0)")
        return Proxy(Node("bcolsum", (x.node,), dt.f32, "col_block", x.node.attr, _here()))
    _no_blocks((x.node,), f"ex.{op}")
    if x.dtype in (dt.i32, dt.u32) and op in ("sum", "min", "max"):   # CUB 2c: exact integer reductions
        if axis != -1 or isinstance(axis, bool):
            raise EmitError("E-EXPR-AXIS", f"axis={axis!r}: an integer reduction is over the last axis (-1)",
                            Where.here(), f"ex.{op}(x, axis=-1)")
        if x.node.kind != "full":
            raise EmitError("E-EXPR-AXIS", f"ex.{op} over the last axis of a {x.node.kind} value: it is one value per "
                            "row already", Where.here(), f"ex.{op}(x, axis=-1) of a full-size x")
        return Proxy(Node("r" + op, (x.node,), x.dtype, "row", None, _here()))
    n = _widen(x.node, f"ex.{op}")
    if axis is None:
        if keepdims:
            raise EmitError("E-EXPR-AXIS", "keepdims with axis=None: a reduction over everything is one value",
                            Where.here(), f"ex.{op}(x, axis=None)")
        if n.kind == "row":
            raise EmitError("E-EXPR-AXIS", f"ex.{op} over everything of a row value: reductions over everything "
                            "take full-size values", Where.here(), f"ex.{op}(x, axis=None) of a full-size x")
        return Proxy(Node("all_" + op, (n,), dt.f32, "scalar", None, _here()))
    if axis != -1 or isinstance(axis, bool):
        raise EmitError("E-EXPR-AXIS", f"axis={axis!r}: a reduction is over the last axis (-1) or everything "
                        "(None)", Where.here(), f"ex.{op}(x, axis=-1) or ex.{op}(x, axis=None)")
    if n.kind not in ("full", "pair"):
        raise EmitError("E-EXPR-AXIS", f"ex.{op} over the last axis of a {n.kind} value: it is one value per "
                        "row already", Where.here(), f"ex.{op}(x, axis=-1) of a full-size x")
    return Proxy(Node("r" + op, (n,), dt.f32, "row", None, _here()))


class ex:
    """The functions of the tree.  Elementwise: abs, erf, exp, log, sqrt, rsqrt, tanh, min(a, b),
    max(a, b), where(c, a, b), cast, f32, round_to; reductions: sum, mean, max(x, axis=...),
    min(x, axis=...) over the last axis (-1: a row value, which broadcasts along the row where an
    elementwise operation uses it; keepdims changes nothing) or everything (None); param(v): a run-time
    scalar of ``fuse``."""

    @staticmethod
    def erf(x):
        return _unary("erf", x)

    @staticmethod
    def abs(x):
        return _unary("abs", x)

    @staticmethod
    def exp(x):
        return _unary("exp", x)

    @staticmethod
    def log(x):
        return _unary("log", x)

    @staticmethod
    def log1p(x):
        """log(1 + x) in FP32 (``cute.math.log1p``)."""
        return _unary("log1p", x)

    @staticmethod
    def expm1(x):
        """exp(x) - 1 in FP32 (``cute.math.expm1``)."""
        return _unary("expm1", x)

    @staticmethod
    def exp2(x):
        """W2: 2 ** x on the device's fast path (``ex2.approx``: ``cute.math.exp2(x, fastmath=True)``), as user-catalog softmax."""
        return _unary("exp2", x)

    @staticmethod
    def ex2_approx_ftz(x):
        """Fast inline PTX ``ex2.approx.ftz.f32`` base-2 exponential approximation."""
        return _unary("ex2_approx_ftz", x)

    @staticmethod
    def log2(x):
        """W2: log2(x) on the device's fast path (``lg2.approx``: ``cute.math.log2(x, fastmath=True)``)."""
        return _unary("log2", x)

    @staticmethod
    def lg2_approx(x):
        """Fast inline PTX ``lg2.approx.f32`` base-2 logarithm approximation."""
        return _unary("lg2_approx", x)

    @staticmethod
    def column():
        """W2: each element's column index, int32 (a full-size value; compare it with a row's int32 / int64 operand)."""
        return Proxy(Node("colidx", (), dt.i32, "full", None, _here()))

    @staticmethod
    def row_mod_cols():
        """Each row's index modulo the matrix width ``cols`` (int32 row value; e.g. ``ex.column() == ex.row_mod_cols()`` for batched square diagonals)."""
        return Proxy(Node("rowmod", (), dt.i32, "row", None, _here()))

    @staticmethod
    def row_select(even, odd):
        """W3: a row value: ``even`` on the program's even rows, ``odd`` on its odd rows (each a row value or a number).  For a
        view of [M, 2 D] as [2 M, D] whose two halves differ in one factor (COPY's normalised q and k rows)."""
        na, nb = _operand(even, "ex.row_select"), _operand(odd, "ex.row_select")
        if "full" in (na.kind, nb.kind):
            raise EmitError("E-EXPR-TYPE", "ex.row_select of a full-size value: its two choices are row values or numbers", Where.here(),
                            "ex.row_select(gain, 1.0)")
        return Proxy(Node("rowsel", (na, nb), dt.f32, "row", None, _here()))

    @staticmethod
    def at(x, index):
        """W2: per row, the input ``x`` at the column ``index`` names (an int32 / int64 row operand), FP32: a row value.  It is
        read from memory before the row's first reduction, so a program writing over ``x`` (in place) still reads the original."""
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0 and isinstance(x, Proxy) and x.node.op == "in":
            rdt = x.dtype if x.dtype in (dt.i32, dt.i64) else dt.f32
            return Proxy(Node("rat", (x.node,), rdt, "row", index, _here()))       # a fixed column of a small per-row input (a statistics row)
        if not isinstance(x, Proxy) or x.node.op != "in" or not isinstance(index, Proxy) or index.node.op != "row" \
                or index.dtype not in (dt.i32, dt.i64):
            raise EmitError("E-EXPR-AT", "ex.at(x, index): x a full-size input as it is, index an int32 / int64 row operand",
                            Where.here(), "ex.at(z, target) with target: I64[M]")
        return Proxy(Node("rat", (x.node, index.node), dt.f32, "row", None, _here()))

    @staticmethod
    def sqrt(x):
        return _unary("sqrt", x)

    @staticmethod
    def rsqrt(x):
        return _unary("rsqrt", x)

    @staticmethod
    def tanh(x):
        return _unary("tanh", x)

    @staticmethod
    def tanh_approx(x):
        """Fast inline PTX ``tanh.approx.f32`` hyperbolic tangent approximation."""
        return _unary("tanh_approx", x)

    @staticmethod
    def min(a, b=None, *, axis=-1, keepdims=False):
        """min(a, b): elementwise (IEEE minimumNumber: a NaN operand loses; -0 < +0); min(x, axis=-1 | None):
        a reduction."""
        return _reduce("min", a, axis, keepdims) if b is None else _binary("min", a, b)

    @staticmethod
    def max(a, b=None, *, axis=-1, keepdims=False):
        """max(a, b): elementwise (IEEE maximumNumber: a NaN operand loses; -0 < +0); max(x, axis=-1 | None):
        a reduction."""
        return _reduce("max", a, axis, keepdims) if b is None else _binary("max", a, b)

    @staticmethod
    def sum(x, axis=-1, keepdims=False):
        return _reduce("sum", x, axis, keepdims)

    @staticmethod
    def mean(x, axis=-1, keepdims=False):
        return _reduce("mean", x, axis, keepdims)

    @staticmethod
    def logsumexp(x, axis=-1):
        """L2: ``ex.logsumexp(ex.blocks(x, n), axis=-1)``, one log(sum(exp(x))) per (row, block), stored (a GEMM epilogue's
        output). The fold is reference OnlineLSEReduce: a running (max, sum) with the device's fast exp and log, so exact mode
        cannot model it. Over a whole row: not built."""
        if not isinstance(x, Proxy) or x.node.kind != "blocked":
            raise EmitError("E-EXPR-BLOCK", "ex.logsumexp of a value that is not ex.blocks(...): only a block's logsumexp "
                            "is built (a GEMM epilogue's output)", Where.here(), "ex.logsumexp(ex.blocks(x, n), axis=-1)")
        return _reduce("lse", x, axis, False)

    @staticmethod
    def block_rstd(x, eps=1e-6):
        """L2 step 3b: ``ex.block_rstd(ex.blocks(x, n), eps=1e-6)``, one rsqrt(sum(x)/n + eps) per (row, block of n columns)
        . Usable both as a block-reduction output and broadcast back across each
        block inside the same GEMM epilogue via ``ex.spread(r)``."""
        if not isinstance(x, Proxy) or x.node.kind != "blocked":
            raise EmitError("E-EXPR-BLOCK", "ex.block_rstd of a value that is not ex.blocks(...)",
                            Where.here(), "ex.block_rstd(ex.blocks(z * z, 64), eps=1e-6)")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise EmitError("E-EXPR-BLOCK", f"ex.block_rstd eps={eps!r}: expected a finite positive float",
                            Where.here(), "ex.block_rstd(ex.blocks(z * z, 64), eps=1e-6)")
        return Proxy(Node("brstd", (x.node,), dt.f32, "block", (x.node.attr, float(eps)), _here()))

    @staticmethod
    def spread(b):
        """L2 step 3b: spread a per-(row, block) reduction ``b`` (``ex.block_rstd(ex.blocks(x, n), eps=...)``) back across
        every column of its block inside the same GEMM epilogue (producing a full-size FP32 value)."""
        if not isinstance(b, Proxy) or b.node.kind != "block" or b.node.op != "brstd":
            raise EmitError("E-EXPR-BLOCK", "ex.spread expects a block reduction from ex.block_rstd(...)",
                            Where.here(), "ex.spread(ex.block_rstd(ex.blocks(z * z, 64), eps=1e-6))")
        return Proxy(Node("spread", (b.node,), dt.f32, "full", b.node.attr, _here()))

    @staticmethod
    def pick(x, index):
        """L2: per row, ``x`` at the column ``index`` names (``index``: an int32 / int64 vector over the product's rows,
        read as Int32), FP32 [M], stored as it is (a GEMM epilogue's output): reference ColVecSelect. A row whose index is
        outside [0, N), or whose value there is -inf, is not written (the caller pre-fills the output when that matters)."""
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype != dt.f32:
            raise EmitError("E-EXPR-PICK", "ex.pick of a value that is not a full-size FP32 value of the product",
                            Where.here(), "ex.pick(f32(round_to(acc, dt.bf16)), target)")
        _no_blocks((x.node,), "ex.pick")
        if not isinstance(index, Proxy) or index.node.op != "row" or index.dtype not in (dt.i32, dt.i64):
            raise EmitError("E-EXPR-PICK", "ex.pick's index is not an int32 / int64 vector over the product's rows",
                            Where.here(), "declare it target: I64[M] and pass it as it is")
        return Proxy(Node("pick", (x.node, index.node), dt.f32, "picked", None, _here()))

    @staticmethod
    def scan(x, op="add", init=None, *, inclusive=True):
        """CUB pilot step 3: prefix scan along the row (last axis) for ``f32``, ``i32``, ``u32`` with ``op`` in
        ``("add", "min", "max")``, ``inclusive`` True (inclusive) or False (exclusive), and optional scalar ``init``."""
        if op not in ("add", "min", "max"):
            raise EmitError("E-EXPR-TYPE", f"ex.scan op={op!r}: expected 'add', 'min' or 'max'",
                            Where.here(), 'ex.scan(x, "add", init, inclusive=True)')
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype not in (dt.f32, dt.i32, dt.u32):
            raise EmitError("E-EXPR-DTYPE", "ex.scan takes a full-size f32, i32 or u32 input",
                            Where.here(), 'ex.scan(x, "add", init, inclusive=True)')
        _no_blocks((x.node,), "ex.scan")
        if init is None:
            args = (x.node,)
        else:
            if isinstance(init, Proxy):
                if init.node.kind != "scalar" or init.dtype != x.dtype:
                    raise EmitError("E-EXPR-DTYPE", f"ex.scan init must be a {x.dtype} scalar; got {init.dtype} {init.node.kind}",
                                    Where.here(), f"declare init as {x.dtype.name.upper()}.scalar")
                in_node = init.node
            elif isinstance(init, (int, float)) and not isinstance(init, bool):
                in_node = Node("lit", (), x.dtype, "scalar", _round_f32(float(init)) if x.dtype == dt.f32 else int(init), _here())
            else:
                raise EmitError("E-EXPR-TYPE", f"ex.scan init={init!r}: not a scalar", Where.here(), "pass a scalar parameter or literal")
            args = (x.node, in_node)
        return Proxy(Node("scan", args, x.dtype, "full", (op, bool(inclusive)), _here()))

    @staticmethod
    def select(x, pred=None, arg=None, *, flags=None, mode="select"):
        """CUB pilot step 4: single-pass decoupled look-back stream compaction / two-way partition / unique
        (``DeviceSelect::{If,Flagged,Unique}`` and ``DevicePartition::{If,Flagged}``) for ``f32``, ``i32``, ``u32``."""
        if mode not in ("select", "partition", "unique"):
            raise EmitError("E-EXPR-TYPE", f"ex.select mode={mode!r}: expected 'select', 'partition' or 'unique'",
                            Where.here(), 'ex.select(x, "gt", arg, mode="select")')
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype not in (dt.f32, dt.i32, dt.u32):
            raise EmitError("E-EXPR-DTYPE", "ex.select takes a full-size f32, i32 or u32 input",
                            Where.here(), 'ex.select(x, "gt", arg)')
        _no_blocks((x.node,), "ex.select")
        if mode == "unique":
            if pred is not None or arg is not None or flags is not None:
                raise EmitError("E-EXPR-TYPE", "ex.select(mode='unique') takes no pred, arg or flags",
                                Where.here(), 'ex.select(x, mode="unique")')
            return Proxy(Node("select", (x.node,), x.dtype, "full", ("unique", "unique"), _here()))
        if flags is not None:
            if pred is not None or arg is not None:
                raise EmitError("E-EXPR-TYPE", "ex.select with flags takes no pred or arg",
                                Where.here(), "ex.select(x, flags=f)")
            if not isinstance(flags, Proxy) or flags.node.kind != "full" or flags.dtype != dt.u8:
                raise EmitError("E-EXPR-DTYPE", "ex.select flags must be a full-size U8 input",
                                Where.here(), "declare flags: U8[R, C]")
            _no_blocks((flags.node,), "ex.select")
            return Proxy(Node("select", (x.node, flags.node), x.dtype, "full", (mode, "flagged"), _here()))
        if isinstance(pred, Proxy):
            if pred.dtype != dt.bool:
                raise EmitError("E-EXPR-TYPE", f"ex.select predicate Proxy must be bool; got {pred.dtype}",
                                Where.here(), "pass a boolean ex expression like (x > 0) & (x < 10)")
            _no_blocks((pred.node,), "ex.select")
            return Proxy(Node("select", (x.node, pred.node), x.dtype, "full", (mode, "expr"), _here()))
        if pred not in ("gt", "ge", "lt", "le", "ne"):
            raise EmitError("E-EXPR-TYPE", f"ex.select pred={pred!r}: expected 'gt', 'ge', 'lt', 'le' or 'ne'",
                            Where.here(), 'ex.select(x, "gt", arg)')
        if isinstance(arg, Proxy):
            if arg.node.kind != "scalar" or arg.dtype != x.dtype:
                raise EmitError("E-EXPR-DTYPE", f"ex.select arg must be a {x.dtype} scalar; got {arg.dtype} {arg.node.kind}",
                                Where.here(), f"declare arg as {x.dtype.name.upper()}.scalar")
            an = arg.node
        elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
            an = Node("lit", (), x.dtype, "scalar", _round_f32(float(arg)) if x.dtype == dt.f32 else int(arg), _here())
        else:
            raise EmitError("E-EXPR-TYPE", f"ex.select arg={arg!r}: not a scalar", Where.here(), "pass a scalar parameter or literal")
        return Proxy(Node("select", (x.node, an), x.dtype, "full", (mode, pred), _here()))

    @staticmethod
    def select_count(s):
        """CUB pilot step 4: the int32 count of selected elements of an ``ex.select`` stream (stored to ``I32[R]``)."""
        if not isinstance(s, Proxy) or s.node.op != "select":
            raise EmitError("E-EXPR-TYPE", "ex.select_count takes an ex.select(...) value",
                            Where.here(), "s = ex.select(...); ex.select_count(s)")
        return Proxy(Node("select_count", (s.node,), dt.i32, "row", None, _here()))

    @staticmethod
    def batched_dual_quantize(x, *, dtype=None):
        """user-catalog W3 (BatchedDualQuantize): multi-region flat-arena dual-orientation MX8 (E4M3 or E5M2) producer returning ``(qr, qc)``."""
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype != dt.bf16:
            raise EmitError("E-EXPR-DTYPE", "ex.batched_dual_quantize takes a flat BF16[R, C] arena input",
                            Where.here(), "declare x as BF16[R, C]")
        out_dt = dt.e4m3 if dtype is None else dtype
        if out_dt not in (dt.e4m3, dt.e5m2):
            raise EmitError("E-EXPR-DTYPE", f"ex.batched_dual_quantize dtype={out_dt} must be dt.e4m3 or dt.e5m2",
                            Where.here(), "pass dtype=dt.e4m3 or dtype=dt.e5m2")
        attr = "e5m2" if out_dt == dt.e5m2 else None
        p = Node("batched_dual_quantize", (x.node,), out_dt, "full", attr, _here())
        return Proxy(p), Proxy(Node("out_slot", (p,), out_dt, "full", "qc", _here()))

    @staticmethod
    def batched_transpose(x, rows, cols, norm=None):
        """Batched 2-D transpose ``(B, R*C) -> (B, C*R)`` via bank-conflict-free 32x32+1 smem tile with optional per-batch FP32 divisor ``norm[B]``."""
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype not in (dt.bf16, dt.f16, dt.f32):
            raise EmitError("E-EXPR-DTYPE", "ex.batched_transpose takes a BF16/F16/F32[B, N] input",
                            Where.here(), "declare x as BF16/F16/F32[B, N]")
        for nm, s in (("rows", rows), ("cols", cols)):
            if not isinstance(s, Proxy) or s.node.kind != "scalar" or s.dtype != dt.i32:
                raise EmitError("E-EXPR-DTYPE", f"ex.batched_transpose {nm} must be an I32.scalar",
                                Where.here(), f"declare {nm} as I32.scalar")
        args = [x.node, rows.node, cols.node]
        if norm is not None:
            if not isinstance(norm, Proxy) or norm.node.kind != "row" or norm.dtype != dt.f32:
                raise EmitError("E-EXPR-DTYPE", "ex.batched_transpose norm must be an F32[B] row vector",
                                Where.here(), "declare norm as F32[B]")
            args.append(norm.node)
        return Proxy(Node("batched_transpose", tuple(args), dt.f32, "full", None, _here()))

    @staticmethod
    def health_scan(block_meta):
        """Deterministic multi-region integer health scan returning ``partials[B, 4]`` (bad, neg, first_bad, first_neg)."""
        if not isinstance(block_meta, Proxy) or block_meta.node.kind != "full" or block_meta.dtype != dt.i32:
            raise EmitError("E-EXPR-DTYPE", "ex.health_scan takes an I32[B, 2] block_meta input",
                            Where.here(), "declare block_meta as I32[B, K2]")
        return Proxy(Node("health_scan", (block_meta.node,), dt.i32, "full", None, _here()))

    @staticmethod
    def health_merge(block_ranges):
        """Deterministic per-region health partial merge returning ``output[R, 4]`` (sum, sum, min, min)."""
        if not isinstance(block_ranges, Proxy) or block_ranges.node.kind != "full" or block_ranges.dtype != dt.i32:
            raise EmitError("E-EXPR-DTYPE", "ex.health_merge takes an I32[R, 2] block_ranges input",
                            Where.here(), "declare block_ranges as I32[R, K2]")
        return Proxy(Node("health_merge", (block_ranges.node,), dt.i32, "full", None, _here()))

    @staticmethod
    def muon_arena(driver, op):
        """Descriptor-indexed batched Muon-H arena primitive (`op` selects the batched kernel mode)."""
        if not isinstance(driver, Proxy) or driver.node.kind != "full":
            raise EmitError("E-EXPR-DTYPE", "ex.muon_arena takes a 2-D driver tensor",
                            Where.here(), "declare driver as a 2-D tensor")
        return Proxy(Node("muon_arena", (driver.node,), dt.f32, "full", str(op), _here()))

    @staticmethod
    def windowed_pointer(driver, op):
        """Windowed causal segmented pointer primitive (`op` in forward/query/key/merge)."""
        if not isinstance(driver, Proxy) or driver.node.kind != "full":
            raise EmitError("E-EXPR-DTYPE", "ex.windowed_pointer takes a 2-D driver tensor",
                            Where.here(), "declare driver as a 2-D tensor")
        return Proxy(Node("windowed_pointer", (driver.node,), dt.f32, "full", str(op), _here()))

    @staticmethod
    def anvil_bank(driver, op):
        """Descriptor-indexed batched ANVIL-II bank primitive (`op` selects the bank kernel)."""
        if not isinstance(driver, Proxy) or driver.node.kind != "full":
            raise EmitError("E-EXPR-DTYPE", "ex.anvil_bank takes a 2-D driver tensor",
                            Where.here(), "declare driver as a 2-D tensor")
        return Proxy(Node("anvil_bank", (driver.node,), dt.f32, "full", str(op), _here()))

    @staticmethod
    def dion_bank(driver, op):
        """Descriptor-indexed batched Dion3 bank primitive (`op` selects the bank kernel)."""
        if not isinstance(driver, Proxy) or driver.node.kind != "full":
            raise EmitError("E-EXPR-DTYPE", "ex.dion_bank takes a 2-D driver tensor",
                            Where.here(), "declare driver as a 2-D tensor")
        return Proxy(Node("dion_bank", (driver.node,), dt.f32, "full", str(op), _here()))

    _RETIRED_PREFILL_ATTENTION_OPS = frozenset({
        "prefill_gqa",
        "prefill_tc_gqa_d64",
        "prefill_tc_gqa_d128",
        "prefill_tc_gqa_b128_d64",
        "prefill_tc_gqa_b128_d128",
    })

    @staticmethod
    def causal_mask(scores, q_offset=0, window=None):
        """Causal (and optional sliding-window) attention predicate over ``scores = q @ k.T``.

        Element ``(qi, kj)`` is True iff ``kj <= qi + q_offset`` (and, when ``window`` is given
        and ``window > 0``, ``kj >= qi + q_offset - window + 1``). Returns a boolean ``Proxy``
        for use in ``ex.where(mask, scores * scale, -math.inf)``.
        """
        if not isinstance(scores, Proxy) or scores.node.kind != "full":
            raise EmitError("E-EXPR-TYPE", "ex.causal_mask takes a full-size score tensor (q @ k.T)",
                            Where.here(), "ex.causal_mask(q @ k.T, q_offset[, window])")

        def _i32_arg(v, nm):
            if isinstance(v, Proxy):
                if v.node.kind != "scalar" or v.dtype != dt.i32:
                    raise EmitError("E-EXPR-DTYPE", f"ex.causal_mask {nm} must be an I32.scalar; got {v.dtype} {v.node.kind}",
                                    Where.here(), f"declare {nm}: I32.scalar or pass an int")
                return v.node
            if isinstance(v, int) and not isinstance(v, bool):
                return Node("lit", (), dt.i32, "scalar", int(v), _here())
            raise EmitError("E-EXPR-TYPE", f"ex.causal_mask {nm}={v!r}: expected I32.scalar or int",
                            Where.here(), f"declare {nm}: I32.scalar or pass an int")

        qo_n = _i32_arg(q_offset, "q_offset")
        if window is not None:
            win_n = _i32_arg(window, "window")
            return Proxy(Node("causal_mask", (scores.node, qo_n, win_n), dt.bool, "full", True, _here()))
        return Proxy(Node("causal_mask", (scores.node, qo_n), dt.bool, "full", False, _here()))

    @staticmethod
    def row_softmax(scores, *, order=None, return_lse=False):
        """Row-wise softmax over the last axis of ``scores`` (data-flow attention primitive).

        ``order`` is an optional ``SoftmaxOrder`` hashed into ``program.core`` and printed by
        ``explain()``; when ``return_lse=True``, returns ``(p, lse)`` where ``lse`` is the
        per-row float32 log-sum-exp.
        """
        from .softmax_order import SoftmaxOrder
        if not isinstance(scores, Proxy) or scores.node.kind != "full":
            raise EmitError("E-EXPR-TYPE", "ex.row_softmax takes a full-size float score tensor",
                            Where.here(), "ex.row_softmax(sm, order=SoftmaxOrder(...), return_lse=True)")
        sn = _widen(scores.node, "ex.row_softmax")
        if order is not None and not isinstance(order, SoftmaxOrder):
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"ex.row_softmax order must be a SoftmaxOrder, got {type(order).__name__}",
                Where.here(),
                "pass a SoftmaxOrder(...) instance from sleek.dsl._core.softmax_order",
            )
        p_node = Node("row_softmax", (sn,), dt.f32, "full", order, _here())
        if return_lse:
            lse_node = Node("row_softmax_lse", (p_node,), dt.f32, "row", order, _here())
            return Proxy(p_node), Proxy(lse_node)
        return Proxy(p_node)

    @staticmethod
    def split_halves(x):
        """Split the last axis of a full-size value into equal first and second halves ``(x[..., :N], x[..., N:])``."""
        if not isinstance(x, Proxy) or x.node.kind != "full":
            raise EmitError("E-EXPR-TYPE", "ex.split_halves takes a full-size tensor expression",
                            Where.here(), "g, u = ex.split_halves(gu)")
        w = _here()
        xn = _widen(x.node, "ex.split_halves")
        return Proxy(Node("half_lo", (xn,), dt.f32, "full", None, w)), Proxy(Node("half_hi", (xn,), dt.f32, "full", None, w))

    @staticmethod
    def attention(driver, op, *, softmax_order=None):
        """Retired driver-tensor attention spelling."""
        op_s = str(op)
        raise EmitError(
            "E-FAMILY",
            f"ex.attention(x, {op_s!r}) is retired: write causal GQA prefill as data flow "
            "or use typed ex.decode_gqa_split / ex.decode_gqa_merge / ex.lowp_attention with real tensors",
            Where.here(),
            "use data-flow prefill or ex.decode_gqa_split / ex.decode_gqa_merge / ex.lowp_attention",
        )

    @staticmethod
    def model_op(driver, op):
        """Retired driver-tensor model_op spelling."""
        op_s = str(op)
        raise EmitError(
            "E-FAMILY",
            f"ex.model_op(x, {op_s!r}) is retired: write model primitives as data flow "
            "or use typed ex.rope_kv_write / ex.argmax_step with real tensors",
            Where.here(),
            "use data-flow @kernel expressions or ex.rope_kv_write / ex.argmax_step",
        )

    @staticmethod
    def decode_gqa_split(q, k_cache, v_cache, pos_dev, h_q, h_kv, head_dim, n_splits, scale, *, part_o, part_ml):
        """Typed opaque split-KV GQA decode attention (reads live GPU ``pos_dev[0]`` into split workspace)."""
        return OpaqueCall(
            kind="attention",
            op_name="decode_gqa_split",
            role="decode_split",
            attrs={"causal": True, "is_lowp": False, "is_tensor_core": False},
            inputs=(q, k_cache, v_cache, pos_dev, h_q, h_kv, head_dim, n_splits, scale),
            out_specs=(("part_o", part_o), ("part_ml", part_ml)),
            where=_here(),
        )

    @staticmethod
    def decode_gqa_merge(part_o, part_ml, h_q, head_dim, n_splits, *, o):
        """Typed opaque split-KV GQA decode merge (reduces split workspace into final BF16 output)."""
        return OpaqueCall(
            kind="attention",
            op_name="decode_gqa_merge",
            role="decode_merge",
            attrs={"causal": False, "is_lowp": False, "is_tensor_core": False},
            inputs=(part_o, part_ml, h_q, head_dim, n_splits),
            out_specs=(("o", o),),
            where=_here(),
        )

    @staticmethod
    def lowp_attention(mode: str, *, op_name: str, spec: dict, inputs: tuple, out_specs: tuple):
        """Typed opaque D=64 low-precision training/eval FlashAttention (forward, dq_saved, dkdv)."""
        role_map = {"forward": "lowp_fwd", "dq_saved": "lowp_dq", "dkdv": "lowp_dkdv"}
        if mode not in role_map:
            raise EmitError("E-FAMILY", f"unknown lowp_attention mode {mode!r}", Where.here(),
                            "one of 'forward', 'dq_saved', 'dkdv'")
        return OpaqueCall(
            kind="attention",
            op_name=op_name,
            role=role_map[mode],
            attrs={"causal": True, "is_lowp": True, "is_tensor_core": False, "lowp_spec": dict(spec)},
            inputs=tuple(inputs),
            out_specs=tuple(out_specs),
            where=_here(),
        )

    @staticmethod
    def rope_kv_write(q_in, k_in, v_in, cos_sin, pos_dev, t_len, h_q, h_kv, head_dim, interleaved, *, q_out, k_cache, v_cache):
        """Typed opaque RoPE + dynamic ``pos_dev[0]`` KV-cache scatter."""
        return OpaqueCall(
            kind="model_op",
            op_name="rope_kv_write",
            role="rope_kv_write",
            attrs={},
            inputs=(q_in, k_in, v_in, cos_sin, pos_dev, t_len, h_q, h_kv, head_dim, interleaved),
            out_specs=(("q_out", q_out), ("k_cache", k_cache), ("v_cache", v_cache)),
            where=_here(),
        )

    @staticmethod
    def argmax_step(logits, vocab_size, max_out, *, cur_tok, pos_dev, out_tokens):
        """Typed opaque greedy argmax + stateful ``pos_dev[0]`` increment and ``out_tokens[pos]`` scatter."""
        return OpaqueCall(
            kind="model_op",
            op_name="argmax_step",
            role="argmax_step",
            attrs={},
            inputs=(logits, vocab_size, max_out),
            out_specs=(("cur_tok", cur_tok), ("pos_dev", pos_dev), ("out_tokens", out_tokens)),
            where=_here(),
        )

    @staticmethod
    def histogram_even(x, lower, upper):
        """CUB pilot step 6a (DeviceHistogram::HistogramEven): returns ``int32[B]`` bin counts for ``u8``/``u16``/``i32``/``f32`` samples."""
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype not in (dt.u8, dt.u16, dt.i32, dt.f32):
            raise EmitError("E-EXPR-DTYPE", "ex.histogram_even takes a full-size u8/u16/i32/f32 sample input",
                            Where.here(), "declare x as U8/U16/I32/F32[R, C]")
        lt = dt.f32 if x.dtype == dt.f32 else dt.i32
        def _lv(v, name):
            if isinstance(v, Proxy):
                if v.node.kind != "scalar" or v.dtype != lt:
                    raise EmitError("E-EXPR-DTYPE", f"ex.histogram_even {name} must be a {lt} scalar; got {v.dtype} {v.node.kind}",
                                    Where.here(), f"declare {name} as {'F32' if lt == dt.f32 else 'I32'}.scalar")
                return v.node
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return Node("lit", (), lt, "scalar", _round_f32(float(v)) if lt == dt.f32 else int(v), _here())
            raise EmitError("E-EXPR-TYPE", f"ex.histogram_even {name}={v!r}: not a scalar", Where.here(), "pass a scalar parameter or literal")
        return Proxy(Node("histogram", (x.node, _lv(lower, "lower"), _lv(upper, "upper")), dt.i32, "full", None, _here()))

    @staticmethod
    def rle(keys):
        """CUB pilot step 5 (DeviceRunLengthEncode::Encode): returns ``(unique, lengths, num)``."""
        if not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.f32, dt.i32, dt.u32):
            raise EmitError("E-EXPR-DTYPE", "ex.rle takes a 4-byte full-size f32/i32/u32 key input",
                            Where.here(), "declare keys as F32[R, C], I32[R, C] or U32[R, C]")
        p = Node("rle", (keys.node,), keys.dtype, "full", None, _here())
        return (Proxy(p),
                Proxy(Node("out_slot", (p,), dt.i32, "full", "lengths", _here())),
                Proxy(Node("out_slot", (p,), dt.i32, "row", "num", _here())))

    @staticmethod
    def non_trivial_runs(keys):
        """CUB pilot step 5 (DeviceRunLengthEncode::NonTrivialRuns): returns ``(offsets, lengths, num)``."""
        if not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.f32, dt.i32, dt.u32):
            raise EmitError("E-EXPR-DTYPE", "ex.non_trivial_runs takes a 4-byte full-size f32/i32/u32 key input",
                            Where.here(), "declare keys as F32[R, C], I32[R, C] or U32[R, C]")
        p = Node("ntr", (keys.node,), dt.i32, "full", None, _here())
        return (Proxy(p),
                Proxy(Node("out_slot", (p,), dt.i32, "full", "lengths", _here())),
                Proxy(Node("out_slot", (p,), dt.i32, "row", "num", _here())))

    @staticmethod
    def reduce_by_key(keys, vals, op="add"):
        """CUB pilot step 5 (DeviceReduce::ReduceByKey): returns ``(unique, aggs, num)``."""
        if op not in ("add", "min", "max"):
            raise EmitError("E-EXPR-TYPE", f"ex.reduce_by_key op={op!r}: expected 'add', 'min' or 'max'",
                            Where.here(), "op='add', 'min' or 'max'")
        if (not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.f32, dt.i32, dt.u32)
                or not isinstance(vals, Proxy) or vals.node.kind != "full" or vals.dtype not in (dt.f32, dt.i32, dt.u32)):
            raise EmitError("E-EXPR-DTYPE", "ex.reduce_by_key takes 4-byte full-size f32/i32/u32 keys and values",
                            Where.here(), "declare keys and vals as F32/I32/U32[R, C]")
        p = Node("rbk", (keys.node, vals.node), keys.dtype, "full", op, _here())
        return (Proxy(p),
                Proxy(Node("out_slot", (p,), vals.dtype, "full", "aggs", _here())),
                Proxy(Node("out_slot", (p,), dt.i32, "row", "num", _here())))

    @staticmethod
    def scan_by_key(keys, vals, op="add", init=None, *, inclusive=True):
        """CUB pilot step 5 (DeviceScan::{Inclusive,Exclusive}ScanByKey): returns scanned ``out``."""
        if op not in ("add", "min", "max"):
            raise EmitError("E-EXPR-TYPE", f"ex.scan_by_key op={op!r}: expected 'add', 'min' or 'max'",
                            Where.here(), "op='add', 'min' or 'max'")
        if (not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.f32, dt.i32, dt.u32)
                or not isinstance(vals, Proxy) or vals.node.kind != "full" or vals.dtype not in (dt.f32, dt.i32, dt.u32)):
            raise EmitError("E-EXPR-DTYPE", "ex.scan_by_key takes 4-byte full-size f32/i32/u32 keys and values",
                            Where.here(), "declare keys and vals as F32/I32/U32[R, C]")
        args = [keys.node, vals.node]
        if init is not None:
            if isinstance(init, Proxy):
                if init.node.kind != "scalar" or init.dtype != vals.dtype:
                    raise EmitError("E-EXPR-DTYPE", f"ex.scan_by_key init must be a {vals.dtype} scalar",
                                    Where.here(), "match init dtype to vals")
                args.append(init.node)
            elif isinstance(init, (int, float)) and not isinstance(init, bool):
                args.append(Node("lit", (), vals.dtype, "scalar", float(init) if vals.dtype == dt.f32 else int(init), _here()))
            else:
                raise EmitError("E-EXPR-TYPE", f"ex.scan_by_key init={init!r}: not a scalar", Where.here(), "pass a scalar")
        return Proxy(Node("sbk", tuple(args), vals.dtype, "full", (op, bool(inclusive)), _here()))

    @staticmethod
    def unique_by_key(keys, vals):
        """CUB pilot step 5 (DeviceSelect::UniqueByKey): returns ``(keys_out, vals_out, num)``."""
        if (not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.f32, dt.i32, dt.u32)
                or not isinstance(vals, Proxy) or vals.node.kind != "full" or vals.dtype not in (dt.f32, dt.i32, dt.u32)):
            raise EmitError("E-EXPR-DTYPE", "ex.unique_by_key takes 4-byte full-size f32/i32/u32 keys and values",
                            Where.here(), "declare keys and vals as F32/I32/U32[R, C]")
        p = Node("ubk", (keys.node, vals.node), keys.dtype, "full", None, _here())
        return (Proxy(p),
                Proxy(Node("out_slot", (p,), vals.dtype, "full", "vals", _here())),
                Proxy(Node("out_slot", (p,), dt.i32, "row", "num", _here())))

    @staticmethod
    def partition_three_way(x, pred1, arg1, pred2, arg2):
        """CUB pilot step 5 (DevicePartition::If 3-way): returns ``(first, second, unselected, counts)``."""
        if pred1 not in ("gt", "ge", "lt", "le", "ne") or pred2 not in ("gt", "ge", "lt", "le", "ne"):
            raise EmitError("E-EXPR-TYPE", f"ex.partition_three_way predicates=({pred1!r}, {pred2!r})",
                            Where.here(), "predicates in ('gt', 'ge', 'lt', 'le', 'ne')")
        if not isinstance(x, Proxy) or x.node.kind != "full" or x.dtype not in (dt.f32, dt.i32, dt.u32):
            raise EmitError("E-EXPR-DTYPE", "ex.partition_three_way takes a 4-byte full-size f32/i32/u32 input",
                            Where.here(), "declare x as F32/I32/U32[R, C]")
        an = []
        for a in (arg1, arg2):
            if isinstance(a, Proxy):
                if a.node.kind != "scalar" or a.dtype != x.dtype:
                    raise EmitError("E-EXPR-DTYPE", f"ex.partition_three_way arg must be a {x.dtype} scalar",
                                    Where.here(), "match arg dtype to x")
                an.append(a.node)
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                an.append(Node("lit", (), x.dtype, "scalar", float(a) if x.dtype == dt.f32 else int(a), _here()))
            else:
                raise EmitError("E-EXPR-TYPE", f"ex.partition_three_way arg={a!r}: not a scalar", Where.here(), "pass a scalar")
        p = Node("three_way", (x.node, an[0], an[1]), x.dtype, "full", (pred1, pred2), _here())
        return (Proxy(p),
                Proxy(Node("out_slot", (p,), x.dtype, "full", "second", _here())),
                Proxy(Node("out_slot", (p,), x.dtype, "full", "unselected", _here())),
                Proxy(Node("out_slot", (p,), dt.i64, "row", "counts", _here())))

    @staticmethod
    def radix_sort(keys, values=None, *, descending=False, begin_bit=None, end_bit=None):
        """CUB pilot step 6b (DeviceRadixSort Onesweep PDL): returns sorted ``keys`` (or ``(keys, values)`` for pairs)."""
        if not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.u32, dt.i32, dt.f32):
            raise EmitError("E-EXPR-DTYPE", "ex.radix_sort keys must be a full-size U32/I32/F32 input",
                            Where.here(), "declare keys as U32/I32/F32[R, C]")
        args = [keys.node]
        if values is not None:
            if not isinstance(values, Proxy) or values.node.kind != "full" or values.dtype not in (dt.u32, dt.i32, dt.i64):
                raise EmitError("E-EXPR-DTYPE", "ex.radix_sort values must be a full-size U32/I32/I64 input",
                                Where.here(), "declare values as U32/I32/I64[R, C]")
            args.append(values.node)
        if begin_bit is not None or end_bit is not None:
            for nm, b in (("begin_bit", begin_bit), ("end_bit", end_bit)):
                if isinstance(b, Proxy):
                    if b.node.kind != "scalar" or b.dtype != dt.i32:
                        raise EmitError("E-EXPR-DTYPE", f"ex.radix_sort {nm} must be an I32 scalar",
                                        Where.here(), f"declare {nm}: I32.scalar")
                    args.append(b.node)
                elif isinstance(b, int) and not isinstance(b, bool):
                    args.append(Node("lit", (), dt.i32, "scalar", int(b), _here()))
                else:
                    raise EmitError("E-EXPR-TYPE", f"ex.radix_sort {nm}={b!r}: expected an I32 scalar",
                                    Where.here(), f"{nm}: I32.scalar")
        p = Node("radix_sort", tuple(args), keys.dtype, "full", bool(descending), _here())
        if values is not None:
            return (Proxy(p), Proxy(Node("out_slot", (p,), values.dtype, "full", "values", _here())))
        return Proxy(p)

    @staticmethod
    def batched_topk(keys, k, *, values=None, indices=False, largest=True, index_dtype=dt.i64):
        """CUB pilot step 7 (DeviceBatchedTopK, deterministic D40 order): returns top-k keys per row (or
        ``(keys, values)`` for pairs, or ``(keys, indices)`` for ``indices=True`` with ``I64`` or ``I32`` segment-local indices)."""
        if not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.u32, dt.i32, dt.f32):
            raise EmitError("E-EXPR-DTYPE", "ex.batched_topk keys must be a full-size U32/I32/F32 input",
                            Where.here(), "declare keys as U32/I32/F32[R, C]")
        if values is not None and indices:
            raise EmitError("E-EXPR-TYPE", "ex.batched_topk cannot take both values and indices=True",
                            Where.here(), "pass either values=... or indices=True")
        if indices and index_dtype not in (dt.i64, dt.i32):
            raise EmitError("E-EXPR-DTYPE", f"ex.batched_topk index_dtype={index_dtype!r}: expected I64 or I32",
                            Where.here(), "index_dtype=dt.i64 or dt.i32")
        if isinstance(k, Proxy):
            if k.node.kind != "scalar" or k.dtype != dt.i32:
                raise EmitError("E-EXPR-DTYPE", "ex.batched_topk k must be an I32 scalar",
                                Where.here(), "declare k: I32.scalar")
            kn = k.node
        elif isinstance(k, int) and not isinstance(k, bool):
            kn = Node("lit", (), dt.i32, "scalar", int(k), _here())
        else:
            raise EmitError("E-EXPR-TYPE", f"ex.batched_topk k={k!r}: expected an I32 scalar",
                            Where.here(), "k: I32.scalar")
        args = [keys.node, kn]
        vmode = "index" if indices else None
        if values is not None:
            if not isinstance(values, Proxy) or values.node.kind != "full" or values.dtype not in (dt.u32, dt.i32, dt.i64):
                raise EmitError("E-EXPR-DTYPE", "ex.batched_topk values must be a full-size U32/I32/I64 input",
                                Where.here(), "declare values as U32/I32/I64[R, C]")
            args.append(values.node)
            vmode = "pairs"
        p = Node("batched_topk", tuple(args), keys.dtype, "full", (bool(largest), vmode), _here())
        if values is not None:
            return (Proxy(p), Proxy(Node("out_slot", (p,), values.dtype, "full", "values", _here())))
        if indices:
            return (Proxy(p), Proxy(Node("out_slot", (p,), index_dtype, "full", "indices", _here())))
        return Proxy(p)

    @staticmethod
    def grouped_matmul(a, *, mode="var_m", act=None, precision="bf16"):
        """Device-offset grouped GEMM (``bf16``, ``mxfp8``, ``mxfp4``, or ``nvfp4``) with zero host syncs.

        ``mode="var_m"`` computes ``A [TK, K] @ B [E*N, K]^T -> Y [TK, N]`` (with optional fused ``act="relu2"``
        returning ``(pre, y)``); ``mode="var_k"`` computes ``A [TK, M]^T @ B [TK, N] -> Y [E*M, N]``.
        """
        prec = "bf16" if precision is None else str(precision)
        if prec not in ("bf16", "mxfp8", "mxfp4", "nvfp4"):
            raise EmitError("E-EXPR-TYPE",
                            f"ex.grouped_matmul precision={precision!r}: expected 'bf16', 'mxfp8', 'mxfp4', or 'nvfp4'",
                            Where.here(), "precision='bf16', 'mxfp8', 'mxfp4', or 'nvfp4'")
        want_dt = {"bf16": dt.bf16, "mxfp8": dt.e4m3, "mxfp4": dt.e2m1, "nvfp4": dt.e2m1}[prec]
        want_lbl = {"bf16": "BF16", "mxfp8": "E4M3", "mxfp4": "E2M1", "nvfp4": "E2M1"}[prec]
        if not isinstance(a, Proxy) or a.node.kind != "full" or a.dtype != want_dt:
            raise EmitError("E-EXPR-DTYPE",
                            f"ex.grouped_matmul(precision={prec!r}) input must be a full-size {want_lbl} tensor",
                            Where.here(), f"declare a as {want_lbl}[R, C]")
        if mode not in ("var_m", "var_m_nn", "var_k"):
            raise EmitError("E-EXPR-TYPE", f"ex.grouped_matmul mode={mode!r}: expected 'var_m', 'var_m_nn', or 'var_k'",
                            Where.here(), "mode='var_m', 'var_m_nn', or 'var_k'")
        if prec in ("mxfp4", "nvfp4") and mode != "var_m":
            raise EmitError("E-LAYOUT",
                            f"ex.grouped_matmul(precision={prec!r}, mode={mode!r}): FP4 grouped GEMM requires K-major operands (mode='var_m')",
                            Where.here(), "use mode='var_m' for mxfp4/nvfp4 grouped GEMM")
        if act not in (None, "relu2") or (act is not None and mode != "var_m"):
            raise EmitError("E-EXPR-TYPE", f"ex.grouped_matmul act={act!r} with mode={mode!r}",
                            Where.here(), "act=None or act='relu2' with mode='var_m'")
        # Preserve exact legacy bool attr for bf16/mxfp8 so existing program hashes remain bit-identical.
        prec_attr = False if prec == "bf16" else (True if prec == "mxfp8" else prec)
        p = Node("grouped_matmul", (a.node,), dt.f32, "full", (mode, act, prec_attr), _here())
        if act == "relu2":
            return (Proxy(Node("out_slot", (p,), dt.f32, "full", "pre", _here())), Proxy(p))
        return Proxy(p)

    @staticmethod
    def rope(x):
        """Interleaved-pair RoPE using FP32 ``cos, sin [T, H]`` tables (head width ``D = 2 * H``):
        ``ye = c * xe - s * xo``, ``yo = s * xe + c * xo`` in FP32."""
        if not isinstance(x, Proxy) or x.node.kind != "full" or not x.dtype.is_float:
            raise EmitError("E-EXPR-DTYPE", "ex.rope input x must be a full-size float tensor",
                            Where.here(), "declare x as BF16/F16/F32[M, C]")
        return Proxy(Node("rope", (x.node,), dt.f32, "full", None, _here()))

    @staticmethod
    def segmented_radix_sort(keys, values=None, *, descending=False):
        """CUB pilot step 7 (DeviceSegmentedRadixSort): stable radix sort of each segment ``[seg_beg[s], seg_end[s])``
        of ``keys`` (or ``(keys, values)`` pairs)."""
        if not isinstance(keys, Proxy) or keys.node.kind != "full" or keys.dtype not in (dt.u32, dt.i32, dt.f32):
            raise EmitError("E-EXPR-DTYPE", "ex.segmented_radix_sort keys must be a full-size U32/I32/F32 input",
                            Where.here(), "declare keys as U32/I32/F32[R, C]")
        args = [keys.node]
        if values is not None:
            if not isinstance(values, Proxy) or values.node.kind != "full" or values.dtype not in (dt.u32, dt.i32, dt.i64):
                raise EmitError("E-EXPR-DTYPE", "ex.segmented_radix_sort values must be a full-size U32/I32/I64 input",
                                Where.here(), "declare values as U32/I32/I64[R, C]")
            args.append(values.node)
        p = Node("segmented_radix_sort", tuple(args), keys.dtype, "full", bool(descending), _here())
        if values is not None:
            return (Proxy(p), Proxy(Node("out_slot", (p,), values.dtype, "full", "values", _here())))
        return Proxy(p)

    @staticmethod
    def doc_bounds(ids, eos, window):
        """W2: per-sequence inclusive prefix-max / exclusive suffix-min document bounds
        over ``ids: I64[S, T]`` (T <= 1024) with ``eos: I64.scalar`` and ``window: I32.device_scalar``,
        packed as ``I64[S, T]`` (``lo | (hi << 32)`` = contiguous ``int32[S*T, 2]``)."""
        if not isinstance(ids, Proxy) or ids.node.kind != "full" or ids.dtype != dt.i64:
            raise EmitError("E-EXPR-DTYPE", "ex.doc_bounds ids must be a full-size I64 input",
                            Where.here(), "declare ids: I64[S, T]")
        if isinstance(eos, Proxy):
            if eos.node.kind != "scalar" or eos.dtype != dt.i64:
                raise EmitError("E-EXPR-DTYPE", f"ex.doc_bounds eos must be an I64 scalar; got {eos.dtype} {eos.node.kind}",
                                Where.here(), "declare eos: I64.scalar")
            en = eos.node
        elif isinstance(eos, int) and not isinstance(eos, bool):
            en = Node("lit", (), dt.i64, "scalar", int(eos), _here())
        else:
            raise EmitError("E-EXPR-TYPE", f"ex.doc_bounds eos={eos!r}: expected an I64 scalar", Where.here(), "eos: I64.scalar")
        if not isinstance(window, Proxy) or window.node.kind != "scalar" or window.dtype != dt.i32:
            raise EmitError("E-EXPR-DTYPE", "ex.doc_bounds window must be an I32.device_scalar",
                            Where.here(), "declare window: I32.device_scalar")
        return Proxy(Node("doc_bounds", (ids.node, en, window.node), dt.i64, "full", None, _here()))

    @staticmethod
    def eos_segments(ids, eos):
        """Per-sequence inclusive integer EOS segment count (`cumsum(ids == eos, axis=-1)` -> `I32[S, T]`)."""
        if not isinstance(ids, Proxy) or ids.node.kind != "full" or ids.dtype != dt.i64:
            raise EmitError("E-EXPR-DTYPE", "ex.eos_segments ids must be a full-size I64 input",
                            Where.here(), "declare ids: I64[S, T]")
        if isinstance(eos, Proxy):
            if eos.node.kind != "scalar" or eos.dtype != dt.i64:
                raise EmitError("E-EXPR-DTYPE", f"ex.eos_segments eos must be an I64 scalar; got {eos.dtype} {eos.node.kind}",
                                Where.here(), "declare eos: I64.scalar")
            en = eos.node
        elif isinstance(eos, int) and not isinstance(eos, bool):
            en = Node("lit", (), dt.i64, "scalar", int(eos), _here())
        else:
            raise EmitError("E-EXPR-TYPE", f"ex.eos_segments eos={eos!r}: expected an I64 scalar", Where.here(), "eos: I64.scalar")
        return Proxy(Node("eos_segments", (ids.node, en), dt.i32, "full", None, _here()))

    @staticmethod
    def segsum(x, init=None):
        """W2: the sum of a segmented source's rows (``x``: an input declared ``.segments(offsets, pos, rows=V)``) per
        segment, FP32, one addition after another in ascending order of the segment's entries, starting from ``init`` (a
        full-size FP32 value over the segments) or from +0.0: ``((init + x[p0]) + x[p1]) + ...``.  A full-size value
        over the program's rows (the segments); a segment with no rows is ``init`` (or +0.0) as it is."""
        if not isinstance(x, Proxy) or x.node.op != "in":
            raise EmitError("E-EXPR-SEG", "ex.segsum of a value that is not a segmented input", Where.here(),
                            'declare x: BF16[S, C].segments("offsets", "pos", rows=V) and pass x as it is')
        if init is not None and (not isinstance(init, Proxy) or init.node.kind != "full" or init.dtype != dt.f32):
            raise EmitError("E-EXPR-SEG", "ex.segsum's init is not a full-size FP32 value over the segments", Where.here(),
                            "pass an F32[V, C] input as it is")
        args = (x.node,) + (() if init is None else (init.node,))
        return Proxy(Node("segsum", args, dt.f32, "full", None, _here()))

    @staticmethod
    def blocks(x, n):
        """``x`` (a full-size FP32 value) seen as blocks of ``n`` consecutive columns: ``ex.sum(ex.blocks(x, n), axis=-1)``
        and ``ex.max(...)`` are one value per (row, block), an output of N / n columns (a GEMM epilogue's; L2,
        notes/l2/epilogue-reductions.md). ``n`` is a power of two; the plan's tile N must equal it (one block per CTA tile,
        as reference ColVecReduce)."""
        if not isinstance(x, Proxy):
            raise EmitError("E-EXPR-CONST", "ex.blocks of a Python number", Where.here(), "ex.blocks(x, n) of a traced value")
        if isinstance(n, bool) or not isinstance(n, int) or n < 2 or n & (n - 1):
            raise EmitError("E-EXPR-BLOCK", f"ex.blocks(x, {n!r}): a block is a power of two of columns", Where.here(),
                            "ex.blocks(x, 128)")
        _no_blocks((x.node,), "ex.blocks")
        a = _widen(x.node, "ex.blocks")
        if a.kind != "full":
            raise EmitError("E-EXPR-BLOCK", f"ex.blocks of a {a.kind} value: blocks are of a full-size value's columns",
                            Where.here(), "ex.blocks(x, n) of a full-size x")
        return Proxy(Node("blocks", (a,), dt.f32, "blocked", n, _here()))

    @staticmethod
    def col_blocks(x, m):
        """R29b CODA: ``x`` (a full-size FP32 value) seen as column blocks of ``m`` consecutive rows:
        ``ex.sum(ex.col_blocks(x, m), axis=0)`` emits one FP32 partial per (row-tile, column), shape ``[M // m, N]``,
        for fusing RMSNorm ``dgamma`` / ``dbias`` reductions into backward GEMM epilogues."""
        if not isinstance(x, Proxy):
            raise EmitError("E-EXPR-CONST", "ex.col_blocks of a Python number", Where.here(), "ex.col_blocks(x, m) of a traced value")
        if isinstance(m, bool) or not isinstance(m, int) or m < 2 or m & (m - 1):
            raise EmitError("E-EXPR-BLOCK", f"ex.col_blocks(x, {m!r}): a block is a power of two of rows", Where.here(),
                            "ex.col_blocks(x, 128)")
        _no_blocks((x.node,), "ex.col_blocks")
        a = _widen(x.node, "ex.col_blocks")
        if a.kind != "full":
            raise EmitError("E-EXPR-BLOCK", f"ex.col_blocks of a {a.kind} value: col_blocks are of a full-size value's rows",
                            Where.here(), "ex.col_blocks(x, m) of a full-size x")
        return Proxy(Node("col_blocks", (a,), dt.f32, "col_blocked", m, _here()))

    @staticmethod
    def sin_approx(x):
        """The device's fast sine of ``x`` radians (``sin.approx.f32``: cute.math.sin(x, fastmath=True)). No bit model: exact
        mode refuses it; bound mode carries PTX ISA 8.5's figure (9.7.3.18: max abs error 2^-20.9, stated for quadrant 00)
        ."""
        return _unary("sin_approx", x)

    @staticmethod
    def cos_approx(x):
        """The device's fast cosine of ``x`` radians (``cos.approx.f32``: cute.math.cos(x, fastmath=True)); as sin_approx
        (PTX ISA 8.5 9.7.3.19: max abs error 2^-20.9, stated for quadrant 00)."""
        return _unary("cos_approx", x)

    @staticmethod
    def fma(a, b, c):
        """a b + c rounded once (``fma.rn.f32``: cute.math.fma), FP32."""
        if not any(isinstance(v, Proxy) for v in (a, b, c)):
            raise EmitError("E-EXPR-CONST", "fma of Python numbers only", Where.here(), "compute it in Python")
        na, nb, nc = (_operand(v, "ex.fma") for v in (a, b, c))
        return Proxy(Node("fma", (na, nb, nc), dt.f32, _kind(na, nb, nc), None, _here()))

    @staticmethod
    def mul_rn(a, b):
        """Non-contracting IEEE round-to-nearest-even product (``mul.rn.f32``: ``cute.math.mul(..., RoundingMode.NEAREST_EVEN)``)."""
        return _binary("mul_rn", a, b)

    @staticmethod
    def pairs(x):
        """(even, odd): a full-size value's columns 2j and 2j + 1 (the accumulator, or a column vector: reference
        ``mode="acc_pair"``), two values on the pair grid. Arithmetic on the pair grid takes pair values, row values and
        numbers; a full-size value there is refused (E-EXPR-PAIR); ``ex.interleave(u, v)`` stores two of them back (L2 step
        3a: reference rotary epilogue)."""
        if not isinstance(x, Proxy):
            raise EmitError("E-EXPR-CONST", "ex.pairs of a Python number", Where.here(), "ex.pairs(x) of a traced value")
        _no_blocks((x.node,), "ex.pairs")
        a = _widen(x.node, "ex.pairs")
        if a.kind == "paired":
            # R29b CODA: paired [M, 2N] epilogue input unpacked onto the [M, N] full grid
            return (Proxy(Node("even", (a,), dt.f32, "full", None, _here())),
                    Proxy(Node("odd", (a,), dt.f32, "full", None, _here())))
        if a.kind != "full":
            raise EmitError("E-EXPR-PAIR", f"ex.pairs of a {a.kind} value: the pairs are a full-size value's columns",
                            Where.here(), "ex.pairs(acc) or ex.pairs(column_vector)")
        return (Proxy(Node("even", (a,), dt.f32, "pair", None, _here())),
                Proxy(Node("odd", (a,), dt.f32, "pair", None, _here())))

    @staticmethod
    def pack_pairs(u, v):
        """R29b CODA: pack two full-grid ``[M, N]`` values ``(u, v)`` into an interleaved ``[M, 2N]`` output
        (stored via ``BF16.paired(...)`` / ``MX8.paired(...)`` for SwiGLU backward)."""
        nu, nv = _operand(u, "ex.pack_pairs"), _operand(v, "ex.pack_pairs")
        if "pair" in (nu.kind, nv.kind) or "paired" in (nu.kind, nv.kind):
            raise EmitError("E-EXPR-PAIR", "ex.pack_pairs takes two full-size [M, N] values", Where.here(),
                            "ex.pack_pairs(dg, du) over full-size values")
        _kind(nu, nv)
        return Proxy(Node("pack_pairs", (nu, nv), dt.f32, "paired", None, _here()))

    @staticmethod
    def interleave(u, v):
        """A full-size value whose columns 2j and 2j + 1 are ``u`` and ``v`` (two values on the pair grid): reference
        ``pack(u, v)`` in ``mode="acc_pair"``."""
        nu, nv = _operand(u, "ex.interleave"), _operand(v, "ex.interleave")
        if "full" in (nu.kind, nv.kind) or "pair" not in (nu.kind, nv.kind):
            raise EmitError("E-EXPR-PAIR", "ex.interleave of values that are not on the pair grid", Where.here(),
                            "u, v of ex.pairs(...): ex.interleave(x1 * c - x2 * s, x1 * s + x2 * c)")
        _kind(nu, nv)
        return Proxy(Node("interleave", (nu, nv), dt.f32, "full", None, _here()))

    @staticmethod
    def where(cond, a, b):
        """``a`` where ``cond`` (a comparison of traced values) holds, else ``b``; both FP32 (rule 1)."""
        if not isinstance(cond, Proxy) or cond.dtype != dt.bool:
            raise EmitError("E-EXPR-TYPE", "ex.where's condition is not a comparison of traced values",
                            Where.here(), "ex.where(x > 0.0, a, b)")
        na, nb = _operand(a, "ex.where"), _operand(b, "ex.where")
        return Proxy(Node("where", (cond.node, na, nb), dt.f32, _kind(cond.node, na, nb), None, _here()))

    @staticmethod
    def cast(x, d):
        """Widen to float32 (exact): ``cast(x, dt.f32)`` is ``f32(x)``.  A narrowing cast is refused.  An integer value
        (L2: a GEMM epilogue's int32 / int64 vector) converts to float32 by round to nearest even, exact below 2^24 --
        the conversion reference vector loads make; explicit, as it can round."""
        d = _dtype_of(d)
        if not isinstance(x, Proxy):
            raise EmitError("E-EXPR-CONST", "cast of a Python number", Where.here(),
                            "write the number directly")
        if x.dtype == dt.bool:
            raise _bool_error("cast")
        _no_blocks((x.node,), "cast")
        if not d.is_float:
            raise EmitError("E-EXPR-TYPE", f"a cast to {d}: casts are between float dtypes (float32, "
                            "bfloat16, float16)", Where.here(), "f32(x) widens; round_to(x, dt.bf16) rounds")
        if d != dt.f32:
            raise EmitError("E-EXPR-ROUND2",
                            f"a cast to {d} is a narrowing conversion: it would round implicitly",
                            Where.here(), f"round explicitly: round_to(x, dt.{_short(d)})")
        if not x.dtype.is_float and x.dtype not in (dt.i32, dt.i64):
            raise EmitError("E-EXPR-DTYPE", f"a cast of a {x.dtype} value: the tree converts floats and int32 / int64 "
                            "vectors only", Where.here(), "pass the value as a float tensor (bf16, f16 or f32)")
        if x.dtype == dt.f32:
            return x
        return Proxy(Node("cast", (x.node,), d, x.node.kind, d.cutlass, _here()))

    @staticmethod
    def round_to(x, d):
        """Round a float32 value once to ``d`` (round to nearest even): the one explicit rounding."""
        d = _dtype_of(d)
        if not isinstance(x, Proxy):
            raise EmitError("E-EXPR-CONST", "round_to of a Python number", Where.here(),
                            "write the rounded number directly")
        if x.dtype == dt.bool:
            raise _bool_error("round_to")
        _no_blocks((x.node,), "round_to")
        if x.dtype != dt.f32:
            raise EmitError("E-EXPR-ROUND2", f"round_to on a {x.dtype} value rounds a rounded value again",
                            Where.here(), "round the float32 value once")
        if not (d.is_float and d.width == 16):
            raise EmitError("E-EXPR-ROUNDTO", f"round_to {d}: a value-level rounding to bf16 or f16 only "
                            "(an 8-bit output is a block-scaled store)", Where.here(),
                            "round_to(x, dt.bf16), or store the float32 value into the block-scaled output")
        return Proxy(Node("round", (x.node,), d, x.node.kind, d.cutlass, _here()))

    @staticmethod
    def f32(x):
        """Widen a 16- or 8-bit float value to float32 (exact); an FP32 value is itself."""
        return ex.cast(x, dt.f32)

    @staticmethod
    def param(value):
        """A run-time scalar of ``fuse`` (FP32): passed at launch, so not part of the key."""
        s = _stack()
        if not s:
            raise EmitError("E-EXPR-TYPE", "ex.param outside a fuse trace: a run-time scalar is an argument "
                            "of a fused call", Where.here(), "write the number (a literal)")
        return s[-1].param(value)


# ------------------------------------------------------------------------------ the GEMM epilogue's trace
def trace(fn, inputs, kinds=None, params=None, gemm_kinds=None):
    """Trace ``fn`` over named inputs [(name, dtype)]: returns ({result name: root Node}, [input Nodes]).
    A function returning one value names it ``None``.  ``kinds`` (a program without a product): each input's
    leaf, ``in`` (full-size), ``row``, ``col`` or ``param`` (a run-time scalar, attr its slot); otherwise
    every input is ``in``. ``params``: a flag per input, True for
    a scalar (a ``param`` leaf, its slot the number of scalars before it); the rest are ``in``.  ``gemm_kinds`` (L2): a GEMM
    epilogue's leaves given one by one -- ``in``, ``row`` (a vector over the product's rows, broadcast along its columns),
    ``col`` (over its columns) or ``param`` -- under the GEMM epilogue's rules."""
    leaves = []
    if gemm_kinds is not None:
        kinds, gemm_params = list(gemm_kinds), True
    elif params and any(params) and not kinds:
        kinds = ["param" if f else "in" for f in params]
        gemm_params = True
    else:
        gemm_params = False
    for k, (name, d) in enumerate(inputs):
        op = kinds[k] if kinds else "in"
        kind = {"in": "full", "col": "full", "row": "row", "param": "scalar"}[op]
        attr = sum(1 for j in range(k) if kinds and kinds[j] == "param") if op == "param" else (k, name)
        leaves.append(Node(op, (), d, kind, attr, Where.here()))
    out = fn(*[Proxy(n) for n in leaves])
    named = out if isinstance(out, dict) else {None: out}
    roots = {}
    for k, v in named.items():
        if not isinstance(v, Proxy):
            raise EmitError("E-EXPR-RESULT", f"the epilogue returned a Python value{f' for {k!r}' if k else ''}, "
                            "not an expression", Where.here(), "return expressions of the accumulator")
        if v.node.kind == "pair":                     # L2 step 3a: the pair grid is stored through ex.interleave
            raise EmitError("E-EXPR-PAIR", f"the epilogue result{f' {k!r}' if k else ''} is a value on the pair grid",
                            v.node.where, "return ex.interleave(u, v)")
        if v.dtype == dt.bool:                       # rule 5: as fuse refuses a comparison as its result
            raise EmitError("E-EXPR-BOOL", f"the epilogue result{f' {k!r}' if k else ''} is a comparison",
                            v.node.where, "return ex.where(condition, 1.0, 0.0)")
        # a program without a product (``kinds``) may store an input as it is, or an exact integer value: no float arithmetic to round
        if v.dtype != dt.f32 and v.node.op != "round" and not (
                kinds and not gemm_params and (v.node.op in ("in", "row", "col", "batched_dual_quantize", "radix_sort", "batched_topk", "segmented_radix_sort", "out_slot") or v.dtype in (dt.i32, dt.u32, dt.i64))):
            raise EmitError("E-EXPR-OUT", f"the epilogue result{f' {k!r}' if k else ''} is {v.dtype} without "
                            "an explicit rounding", v.node.where, "compute in float32, then round_to(x, dtype) or "
                            "store the float32 value (the store rounds once)")
        if not kinds or gemm_params:
            elementwise(v.node, 'a tap: absmax(value)')
        roots[k] = v.node
    return roots, leaves


def elementwise(root, fix):
    """A GEMM epilogue is elementwise: a reduction node in it is refused (E-FAMILY) at its line."""
    for n in nodes_of(root):
        if n.op in REDUCTIONS:
            raise EmitError("E-FAMILY", f"a reduction in the epilogue ({n.op}): the epilogue is elementwise; the "
                            "only reduction is an abs-max tap", n.where, fix)


def nodes_of(root):
    """The DAG's nodes, children first, in first-visit order (``root``: a node or a list of nodes)."""
    seen, order = set(), []

    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for a in n.args:
            visit(a)
        order.append(n)
    for r in (root if isinstance(root, (list, tuple)) else (root,)):
        visit(r)
    return order


def canonical(root):
    """Canonical text of the tree (part of the plan's hash; ``fuse``'s key)."""
    order = nodes_of(root)
    index = {id(n): i for i, n in enumerate(order)}
    parts = []
    for n in order:
        attr = n.attr.hex() if isinstance(n.attr, float) else n.attr
        parts.append(f"{n.op}:{n.dtype}:{attr}:{[index[id(a)] for a in n.args]}")
    return ";".join(parts)


# The nodes with no GEMM-epilogue spelling, and why (each other node prints as CuTe DSL TensorSSA in expr_emit.py).
_NO_REDUCTION = "a GEMM epilogue is elementwise (E-FAMILY at tracing): a reduction is fuse's row or two-pass template"
NO_EPILOGUE = {
    "ncols": INTERNAL["ncols"] + "; " + _NO_REDUCTION,
    "numel": INTERNAL["numel"] + "; " + _NO_REDUCTION,
    "aux": INTERNAL["aux"],
    "bcast": INTERNAL["bcast"] + "; no GEMM program is a derivative traced by vjp (mlp_backward writes its own)",
    **{op: _NO_REDUCTION for op in REDUCTIONS},
    **{op: "a block reduction is a GEMM epilogue's sink (stored as it is, L2): the value it reduces is the epilogue's, the "
           "reduction is the block-reduce sink's code" for op in ("blocks", "col_blocks") + BLOCKRED},
    "pack_pairs": "ex.pack_pairs(u, v) is a GEMM epilogue's dimension-expanding interleaved output (R29b CODA): stored via .paired(...)",
    "pick": "a pick is a GEMM epilogue's sink (stored as it is, L2): the value it picks is the epilogue's, the selection "
            "is the pick sink's code",
    # W2: nodes of the programs without a product (a table, a segment, a row's column index)
    "segsum": "a segment sum reads a segmented source's rows through its offsets and positions: a map program's loop (W2), a GEMM "
              "epilogue has no such operand",
    "rat": "an element at a row's index reads the input from memory before the row's reductions: a CTA-per-row program's prologue (W2)",
    "rowsel": "a row program's choice by the row's parity (W3): a GEMM epilogue has no row index of that kind",
    "colidx": "a column index is a CTA-per-row program's leaf (W2): the chunk's columns, an integer vector beside the elements",
    "rowmod": "ex.row_mod_cols() is a non-GEMM map leaf (row % cols): not a GEMM epilogue",
    "batched_transpose": "ex.batched_transpose runs as its own 32x32+1 smem transpose kernel family: not a GEMM epilogue",
    "health_scan": "ex.health_scan runs as its own deterministic integer scan family: not a GEMM epilogue",
    "health_merge": "ex.health_merge runs as its own deterministic integer merge family: not a GEMM epilogue",
    "muon_arena": "ex.muon_arena runs as its own batched arena family: not a GEMM epilogue",
    "windowed_pointer": "ex.windowed_pointer runs as its own windowed causal pointer family: not a GEMM epilogue",
    "anvil_bank": "ex.anvil_bank runs as its own batched bank family: not a GEMM epilogue",
    "dion_bank": "ex.dion_bank runs as its own batched bank family: not a GEMM epilogue",
    "half_lo": "ex.split_halves(x)[0] splits the last dimension in half in multi-stage SwiGLU GEMV: not a GEMM epilogue",
    "half_hi": "ex.split_halves(x)[1] splits the last dimension in half in multi-stage SwiGLU GEMV: not a GEMM epilogue",
    "scan": "a prefix scan crosses the whole row: a scan program, not a GEMM epilogue",
    "select": "stream compaction crosses the whole row: a select program, not a GEMM epilogue",
    "select_count": "stream compaction count: a select program, not a GEMM epilogue",
    "doc_bounds": "per-sequence document bounds scan: a doc_bounds program, not a GEMM epilogue",
    "eos_segments": "per-sequence inclusive EOS segment scan: an eos_segments program, not a GEMM epilogue",
    **{op: f"{op} crosses the whole row: not a GEMM epilogue"
       for op in ("rle", "ntr", "rbk", "sbk", "ubk", "three_way", "out_slot")},
    "histogram": "histogram runs as its own atomic sweep kernel: not a GEMM epilogue",
    "radix_sort": "radix_sort runs as a multi-kernel Onesweep PDL pipeline: not a GEMM epilogue",
    "batched_topk": "batched_topk runs as a per-segment radix-select kernel family: not a GEMM epilogue",
    "segmented_radix_sort": "segmented_radix_sort runs as a segmented radix-sort kernel family: not a GEMM epilogue",
    "batched_dual_quantize": "batched_dual_quantize runs as its own 32x128 dual-tile smem transpose kernel: not a GEMM epilogue",
    "grouped_matmul": "grouped_matmul runs as its own persistent device-offset MMA kernel family: not a GEMM epilogue",
    "rope": "standalone RoPE runs as its own interleaved-pair table kernel family: not a GEMM epilogue",
}


# Re-export scalar evaluation, TensorSSA codegen, and infix pretty-printing from expr_emit (Layer 3).
from .expr_emit import (  # noqa: E402, F401
    CONTRACT,
    _CALL,
    _CALL2,
    _CMP,
    _CMPOP,
    _EMITS,
    _INFIX,
    _PREC,
    _bf16,
    _emit_args,
    _emit_full,
    _emit_lit,
    _f16,
    _f32,
    _scalar_div,
    _scalar_fma,
    _scalar_node,
    _scalar_unary,
    contractions,
    emit_tensorssa,
    emit_tensorssa_lines,
    fused_operand,
    infix,
    min_max,
    min_max_fix,
    scalar_value,
    zero_tie,
)
