# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The math form: a typed Python function becomes a core program (lang.py).

    F, T, C = dims(F=3072, T=32768, C=768)

    @kernel
    def mlp_backward(w: MX8[F, C], dy: MX8[T, C], pre: BF16[F, T].major(F)):
        x = f32(pre)
        r = relu(x)
        dx = round_to(2.0 * ((w @ dy.T) * r), dt.bf16)
        act = round_to(r * x, dt.bf16)
        return {"main": MX8.along(F)(dx), "side": MX8.along(T)(dx), "act": MX8.along(T)(act)}

Desugaring, exactly:
  parameters        inputs, in parameter order; the two ``@`` operands, then the others one by one
  ``a @ b.T``       the product (``matmul(a, b)``); its result is the epilogue's accumulator
  the body          one traced epilogue; a parameter used in it is an epilogue input
  the returned dict outputs in dict order: ``TYPE(value)`` a store, ``absmax(value)`` a float32 tap
  value names       the local variable that holds each stored or tapped value at the return
                    (an expression without one is ``value``)
  ``pins=``         ``[(fields, why), ...]``, the core program's pins
  ``inplace=`` ``{output: input}``: the output is stored over that epilogue input's storage, C = A @ B.T + C
The family is the emitter's: one product, an elementwise epilogue, abs-max taps, stores.  A second
product, a product of a computed value, or another reduction fails naming the family.  A body without a
product is a map, row or reduction program: its first 2-D
parameter sets its rows and columns, a 1-D parameter over the rows is a row operand, one over the columns
a column vector, ``F32.scalar`` a run-time scalar; an output is shaped by its value (over the rows and
columns, or over the rows for a row value).  Errors point at
the line inside the function.  Pure Python.
"""
from __future__ import annotations

import dataclasses
import inspect
import sys

from . import expr as _expr
from .base import EmitError, Where, dt
from .lang import BlockScaled, Dim, Program, Spec, StoreSpec, TensorType, Values, Value, _ColSumType, free_check, seg_check

__all__ = ["kernel", "dims", "absmax"]


def dims(**extents):
    """The math form's dims (name = typical extent, or None)."""
    out = []
    for k, v in extents.items():
        if v is not None and (not isinstance(v, int) or v <= 0):
            raise EmitError("E-DIM", f"dim {k}={v!r}: a typical extent is a positive int or None", Where.here(),
                            f"{k}=None if it is not known")
        out.append(Dim(k, v, Where.here()))
    return tuple(out) if len(out) != 1 else out[0]


class Tap:
    def __init__(self, value, where):
        self.value, self.where = value, where


def absmax(value):
    """A tap: the largest |value| over the output, a float32 scalar output."""
    return Tap(value, Where.here())


class _Trace:
    def __init__(self):
        self.product = None
        self.chain = None
        self.gqa_attn = None
        self.pre_product = None


class _Transposed:
    def __init__(self, param):
        self.param = param

    def __matmul__(self, other):
        raise EmitError("E-FAMILY", "the product's left operand transposed: write a @ b.T with both operands "
                        "contiguous along the reduction dim", Where.here(), "a @ b.T")

    def _chain_matmul(self, lhs):
        """Step 5b: allow a pre-mapped 2-D BF16 expression ``round_to(pre(x), dt.bf16) @ w.T``."""
        w = Where.here()
        p = self.param
        tr = p.trace
        if tr.product is not None or tr.pre_product is not None:
            raise EmitError("E-FAMILY", "a second product: split into two programs", w, "one product per program")
        if (not isinstance(lhs, _expr.Proxy) or lhs.node.op != "round" or lhs.node.dtype != dt.bf16
                or p.spec.kind != "data" or p.spec.dtype != dt.bf16 or len(p.spec.dims) != 2):
            raise EmitError("E-FAMILY", "a product of a computed value: pre-mapped 2-D product requires "
                            "round_to(..., dt.bf16) @ w.T with 2-D BF16 weight", w,
                            "write round_to(..., dt.bf16) @ w.T, or split into two programs")
        tr.pre_product = (lhs.node, p, w)
        return _expr.Proxy(_expr.Node("in", (), dt.f32, "full", (0, "prod_acc"), w))

    def __getattr__(self, k):
        raise EmitError("E-FAMILY", f"{self.param.name}.T is only an operand of the product", Where.here(),
                        f"x @ {self.param.name}.T")


class Param(_expr.Proxy):
    """A parameter: an operand of ``@`` or an epilogue input (a traced leaf)."""
    __slots__ = ("name", "spec", "trace", "used")

    def __init__(self, name, spec, trace, op="in", slot=None):
        kind = ("paired" if (op == "in" and getattr(spec, "pair_mode", "") == "expand")
                else {"in": "full", "col": "full", "row": "row", "param": "scalar"}[op])
        leaf = _expr.Node(op, (), spec.dtype, kind,
                          slot if op == "param" else (None, name), Where.here())
        super().__init__(leaf)
        self.name, self.spec, self.trace = name, spec, trace

    @property
    def T(self):
        return _Transposed(self)

    def __matmul__(self, other):
        w = Where.here()
        tr = self.trace
        if tr.product is not None:
            raise EmitError("E-FAMILY", "a second product: the kernel family is one product, an elementwise "
                            "epilogue, taps and stores", w, "split it into two programs")
        if isinstance(other, _Transposed):
            b = other.param
            if self.spec.dims[-1] != b.spec.dims[-1]:
                raise EmitError("E-EXTENT", f"{self.name} @ {b.name}.T: inner dims {self.spec.dims[-1]} and "
                                f"{b.spec.dims[-1]} differ", w, "the reduction dim is the last dim of both")
        elif isinstance(other, Param):
            b = other
            if len(self.spec.dims) == 3 or len(b.spec.dims) == 3:
                raise EmitError("E-EXTENT", f"{self.name} @ {b.name}: a batched product is written "
                                f"{self.name} @ {b.name}.T, both operands [L, rows, K] contiguous along K", w,
                                f"{self.name} @ {b.name}.T")
            if self.spec.dims[-1] != b.spec.dims[0]:
                raise EmitError("E-EXTENT", f"{self.name} @ {b.name}: inner dims {self.spec.dims[-1]} and "
                                f"{b.spec.dims[0]} differ", w, f"{self.name} @ {b.name}.T")
        else:
            return super().__matmul__(other)
        tr.product = (self, b, w)
        acc = _expr.Node("in", (), dt.f32, "full", (0, "acc"), w)
        return _expr.Proxy(acc)

    __rmatmul__ = _expr.Proxy.__rmatmul__

    def _chain_matmul(self, lhs):
        """allow 2-D ``round_to(mid(Q @ K.T), dt.bf16) @ V`` or
        3-D GQA prefill attention ``(round_to(p, dt.bf16) | p) @ V``."""
        w = Where.here()
        tr = self.trace
        if tr.product is None or tr.chain is not None or tr.gqa_attn is not None:
            raise EmitError("E-FAMILY", "a product of a computed value: the kernel family is one product of two "
                            "inputs, an elementwise epilogue over its accumulator, taps and stores", w,
                            "split it into two programs (one product each)")
        a, b, _ = tr.product
        # Step 5a: 3-D GQA prefill attention second product: [T, HQ, TKV] @ [TKV, HKV, D] -> [T, HQ, D]
        if (len(a.spec.dims) == 3 and len(b.spec.dims) == 3 and len(self.spec.dims) == 3
                and a.spec.dims[0] != b.spec.dims[0] and a.spec.dims[2] == b.spec.dims[2]):
            if (self.spec.kind != "data" or a.spec.dtype not in (dt.bf16, dt.f16)
                    or b.spec.dtype != a.spec.dtype or self.spec.dtype != a.spec.dtype):
                raise EmitError("E-DTYPE", "GQA prefill attention requires matching BF16 or F16 Q, K, V tensors", w,
                                "declare q, k, v as matching BF16[T, HQ, D] or F16[T, HQ, D]")
            if tuple(self.spec.dims) != tuple(b.spec.dims):
                raise EmitError("E-EXTENT", f"attention V operand {self.name}{list(self.spec.dims)} must match "
                                f"K dims {list(b.spec.dims)}", w,
                                f"declare {self.name}: BF16[{b.spec.dims[0]}, {b.spec.dims[1]}, {b.spec.dims[2]}]")
            if self.spec.contiguous != self.spec.dims[2]:
                raise EmitError("E-LAYOUT", f"attention operand {self.name} must be contiguous along {self.spec.dims[2]}", w,
                                f"declare {self.name}: BF16[{b.spec.dims[0]}, {b.spec.dims[1]}, {b.spec.dims[2]}]")
            if lhs.node.op == "row_softmax":
                p_round_bf16 = False
            elif lhs.node.op == "round" and lhs.node.dtype == a.spec.dtype and lhs.node.args[0].op == "row_softmax":
                p_round_bf16 = True
            else:
                raise EmitError("E-FAMILY", "GQA attention second product requires ex.row_softmax(...) or "
                                "round_to(ex.row_softmax(...), dt.bf16|dt.f16) on its left operand", w,
                                "write p = ex.row_softmax(...) and p @ v or round_to(p, dt.bf16|dt.f16) @ v")
            tr.gqa_attn = (lhs.node, self, w, p_round_bf16)
            o_acc = _expr.Node("in", (), dt.f32, "full", (0, "o_acc"), w)
            return _expr.Proxy(o_acc)
        # Require explicit BF16 rounding of an elementwise expression over the first product's acc
        if lhs.node.op != "round" or lhs.node.dtype != dt.bf16:
            raise EmitError("E-FAMILY", "a product of a computed value: chained two-product fusion requires "
                            "explicit BF16 rounding (round_to(..., dt.bf16)) on the intermediate matrix", w,
                            "write round_to(ex.max(q @ k.T, 0.0), dt.bf16) @ v, or split into two programs")
        _expr.elementwise(lhs.node, "chained two-product intermediate")
        in_names = {n.attr[1] for n in _expr.nodes_of(lhs.node) if n.op in ("in", "row", "col")}
        if in_names != {"acc"} or any(n.op == "param" for n in _expr.nodes_of(lhs.node)):
            raise EmitError("E-FAMILY", "chained two-product intermediate may read only the first product's "
                            "accumulator", w, "express the intermediate purely as an elementwise function of q @ k.T")
        if (self.spec.kind != "data" or self.spec.dtype != dt.bf16 or len(self.spec.dims) != 2
                or len(a.spec.dims) != 2 or len(b.spec.dims) != 2):
            raise EmitError("E-FAMILY", "chained two-product fusion requires 2-D BF16 Q[M, D], K[S, D], V[S, D]", w,
                            "declare Q, K, V as 2-D BF16 tensors")
        if self.spec.dims[0] != b.spec.dims[0] or self.spec.dims[1] != a.spec.dims[1]:
            raise EmitError("E-EXTENT", f"chained operand {self.name}{list(self.spec.dims)} must match "
                            f"[{b.spec.dims[0]}, {a.spec.dims[1]}]", w,
                            f"declare {self.name}: BF16[{b.spec.dims[0]}, {a.spec.dims[1]}]")
        if self.spec.contiguous != self.spec.dims[1]:
            raise EmitError("E-LAYOUT", f"chained operand {self.name} must be contiguous along {self.spec.dims[1]}", w,
                            f"declare {self.name}: BF16[{b.spec.dims[0]}, {a.spec.dims[1]}]")
        tr.chain = (lhs.node, self, w)
        acc2 = _expr.Node("in", (), dt.f32, "full", (0, "acc"), w)
        return _expr.Proxy(acc2)


def _at(where, thunk):
    """Run a core-program call; its errors point at the math form's own line."""
    try:
        return thunk()
    except EmitError as e:
        raise EmitError(e.code, e.message, where, e.fix) from None


def _safe_source(f) -> str:
    try:
        return inspect.getsource(f)
    except (OSError, TypeError):
        return ""


def _apply_kernel_pins(g, pins, where):
    """Apply ``pins`` entries ``(fields, why)`` or ``(fields, why, targets)`` through ``ProgramGraph.with_pins``."""
    for entry in pins:
        if len(entry) == 2:
            fields, why = entry
            tgts = None
        elif len(entry) == 3:
            fields, why, tgts = entry
        else:
            raise EmitError("E-PIN", f"invalid pin tuple of length {len(entry)}", where,
                            "use (fields, why) or (fields, why, targets)")
        g = g.with_pins(fields, why, where, targets=tgts)
    return g


def kernel(fn=None, *, target="sm_120a", name=None, pins=(), inplace=None, domains=None, symmetric=False, contracts=()):
    """``@kernel`` / ``@kernel(target=..., name=..., pins=[(fields, why), ...], symmetric=..., contracts=...)``: the core program of a
    typed function (module docstring)."""
    def make(f):
        return _build(f, target, name or f.__name__, pins, Where.here(), inplace, domains, symmetric=symmetric, contracts=contracts)
    return make(fn) if fn is not None else make


def _vector_leaves(params, product, rw):
    """L2: in a program with a product, a 1-D parameter is a row vector (over the product's rows: one value per row,
    broadcast along the columns; leaf ``row``) or a column vector (over its columns; leaf ``col``), E-EXTENT otherwise.
    The leaves were made before the product was known (from the first 2-D parameter's dims); their kind must agree."""
    if product is None:
        return
    a, b, _ = product
    da, db = tuple(a.spec.dims), tuple(b.spec.dims)
    if len(da) != 2 or len(db) != 2:
        return                           # a batched product: lang.vector_kind refuses its vectors
    k = [d for d in da if d in db]
    if len(k) != 1:
        return                           # the product's own error comes later
    m = next(d for d in da if d is not k[0])
    n = next(d for d in db if d is not k[0])
    for x in params:
        if x.spec.kind == "scalar" or len(x.spec.dims) != 1 or x is a or x is b:
            continue
        d = x.spec.dims[0]
        if d is not m and d is not n:
            raise EmitError("E-EXTENT", f"parameter {x.name}{[d.name]} is over neither the product's rows {m.name} nor its "
                            f"columns {n.name}", rw, f"declare it over ({m.name},) or ({n.name},)")
        op, kind = ("row", "row") if d is m else ("col", "full")
        if x.node.kind != kind:
            raise EmitError("E-EXTENT", f"vector parameter {x.name}: declare the operands before it (its rows and "
                            "columns are the product's)", rw, "put a and b first in the signature")
        x.node.op = op


def _build(f, target, name, pins, where, inplace=None, domains=None, *, symmetric=False, contracts=()):
    sig = inspect.signature(f)
    params = []
    tr = _Trace()
    specs = [(pn, prm.annotation) for pn, prm in sig.parameters.items()]
    for pn, spec in specs:
        if not isinstance(spec, Spec):
            raise EmitError("E-TYPE", f"parameter {pn} is not annotated with a tensor type", where,
                            f"{pn}: BF16[M, N] or {pn}: MX8[M, K]")
    # a program without a product: the first 3-D (grouped) or 2-D parameter's dims are its shape;
    # a 1-D (or 2-D group-weight) parameter is a row operand or a column vector, F32.scalar a run-time scalar
    three = [sp for _, sp in specs if sp.kind != "scalar" and len(sp.dims) == 3 and sp.gather is None and sp.seg is None]
    two = [sp for _, sp in specs if sp.kind != "scalar" and len(sp.dims) == 2 and sp.gather is None and sp.seg is None]
    shape = tuple(three[0].dims) if three else (tuple(two[0].dims) if two else None)
    segidx = {nm for _, sp in specs if sp.kind != "scalar" and sp.seg is not None for nm in sp.seg[:2]}
    if shape is None:
        for _, sp in specs:                          # W2: only a segmented source: its segments are the rows
            if sp.kind == "data" and sp.seg is not None:
                shape = (sp.seg[2], sp.dims[1])
                break
    if shape is None:                                # W2: only a gathered table: the index vector's rows, the table's columns
        for _, sp in specs:
            if sp.kind == "data" and sp.gather is not None:
                ix = next((s2 for n2, s2 in specs if n2 == sp.gather), None)
                if ix is not None and len(ix.dims) == 1:
                    shape = (ix.dims[0], sp.dims[1])
                break
    scalars = 0
    for pn, spec in specs:
        if spec.kind == "scalar":
            params.append(Param(pn, spec, tr, "param", scalars))
            scalars += 1
        elif pn in segidx:                           # W2: an index vector of a segmented source (read by ex.segsum's loop)
            params.append(Param(pn, spec, tr, "row"))
        elif shape and len(shape) == 3 and tuple(spec.dims) == shape[1:]:
            params.append(Param(pn, spec, tr, "col"))
        elif shape and len(shape) == 3 and tuple(spec.dims) == shape[:2]:
            params.append(Param(pn, spec, tr, "row"))
        elif (
            shape
            and len(shape) == 2
            and spec.kind == "data"
            and len(spec.dims) == 2
            and spec.dims[0] == shape[0]
            and spec.dims[1] != shape[1]
            and spec.dims[1].typical == 1
            and not any(
                sp2.kind != "scalar"
                and len(sp2.dims) == 2
                and spec.dims[1] in sp2.dims
                and sp2.dims[0] != shape[0]
                for _, sp2 in specs
            )
        ):
            params.append(Param(pn, spec, tr, "row"))
        elif shape and len(spec.dims) == 1 and spec.dims[0] in shape:
            params.append(Param(pn, spec, tr, "row" if spec.dims[0] == shape[0] else "col"))
        else:
            params.append(Param(pn, spec, tr))
    # trace the body, keeping its locals at the return (they name the values)
    names, ret_where = {}, [None]
    code = f.__code__

    def prof(frame, event, arg):
        if event == "return" and frame.f_code is code:
            for k, v in frame.f_locals.items():
                if isinstance(v, _expr.Proxy) and not isinstance(v, Param):
                    names.setdefault(id(v.node), k)
            src = inspect.getframeinfo(frame)
            ret_where[0] = Where(src.filename and __import__("os").path.relpath(src.filename), frame.f_lineno,
                                 (src.code_context or [""])[0].strip())
    old = sys.getprofile()
    sys.setprofile(prof)
    try:
        out = f(*params)
    finally:
        sys.setprofile(old)
    rw = ret_where[0] or where
    if isinstance(out, _expr.OpaqueCall):
        return _build_opaque_op(f, target, name, pins, where, params, out, rw)
    if tr.pre_product is not None:
        return _build_pre_mapped_product(f, target, name, pins, where, params, tr, out, rw)
    if tr.product is None:
        return _build_free(f, target, name, pins, where, params, out, names, rw, inplace, domains, contracts=contracts)
    if tr.gqa_attn is not None:
        return _build_gqa_prefill_attention(f, target, name, pins, where, params, tr, out, rw)
    _vector_leaves(params, tr.product, rw)        # L2: a 1-D parameter over the product's rows or columns
    for x in params:
        if x.node.op not in ("in", "param", "row", "col"):  # a run-time scalar (F32.scalar) is an epilogue input too
            raise EmitError("E-TYPE", f"parameter {x.name}: {x.spec!r} in a program with a product: its inputs are "
                            "the operands, full-size epilogue inputs, row and column vectors and run-time scalars", rw,
                            f"declare {x.name} over the product's dims")
    if not isinstance(out, dict) or not out:
        raise EmitError("E-TYPE", "the function returns no outputs", rw,
                        'return {"c": BF16(value)} -- a dict of typed outputs')
    a, b, pw = tr.product
    # the stored and tapped values, in first-use order, named by their locals
    stored, taps, blocked, picked = [], [], [], []
    for k, v in out.items():
        if isinstance(v, (StoreSpec, Tap)) and isinstance(getattr(v, "value", None), _expr.Proxy) and any(
                n.op == "pick" for n in _expr.nodes_of(v.value.node)):            # L2: a pick is its own output
            raise EmitError("E-EXPR-PICK", f"output {k!r} rounds or reduces ex.pick(...): a pick is stored as it is, one "
                            "FP32 per row", v.where, f'"{k}": ex.pick(value, index), unwrapped')
        if isinstance(v, StoreSpec):
            stored.append((k, v))
        elif isinstance(v, Tap):
            taps.append((k, v))
        elif isinstance(v, _expr.Proxy) and v.node.kind in ("block", "col_block"):      # L2 / R29b CODA: block reductions
            blocked.append((k, v))
        elif isinstance(v, _expr.Proxy) and v.node.kind == "picked":     # L2: ex.pick(x, index)
            picked.append((k, v))
        else:
            raise EmitError("E-TYPE", f"output {k!r} has no type", rw, f'"{k}": BF16(value) or MX8(value), or '
                            f'absmax(value) for a tap')
    vals = []
    for _, v in stored + taps:
        val = v.value
        if not isinstance(val, _expr.Proxy) or isinstance(val, Param):
            raise EmitError("E-TYPE", "an output holds an input or a Python value, not a computed value", v.where,
                            "store an expression of the product")
        _expr.elementwise(val.node, "absmax(value) as an output (a tap)")
        if all(x is not val.node for x in vals):
            vals.append(val.node)
    for k, v in blocked:                 # the value a block reduction reads is an epilogue value like a stored one
        val = v.node.args[0].args[0]
        _expr.elementwise(val, f"ex.{v.node.op[1:]}(ex.blocks(value, n), axis=-1) as an output")
        if val.op == "in" and val.attr[1] != "acc":
            raise EmitError("E-TYPE", f"output {k!r} reduces an input, not a computed value", v.node.where,
                            "reduce an expression of the product")
        if all(x is not val for x in vals):
            vals.append(val)
    for k, v in picked:                  # the value a pick reads is an epilogue value too; its index is a kernel argument
        val = v.node.args[0]
        if val.op == "in" and val.attr[1] != "acc":
            raise EmitError("E-TYPE", f"output {k!r} picks from an input, not a computed value", v.node.where,
                            "pick from an expression of the product")
        if all(x is not val for x in vals):
            vals.append(val)
    unnamed = [n for n in vals if id(n) not in names]
    if len(unnamed) > 1:
        raise EmitError("E-NAME", "two stored values without a name", rw, "assign each to a variable")
    vname = {id(n): names.get(id(n), "value") for n in vals}
    # the epilogue inputs: parameters (not operands) that a value reads, in parameter order
    used = {n.attr[1] for v in vals for n in _expr.nodes_of(v) if n.op in ("in", "row", "col") and n.attr[1] != "acc"}
    slots = {n.attr for v in vals for n in _expr.nodes_of(v) if n.op == "param"}
    v_param = tr.chain[1] if tr.chain is not None else None
    epi = [x for x in params if (x.node.op == "param" and x.node.attr in slots) or
           (x.node.op in ("in", "row", "col") and x.name in used and x is not a and x is not b and x is not v_param)]  # identity: == is traced
    slot = 0
    for i, x in enumerate(epi):
        if x.node.op == "param":              # a scalar's slot counts the scalars the epilogue reads, in order
            x.node.attr = slot
            slot += 1
        else:
            x.node.attr = (i + 1, x.name)
    for x in ((a, b, v_param) if v_param is not None else (a, b)):
        if x.name in used:
            raise EmitError("E-FAMILY", f"operand {x.name} is also read by the epilogue", rw,
                            "pass it again as a separate input")
    # Build ProgramGraph directly
    from .lang import Tensor
    from .graph.product import _check_vector_kind, build_product_graph

    seen = []
    for x in params:
        for d in x.spec.dims:
            if d not in seen:
                seen.append(d)
    for _, v in stored:
        if isinstance(v.type, Spec):
            for d in v.type.dims:
                if d not in seen:
                    seen.append(d)
    dim_list = sorted(seen, key=lambda d: d.seq)
    _seen_dt: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dt and _seen_dt[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dt[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dt[d.name] = d.typical
    tensors_list: list[Tensor] = []
    t: dict[str, Tensor] = {}

    def _decl(role: str, nm: str, sp: Spec, w: Where | None) -> Tensor:
        if not isinstance(sp, Spec):
            raise EmitError("E-TYPE", f"{nm}={sp!r} is not a tensor type", w, "BF16[M, N], MX8[M, K], F32.scalar, ...")
        if sp.kind == "block":
            sp.bs.realisable(w, role)
        if nm in t:
            raise EmitError("E-NAME", f"{nm} is declared twice", w, "one name per tensor")
        obj = Tensor(nm, sp, role, w)
        tensors_list.append(obj)
        t[nm] = obj
        return obj

    lead = [a, b, v_param] if v_param is not None else [a, b]
    order = lead + [x for x in params if all(x is not y for y in lead)]
    for x in order:
        _decl("input", x.name, x.spec, x.spec.where or where)

    # Determine product dims (m, n, k, l) directly for output shapes
    da, db = tuple(a.spec.dims), tuple(b.spec.dims)
    acc_l = None
    if len(da) == 3 and len(db) == 3 and da[0] == db[0]:
        acc_l, da_2, db_2 = da[0], da[1:], db[1:]
    else:
        da_2, db_2 = da, db
    shared = [d for d in da_2 if d in db_2]
    if len(shared) != 1:
        # Delegate exact error formatting to build_product_graph
        build_product_graph(
            name=name, target=target, where=where, dim_list=dim_list, tensors=tensors_list,
            a_tensor=t[a.name], b_tensor=t[b.name], matmul_where=pw, chain=None,
            epi_inputs=(), values_dict={}, stores=[], taps=[], blockreds=[], picks=[],
            inplace_pairs=[], pins_list=[], symmetric=symmetric, contracts=contracts,
        )
    acc_k = shared[0]
    acc_m = next(d for d in da_2 if d != acc_k)
    acc_n = next(d for d in db_2 if d != acc_k)

    chain_arg = None
    if tr.chain is not None:
        mid_node, v_prm, cw = tr.chain
        chain_arg = (mid_node, t[v_prm.name], cw)
        dmn = (acc_m, acc_k)
    else:
        dmn = ((acc_l,) if acc_l is not None else ()) + (acc_m, acc_n)

    if picked and acc_l is not None:
        raise EmitError("E-FAMILY", "a pick in a batched product: not built (L2 is the plain product)",
                        picked[0][1].node.where, "one product per batch entry")
    if blocked and acc_l is not None:
        raise EmitError("E-FAMILY", "a block reduction in a batched product: not built (L2 step 1 is the plain product)",
                        blocked[0][1].node.where, "one product per batch entry, or no block reduction")

    outs: dict[str, Tensor] = {}
    from .lang import _PairStoreType
    compact_val_ids: set[int] = set()
    expand_val_ids: set[int] = set()
    for k, v in out.items():
        if isinstance(v, StoreSpec):
            ty = v.type
            if isinstance(ty, _ColSumType):
                op_name = "colmean" if ty.mean else "colsum"
                raise EmitError(
                    "E-FAMILY",
                    f"output {k!r}: {ty.d.name}.{op_name} is not supported on a GEMM product",
                    v.where,
                    "use a row/map program for colsum/colmean, or store the GEMM product directly",
                )
            if isinstance(ty, _PairStoreType):
                spec = ty[dmn]
            elif isinstance(ty, Spec):
                spec = ty
            else:
                spec = ty[dmn] if isinstance(ty, (BlockScaled, TensorType)) else None
            if spec is None:
                raise EmitError("E-TYPE", f"output {k!r}: {ty!r} is not a tensor type", v.where, "BF16 or MX8")
            if spec.kind == "block" and spec.pair_mode == "expand":
                raise EmitError(
                    "E-TYPE",
                    f"output {k!r}: {spec.bs.name} does not support .paired",
                    v.where or rw,
                    "use a dense type (e.g. BF16.paired) for .paired outputs, or store without .paired",
                )
            if spec.kind == "block" and spec.pair_mode == "compact":
                if spec.bs.elem.width != 8 or spec.bs.block_shape != (1, 32) or spec.bs.rule != "mx":
                    raise EmitError(
                        "E-TYPE",
                        f"output {k!r}: {spec.bs.name} does not support .compact_pairs",
                        v.where or rw,
                        "use MX8.compact_pairs / MX8_E5M2.compact_pairs, or NVFP4_RNE without .compact_pairs",
                    )
                if (spec.along is not None and spec.along != spec.dims[-1]) or (
                    spec.contiguous is not None and spec.contiguous != spec.dims[-1]
                ):
                    raise EmitError(
                        "E-QUANT-VIA",
                        f"output {k!r}: {spec.bs.name}.compact_pairs requires row-major codes and blocks along {spec.dims[-1]}",
                        v.where or rw,
                        f"declare {k} row-major and blocked along {spec.dims[-1]}",
                    )
            if v.norm_const:
                if tr.chain is not None:
                    raise EmitError(
                        "E-TYPE",
                        f"output {k!r}: norm_const={v.norm_const!r} is not supported on a chained GEMM",
                        v.where or rw,
                        "use NVFP4_RNE(..., norm_const=...) on a single GEMM product",
                    )
                if spec.pair_mode:
                    mode_lbl = ".compact_pairs" if spec.pair_mode == "compact" else ".paired"
                    raise EmitError(
                        "E-TYPE",
                        f"output {k!r}: norm_const={v.norm_const!r} is not supported with {mode_lbl}",
                        v.where or rw,
                        "use NVFP4_RNE(..., norm_const=...) without .compact_pairs/.paired",
                    )
                if spec.kind != "block" or spec.bs.rule != "nv_rne":
                    raise EmitError(
                        "E-TYPE",
                        f"output {k!r}: norm_const={v.norm_const!r} requires NVFP4_RNE (rule 'nv_rne'), got {spec!r}",
                        v.where or rw,
                        "use NVFP4_RNE(..., norm_const=...)",
                    )
                nc_t = t.get(v.norm_const)
                if (
                    nc_t is None
                    or nc_t.role != "input"
                    or nc_t.spec.kind != "scalar"
                    or not nc_t.spec.device
                    or nc_t.spec.dtype != dt.f32
                ):
                    raise EmitError(
                        "E-TYPE",
                        f"output {k!r}: norm_const={v.norm_const!r} must name an F32.device_scalar input parameter",
                        v.where or rw,
                        f"declare {v.norm_const}: F32.device_scalar in the kernel signature",
                    )
            if spec.pair_mode == "compact":
                if v.value.node.kind != "pair":
                    raise EmitError("E-EXPR-PAIR", f"output {k!r}: .compact_pairs expects a value on the pair grid",
                                    v.where, "compute from ex.pairs(acc)")
                compact_val_ids.add(id(v.value.node))
            elif spec.pair_mode == "expand":
                if v.value.node.kind != "paired":
                    raise EmitError("E-EXPR-PAIR", f"output {k!r}: .paired expects ex.pack_pairs(u, v)",
                                    v.where, "return BF16.paired(ex.pack_pairs(dg, du))")
                expand_val_ids.add(id(v.value.node))
            outs[k] = _decl("output", k, spec, v.where or rw)
        elif isinstance(v, Tap):
            outs[k] = _decl("output", k, Spec("scalar", dt.f32, (), None, None, None, v.where), v.where or rw)
        elif v.node.kind == "picked":
            outs[k] = _decl("output", k, Spec("data", dt.f32, (acc_m,), acc_m, None, None, v.node.where), v.node.where or rw)
        elif v.node.kind == "col_block":
            outs[k] = _decl("output", k, Spec("col_blocks", dt.f32, (acc_m, acc_n), acc_n, None, None, v.node.where,
                                              v.node.args[0].attr), v.node.where or rw)
        else:
            outs[k] = _decl("output", k, Spec("blocks", dt.f32, (acc_m, acc_n), acc_n, None, None, v.node.where,
                                              v.node.args[0].attr), v.node.where or rw)

    epi_inputs = tuple(t[x.name] for x in epi)
    for x in epi:
        if x.node.op in ("row", "col") or (x.node.op == "in" and len(x.spec.dims) == 1):
            if _check_vector_kind(t[x.name], acc_m, acc_n, acc_l, rw) is None:
                raise EmitError("E-EXTENT", f"parameter {x.name}{[d.name for d in x.spec.dims]} is over neither the "
                                "product's rows nor its columns", rw, "declare it over the product's rows or columns")
        elif x.node.op == "in" and not x.spec.dtype.is_float:
            raise EmitError("E-DTYPE", f"epilogue input {x.name}: {x.spec.dtype.name} over the product: an integer "
                            "epilogue input is a row or column vector (L2)", rw, f"declare {x.name} as BF16, F16 or F32")

    vv = Values()
    for n in vals:
        reads = {m.attr[1] for m in _expr.nodes_of(n) if m.op in ("in", "row", "col")}
        reads |= {x.name for x in epi if x.node.op == "param" and any(m is x.node for m in _expr.nodes_of(n))}
        if n.kind == "pair" and id(n) not in compact_val_ids:
            raise EmitError("E-EXPR-PAIR", f"value {vname[id(n)]} is a value on the pair grid", n.where,
                            "store ex.interleave(u, v)")
        if n.kind == "paired" and id(n) not in expand_val_ids:
            raise EmitError("E-EXPR-PAIR", f"value {vname[id(n)]} is a paired value", n.where,
                            "store via BF16.paired(ex.pack_pairs(u, v))")
        if n.dtype == dt.bool:
            raise EmitError("E-EXPR-BOOL", f"value {vname[id(n)]} is a comparison (bool), not a value to store",
                            n.where, "choose with ex.where(cond, a, b)")
        if n.dtype != dt.f32 and n.op != "round":
            raise EmitError("E-EXPR-OUT", f"value {vname[id(n)]} is {n.dtype} without an explicit rounding",
                            n.where, "compute in float32, then round_to(x, dtype)")
        vv[vname[id(n)]] = Value(vname[id(n)], n, tuple(t[x.name] for x in epi if x.name in reads), rw)

    by_node = {id(v.node): v for v in vv.values()}
    stores_list = [(by_node[id(v.value.node)], outs[k], v.where) for k, v in stored]
    norm_consts = {k: v.norm_const for k, v in stored if v.norm_const}
    taps_list = [(by_node[id(v.value.node)], "absmax", outs[k], v.where) for k, v in taps]
    blockreds_list = [
        (by_node[id(v.node.args[0].args[0])], v.node.op[1:], outs[k], v.node.where,
         v.node.attr[1] if v.node.op == "brstd" else None)
        for k, v in blocked
    ]
    picks_list = [
        (by_node[id(v.node.args[0])], t[next(x for x in params if x.node is v.node.args[1]).name], outs[k], v.node.where)
        for k, v in picked
    ]
    inplace_list = []
    for o_nm, i_nm in (inplace or {}).items():
        if o_nm not in outs or i_nm not in t:
            raise EmitError("E-INPLACE", f"inplace={{{o_nm!r}: {i_nm!r}}}: {o_nm!r} is not an output or {i_nm!r} not an input of the "
                            "function", where, "inplace={output name: input parameter name}")
        inplace_list.append((outs[o_nm], t[i_nm], where))

    g = build_product_graph(
        name=name,
        target=target,
        where=where,
        dim_list=dim_list,
        tensors=tensors_list,
        a_tensor=t[a.name],
        b_tensor=t[b.name],
        matmul_where=pw,
        chain=chain_arg,
        epi_inputs=epi_inputs,
        values_dict=vv,
        stores=stores_list,
        norm_consts=norm_consts or None,
        taps=taps_list,
        blockreds=blockreds_list,
        picks=picks_list,
        inplace_pairs=inplace_list,
        pins_list=[(e[0], e[1], where) for e in pins],
        symmetric=symmetric,
        contracts=contracts,
        block_nodes=tuple(v.node for _, v in blocked),
        pick_nodes=tuple(v.node for _, v in picked),
        sugar=_safe_source(f),
    )
    g = _apply_kernel_pins(g, pins, where)
    return Program(g)


def _build_free(f, target, name, pins, where, params, out, names, rw, inplace=None, domains=None, *, contracts=()):
    """A body without a product: directly constructs a ``ProgramGraph`` and wraps it in ``Program``."""
    from .lang import Tensor
    from .graph.free import _infer_free_roles, build_free_graph

    if not isinstance(out, dict) or not out:
        raise EmitError("E-TYPE", "the function returns no outputs", rw,
                        'return {"y": BF16(value)} -- a dict of typed outputs')
    stored = []
    col_blocked = []
    items = []
    for k, v in out.items():
        if isinstance(v, StoreSpec) and v.norm_const:
            raise EmitError(
                "E-TYPE",
                f"output {k!r}: norm_const={v.norm_const!r} is only supported on NVFP4_RNE GEMM outputs",
                v.where or rw,
                "use NVFP4_RNE(..., norm_const=...) in a GEMM program",
            )
        if isinstance(v, StoreSpec) and isinstance(v.value, tuple):
            items += [(k, StoreSpec(v.type, x, v.where, i)) for i, x in enumerate(v.value)]
        elif isinstance(v, StoreSpec) and (v.parity >= 0 or v.total or v.cta or v.bins):
            items.append((k, v))
        else:
            items.append((k, v))
    for k, v in items:
        if isinstance(v, Tap):
            raise EmitError("E-FAMILY", f"output {k!r}: a tap is a GEMM program's (the abs-max of a product's values)",
                            v.where, f'"{k}": F32(ex.max(abs(value), axis=-1)), a row value')
        if isinstance(v, _expr.Proxy) and v.node.kind == "col_block":
            col_blocked.append((k, v))
            continue
        if not isinstance(v, StoreSpec):
            raise EmitError("E-TYPE", f"output {k!r} has no type", rw, f'"{k}": BF16(value), F32(value) or MX8(value)')
        if not isinstance(v.value, _expr.Proxy):
            raise EmitError("E-TYPE", f"output {k!r} holds a Python value, not a traced one", v.where,
                            "store an expression of the inputs")
        stored.append((k, v))
    vals = []
    for _, v in stored:
        node = v.value.node
        free_check(node)
        if all(x is not node for x in vals):
            vals.append(node)
    for k, v in col_blocked:
        node = v.node.args[0].args[0]
        free_check(node)
        names.setdefault(id(node), f"{k}_src")
        if all(x is not node for x in vals):
            vals.append(node)
    for x in params:
        names.setdefault(id(x.node), x.name)
    unnamed = [n for n in vals if id(n) not in names]
    if len(unnamed) > 1:
        raise EmitError("E-NAME", "two stored values without a name", rw, "assign each to a variable")
    vname = {id(n): names.get(id(n), "value") for n in vals}
    used = {n.attr[1] for v in vals for n in _expr.nodes_of(v) if n.op in ("in", "row", "col")}
    slots = {n.attr for v in vals for n in _expr.nodes_of(v) if n.op == "param"}
    epi = [x for x in params if (x.node.op == "param" and x.node.attr in slots) or
           (x.node.op != "param" and x.name in used)]

    seen = []
    for x in params:
        for d in tuple(x.spec.dims) + ((x.spec.seg[2],) if x.spec.seg is not None else ()) + ((x.spec.batch,) if x.spec.batch is not None else ()):
            if d not in seen:
                seen.append(d)
    for _, v in stored:
        if v.column >= 0 and v.type.dims[1] not in seen:
            seen.append(v.type.dims[1])
        if (v.parity >= 0 or v.total or v.cta or v.bins) and v.type.dims[0] not in seen:
            seen.append(v.type.dims[0])
    dim_list = sorted(seen, key=lambda d: d.seq)
    _seen_dt: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dt and _seen_dt[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dt[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dt[d.name] = d.typical

    tensors_list: list[Tensor] = []
    t: dict[str, Tensor] = {}

    def _decl(role: str, nm: str, sp: Spec, w: Where | None) -> Tensor:
        if not isinstance(sp, Spec):
            raise EmitError("E-TYPE", f"{nm}={sp!r} is not a tensor type", w, "BF16[M, N], MX8[M, K], F32.scalar, ...")
        if sp.kind == "block":
            sp.bs.realisable(w, role)
        if nm in t:
            raise EmitError("E-NAME", f"{nm} is declared twice", w, "one name per tensor")
        obj = Tensor(nm, sp, role, w)
        tensors_list.append(obj)
        t[nm] = obj
        return obj

    for x in params:
        _decl("input", x.name, x.spec, x.spec.where or where)

    in_list = [t[x.name] for x in params]
    shape, kinds, batch_dim = _infer_free_roles(in_list, tensors_list, rw)
    for x, kd in zip(params, kinds):
        if kd != x.node.op:
            raise EmitError("E-EXTENT", f"parameter {x.name}: {x.spec!r} is not over the program's rows and columns "
                            f"{[d.name for d in shape]}", x.spec.where or rw, "declare it over those dims, or one of them")
    segnames = {x.name for x in params if x.spec.kind == "data" and x.spec.seg is not None}
    for n in vals:
        seg_check(n, segnames)

    slot = 0
    for i, x in enumerate(epi):
        if x.node.op == "param":
            x.node.attr = slot
            slot += 1
        else:
            x.node.attr = (i, x.name)

    if len(shape) == 3:
        rows, grp_dim, cols = shape
        full_dims = (rows, grp_dim, cols)
        row_dims = (rows, grp_dim)
    else:
        rows, cols = shape
        full_dims = (rows, cols)
        row_dims = (rows,)
    outs: dict[str, Tensor] = {}
    for k, v in stored:
        kind = v.value.node.kind
        if v.column >= 0 or v.parity >= 0 or v.total or v.cta or v.bins:
            if k not in outs:
                outs[k] = _decl("output", k, v.type, v.where)
            continue
        if isinstance(v.type, _ColSumType):
            if kind != "full":
                raise EmitError("E-EXTENT", f"output {k!r}: a column sum of a {kind} value", v.where,
                                "sum a full-size value over the rows")
            odims = (cols,)
        else:
            odims = full_dims if kind == "full" or isinstance(v.type, BlockScaled) else row_dims if kind == "row" else ()
        if not odims:
            raise EmitError("E-EXTENT", f"output {k!r} holds a scalar value: a reduction over everything is two "
                            "programs", v.where, "reduce each row (axis=-1), then the row values in a second program")
        if not isinstance(v.type, (BlockScaled, TensorType)):
            raise EmitError("E-TYPE", f"output {k!r}: {v.type!r} is not a tensor type", v.where, "BF16, F32 or MX8")
        spec = v.type[odims]
        if batch_dim is not None:
            spec = dataclasses.replace(spec, batch=batch_dim)
        outs[k] = _decl("output", k, spec, v.where)
    for k, v in col_blocked:
        if batch_dim is not None:
            raise EmitError("E-FAMILY", f"output {k!r}: col_blocks is not built for batched free programs",
                            v.node.where or rw, "use a 2-D dual MX8 map program")
        outs[k] = _decl(
            "output",
            k,
            Spec("col_blocks", dt.f32, (rows, cols), cols, None, None, v.node.where, v.node.args[0].attr),
            v.node.where or rw,
        )

    epi_inputs = tuple(t[x.name] for x in epi)
    compact_val_ids: set[int] = set()
    expand_val_ids: set[int] = set()
    vv = Values()
    for n in vals:
        if n.kind == "pair" and id(n) not in compact_val_ids:
            raise EmitError("E-EXPR-PAIR", f"value {vname[id(n)]} is a value on the pair grid", n.where,
                            "store ex.interleave(u, v)")
        if n.kind == "paired" and id(n) not in expand_val_ids:
            raise EmitError("E-EXPR-PAIR", f"value {vname[id(n)]} is a paired value", n.where,
                            "store via BF16.paired(ex.pack_pairs(u, v))")
        if n.dtype != dt.f32 and n.op not in ("round", "in", "row", "col", "batched_dual_quantize", "radix_sort", "batched_topk", "segmented_radix_sort", "out_slot") and n.dtype not in (dt.i32, dt.u32, dt.i64):
            raise EmitError("E-EXPR-OUT", f"value {vname[id(n)]} is {n.dtype} without an explicit rounding",
                            n.where, "compute in float32, then round_to(x, dtype)")
        reads = {m.attr[1] for m in _expr.nodes_of(n) if m.op in ("in", "row", "col")}
        reads |= {x.name for x in epi if x.node.op == "param" and any(m is x.node for m in _expr.nodes_of(n))}
        vv[vname[id(n)]] = Value(vname[id(n)], n, tuple(t[x.name] for x in epi if x.name in reads), rw)

    by_node = {id(v.node): v for v in vv.values()}
    store_items = []
    for k, v in stored:
        flags = {
            "column": v.column if v.column >= 0 else None,
            "parity": v.parity if v.parity >= 0 else None,
            "total": bool(v.total),
            "cta": bool(v.cta),
            "bins": bool(v.bins),
            "mean": bool(isinstance(v.type, _ColSumType) and v.type.mean),
        }
        store_items.append((by_node[id(v.value.node)], outs[k], v.where, flags))

    inplace_list = []
    for o_nm, i_nm in (inplace or {}).items():
        if o_nm not in outs or i_nm not in t:
            raise EmitError("E-INPLACE", f"inplace={{{o_nm!r}: {i_nm!r}}}: {o_nm!r} is not an output or {i_nm!r} not an input of the "
                            "function", where, "inplace={output name: input parameter name}")
        inplace_list.append((outs[o_nm], t[i_nm], where))

    domains_dict = {}
    for k, dv in (domains or {}).items():
        if k not in t:
            raise EmitError("E-DOMAIN", f"domains={{{k!r}: ...}}: {k!r} is not an input of the function", where,
                            "domains={input name: 'nonneg' or, for a run-time scalar, its value}")
        domains_dict[k] = dv

    col_block_items = [(by_node[id(v.node.args[0].args[0])], outs[k], v.node.where) for k, v in col_blocked]
    g = build_free_graph(
        name=name,
        target=target,
        where=where,
        dim_list=dim_list,
        tensors=tensors_list,
        shape=shape,
        batch_dim=batch_dim,
        epi_inputs=epi_inputs,
        values_dict=vv,
        store_items=store_items,
        col_block_items=col_block_items,
        inplace_pairs=inplace_list,
        domains_dict=domains_dict,
        pins_list=[(e[0], e[1], where) for e in pins],
        contracts=contracts,
        sugar=_safe_source(f),
    )
    g = _apply_kernel_pins(g, pins, where)
    return Program(g)


def _build_gqa_prefill_attention(f, target, name, pins, where, params, tr, out, rw):
    """Build a pure data-flow causal GQA prefill attention ProgramGraph."""
    from .lang import Tensor
    from .graph.macro import build_prefill_attention_graph

    if not isinstance(out, dict) or "o" not in out:
        raise EmitError("E-TYPE", "GQA prefill attention must return a dict containing 'o' (and optional 'lse')", rw,
                        'return {"o": BF16(o)} or {"o": BF16(o), "lse": F32(lse)}')
    extra_keys = set(out.keys()) - {"o", "lse"}
    if extra_keys:
        raise EmitError("E-FAMILY", f"unexpected GQA prefill attention output(s) {sorted(extra_keys)}", rw,
                        'return {"o": BF16(o)} or {"o": BF16(o), "lse": F32(lse)}')

    q_p, k_p, _pw = tr.product
    p_expr, v_p, _cw, p_round_bf16 = tr.gqa_attn
    smax_node = p_expr.args[0] if p_round_bf16 else p_expr
    score_body = smax_node.args[0]
    softmax_order = smax_node.attr

    o_spec = out["o"]
    if isinstance(o_spec, StoreSpec) and o_spec.norm_const:
        raise EmitError("E-TYPE", f"output 'o': norm_const={o_spec.norm_const!r} is only supported on NVFP4_RNE GEMM outputs",
                        o_spec.where or rw, "use NVFP4_RNE(..., norm_const=...) in a GEMM program")
    if not isinstance(o_spec, StoreSpec) or not isinstance(o_spec.value, _expr.Proxy) or o_spec.value.node.attr != (0, "o_acc"):
        raise EmitError("E-TYPE", "output 'o' must store the second product's result (e.g. BF16(o))", rw,
                        'return {"o": BF16(o), ...}')
    lse_spec = out.get("lse")
    if lse_spec is not None:
        if isinstance(lse_spec, StoreSpec) and lse_spec.norm_const:
            raise EmitError("E-TYPE", f"output 'lse': norm_const={lse_spec.norm_const!r} is only supported on NVFP4_RNE GEMM outputs",
                            lse_spec.where or rw, "use NVFP4_RNE(..., norm_const=...) in a GEMM program")
        if (not isinstance(lse_spec, StoreSpec) or not isinstance(lse_spec.value, _expr.Proxy)
                or lse_spec.value.node.op != "row_softmax_lse" or lse_spec.value.node.args[0] is not smax_node):
            raise EmitError("E-TYPE", "output 'lse' must store the lse returned by ex.row_softmax(..., return_lse=True)", rw,
                            'p, lse = ex.row_softmax(..., return_lse=True); return {"o": BF16(o), "lse": F32(lse)}')

    # Validate inputs & dims
    t_dim, hq_dim, d_dim = q_p.spec.dims
    for nm, op_p in (("q", q_p), ("k", k_p), ("v", v_p)):
        if op_p.spec.contiguous != d_dim:
            raise EmitError("E-LAYOUT", f"attention operand {nm} must be contiguous along {d_dim}", where,
                            f"declare {nm} contiguous along {d_dim}")

    seen = []
    for x in params:
        for d in x.spec.dims:
            if d not in seen:
                seen.append(d)
    dim_list = sorted(seen, key=lambda d: d.seq)
    _seen_dt: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dt and _seen_dt[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dt[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dt[d.name] = d.typical

    # Collect scalar parameters in declaration order and normalize param slot numbers
    scalar_params = [x for x in params if x.node.op == "param"]
    for idx, sp in enumerate(scalar_params):
        sp.node.attr = idx
    _FLEX_AUX_TENSORS = frozenset({"kv_num_blocks", "kv_indices", "doc_id", "key_mask", "head_bias", "score_bias"})
    extra_tensor_params = []
    for x in params:
        if x is not q_p and x is not k_p and x is not v_p and x.node.op != "param":
            if x.name in _FLEX_AUX_TENSORS:
                extra_tensor_params.append(x)
            else:
                raise EmitError("E-TYPE", f"unexpected tensor parameter {x.name!r} in GQA prefill attention", where,
                                "pass q, k, v and scalar parameters (q_offset, [window,] scale)")

    def _check_attn_spec(sp: Spec, w: Where | None, role: str) -> Spec:
        if sp.kind == "block":
            sp.bs.realisable(w, role)
        return sp

    q_t = Tensor(q_p.name, _check_attn_spec(q_p.spec, q_p.spec.where or where, "input"), "input", where)
    k_t = Tensor(k_p.name, _check_attn_spec(k_p.spec, k_p.spec.where or where, "input"), "input", where)
    v_t = Tensor(v_p.name, _check_attn_spec(v_p.spec, v_p.spec.where or where, "input"), "input", where)
    extra_ts = tuple(
        Tensor(ep.name, _check_attn_spec(ep.spec, ep.spec.where or where, "input"), "input", where)
        for ep in extra_tensor_params
    )
    sc_ts = [
        Tensor(sp.name, _check_attn_spec(sp.spec, sp.spec.where or where, "input"), "input", where)
        for sp in scalar_params
    ]
    o_t = Tensor("o", _check_attn_spec(o_spec.type[t_dim, hq_dim, d_dim], o_spec.where or rw, "output"), "output", o_spec.where or rw)
    lse_t = (
        Tensor("lse", _check_attn_spec(lse_spec.type[t_dim, hq_dim], lse_spec.where or rw, "output"), "output", lse_spec.where or rw)
        if lse_spec is not None else None
    )

    g = build_prefill_attention_graph(
        name=name,
        target=target,
        where=where,
        dim_list=dim_list,
        q_tensor=q_t,
        k_tensor=k_t,
        v_tensor=v_t,
        scalar_tensors=sc_ts,
        o_tensor=o_t,
        lse_tensor=lse_t,
        score_body=score_body,
        softmax_order=softmax_order,
        p_round_bf16=p_round_bf16,
        pins_list=[(e[0], e[1], where) for e in pins],
        sugar=_safe_source(f),
        extra_tensors=extra_ts,
    )
    g = _apply_kernel_pins(g, pins, where)
    return Program(g)


def _build_opaque_op(f, target, name, pins, where, params, call: _expr.OpaqueCall, rw):
    """Build a typed opaque AttentionOp / ModelMacroOp ProgramGraph with real decls and zero dummy ops."""
    from .lang import Tensor
    from .graph.macro import build_opaque_op_graph

    seen = []
    for x in params:
        for d in x.spec.dims:
            if d not in seen:
                seen.append(d)
    for _oname, osp in call.out_specs:
        if not isinstance(osp, Spec):
            raise EmitError("E-TYPE", f"opaque output {_oname!r} must be a tensor Spec (e.g. BF16[R1, HQD])",
                            call.where or rw, "pass typed Specs for every opaque output")
        for d in osp.dims:
            if d not in seen:
                seen.append(d)
    dim_list = sorted(seen, key=lambda d: d.seq)
    _seen_dt: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dt and _seen_dt[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dt[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dt[d.name] = d.typical

    for x in params:
        if x.spec.kind == "block":
            x.spec.bs.realisable(x.spec.where or where, "input")
    for _onm, osp in call.out_specs:
        if osp.kind == "block":
            osp.bs.realisable(call.where or rw, "output")
    in_tensors = [Tensor(x.name, x.spec, "input", where) for x in params]
    out_tensors = [Tensor(onm, osp, "output", call.where or rw) for onm, osp in call.out_specs]
    g = build_opaque_op_graph(
        name=name,
        target=target,
        where=where,
        dim_list=dim_list,
        in_tensors=in_tensors,
        out_tensors=out_tensors,
        call=call,
        pins_list=[(e[0], e[1], where) for e in pins],
        sugar=_safe_source(f),
    )
    g = _apply_kernel_pins(g, pins, where)
    return Program(g)


def _build_pre_mapped_product(f, target, name, pins, where, params, tr, out, rw):
    """Build a pure data-flow pre-mapped product ProgramGraph (e.g. rms_gemv, rms_swiglu_gemv: Step 5b)."""
    from .lang import Tensor
    from .graph.product import build_pre_mapped_product_graph

    if not isinstance(out, dict) or len(out) != 1:
        raise EmitError("E-TYPE", "pre-mapped product must return a single-entry output dict", rw,
                        'return {"y": BF16(...)}')
    (out_name, out_spec), = out.items()
    if isinstance(out_spec, StoreSpec) and out_spec.norm_const:
        raise EmitError("E-TYPE", f"output {out_name!r}: norm_const={out_spec.norm_const!r} is only supported on NVFP4_RNE GEMM outputs",
                        out_spec.where or rw, "use NVFP4_RNE(..., norm_const=...) in a GEMM program")
    if not isinstance(out_spec, StoreSpec) or not isinstance(out_spec.value, _expr.Proxy):
        raise EmitError("E-TYPE", f"output {out_name!r} must store a typed expression", rw,
                        f'return {{{out_name!r}: BF16(...)}}')

    pre_node, w_param, pw = tr.pre_product
    post_node = out_spec.value.node

    # Find primary 2-D input tensor feeding pre_node (must share reduction dim K with w_param)
    k_dim = w_param.spec.dims[1]
    n_dim = w_param.spec.dims[0]
    x_param = next(
        (p for p in params if p is not w_param and p.spec.kind == "data" and len(p.spec.dims) == 2 and p.spec.dims[1] == k_dim),
        None,
    )
    if x_param is None:
        raise EmitError("E-EXTENT", f"pre-mapped product requires a 2-D input sharing reduction dim {k_dim} with {w_param.name}",
                        pw, f"declare x: BF16[R1, {k_dim}]")
    m_dim = x_param.spec.dims[0]

    # Output shape: if post_node uses half_lo/half_hi (splits N2 -> N), pick the declared N dim if present else n_dim
    uses_half = any(nd.op in ("half_lo", "half_hi") for nd in _expr.nodes_of(post_node))
    seen = []
    for p in params:
        for d in p.spec.dims:
            if d not in seen:
                seen.append(d)
    if isinstance(out_spec.type, Spec) and out_spec.type.dims:
        for d in out_spec.type.dims:
            if d not in seen:
                seen.append(d)
        out_dims = tuple(out_spec.type.dims)
        out_tensor_spec = out_spec.type
    else:
        out_dims = (m_dim, n_dim)
        out_tensor_spec = out_spec.type[out_dims[0], out_dims[1]]
    dim_list = sorted(seen, key=lambda d: d.seq)
    _seen_dt: dict[str, int | None] = {}
    for d in dim_list:
        if d.name in _seen_dt and _seen_dt[d.name] != d.typical:
            raise EmitError(
                "E-DIM",
                f"dim {d.name!r} declared twice with different extents ({_seen_dt[d.name]} vs {d.typical})",
                d.where or where,
                f"use one Dim object for {d.name} or give distinct names",
            )
        _seen_dt[d.name] = d.typical

    scalar_params = [p for p in params if p.node.op == "param"]
    for idx, sp in enumerate(scalar_params):
        sp.node.attr = idx

    for p in params:
        if p.spec.kind == "block":
            p.spec.bs.realisable(p.spec.where or where, "input")
    if out_tensor_spec.kind == "block":
        out_tensor_spec.bs.realisable(out_spec.where or rw, "output")
    in_tensors = [Tensor(p.name, p.spec, "input", where) for p in params]
    out_tensor = Tensor(out_name, out_tensor_spec, "output", out_spec.where or rw)
    g = build_pre_mapped_product_graph(
        name=name,
        target=target,
        where=where,
        dim_list=dim_list,
        in_tensors=in_tensors,
        w_name=w_param.name,
        x_name=x_param.name,
        out_tensor=out_tensor,
        pre_node=pre_node,
        post_node=post_node,
        pins_list=[(e[0], e[1], where) for e in pins],
        sugar=_safe_source(f),
    )
    g = _apply_kernel_pins(g, pins, where)
    return Program(g)
