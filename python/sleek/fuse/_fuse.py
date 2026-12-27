# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`fuse(fn)`: a Python callable traced into sleek.dsl's expression tree, keyed by its canonical
text, emitted through a template, compiled and stored by `sleek.kernels`, and launched (the kernel templates's prototype, moved into Sleek).

    f = fuse(lambda x, y: ex.where(x > 0.0, x * y, 0.0))
    z = f(x, y)                   # Sleek or torch tensors on the GPU (contiguous); a Python number argument is a run-time scalar

Arguments: the first tensor sets the call's shape S. A tensor of shape S is a full-size input; one of shape S[:-1] (or S[:-1] + (1,))
is a row operand, broadcast along the last axis. A Python number is a run-time scalar (`ex.param`). The result's shape: S, S[:-1] for
a row result (a reduction over the last axis), or (1,) for a reduction over everything.

The dtype rule is the tree's (sleek/dsl/_core/expr.py): arithmetic is FP32, a 16-bit input widens where it enters arithmetic (the
same node f32(x) makes), a Python number is an FP32 constant, and the store rounds once to the output's dtype. The output's dtype
(rule 4): the float inputs' when they share one; when they differ, `out=` (a tensor, or a dtype) is required.

Every call traces (cheap: the tree is small, and nodes record no source line inside a trace) and computes the key: the tree's
canonical text (the plan hash's text in sleek.dsl), the inputs' roles, dtypes and ranks, the template and the output dtype. The
process keeps one kernel per key, so two callables with the same tree share it, and a callable whose captured value changed gets
the kernel of its new tree. The store under it is `sleek.kernels.cached`'s (the serialised tree, the templates' closure, the
toolchain).

before the templates, the front (fuse/_front.py). A tree a map, row or reduction program takes (no row max or min,
no reduction over everything, no PDL) becomes that program, planned with its defaults, built and stored by sleek.hosted and
keyed by (the program hash, the plan hash); `Fused.route` names the route each call took, and why a tree stayed on the
templates.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time

from sleek.dsl._core.base import EmitError, Where, dt
from sleek.dsl._core.expr import Node, Proxy, Trace, _dtype_of

from ..dsl._core import expr as T
from . import _front

FLOATS = (dt.f32, dt.bf16, dt.f16)
MAXF, MAXR, MAXP = 4, 2, 2          # the templates' full-size input, row operand and run-time scalar slots


class ShapeError(ValueError):
    """An argument the templates cannot take (the message names what they take)."""


def _err(code, msg, fix):
    return EmitError(code, msg, Where.here(), fix)


def _dname(t) -> str:
    d = t.dtype
    return getattr(d, "name", None) if not str(d).startswith("torch.") else str(d)[len("torch."):]


def _is_tensor(a) -> bool:
    return hasattr(a, "shape") and hasattr(a, "dtype") and not isinstance(a, (int, float))


def _reach(nodes, start, stop=None):
    """Indices reachable from `start` in a serialised node list, not descending below `stop`."""
    seen, todo = set(), [start]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        if i != stop:
            todo.extend(nodes[i][4])
    return seen


def template_of(root: Node) -> str:
    """map (elementwise, row operands allowed), row (row reductions, then the root over the same row), all (one reduction over
    everything, with only scalar operations above it: two row passes)."""
    nodes = T.nodes_of(root)
    alls = [n for n in nodes if n.op in T.ALLRED]
    if alls:
        if len(alls) > 1:
            raise NotImplementedError("more than one reduction over everything: fuse's templates fuse one; call fuse once per "
                                      "reduction")
        sub = {id(n) for n in T.nodes_of(alls[0].args[0])}
        if any(n.op in T.ROWRED or n.op in ("row", "ncols") for n in nodes if id(n) in sub):
            raise NotImplementedError("a reduction over everything of an expression with row reductions or row operands: the "
                                      "two passes cut the input into their own rows")
        if any(n.kind != "scalar" for n in nodes if id(n) not in sub and n is not alls[0]):
            raise NotImplementedError("a reduction over everything used by an elementwise operation: it needs the whole input first; "
                                      "fuse the reduction alone and pass its value as a run-time scalar")
        return "all"
    if root.kind == "scalar":
        raise _err("E-EXPR-RESULT", "the result depends on no tensor argument", "return an expression of a tensor argument")
    if any(n.op in T.ROWRED for n in nodes):
        return "row"
    if root.kind == "row":
        raise NotImplementedError("a row result without a reduction: write it over the row operand's own shape")
    return "map"


def serial(root: Node, template: str, out: str) -> dict:
    """The tree as the templates read it: [op, dtype, kind, attr, argument indices] per node (attr: an input's slot, a literal as
    a hex float, a run-time scalar's slot, a cast's or round_to's dtype, a broadcast's kind), the root, the template, the output
    dtype."""
    order = T.nodes_of(root)
    index = {id(n): i for i, n in enumerate(order)}

    def attr(n):
        if n.op in ("in", "row"):
            return n.attr[0]
        if n.op == "lit":
            return float(n.attr).hex()
        if n.op in ("cast", "round"):
            return n.dtype.name
        return n.attr
    return {"nodes": [[n.op, n.dtype.name, n.kind, attr(n), [index[id(a)] for a in n.args]] for n in order],
            "roots": [index[id(root)]], "template": template, "out": out}


def all_split(total: int) -> tuple:
    """A reduction over everything: rows of C elements (a multiple of 32, at least 1024), R = ceil(total / C) partials (<= 4096)."""
    from ..dsl._oracle.interp import row_split
    return row_split(total)


def split_all(canon: dict) -> tuple:
    """The two passes of a reduction over everything, as serialised trees for the row template: pass 1 reduces rows of C elements
    of the expression under the reduction into float32 partials; pass 2 reduces the partials (one row) and applies the scalar
    operations above it (a mean divides by `aux`, the element count)."""
    nodes, root = canon["nodes"], canon["roots"][0]
    a = next(i for i, n in enumerate(nodes) if n[0].startswith("all_"))
    op = nodes[a][0][4:]
    rop = "rsum" if op in ("sum", "mean") else "r" + op
    child = nodes[a][4][0]
    sub = sorted(_reach(nodes, child))
    m1 = {i: k for k, i in enumerate(sub)}
    p1 = [[n[0], n[1], n[2], n[3], [m1[j] for j in n[4]]] for n in (nodes[i] for i in sub)]
    p1.append([rop, "float32", "row", None, [m1[child]]])
    p2 = [["in", "float32", "full", 0, []], [rop, "float32", "row", None, [0]]]
    red = 1
    if op == "mean":
        p2 += [["aux", "float32", "scalar", None, []], ["div", "float32", "row", None, [1, 2]]]
        red = 3
    post = sorted(_reach(nodes, root, stop=a) - {a})
    m2 = {a: red}
    for i in post:
        m2[i] = len(p2)
        n = nodes[i]
        p2.append([n[0], n[1], n[2], n[3], [m2[j] for j in n[4]]])
    return ({"nodes": p1, "roots": [len(p1) - 1], "template": "row", "out": "float32", "of": canon},
            {"nodes": p2, "roots": [m2[root]], "template": "row", "out": canon["out"], "of": canon})


class Traced:
    """One call's trace: the tree, its key, and what the launch needs."""
    __slots__ = ("root", "canon", "canon_json", "tree_text", "key", "template", "shape", "roles", "params", "slots", "out_kind",
                 "out_dtype", "t_trace", "t_key")


def _out_dtype(dtypes, out):
    """Rule 4: `out`'s dtype if given, else the float inputs' shared dtype; when they differ, `out=` is required."""
    if out is not None:
        d = _dtype_of(_dname(out) if _is_tensor(out) else out)
        if d not in FLOATS:
            raise _err("E-EXPR-TYPE", f"out= of {d}: fuse stores {', '.join(x.name for x in FLOATS)}", "out=dt.bf16 (or a tensor)")
        return d
    names = sorted({d.name for _, d in dtypes})
    if len(names) == 1:
        return dtypes[0][1]
    listed = ", ".join(f"argument {k} ({d.name})" for k, d in dtypes)
    raise _err("E-EXPR-OUT", f"the float inputs' dtypes differ ({listed}): no promotion chooses the output's dtype",
               f"pass out= (a tensor, or a dtype: out={names[0]!r})")


def trace(fn, args, out=None) -> Traced:
    t0 = time.perf_counter()
    tensors = [a for a in args if _is_tensor(a)]
    if not tensors:
        raise ShapeError("no tensor argument: the call's shape comes from its first tensor")
    S = tuple(tensors[0].shape)
    proxies, inputs, roles, full, rows, dtypes = [], [], [], [], [], []
    with Trace(maxp=MAXP) as tr:
        for k, a in enumerate(args):
            if _is_tensor(a):
                name = _dname(a)
                d = _dtype_of(name) if name in ("float32", "bfloat16", "float16") else None
                if d is None:
                    raise _err("E-EXPR-DTYPE", f"argument {k}: dtype {name}: fuse takes float32, bfloat16, float16",
                               "pass a float tensor")
                sh = tuple(a.shape)
                if not a.is_contiguous():
                    raise ShapeError(f"argument {k} is not contiguous: pass x.contiguous()")
                if sh == S:
                    role, slot = "full", len(full)
                    full.append(d.name)
                elif len(S) >= 1 and sh in (S[:-1], S[:-1] + (1,)):
                    role, slot = "row", len(rows)
                    rows.append(d.name)
                else:
                    raise ShapeError(f"argument {k} has shape {sh}; the call's shape is {S} (its first tensor): a full-size input has "
                                     f"shape {S}, a row operand {S[:-1]} or {S[:-1] + (1,)}")
                if len(full) > MAXF or len(rows) > MAXR:
                    raise ShapeError(f"more than {MAXF} full-size inputs or {MAXR} row operands: the templates' slots")
                leaf = "in" if role == "full" else "row"
                proxies.append(Proxy(Node(leaf, (), d, role, (slot, f"{leaf}{slot}"))))
                inputs.append([role, d.name, len(sh), True])
                roles.append((role, slot))
                dtypes.append((k, d))
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                proxies.append(tr.param(a))
                inputs.append(["param"])
                roles.append(("param", len(tr.params) - 1))
            else:
                raise _err("E-EXPR-TYPE", f"argument {k}: {type(a).__name__}: a tensor or a Python number", "pass a tensor or a "
                           "Python number")
        root = fn(*proxies)
    if not isinstance(root, Proxy):
        raise _err("E-EXPR-RESULT", f"the callable returned {type(root).__name__}: it must return a traced value",
                   "return an expression of the arguments")
    if root.dtype == dt.bool:
        raise _err("E-EXPR-BOOL", "the result is a comparison", "return ex.where(condition, 1.0, 0.0)")
    t1 = time.perf_counter()
    r = Traced()
    r.root = root.node
    r.template = template_of(root.node)
    r.out_dtype = _out_dtype(dtypes, out).name
    r.tree_text = T.canonical(root.node)
    r.canon = serial(root.node, r.template, r.out_dtype)
    r.canon_json = json.dumps(r.canon, sort_keys=True)
    r.key = hashlib.sha256(json.dumps({"tree": r.tree_text, "inputs": inputs, "template": r.template, "out": r.out_dtype},
                                      sort_keys=True).encode()).hexdigest()
    r.t_trace, r.t_key = t1 - t0, time.perf_counter() - t1
    r.shape, r.roles, r.params = S, roles, list(tr.params)
    r.slots = (tuple(full), tuple(rows))
    r.out_kind = root.node.kind
    return r


_KERNELS: dict = {}               # (the key, the serialised tree, pdl) -> the compiled kernel(s), per process


def kernels(t: Traced, pdl: bool = False):
    """The compiled kernel(s) of a trace: one per key in the process; `sleek.kernels.cached` under it."""
    k = (t.key, t.canon_json, pdl)
    got = _KERNELS.get(k)
    if got is None:
        from . import _templates as emit
        if t.template == "map":
            got = (emit.compile_map(t.canon_json, t.slots, pdl),)
        elif t.template == "row":
            got = (emit.compile_row(t.canon_json, t.slots, pdl),)
        else:
            p1, p2 = split_all(t.canon)
            got = (emit.compile_row(json.dumps(p1, sort_keys=True), t.slots, pdl),
                   emit.compile_row(json.dumps(p2, sort_keys=True), (("float32",), ()), pdl))
        _KERNELS[k] = got
    return got


class _Lib:
    """Allocation in the arguments' own library (Sleek or torch: torch is the caller's, already imported, never imported here)."""

    def __init__(self, t):
        self.torch = sys.modules.get("torch") if type(t).__module__.startswith("torch") else None
        self.device = t.device

    def empty(self, shape, dtype):
        if self.torch is not None:
            return self.torch.empty(shape, dtype=getattr(self.torch, dtype), device=self.device)
        import sleek
        return sleek.empty(*shape, dtype=getattr(sleek, dtype), device="cuda")


_DUMMY: dict = {}


def _dummy(lib: _Lib):
    k = (lib.torch is not None, str(lib.device))
    if k not in _DUMMY:
        _DUMMY[k] = lib.empty((1,), "float32")
    return _DUMMY[k]


class Launch:
    """A prepared call: the kernel(s) and their arguments (allocation done), so that `run()` only launches (graph capture)."""

    def __init__(self, t: Traced, ks, args, out=None, pdl=False):
        lib = _Lib(next(a for a in args if _is_tensor(a)))
        S = t.shape
        total = math.prod(S)
        n_cols = S[-1] if S else 1
        self.total = total
        full = [None] * len(t.slots[0])
        rows = [None] * len(t.slots[1])
        for a, (role, slot) in zip(args, t.roles):
            if role == "full":
                full[slot] = a.reshape(-1)
            elif role == "row":
                rows[slot] = a.reshape(-1)
        d = _dummy(lib)
        full += [d] * (MAXF - len(full))
        rows += [d] * (MAXR - len(rows))
        p = [float(v) for v in t.params] + [0.0] * (MAXP - len(t.params))
        shape = S if t.out_kind == "full" else S[:-1] if t.out_kind == "row" else (1,)
        self.out = out if out is not None and _is_tensor(out) else lib.empty(shape, t.out_dtype)
        flat = self.out.reshape(-1)
        if t.template in ("map", "row"):
            n_rows = total // n_cols if n_cols else 0
            self.calls = [(ks[0], (*full, *rows, flat, p[0], p[1], n_rows, n_cols, total, 0.0))]
        else:
            c, r = all_split(total)
            part = lib.empty((r,), "float32")
            self.calls = [(ks[0], (*full, *rows, part, p[0], p[1], r, c, total, 0.0)),
                          (ks[1], (part, d, d, d, d, d, flat, p[0], p[1], 1, r, r, float(total)))]
        if total == 0:
            self.calls = []

    def run(self):
        for k, a in self.calls:
            k(*a)
        return self.out


class Fused:
    """`fuse(fn)`: call it with tensors (and Python numbers: run-time scalars); `out=` a tensor or a dtype (rule 4).

    a tree a map, row or reduction program takes runs as that program (fuse/_front.py), keyed by (the program
    hash, the plan hash); any other runs on the template route. `route` says which the last call took: ("program", its
    key) or ("template", why)."""

    def __init__(self, fn, pdl=False):
        self.fn, self.pdl = fn, pdl
        self.last: Traced | None = None
        self.route: tuple | None = None

    def trace(self, *args, out=None) -> Traced:
        return trace(self.fn, args, out)

    def key(self, *args, out=None) -> str:
        """The program key ("program hash:plan hash") when a program takes the tree, else the tree's key."""
        t = self.trace(*args, out=out)
        if _front.why_not(t, self.pdl) is None:
            key, _ = _front.program_key(t, pdl=self.pdl)
            if key is not None:
                return key
        return t.key

    def _launch(self, t, args, out):
        why = _front.why_not(t, self.pdl)
        if why is None:
            key, spec = _front.program_key(t, pdl=self.pdl)
            if key is None:
                why = spec
            else:
                path = _front.catalog(key, spec)
                why = _front.refusal(key, path, math.prod(t.shape[:-1]), t.shape[-1])
                if why is None:
                    self.route = ("program", key)
                    lib = _Lib(next(a for a in args if _is_tensor(a)))
                    return _front.Launch(t, path, args, out if out is not None and _is_tensor(out) else None, lib)
        self.route = ("template", why)
        return Launch(t, kernels(t, self.pdl), args, out, self.pdl)

    def prepare(self, *args, out=None):
        t = self.last = self.trace(*args, out=out)
        return self._launch(t, args, out)

    def __call__(self, *args, out=None):
        t = self.last = trace(self.fn, args, out)
        return self._launch(t, args, out).run()


def fuse(fn, *, pdl=False) -> Fused:
    return Fused(fn, pdl)
