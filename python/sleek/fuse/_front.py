# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`fuse` as a front for sleek.dsl's programs without a product ( section 6).

A trace whose tree a map, row or reduction program takes becomes that program:

- its arguments by role, in call order: a full-size argument ``T[R, C]``, a row operand ``T[R]``, a Python number
  ``F32.scalar`` (``a0``, ``a1``, ...); R is the product of the call's shape but its last extent, C the last extent;
- the traced tree as its one epilogue value, stored into ``out``: ``T[R, C]`` (a full-size value) or ``T[R]`` (a row
  value), T the call's output dtype (rule 4), rounded once by the store;
- the plan's defaults (lane l reduces elements l, l + 32, ..., a product under a row sum contracted into one fma, then a
  butterfly 16 -> 1);
- built and stored by `sleek.hosted` (the DSL's own compile in a fresh process, GPU hidden) from a one-program catalog
  written beside the store, and launched with one C call on the current stream.

Its key, in this process and in the store, is (the program hash, the plan hash): two lambdas with the same tree, roles
and dtypes share one program and one object. Such a program has no baseline (no recorded GPU check of its PTX), so
`sleek.hosted` launches it as unverified, which it says once per program and process and writes to an open run log;
tests/fuse checks every result against the interpreter's bound.

A tree no such program takes keeps the template route (fuse/_templates.py), and ``route`` says why: a row max or min, a
reduction over everything (two passes), PDL, or a shape the object's extent rules refuse (a map's row length must be a
multiple of its elements per thread).
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

from sleek.dsl._core.base import TARGETS, DType, EmitError, dt

from ..dsl._core import expr as T

NAME = "fused"
_DTYPES = {d.name: d for d in vars(dt).values() if isinstance(d, DType)}
_lock = threading.Lock()
_PROGRAMS: dict = {}          # (tree key, serialised tree, roles, dtypes) -> (program key, spec) or (None, why)
_SHAPES: dict = {}            # (program key, R, C) -> None or the extent rule's refusal


def _resolve_target(target: str | None = None) -> str:
    """Resolve active CUDA target via ``sleek.hosted.resolve_target`` (never hardcoded)."""
    from sleek.hosted import resolve_target

    return resolve_target(target, fallback="sm_120a")


def why_not(t, pdl=False, *, target: str | None = None):
    """None when a program without a product takes the trace's tree; else why it keeps the template route."""
    if pdl:
        tgt_name = _resolve_target(target)
        tgt = TARGETS.get(tgt_name)
        if tgt is None or not tgt.has("pdl"):
            return f"pdl=True: target {tgt_name!r} does not support programmatic dependent launch"
    if t.template not in ("map", "row"):
        return "a reduction over everything: two passes (the template route's split)"
    ops = {n[0] for n in t.canon["nodes"]}
    if ops & {"rmax", "rmin"}:
        return "a row max or min: the row and reduction programs reduce by sum and mean"
    if ops & set(T.INTERNAL):
        return f"a node only a derivative or a two-pass split makes ({', '.join(sorted(ops & set(T.INTERNAL)))})"
    if not t.shape:
        return "a zero-dimensional call"
    return None


def spec_of(t, *, pdl: bool = False, target: str | None = None) -> dict:
    """What the program is built from (JSON): the arguments' roles and dtypes, the tree, the output's dtype and kind."""
    args = [[role, t.slots[0][slot] if role == "full" else t.slots[1][slot] if role == "row" else "float32"]
            for role, slot in t.roles]
    out = {"args": args, "nodes": t.canon["nodes"], "root": t.canon["roots"][0], "out": t.out_dtype,
           "kind": t.out_kind, "target": _resolve_target(target)}
    if pdl:
        out["pdl"] = True
    return out


def program_from_spec(spec, name=NAME, *, target: str | None = None):
    """Build a graph-backed ``Program`` directly from a traced fuse spec via ``pgraph.build_free_graph``."""
    from sleek.dsl._core.base import Where
    from sleek.dsl._core.graph.free import _infer_free_roles, build_free_graph
    from sleek.dsl._core.lang import F32, Dim, Program, Tensor, TensorType, Value

    w = Where.here()
    R, C = Dim("R", None, w), Dim("C", None, w)
    ins = []
    for k, (role, d) in enumerate(spec["args"]):
        sp = (
            TensorType(_DTYPES[d])[R, C]
            if role == "full"
            else TensorType(_DTYPES[d])[R]
            if role == "row"
            else F32.scalar
        )
        ins.append(Tensor(f"a{k}", sp, "input", w))
    o_ty = TensorType(_DTYPES[spec["out"]])
    out_t = Tensor("out", o_ty[R, C] if spec["kind"] == "full" else o_ty[R], "output", w)
    all_tensors = ins + [out_t]

    shape, kinds, batch_dim = _infer_free_roles(ins, all_tensors, w)
    roles = [r for r, _ in spec["args"]]

    def body(*proxies):
        by = {"full": [], "row": [], "param": []}
        for r, px in zip(roles, proxies):
            by[r].append(px.node)
        built = []
        for op, d, kind, attr, args in spec["nodes"]:
            if op in ("in", "row", "param"):
                n = by["full" if op == "in" else op][attr]
            else:
                at = float.fromhex(attr) if op == "lit" else _DTYPES[d].cutlass if op in ("cast", "round") else attr
                n = T.Node(op, [built[i] for i in args], _DTYPES[d], kind, at, None)
            built.append(n)
        return {"value": T.Proxy(built[spec["root"]])}

    roots, _ = T.trace(body, [(t.name, t.spec.dtype) for t in ins], kinds)
    node = roots["value"]
    scalars = [t for t, kd in zip(ins, kinds) if kd == "param"]
    used = {n.attr[1] for n in T.nodes_of(node) if n.op in ("in", "row", "col")}
    used |= {scalars[n.attr].name for n in T.nodes_of(node) if n.op == "param"}
    val = Value("value", node, tuple(t for t in ins if t.name in used), w)
    flags = {"column": None, "parity": None, "total": False, "cta": False, "bins": False, "mean": False}
    eff_target = _resolve_target(target if target is not None else spec.get("target"))
    pins_list = [({"pdl": True}, "sleek.fuse pdl=True", w)] if spec.get("pdl") else []
    g = build_free_graph(
        name=name,
        target=eff_target,
        where=w,
        dim_list=[R, C],
        tensors=all_tensors,
        shape=shape,
        batch_dim=batch_dim,
        epi_inputs=tuple(ins),
        values_dict={"value": val},
        store_items=[(val, out_t, w, flags)],
        inplace_pairs=[],
        domains_dict={},
        pins_list=pins_list,
    )
    return Program(g)


_CATALOG = '''"""One traced tree as a program without a product (written by sleek.fuse): the catalog sleek.hosted
builds it from. Program hash {core}, plan hash {plan}."""
import json

from sleek.fuse._front import program_from_spec

SPEC = json.loads({spec!r})
PROGRAMS = {{"{name}": lambda: program_from_spec(SPEC)}}


def program(name, form=None):
    return PROGRAMS[name]()


def names():
    return list(PROGRAMS)
'''


def catalogs():
    from .._kernel_store import store
    return Path(store().root) / "fuse"


def program_key(t, *, pdl: bool = False, target: str | None = None):
    """(the program key "program hash:plan hash", its spec), or (None, why the template route keeps the tree). Writes
    nothing."""
    eff_target = _resolve_target(target)
    k = (t.key, t.canon_json, tuple(t.roles), t.slots, bool(pdl), eff_target)
    with _lock:
        got = _PROGRAMS.get(k)
    if got is not None:
        return got
    from sleek.dsl._core.plan.core import make_plan
    spec = spec_of(t, pdl=bool(pdl), target=eff_target)
    try:
        plan = make_plan(program_from_spec(spec))
    except EmitError as e:
        got = (None, f"{e.code}: {e.message}")
    else:
        got = (f"{plan['program.core']}:{plan.hash()}", spec)
    with _lock:
        _PROGRAMS[k] = got
    return got


def catalog(key, spec):
    """The one-program catalog sleek.hosted builds the program from, written once beside the store."""
    path = catalogs() / f"{key.replace(':', '-')}.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        core, ph = key.split(":")
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(_CATALOG.format(core=core, plan=ph, spec=json.dumps(spec, sort_keys=True), name=NAME))
        os.replace(tmp, path)
    return path


def kernel(path):
    import sleek.hosted
    return sleek.hosted.verify_local_kernel(
        NAME,
        str(path),
        check_summary="sleek.fuse explicit compile local lint verification",
    )


def refusal(key, path, rows, cols):
    """None when the program's object takes R x C, else its extent rule's text (the object is built on first use)."""
    k = (key, rows, cols)
    if k not in _SHAPES:
        _SHAPES[k] = kernel(path).refusal(R=rows, C=cols)
    return _SHAPES[k]


class Launch:
    """A prepared call of the program's object: arguments bound (allocation and the manifest's checks done), so that
    `run()` only launches (graph capture)."""

    def __init__(self, t, path, args, out, lib):
        """`out`: the caller's output tensor, or None (allocated in `lib`, the arguments' library)."""
        S = t.shape
        cols = S[-1]
        rows = math.prod(S[:-1])
        shape = S if t.out_kind == "full" else S[:-1]
        self.out = out if out is not None else lib.empty(shape, t.out_dtype)
        tensors = {}
        for k, (a, (role, _)) in enumerate(zip(args, t.roles)):
            tensors[f"a{k}"] = (a.reshape(rows, cols) if role == "full" else a.reshape(rows) if role == "row"
                                else float(a))
        tensors["out"] = self.out.reshape(rows, cols) if t.out_kind == "full" else self.out.reshape(rows)
        self._run = kernel(path).prepare(**tensors) if rows * cols else None

    def run(self):
        if self._run is not None:
            self._run()
        return self.out
