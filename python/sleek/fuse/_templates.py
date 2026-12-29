# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""fuse's kernel templates: one map template and one row template, plain CuTe DSL
kernels, compiled and stored by `sleek.kernels` (the stack's compile options;
the key: the serialised tree, this package's closure, the toolchain).

- **map**: one thread per element of the flattened inputs; a row operand is read at `index // n_cols`.
- **row**: one warp per row (4 rows a block). The row reductions of the tree, in order, each a pass over the row (lane `l` takes
  columns `l, l + 32, ...`, then a butterfly over the warp): their values are the row's, broadcast where the tree uses them; then a
  pass writing the elementwise root, or lane 0 writing the row's value. A reduction over everything is two row passes (fuse.py).

Every value is computed in float32 (16-bit inputs are converted where they are loaded: the tree's widening `cast` is that
conversion), and rounded once where it is stored, or where `round_to` is written (the dtype rule, sleek/dsl/_core/expr.py). The kernels take a fixed signature (4 full-size inputs, 2 row operands, the output, 2 run-time
scalars, rows, columns, the element count, an auxiliary float32: the element count a mean over everything divides by); unused slots
get a 1-element float32 tensor. Inputs are contiguous and flattened. `pdl=True` (the decode-chain question): the launch carries
programmatic dependent launch, and the kernel waits on its predecessor (`griddepcontrol.wait`) before any load, then lets its own
dependents launch.
"""
from __future__ import annotations

import json

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

import sleek._kernel_store as sk

from ._fuse import MAXF, MAXR

DT = {"float32": cutlass.Float32, "bfloat16": cutlass.BFloat16, "float16": cutlass.Float16}
THREADS = 256
WARPS = 4
INF = float("inf")


def _min_max(op, x, y, tie=True):
    """IEEE minimumNumber / maximumNumber (a NaN loses, -0 < +0), the tree's min/max: the device's min/max, then the
    ordered zero at a tie of zeros (as sleek/dsl/_core/expr.py's min_max_fix prints it for a GEMM epilogue; the
    instruction alone returns either zero at a tie: evidence/minmax-zero-sign.md). ``tie``: both operands may be zeros."""
    m = cute.math.max(x, y) if op == "max" else cute.math.min(x, y)
    if not tie:
        return m
    z = (x + y) if op == "max" else -((-x) + (-y))
    return cutlass.select_(m == Float32(0.0), cutlass.select_(x == y, z, m), m)


def _zero_tie(nodes, args):
    """Whether both operands may be zeros: no operand is a nonzero literal (expr.zero_tie on the serialised tree)."""
    return not any(nodes[j][0] == "lit" and float.fromhex(nodes[j][3]) != 0.0 for j in args)


def _value(nodes, i, env, memo):
    """The DSL value of node i (trace time: Python recursion that emits the kernel's arithmetic)."""
    if i in memo:
        return memo[i]
    op, dtype, kind, attr, args = nodes[i]
    if i in env["red"]:
        v = env["red"][i]
    elif op == "in":
        v = env["full"][attr][env["idx"]].to(Float32)
    elif op == "row":
        v = env["row"][attr][env["row_idx"]].to(Float32)
    elif op == "param":
        v = env["p"][attr]
    elif op == "lit":
        v = Float32(float.fromhex(attr))
    elif op == "ncols":
        v = Float32(env["ncols"])
    elif op == "numel":
        v = Float32(env["total"])
    elif op == "aux":
        v = env["aux"]
    else:
        a = [_value(nodes, j, env, memo) for j in args]
        if op == "add":
            v = a[0] + a[1]
        elif op == "sub":
            v = a[0] - a[1]
        elif op == "mul":
            v = a[0] * a[1]
        elif op == "div":
            v = a[0] / a[1]
        elif op == "neg":
            v = -a[0]
        elif op in ("min", "max"):
            v = _min_max(op, a[0], a[1], _zero_tie(nodes, args))
        elif op == "abs":
            v = cute.math.abs(a[0])
        elif op == "exp":
            v = cute.math.exp(a[0], fastmath=False)
        elif op == "log":
            v = cute.math.log(a[0], fastmath=False)
        elif op == "sqrt":
            v = cute.math.sqrt(a[0], fastmath=False)
        elif op == "rsqrt":
            v = cute.math.rsqrt(a[0], fastmath=False)
        elif op == "tanh":
            v = cute.math.tanh(a[0], fastmath=False)
        elif op == "erf":
            v = cute.math.erf(a[0])                   # as the GEMM epilogue prints it
        elif op == "cast":
            v = a[0]                                  # a widening: the load already converted to float32
        elif op == "round":
            v = a[0].to(DT[attr]).to(Float32)         # round_to: the one written rounding
        elif op == "lt":
            v = a[0] < a[1]
        elif op == "le":
            v = a[0] <= a[1]
        elif op == "eq":
            v = a[0] == a[1]
        elif op == "ne":
            v = a[0] != a[1]
        elif op == "where":
            v = cutlass.select_(a[0], a[1], a[2])
        elif op == "bcast":
            v = a[0]
        else:
            raise NotImplementedError(f"the templates do not emit {op!r} here (a reduction belongs to the row template)")
    memo[i] = v
    return v


def _init(op):
    return Float32(0.0) if op in ("rsum", "rmean") else Float32(-INF) if op == "rmax" else Float32(INF)


def _combine(op, acc, v):
    if op in ("rsum", "rmean"):
        return acc + v
    return _min_max("max" if op == "rmax" else "min", acc, v)


def _warp(op, acc):
    if op in ("rsum", "rmean"):
        return cute.arch.warp_reduction_sum(acc)
    m = "max" if op == "rmax" else "min"
    return cute.arch.warp_reduction(acc, lambda x, y: _min_max(m, x, y))


class _Spec:
    """The compile-time description a template reads: nodes, root, the output dtype, the row reductions in order."""

    def __init__(self, canon: str, slots: tuple):
        c = json.loads(canon)
        self.nodes = [tuple(n) for n in c["nodes"]]
        self.root = c["roots"][0]
        self.root_kind = self.nodes[self.root][2]
        self.out_dtype = c["out"]
        self.reds = [(i, n[0], n[4][0]) for i, n in enumerate(self.nodes) if n[0] in ("rsum", "rmax", "rmin", "rmean")]
        self.slots = slots                    # (dtype per full slot, dtype per row slot)


def _env(full, row, p, idx, row_idx, ncols, total, aux, red):
    return {"full": full, "row": row, "p": p, "idx": idx, "row_idx": row_idx, "ncols": ncols, "total": total, "aux": aux, "red": red}


class MapKernel:
    def __init__(self, spec, pdl=False):
        self.s, self.pdl = spec, pdl

    @cute.jit
    def __call__(self, a0: cute.Tensor, a1: cute.Tensor, a2: cute.Tensor, a3: cute.Tensor, r0: cute.Tensor, r1: cute.Tensor,
                 out: cute.Tensor, p0: Float32, p1: Float32, n_rows: Int32, n_cols: Int32, total: Int32, aux: Float32, stream):
        self.kernel(a0, a1, a2, a3, r0, r1, out, p0, p1, n_rows, n_cols, total, aux).launch(
            grid=[(total + THREADS - 1) // THREADS, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, a0: cute.Tensor, a1: cute.Tensor, a2: cute.Tensor, a3: cute.Tensor, r0: cute.Tensor, r1: cute.Tensor,
               out: cute.Tensor, p0: Float32, p1: Float32, n_rows: Int32, n_cols: Int32, total: Int32, aux: Float32):
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * THREADS + tidx
        if i < total:
            env = _env([a0, a1, a2, a3], [r0, r1], [p0, p1], i, i // n_cols, n_cols, total, aux, {})
            out[i] = _value(self.s.nodes, self.s.root, env, {}).to(DT[self.s.out_dtype])


class RowKernel:
    def __init__(self, spec, pdl=False):
        self.s, self.pdl = spec, pdl

    @cute.jit
    def __call__(self, a0: cute.Tensor, a1: cute.Tensor, a2: cute.Tensor, a3: cute.Tensor, r0: cute.Tensor, r1: cute.Tensor,
                 out: cute.Tensor, p0: Float32, p1: Float32, n_rows: Int32, n_cols: Int32, total: Int32, aux: Float32, stream):
        self.kernel(a0, a1, a2, a3, r0, r1, out, p0, p1, n_rows, n_cols, total, aux).launch(
            grid=[(n_rows + WARPS - 1) // WARPS, 1, 1], block=[WARPS * 32, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, a0: cute.Tensor, a1: cute.Tensor, a2: cute.Tensor, a3: cute.Tensor, r0: cute.Tensor, r1: cute.Tensor,
               out: cute.Tensor, p0: Float32, p1: Float32, n_rows: Int32, n_cols: Int32, total: Int32, aux: Float32):
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        row = bidx * WARPS + tidx // 32
        if row < n_rows:
            red = {}
            full, rows, ps = [a0, a1, a2, a3], [r0, r1], [p0, p1]
            base = row * n_cols
            stop = cutlass.min(n_cols, total - base)          # a reduction over everything: its last chunk may be short
            for r in cutlass.range_constexpr(len(self.s.reds)):
                node, op, child = self.s.reds[r]
                acc = _init(op)
                for j in cutlass.range(lane, stop, 32):
                    v = _value(self.s.nodes, child, _env(full, rows, ps, base + j, row, n_cols, total, aux, red), {})
                    acc = _combine(op, acc, v)
                acc = _warp(op, acc)
                if cutlass.const_expr(op == "rmean"):
                    acc = acc / Float32(n_cols)
                red[node] = acc
            if cutlass.const_expr(self.s.root_kind == "full"):
                for j in cutlass.range(lane, stop, 32):
                    env = _env(full, rows, ps, base + j, row, n_cols, total, aux, red)
                    out[base + j] = _value(self.s.nodes, self.s.root, env, {}).to(DT[self.s.out_dtype])
            else:
                if lane == 0:
                    env = _env(full, rows, ps, base, row, n_cols, total, aux, red)
                    out[row] = _value(self.s.nodes, self.s.root, env, {}).to(DT[self.s.out_dtype])


def _fake(dtype):
    return cute.runtime.make_fake_tensor(DT[dtype], (cute.sym_int(),), stride=(1,), assumed_align=4 if dtype == "float32" else 2)


def _compile(kernel_cls, canon, slots, pdl):
    spec = _Spec(canon, slots)
    full = [_fake(d) for d in slots[0]] + [_fake("float32") for _ in range(MAXF - len(slots[0]))]
    row = [_fake(d) for d in slots[1]] + [_fake("float32") for _ in range(MAXR - len(slots[1]))]
    return sk.compile(kernel_cls(spec, pdl), *full, *row, _fake(spec.out_dtype), Float32(0), Float32(0), Int32(1), Int32(1), Int32(1),
                      Float32(0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi")


@sk.cached
def compile_map(canon: str, slots: tuple, pdl: bool = False):
    """The map template for a serialised tree (`_fuse.serial`, as JSON) and its slots' dtypes."""
    return _compile(MapKernel, canon, slots, pdl)


@sk.cached
def compile_row(canon: str, slots: tuple, pdl: bool = False):
    """The row template for a serialised tree and its slots' dtypes."""
    return _compile(RowKernel, canon, slots, pdl)
