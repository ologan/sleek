# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`fuse`: Python callables traced into sleek.dsl's expression tree and run as one fused kernel (early M7's prototype, on the one
tree; also a front for sleek.dsl's programs without a product: a tree a map, row or reduction
program takes runs as that program, keyed by its program and plan hashes, through sleek.hosted (fuse/_front.py); any other
on the templates).

    from sleek.fuse import ex, fuse, grad
    f = fuse(lambda x: ex.tanh(x * 1.5 + 0.25) * x)     # traced on each call; one kernel per tree
    y = f(x)                                           # Sleek (or torch) CUDA tensors; a Python number argument: a run-time scalar
    dx = grad(lambda x: x / (1.0 + ex.exp(-x)))(x, dy) # the backward: another tree, one fused kernel

The tree, its dtype rule and `ex` are sleek.dsl's (sleek/dsl/_core/expr.py), the derivative is sleek/dsl/_core/grad.py, and the
reference is sleek.dsl's interpreter (sleek/dsl/_oracle/interp.py, `evaluate`). Errors are sleek.dsl's `EmitError`, with a code, the
user's line and the fix.
"""
from sleek.dsl._core.base import EmitError, dt
from sleek.dsl._core.expr import ex
from sleek.dsl._core.stdlib import gelu, relu, relu2, sigmoid, silu, softplus

from ._fuse import Fused, ShapeError, fuse
from ._grad import grad

__all__ = [
    "ex", "fuse", "grad", "Fused", "EmitError", "ShapeError", "dt",
    "relu", "relu2", "gelu", "silu", "sigmoid", "softplus",
]
