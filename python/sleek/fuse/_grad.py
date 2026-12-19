# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`grad(fn)`: the fused backward of a traced expression (the derivative is sleek/dsl/_core/grad.py's, over the one tree).

    df = grad(lambda x: x * ex.tanh(x), argnum=0)
    dx = df(x, dy)            # dy: the upstream gradient, shaped as the result (a Python number for a reduction over everything)
"""
from __future__ import annotations

from sleek.dsl._core.grad import vjp

from ._fuse import Fused


def grad(fn, argnum=0, *, pdl=False) -> Fused:
    """The fused backward of `fn` with respect to argument `argnum`: call it as `df(*args, dy)`."""
    def backward(*a):
        *xs, dy = a
        return vjp(fn(*xs), xs[argnum], dy)
    backward.__name__ = f"grad_{getattr(fn, '__name__', 'fn')}"
    return Fused(backward, pdl)
