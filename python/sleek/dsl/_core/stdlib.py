# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The epilogue standard library: float32 functions of traced values.

Each function is composed purely from traced ``ex`` operations and documented down
to its FP32 operation order and sign of zero, so every kernel family (SM12x GEMM,
SM10x ``tcgen05`` GEMM, ``sleek.fuse``, and ``interpret()``) executes the exact
same semantics with zero hardcoded kernel templates. None of them rounds: a program
rounds explicitly with ``round_to`` or lets a store round once. Pure Python.
"""
from .expr import ex

__all__ = [
    "relu",
    "relu2",
    "gelu",
    "dgelu",
    "drelu_sq",
    "sigmoid",
    "silu",
    "dsilu",
    "swiglu",
    "dswiglu",
    "softplus",
    "dtanh",
]

_INV_SQRT2 = 0.7071067811865476       # 1 / sqrt(2) as float32 literal
_INV_SQRT_2PI = 0.3989422804014327    # 1 / sqrt(2 * pi) as float32 literal


def relu(x):
    """max(x, 0) as 0.5 (x + |x|).

    Equal to reference ``relu`` (``arith.maxnumf(x, 0)``, PTX ``max.f32``) for every finite x with
    |x| < 2^127: x > 0 gives x exactly (x + x is exact, the halving is exact); x < 0, +0 and -0 give
    +0 (x + |x| is +0 in round-to-nearest).  Differs for |x| >= 2^127, where x + x overflows to +inf
    , and for NaN only in payload. maxnum(0, +0) may return either zero; this returns
    +0. user-catalog operands are BF16-rounded activations, far from 2^127."""
    return 0.5 * (x + ex.abs(x))


def relu2(x):
    """relu(x) * x -- reference ``relu_sq``. For x < 0 the result is (+0) * x = -0 (negative zero), as
    reference maxnum(x, 0) * x; for x = -0 it is (+0) * (0) = -0."""
    return relu(x) * x


def gelu(x):
    """0.5 * x * (1 + erf(x / sqrt(2))), exact erf form. ``gelu(-0) = -0``."""
    return 0.5 * x * (1.0 + ex.erf(x * _INV_SQRT2))


def dgelu(dout, x):
    """Gradient of exact erf ``gelu`` at ``x``:
    ``dout * (0.5 * (1 + erf(x / sqrt(2))) + x * exp(-0.5 * x^2) / sqrt(2*pi))``."""
    cdf = 0.5 * (1.0 + ex.erf(x * _INV_SQRT2))
    pdf = ex.exp(-0.5 * (x * x)) * _INV_SQRT_2PI
    return dout * (cdf + x * pdf)


def drelu_sq(dout, x):
    """The gradient of relu2 at x and relu2 recomputed -- reference ``drelu_sq(x, dout)``:

        relu_x = relu(x);  dx = 2 (dout relu_x);  act = relu_x x

    returned as (dx, act) in float32, in reference operation order (dout * relu_x first, then the
    doubling, which is exact).  Signs of zero: for x <= 0, relu_x = +0, so dx = 2 (dout * +0) is +0 or -0
    with the sign of dout, and act = +0 * x is -0 for x < 0 and +0 * -0 = -0 for x = -0."""
    r = relu(x)
    return 2.0 * (dout * r), r * x


def sigmoid(x):
    """Logistic sigmoid ``1 / (1 + exp(-x))`` in float32."""
    return 1.0 / (1.0 + ex.exp(-x))


def silu(x):
    """SiLU / Swish activation ``x * sigmoid(x)`` in float32."""
    return x * sigmoid(x)


def dsilu(dout, x):
    """Gradient of SiLU at ``x`` and recomputed forward activation ``(dx, y)`` in float32,
    sharing one ``sigmoid(x)`` evaluation."""
    s = sigmoid(x)
    y = x * s
    dx = dout * (s * (1.0 + x * (1.0 - s)))
    return dx, y


def swiglu(gate, up):
    """SwiGLU activation ``silu(gate) * up`` in float32."""
    return silu(gate) * up


def dswiglu(dout, gate, up):
    """Gradient of ``swiglu(gate, up)`` returning ``(dgate, dup)`` in float32,
    sharing one ``sigmoid(gate)`` evaluation."""
    s = sigmoid(gate)
    sg = gate * s
    dup = dout * sg
    dgate = dout * up * (s * (1.0 + gate * (1.0 - s)))
    return dgate, dup


def softplus(x, beta=1.0, threshold=20.0):
    """Numerically stable softplus ``log(1 + exp(beta * x)) / beta`` for ``beta * x <= threshold``,
    falling back to linear ``x`` above ``threshold`` to avoid overflow."""
    bx = x * float(beta)
    inv_beta = 1.0 / float(beta)
    return ex.where(bx > float(threshold), x, ex.log1p(ex.exp(bx)) * inv_beta)


def dtanh(dout, x):
    """Gradient of ``tanh(x)`` and recomputed forward ``(dx, y)`` in float32."""
    y = ex.tanh(x)
    return dout * (1.0 - y * y), y
