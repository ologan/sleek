# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""design (notes/design/06-batched.md): batched products (the batch ``L`` leads every operand and output), run-time scalars
in a product's epilogue, and the symmetric schedule (triangle tiles, mirrored store), each in the math form (``PROGRAMS``)
and the core form (``CORE``).  ``twin(name)`` is the same program for one image (no batch, no symmetric pin): the
verification harness checks a batched program image by image against the interpreter on the twin.

  batched_mx_gram    c[l] = BF16(a[l] @ b[l]^T), MXFP8 K-major operands: external ``ops.gemm_batched_mx_gram`` (a and b are the
                     row image of X twice) -- reference block-scaled symmetric kernel
  batched_mx_poly    c[l] = BF16(alpha * (a[l] @ b[l]^T) + beta * addend[l]): ``ops.gemm_batched_mx_poly`` (alpha, beta run-time
                     scalars; reference default epilogue, ``acc * alpha`` then ``+ beta * C``)
  batched_bf16_gram  c[l] = BF16(a[l] @ b[l]^T), BF16 K-major: ``ops.gemm_batched_symmetric`` with no addend, alpha 1, beta 0
  batched_bf16_sym   c[l] = BF16(alpha * (a[l] @ b[l]^T) + beta * addend[l]): ``ops.gemm_batched_symmetric`` with an addend and
                     ``ops.gemm_batched_commuting`` (b is the ``.mT`` view of a symmetric matrix: K-major as stored)
"""
from sleek.dsl import BF16, F32, MX8, dims, f32, kernel

_PIN = ({"tile_domain": "symmetric"}, "the products' output is symmetric (a Gram matrix, or a polynomial of one): the "
        "lower triangle of tiles is computed and mirrored, as reference gemm_symmetric does")
_PDL_MX = ({"pdl": True}, "verified release: l6 Muon-H batched MX8 GEMM with Blackwell PDL", ("sm_120a",))
_PP_BF16 = ({"shape": "pingpong", "pdl": True}, "verified release: l6 Muon-H batched BF16 symmetric (pingpong + CLC + PDL)", ("sm_120a",))

_SPEC = {"batched_mx_gram": (MX8, False), "batched_mx_poly": (MX8, True),
         "batched_bf16_gram": (BF16, False), "batched_bf16_sym": (BF16, True),
         "batched_bf16_beta": (BF16, "beta"), "batched_mx_affine": (MX8, "affine"),
         "batched_mx_beta": (MX8, "beta")}
SITE_NAMES = tuple(_SPEC)
# the programs with the symmetric schedule (tile_domain pinned, N mirrors M); batched_mx_affine has none (P X: X is not square)
SYMMETRIC = tuple(n for n, (_, poly) in _SPEC.items() if poly != "affine")


def _build(name, batched=True, symmetric=True):
    T, poly = _SPEC[name]
    if poly == "affine":                # design final batch: ops.gemm_batched_mx_affine, out = P X + beta * addend (no symmetric schedule)
        if batched:
            L, M, N, K = dims(L=None, M=None, N=None, K=None)
            A, B, C = MX8.along(K)[L, M, K], MX8.along(K)[L, N, K].major(N), BF16[L, M, N]
        else:
            M, N, K = dims(M=None, N=None, K=None)
            A, B, C = MX8.along(K)[M, K], MX8.along(K)[N, K].major(N), BF16[M, N]

        @kernel(name=name, pins=[_PDL_MX] if batched else [])
        def af(a: A, b: B, addend: C, beta: F32.scalar):
            y = (a @ b.T) + beta * f32(addend)
            return {"c": BF16(y)}
        return af
    pins = [_PDL_MX] if batched and T is MX8 else [_PP_BF16] if batched and T is BF16 else []
    is_sym = bool(batched and symmetric)
    if batched:
        L, M, N, K = dims(L=None, M=None, N=None, K=None)
        A, B, C = T[L, M, K], T[L, N, K], BF16[L, M, N]
    else:
        M, N, K = dims(M=None, N=None, K=None)
        A, B, C = T[M, K], T[N, K], BF16[M, N]
    if poly == "beta":
        @kernel(name=name, pins=pins, symmetric=is_sym)
        def h(a: A, b: B, addend: C, beta: F32.scalar):
            y = (a @ b.T) + beta * f32(addend)
            return {"c": BF16(y)}
        return h
    if poly:
        @kernel(name=name, pins=pins, symmetric=is_sym)
        def f(a: A, b: B, addend: C, alpha: F32.scalar, beta: F32.scalar):
            y = alpha * (a @ b.T) + beta * f32(addend)
            return {"c": BF16(y)}
        return f

    @kernel(name=name, pins=pins, symmetric=is_sym)
    def g(a: A, b: B):
        y = a @ b.T
        return {"c": BF16(y)}
    return g


# (_core retired in refactor Step 3 — lines preserved for @node source maps)




















































PROGRAMS = {n: (lambda n=n: _build(n)) for n in _SPEC}
CORE = PROGRAMS


def twin(name, form="math"):
    """The program for one image: no batch dim, no symmetric schedule."""
    return _build(name, batched=False)


# ---- tuned (5 Dec 2026; G4: a default external run imports no reference): Muon-H's BF16 tail on generated kernels. P X with X read
# as stored ([K, N] row-major: b [N, K] contiguous along N), no symmetric schedule (X is not square). Appended, not merged into
# _SPEC above: the reference texts of the programs above carry this file's line numbers.
#   batched_bf16_affine   c[l] = BF16(a[l] @ b[l]^T + beta * addend[l]): ``ops.gemm_batched_affine`` without alpha (tuned's
#                         rule: the call names the alpha-less program by passing none), Muon-H's BF16 iteration X' = P X + a X
#   batched_bf16_product  c[l] = BF16(a[l] @ b[l]^T): ``ops.gemm_batched_overwrite``, the GNS tail's X2 = Q X
PX = ("batched_bf16_affine", "batched_bf16_product")

def _px(name, batched=True, form="math"):
    if form == "math":
        if batched:
            L, M, N, K = dims(L=None, M=None, N=None, K=None)
            A, B, C = BF16[L, M, K], BF16[L, N, K].major(N), BF16[L, M, N]
        else:
            M, N, K = dims(M=None, N=None, K=None)
            A, B, C = BF16[M, K], BF16[N, K].major(N), BF16[M, N]
        pins = [_PP_BF16] if batched else []
        if name == "batched_bf16_product":
            @kernel(name=name, pins=pins)
            def pf(a: A, b: B):
                y = a @ b.T
                return {"c": BF16(y)}
            return pf

        @kernel(name=name, pins=pins)
        def af(a: A, b: B, addend: C, beta: F32.scalar):
            y = (a @ b.T) + beta * f32(addend)
            return {"c": BF16(y)}
        return af
    raise ValueError(f"retired form: {form!r}")


PROGRAMS.update({n: (lambda n=n: _px(n)) for n in PX})
SITE_NAMES = SITE_NAMES + PX
_twin_spec = twin


def twin(name, form="math"):
    """The program for one image: no batch dim, no symmetric schedule."""
    return _px(name, batched=False, form=form) if name in PX else _twin_spec(name, form)
