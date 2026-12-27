# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device tensors (pure Sleek CUDA tensors, zero PyTorch) for a program's host arguments,
for the verification harness and the stress gate.
"""
from __future__ import annotations

from .._device.tensors import _rc, blocked_bytes, view
from . import _cuda as C


def alloc(prog, g, ext, fill):
    """A Sleek CUDA tensor holding argument ``g`` (a host argument descriptor) at extents ``ext``, filled."""
    from .._device.manifest import program_abi
    dn = program_abi(prog).dim_names

    def name(d):
        return dn[d]

    if g.role == "scalar_out":
        return C.zeros((1,), "float32")
    if len(g.dims) == 1:                              # L2: a row / column vector, (extent, L)
        n = ext[name(g.dims[0])]
        return C.full_bytes((n, 1), fill, g.dtype.name)
    r, c = _rc(g, ext, name)
    if getattr(g, "pair_mode", "") == "compact":
        c = c // 2
    elif getattr(g, "pair_mode", "") == "expand":
        c = c * 2
    if g.kind == "blocks":                            # L2: one FP32 per row and block of g.vec columns
        return C.full_bytes((r, -(-c // g.vec), 1), fill, "float32")
    if g.kind == "col_blocks":                        # R29b CODA: one FP32 per row-block of g.vec rows and column
        return C.full_bytes((-(-r // g.vec), c, 1), fill, "float32")
    if g.kind == "scale":
        along = c if g.along == g.dims[1] else r
        rows = c if g.along == g.dims[0] else r
        return C.full_bytes((blocked_bytes(rows, along // g.vec),), fill, "uint8")
    if g.dtype.width in (16, 32):
        if g.major == g.dims[0]:                      # contiguous along the first dim
            return C.full_bytes((c, r), fill, g.dtype.name).transpose(0, 1).unsqueeze(-1)
        return C.full_bytes((r, c), fill, g.dtype.name).unsqueeze(-1)
    return C.full_bytes((r, c, 1), fill, "uint8")


class Tensors:
    """Every host argument of ``prog`` at extents ``ext``: the given input tensors (Sleek CUDA, by name) and
    fresh outputs filled with ``fill`` (taps zeroed).  ``t``: Sleek CUDA tensors, ``c``: cute views."""

    def __init__(self, prog, ext, inputs, fill=0xA5):
        from .._device.manifest import program_abi
        self.prog, self.ext, self.fill = prog, ext, fill
        self.t, self.c, self.outputs = {}, {}, []
        self.inplace = {o_nm: i_nm for o_nm, i_nm in prog.graph.inplace}
        self._args = program_abi(prog).args
        for g in self._args:
            if g.role == "scalar_in":
                val = inputs[g.name]
                self.t[g.name] = val
                self.c[g.name] = view(g, val) if g.kind == "dscalar" else _scalar_arg(g, val)
                continue
            if g.role == "input":
                t = inputs[g.name]
            elif g.name in self.inplace:
                t = inputs[self.inplace[g.name]]
                self.outputs.append(g.name)
            else:
                t = alloc(prog, g, ext, fill)
                self.outputs.append(g.name)
            self.t[g.name], self.c[g.name] = t, view(g, t)

    def refill(self):
        sl = C._sleek()
        for nm in self.outputs:
            if nm in self.inplace:
                continue
            t = self.t[nm]
            if t.dtype is sl.float32 and t.numel() == 1:        # a tap's target
                t.zero_()
            else:
                C.refill_bytes(t, self.fill)

    def args(self):
        # Product host ABI passes run-time scalars by value after tensor arguments
        # (matching _core/emitter.py and _device/compile.py).
        return ([self.c[g.name] for g in self._args if g.role != "scalar_in"]
                + [self.c[g.name] for g in self._args if g.role == "scalar_in"])


def _scalar_arg(g, val):
    import cutlass
    sc_map = {
        "float32": cutlass.Float32,
        "int32": cutlass.Int32,
        "uint32": cutlass.Uint32,
        "int64": cutlass.Int64,
    }
    return sc_map[g.dtype.name](val)
