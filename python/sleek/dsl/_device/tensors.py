# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The cute views of a program's host arguments, in the storage the emitted module's ``example_args``
declares (docs/MANIFEST.md states the same per argument), and the extents from the GEMM's M, N, K:

  data, 16-bit      (rows, cols, 1) of the 16-bit type, contiguous along the declared major dim
  data, 8-bit       uint8 (rows, cols, 1), element type Float8E4M3FN
  data, 4-bit       uint8 (rows, cols, 1), element type Float4E2M1FN, compact along cols (two codes per
                    byte in the first half: the library's cute_tensor_like)
  scales            a flat uint8 buffer in the 128 x 4 blocked layout
  float32 scalar    one float32

``view`` takes a DLPack device tensor in that storage (Sleek's; torch's in the verification harness, whose
tensors sleek/dsl/_verify/tensors.py allocates). The device layer imports no tensor library.
"""
import cutlass
from cutlass.cute.runtime import from_dlpack

SCALE_TYPE = {"float8_e8m0fnu": cutlass.Float8E8M0FNU, "float8_e4m3fn": cutlass.Float8E4M3FN}


def extents(prog, m, n, k):
    """Program dim name -> extent, from the GEMM's M, N, K."""
    from .manifest import program_abi
    dn = program_abi(prog).dim_names
    return {dn[g]: x for g, x in zip("MNK", (m, n, k))}


def _rc(g, ext, dim_name):
    return [ext[dim_name(d)] for d in g.dims]


def blocked_bytes(rows, groups):
    return -(-rows // 128) * -(-groups // 4) * 512


def view(g, t):
    """The cute view of argument ``g``'s device tensor ``t`` (any DLPack tensor in the storage above)."""
    if g.role == "scalar_out" or g.kind == "dscalar":
        return from_dlpack(t, assumed_align=4)
    if g.kind == "scale":
        ct = from_dlpack(t, assumed_align=16).mark_layout_dynamic()
        if g.role == "input":
            ct.element_type = SCALE_TYPE[g.dtype.name]
        return ct
    lead = 0 if g.major == g.dims[0] else 1
    if getattr(g, "batch", ""):                       # the host tensor is (L, rows, cols), the kernel's view (rows, cols, L)
        t = t.permute(1, 2, 0)
    ct = from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=lead)
    if g.dtype.width == 8:
        ct.element_type = getattr(cutlass, g.dtype.cutlass)
    elif g.dtype.width == 4:
        ct.element_type = cutlass.Float4E2M1FN
        ct.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=2)
    return ct
