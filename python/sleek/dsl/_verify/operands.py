# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Test inputs for a program: the same data on the host (NumPy, for the interpreter) and on the device
, and the device outputs read back in the interpreter's form.
"""
from __future__ import annotations

import numpy as np

from .._core.base import dt
from .._oracle import formats as F
from .._oracle.interp import fmt_of
from . import _cuda as C


def _core(prog):
    return {td.name: td for td in prog.graph.decls}


def make_inputs(prog, ext, seed):
    """(host data for the interpreter, device Sleek CUDA tensors by argument name)."""
    from .gemm_eval import _make_gemm_host_and_dev_cpu

    host, dev_specs = _make_gemm_host_and_dev_cpu(prog, ext, seed, with_dev_specs=True)
    dev = {}
    for name, (kind, arr, dtn, raw_bf) in dev_specs.items():
        if kind == "scalar":
            dev[name] = arr
        elif kind == "plain":
            dev[name] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf)
        elif kind == "transpose_unsq":
            dev[name] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf).transpose(0, 1).unsqueeze(-1)
        elif kind == "unsq":
            dev[name] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf).unsqueeze(-1)
        else:
            raise ValueError(f"unknown GEMM dev upload kind: {kind!r}")
    return host, dev


def read_outputs(prog, tensors):
    """The device outputs in the interpreter's form: BF16 as uint16 bits, block-scaled as
    {"codes", "scales"} (unpacked codes, logical scale bytes), a tap as float32."""
    core = _core(prog)
    out = {}
    for name in tensors.outputs:
        if name not in core:                     # a scale buffer: read with its codes
            continue
        td, x = core[name], tensors.t[name]
        if td.kind == "scalar":
            out[name] = np.float32(C.to_np(x).ravel()[0])
            continue
        shape = tuple(tensors.ext[dn] for dn in td.dims)
        if td.pair_mode == "compact" and len(shape) == 2:
            shape = (shape[0], shape[1] // 2)
        elif td.pair_mode == "expand" and len(shape) == 2:
            shape = (shape[0], shape[1] * 2)
        if td.kind == "block":
            fmt = fmt_of(td)
            raw = C.to_np(x).reshape(-1)
            if fmt.elem == "e2m1":
                codes = F.e2m1_unpack(raw[: shape[0] * shape[1] // 2].reshape(shape[0], shape[1] // 2))
            else:
                codes = raw[: shape[0] * shape[1]].reshape(shape)
            axis = td.dims.index(td.along)
            rows, groups = shape[1 - axis], shape[axis] // fmt.block
            sc = F.unblock_scales(C.to_np(tensors.t[name + "_sf"]), rows, groups)
            out[name] = {"codes": codes, "scales": sc}
        elif td.dtype == dt.f32:
            out[name] = C.to_np(x)[..., 0].copy()
        elif td.dtype == dt.f16:
            out[name] = np.ascontiguousarray(C.to_np(x)[..., 0], dtype=np.float16).view(np.uint16).copy()
        else:
            out[name] = C.to_np(x, raw_bf16_u16=True)[..., 0].copy()
    return out
