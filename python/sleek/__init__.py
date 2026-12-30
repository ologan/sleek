# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek: a lean CUDA runtime, typed Blackwell kernel compiler, and static-slab autograd stack.

Core ``sleek.Tensor`` holds device memory (Sleek storage) and host memory (NumPy arrays, optionally pinned) with
views, copies, fills, streams, events, CUDA graphs, and zero-copy DLPack. There is no hidden dynamic tape, no
dispatcher, and no implicit device maths: an operation on a device tensor without an explicit kernel raises
``NoKernelError``, while opt-in static-slab autograd lives in ``sleek.autograd``. Importing does not touch CUDA.

Importing ``sleek`` loads nothing beyond the standard library: the names below are resolved on first use
(PEP 562), so that ``sleek.dsl``, whose core is pure Python, can be imported without NumPy.
"""
import importlib

__version__ = "0.3.1"
__all__ = [
    # Tensors & constructors (10)
    "Tensor", "dtype", "device", "empty", "empty_like", "zeros", "full", "tensor", "from_numpy", "from_dlpack",
    # Core surfaces & subpackages (23)
    "kernel", "compile", "attention", "explain", "ops", "target", "graph", "memory", "cuda", "ptx", "dsl",
    "autograd", "aot", "bench", "check", "lint", "probe", "bisect", "models", "remote", "dist", "io", "numa",
    # Exceptions (5)
    "NoKernelError", "CudaError", "OutOfMemoryError", "CaptureError", "LocalityMismatchError",
    # Data types (19)
    "bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float16", "bfloat16",
    "float32", "float64", "float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu", "float8_e4m3fnuz",
    "float8_e5m2fnuz", "float4_e2m1fn_x2",
]

# name -> its module (a literal dict of strings, so import-closure tooling follows each lazy entry)
_HOME = {
    "aot": "aot",
    "attention": "_attention",
    "autograd": "autograd",
    "bench": "bench",
    "bisect": "bisect",
    "check": "check",
    "compile": "_compile",
    "cuda": "cuda",
    "dist": "dist",
    "dsl": "dsl",
    "explain": "_attention",
    "graph": "graph",
    "io": "io",
    "kernel": "kernel",
    "lint": "lint",
    "memory": "memory",
    "models": "models",
    "numa": "numa",
    "ops": "ops",
    "probe": "probe",
    "ptx": "ptx",
    "remote": "remote",
    "target": "target",
    "bfloat16": "_dtype", "bool": "_dtype", "device": "_dtype",
    "dtype": "_dtype", "float4_e2m1fn_x2": "_dtype", "float8_e4m3fn": "_dtype", "float8_e4m3fnuz": "_dtype",
    "float8_e5m2": "_dtype", "float8_e5m2fnuz": "_dtype", "float8_e8m0fnu": "_dtype", "float16": "_dtype",
    "float32": "_dtype", "float64": "_dtype", "int8": "_dtype", "int16": "_dtype", "int32": "_dtype",
    "int64": "_dtype", "uint8": "_dtype", "uint16": "_dtype", "uint32": "_dtype", "uint64": "_dtype",
    "CaptureError": "_errors", "CudaError": "_errors", "LocalityMismatchError": "_errors",
    "NoKernelError": "_errors", "OutOfMemoryError": "_errors",
    "Tensor": "_tensor", "empty": "_tensor", "empty_like": "_tensor",
    "from_dlpack": "_tensor", "from_numpy": "_tensor", "full": "_tensor", "tensor": "_tensor", "zeros": "_tensor",
}


def __getattr__(name):
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f"sleek.{home}")
    value = mod if home == name else getattr(mod, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
