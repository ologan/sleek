# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified Layer-5 kernel front door: ``sleek.kernel(...)`` and ``sleek.kernel.compile(...)``."""
from __future__ import annotations

import sys
import types
from typing import Any

from .._compile import CompiledAttention, CompiledKernel, compile
from ._handle import DSLKernelHandle, ExternalKernelHandle, kernel as _kernel_fn

Kernel = (DSLKernelHandle, ExternalKernelHandle, CompiledKernel, CompiledAttention)

class _KernelModule(types.ModuleType):
    """Callable package module so both ``sleek.kernel(name)`` and ``sleek.kernel.compile(...)`` work."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _kernel_fn(*args, **kwargs)


sys.modules[__name__].__class__ = _KernelModule

__all__ = [
    "CompiledAttention",
    "CompiledKernel",
    "DSLKernelHandle",
    "ExternalKernelHandle",
    "Kernel",
    "compile",
    "kernel",
]

kernel = _kernel_fn
