# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek's exceptions.

- `NoKernelError`: an operation on a device tensor that Sleek has no kernel for (device maths, a dtype
  conversion on the device, a strided copy that is not 2-D pitched). Do it on the host with NumPy, explicitly.
- `CudaError` (from the native module): a driver call failed; `.args` is (message, driver error name, code).
- `OutOfMemoryError`: a `CudaError` for device or pinned-host exhaustion (torch spells it the same way).
- `CaptureError`: something not allowed during CUDA graph capture (device allocation).
- `LocalityMismatchError`: a kernel/stream pinned to one locality domain accessed a tensor pinned to another.
"""
from ._native import CaptureError, CudaError, OutOfMemoryError

__all__ = ["NoKernelError", "CudaError", "OutOfMemoryError", "CaptureError", "LocalityMismatchError"]


class NoKernelError(RuntimeError):
    """Sleek provides no kernel for this operation on a device tensor."""


class LocalityMismatchError(RuntimeError):
    """A localized GreenContext/stream accessed a tensor explicitly pinned to a different locality domain."""
