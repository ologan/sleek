# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek's exception hierarchy and structured error formatting.

- ``SleekError(code, msg, hint=None, docs=None)``: base Python exception carrying a stable
  ``SLK-*`` error code, optional actionable ``hint`` (rendered as ``Fix: ...``), and optional
  ``docs`` pointer. Inherits from ``RuntimeError`` for backward compatibility.
- ``NoKernelError``: subclass of ``SleekError`` raised when a device operation has no kernel.
- ``LocalityMismatchError``: subclass of ``SleekError`` raised on cross-domain locality access.
- ``ArgumentError``: subclass of ``(SleekError, ValueError)`` for invalid user arguments.
- ``CudaError``, ``OutOfMemoryError``, ``CaptureError``: native Rust driver/capture exceptions
  re-exported directly from ``sleek._native`` (so ``except sleek.CaptureError:`` matches native
  raises). All inherit from ``RuntimeError``.
"""
from __future__ import annotations

from ._native import CaptureError, CudaError, OutOfMemoryError

__all__ = [
    "ArgumentError",
    "CaptureError",
    "CudaError",
    "LocalityMismatchError",
    "NoKernelError",
    "OutOfMemoryError",
    "SleekError",
    "format_error",
]


def format_error(
    code: str,
    msg: str,
    *,
    hint: str | None = None,
    docs: str | None = None,
) -> str:
    """Format an error message with optional ``[code]``, ``Fix:``, and ``Docs:`` lines."""
    parts = [f"[{code}] {msg}" if code else msg]
    if hint and "Fix:" not in msg:
        parts.append(f"Fix: {hint}")
    if docs and "Docs:" not in msg:
        parts.append(f"Docs: {docs}")
    return "\n".join(parts) if len(parts) > 1 else parts[0]


class SleekError(RuntimeError):
    """Structured base exception for Python-raised Sleek errors."""

    def __init__(
        self,
        code: str,
        msg: str,
        hint: str | None = None,
        docs: str | None = None,
    ) -> None:
        self.code = str(code)
        self.msg = str(msg)
        self.hint = hint
        self.docs = docs
        super().__init__(format_error(self.code, self.msg, hint=self.hint, docs=self.docs))


class NoKernelError(SleekError):
    """Sleek provides no kernel for this operation on a device tensor."""

    def __init__(
        self,
        msg: str,
        *,
        code: str = "SLK-NO-KERNEL",
        hint: str | None = None,
        docs: str | None = None,
    ) -> None:
        super().__init__(code, msg, hint=hint, docs=docs)


class LocalityMismatchError(SleekError):
    """A localized GreenContext/stream accessed a tensor explicitly pinned to a different locality domain."""

    def __init__(
        self,
        msg: str,
        *,
        code: str = "SLK-LOCALITY-MISMATCH",
        hint: str | None = None,
        docs: str | None = None,
    ) -> None:
        super().__init__(code, msg, hint=hint, docs=docs)


class ArgumentError(SleekError, ValueError):
    """Invalid user argument with a structured error code and actionable fix hint."""

    def __init__(
        self,
        msg: str,
        *,
        code: str = "SLK-ARGUMENT",
        hint: str | None = None,
        docs: str | None = None,
    ) -> None:
        super().__init__(code, msg, hint=hint, docs=docs)
