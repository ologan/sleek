# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional Layer-6 PyTorch parity adapter delegating numerical analysis to torch-free ``sleek.check``."""
from __future__ import annotations

from typing import Any

import numpy as np

from .. import _dtype as _dt, check as _check

__all__ = ["check_torch", "to_numpy_with_dtype"]


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "dtype") and hasattr(x, "detach")


def to_numpy_with_dtype(x: Any) -> tuple[np.ndarray, str | None]:
    """Convert a PyTorch tensor to a contiguous NumPy array (raw bits for BF16/FP8/FP4) and dtype name."""
    if not _is_torch_tensor(x):
        return x, None
    import torch

    t = x.detach()
    dname = str(t.dtype).removeprefix("torch.")
    if t.device.type != "cpu":
        torch.cuda.synchronize()
        t = t.cpu()
    sd = getattr(_dt, dname, None)
    if sd is not None and not sd.native:
        raw_dt = {1: torch.uint8, 2: torch.uint16}.get(sd.itemsize)
        if raw_dt is None:
            raise TypeError(f"Unsupported non-native torch dtype width for {dname!r}")
        t = t.contiguous().view(raw_dt)
    return np.ascontiguousarray(t.numpy()), dname


def _wrap_for_check(fn_or_val: Any):
    if callable(fn_or_val):
        def _wrapped(*args: Any, **kwargs: Any):
            out = fn_or_val(*args, **kwargs)
            arr, dname = to_numpy_with_dtype(out)
            return _check._TypedArray(arr, dname) if dname is not None else arr
        return _wrapped
    arr, dname = to_numpy_with_dtype(fn_or_val)
    return _check._TypedArray(arr, dname) if dname is not None else arr


def check_torch(
    fn_or_tensor: Any,
    reference: Any,
    inputs: Any = None,
    **kwargs: Any,
) -> _check.ParityReport:
    """Run :func:`sleek.check.check` on PyTorch tensors or callables returning PyTorch tensors.

    Preserves per-output dtypes (including BF16/FP8/FP4 and mixed-dtype comparisons) via
    ``sleek.check._TypedArray`` while keeping ``probes=0``, raising probes, ``probes > 8``,
    and combined ``inputs=`` + ``input_factory=`` semantics owned entirely by ``sleek.check.check``.
    """
    return _check.check(_wrap_for_check(fn_or_tensor), _wrap_for_check(reference), inputs=inputs, **kwargs)
