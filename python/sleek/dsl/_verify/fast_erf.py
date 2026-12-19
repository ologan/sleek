# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-Python / NumPy float64 erf for the oracle.

Uses ``math.erf`` (0 ULP exact against IEEE/libm ``erf``) via ``np.fromiter`` so verification
requires neither PyTorch nor SciPy.
"""
from __future__ import annotations

import math
import numpy as np


def erf64(x):
    """Exact float64 elementwise erf (0 ULP vs ``math.erf``), zero PyTorch."""
    a = np.ascontiguousarray(x, dtype=np.float64)
    return np.fromiter(map(math.erf, a.ravel().tolist()), dtype=np.float64, count=a.size).reshape(a.shape)


# Compatibility alias for tests checking fast_erf's callable
torch_erf64 = erf64


def install() -> bool:
    """Install ``erf64`` on ``sleek.dsl._oracle.interp`` (always succeeds, zero PyTorch)."""
    from .._oracle import interp
    interp.use_erf64(erf64)
    return True
