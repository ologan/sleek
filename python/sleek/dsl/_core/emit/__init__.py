# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-5 Blackwell CuTe kernel emitters organized by architecture family.

Layout:
  - ``arch.py``: Blackwell ISA capability hierarchy (``Sm10xArch``/``Sm103Arch``, ``Sm12xArch``/``Sm121Arch``)
  - ``softmax_helpers.py``: shared Blackwell PTX float & online-softmax helpers
  - ``families/`` & ``sinks/``: shared Blackwell kernel families and epilogue sinks
  - ``sm12x/``: workstation/edge Blackwell (``sm_120a``, ``sm_121a`` — warp ``mma.sync``)
  - ``sm10x/``: datacenter Blackwell (``sm_100f``, ``sm_103f`` — ``tcgen05`` + TMEM + 2-CTA + CLC)
"""
from __future__ import annotations

from .arch import BlackwellArch, Sm10xArch, Sm103Arch, Sm12xArch, Sm121Arch, arch_for_target

__all__ = [
    "BlackwellArch",
    "Sm10xArch",
    "Sm103Arch",
    "Sm12xArch",
    "Sm121Arch",
    "arch_for_target",
]
