# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM10x ``tcgen05`` low-precision D=64 FP16-MMA attention emitter package (Layer 5)."""
from __future__ import annotations

from .kernel import emit_tcgen05_attn_lowp

__all__ = ["emit_tcgen05_attn_lowp"]
