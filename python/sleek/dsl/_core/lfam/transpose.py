# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the batched_transpose family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

BATCHED_TRANSPOSE_DECL = declare(FamilyDecl(
    name="batched_transpose",
    ops=("batched_transpose",),
))
