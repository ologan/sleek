# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the scan family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

SCAN_DECL = declare(FamilyDecl(
    name="scan",
    ops=("scan",),
    state_workspace=True,
    allow_inplace=True,
))
