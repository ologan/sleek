# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the select family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

SELECT_DECL = declare(FamilyDecl(
    name="select",
    ops=("select",),
    state_workspace=True,
    allow_inplace=False,
))
