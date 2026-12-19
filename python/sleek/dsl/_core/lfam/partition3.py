# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the ubk, three_way family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

UBK_DECL = declare(FamilyDecl(
    name="ubk",
    ops=("ubk",),
    state_workspace=True,
    allow_inplace=False,
))
THREE_WAY_DECL = declare(FamilyDecl(
    name="three_way",
    ops=("three_way",),
    state_workspace=True,
    allow_inplace=False,
))
