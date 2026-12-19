# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declaration of the doc_bounds, eos_segments family: its operators, the graph flags and its lowering into the program graph."""

from __future__ import annotations

from .registry import FamilyDecl, declare

DOC_BOUNDS_DECL = declare(FamilyDecl(
    name="doc_bounds",
    ops=("doc_bounds",),
    state_workspace=False,
    allow_dscalar=True,
))
EOS_SEGMENTS_DECL = declare(FamilyDecl(
    name="eos_segments",
    ops=("eos_segments",),
    state_workspace=False,
    allow_dscalar=False,
))
