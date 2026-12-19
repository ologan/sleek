# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Declarations of the four keyed look-back families (rle, ntr, rbk, sbk)."""

from __future__ import annotations

from .registry import FamilyDecl, declare

RLE_DECL = declare(FamilyDecl(name="rle", ops=("rle",), state_workspace=True))
NTR_DECL = declare(FamilyDecl(name="ntr", ops=("ntr",), state_workspace=True))
RBK_DECL = declare(FamilyDecl(name="rbk", ops=("rbk",), state_workspace=True))
SBK_DECL = declare(FamilyDecl(name="sbk", ops=("sbk",), state_workspace=True, allow_inplace=True))
