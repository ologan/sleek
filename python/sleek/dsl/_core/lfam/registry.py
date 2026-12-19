# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarations of the specialized program families: what the language and the program graph need to know.

A family declares its operators, three facts the graph checks (an in-place output, a tile-state workspace, a
device scalar) and, when its program is built by its own code, the function that builds the graph. Its planning,
emit, explain and verification callbacks are registered separately, by the layer that plans and emits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .. import expr as _expr


@dataclass(frozen=True)
class FamilyDecl:
    name: str
    ops: tuple[str, ...]
    state_workspace: bool = False
    allow_inplace: bool = False
    allow_dscalar: bool = False
    lower_fn: Callable | None = None


DECLARED: dict[str, FamilyDecl] = {}
_OP_TO_FAMILY: dict[str, str] = {}


def declare(decl: FamilyDecl) -> FamilyDecl:
    DECLARED[decl.name] = decl
    for op in decl.ops:
        _OP_TO_FAMILY[op] = decl.name
    return decl


def get(name: str) -> FamilyDecl | None:
    return DECLARED.get(name)


def is_declared(name: str | None) -> bool:
    return name in DECLARED


def detect_family(values) -> str | None:
    """Return the declared family name if any value tree uses a family operator, else None."""
    if not values:
        return None
    for v in values.values():
        for n in _expr.nodes_of(v.node):
            fam = _OP_TO_FAMILY.get(n.op)
            if fam is not None:
                return fam
    return None


def full_ops() -> frozenset[str]:
    """Core expression ops whose full-size output is legally produced by a declared family."""
    return frozenset(_OP_TO_FAMILY)


def declared_names() -> tuple[str, ...]:
    return tuple(DECLARED)
