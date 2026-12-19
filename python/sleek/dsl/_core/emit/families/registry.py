# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Registry for specialized non-GEMM program families (scan, select, doc_bounds, and other specialized families).

Each specialized family registers one ``FamilySpec`` consolidating its planning, extent rules, row-stride policy,
emitter, explain strings, verification shapes, and workspace/inplace capabilities so adding a new family touches
only its own module plus expression/oracle definitions rather than a dozen ``if fam == ...`` ladders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ...plan import family_plans as _plans
from ...base import EmitError
from ...plan.family_plans import FamilyPlanSpec, _dim_name, _family_op_attr, lookback_extent_rules
from ...lfam import registry as _decl
from ...lfam.registry import FamilyDecl


@dataclass(frozen=True)
class FamilySpec:
    decl: FamilyDecl
    emit_fn: Callable
    explain_flow_fn: Callable
    explain_launch_fn: Callable
    verify_shapes_fn: Callable
    plan_spec: FamilyPlanSpec | None = None
    state_words_per_tile: int = 1
    tile_field: str | None = None
    zero_fill_outputs: bool = False
    example_ext_fn: Callable | None = None
    describe_fn: Callable | None = None

    def __post_init__(self) -> None:
        if self.plan_spec is None:
            ps = _plans.get(self.decl.name)
            if ps is None:
                raise EmitError(
                    "E-FAMILY",
                    f"family {self.decl.name!r} has no plan registration",
                    None,
                    "register a FamilyPlanSpec in family_plans.py first",
                )
            object.__setattr__(self, "plan_spec", ps)

    # the declaration's fields, read through the kernel registration
    name = property(lambda self: self.decl.name)
    ops = property(lambda self: self.decl.ops)
    state_workspace = property(lambda self: self.decl.state_workspace)
    allow_inplace = property(lambda self: self.decl.allow_inplace)
    allow_dscalar = property(lambda self: self.decl.allow_dscalar)
    lower_fn = property(lambda self: self.decl.lower_fn)

    # the plan-side registration's fields, read through the kernel registration
    schema_fields_fn = property(lambda self: self.plan_spec.schema_fields_fn)
    extents_fn = property(lambda self: self.plan_spec.extents_fn)
    row_stride_bytes = property(lambda self: self.plan_spec.row_stride_bytes)


REGISTRY: dict[str, FamilySpec] = {}


def register(spec: FamilySpec) -> FamilySpec:
    if _decl.get(spec.name) is not spec.decl:
        raise EmitError("E-FAMILY", f"family {spec.name!r} is registered without its declaration", None,
                        "declare the family in the language layer first")
    if _plans.get(spec.name) is not spec.plan_spec:
        raise EmitError("E-FAMILY", f"family {spec.name!r} is registered without its plan spec", None,
                        "register the family's FamilyPlanSpec in family_plans.py first")
    REGISTRY[spec.name] = spec
    return spec


def get(name: str) -> FamilySpec | None:
    return REGISTRY.get(name)


def is_registered(name: str | None) -> bool:
    return name in REGISTRY


def registered_names() -> tuple[str, ...]:
    return tuple(REGISTRY)


# the language layer's lookups, for callers in this layer
detect_family = _decl.detect_family
full_ops = _decl.full_ops


def lookback_verify_shapes(prefix: str):
    """1 partial tile, 1 exact tile, and >33 tiles (crosses the 32-tile look-back window)."""
    def _shapes(prog, plan):
        tile = plan[f"{prefix}.tile"]
        return [(1, 768), (1, tile), (1, 34 * tile + 3)]
    return _shapes
