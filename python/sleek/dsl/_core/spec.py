# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""B1 / R1 kernel model: ``Spec``, ``Instance``, and declared floating-point reduction order (``OrderSpec``).

Pure Python (standard library only; Layer L0).

A ``Spec`` captures the mathematical definition of a kernel plus its declared floating-point reduction/contraction
order (``OrderSpec``, mirroring ``dsl._oracle.interp.plan_order``).  An ``Instance`` binds a ``Spec`` to a concrete
compilation target, fixed dimensions, and schedule fields — the unit that compiles, lints, fingerprints, and locks.

Invariant (R1 / R2): two ``Instance``s of the same ``Spec`` (same math + same ``OrderSpec``) that differ only in
scheduling fields or in a dimension being compiled-in vs open MUST produce bit-identical GPU outputs on the same
inputs.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from .plan.core import Plan, make_plan
from .plan.schema import derived_order_fields, derived_order_regexes, derived_schedule_prefixes

# Plan fields that govern floating-point reduction/contraction order (derived from PlanSchema; Update §5.4).
ORDER_FIELDS = derived_order_fields()

# Plan fields that govern pure scheduling / specialization (derived from PlanSchema; Update §5.4).
SCHEDULE_PREFIXES = derived_schedule_prefixes()

_EPI_CONTRACT_RE = derived_order_regexes()[0]


@dataclass(frozen=True)
class OrderSpec:
    """Declared floating-point reduction/contraction order of a ``Spec`` (R1)."""

    family: str
    reduce_vec: int | None = None
    reduce_serial: bool | None = None
    reduce_butterfly: str | None = None
    reduce_contract: str | None = None
    row_contract: str | None = None
    map_contract: str | None = None
    epilogue_contract: tuple[tuple[str, Any], ...] = ()
    compile_fmad: bool | None = None

    def label(self) -> str:
        parts = [self.family]
        if self.reduce_vec is not None:
            parts.append(f"vec{self.reduce_vec}")
        if self.reduce_serial:
            parts.append("serial")
        if self.reduce_butterfly:
            parts.append(f"bfly={self.reduce_butterfly}")
        if self.reduce_contract:
            parts.append(f"rc={self.reduce_contract}")
        if self.row_contract:
            parts.append(f"rowc={self.row_contract}")
        if self.map_contract:
            parts.append(f"mapc={self.map_contract}")
        if self.epilogue_contract:
            parts.append("epi=" + ",".join(f"{k}={v}" for k, v in self.epilogue_contract))
        if self.compile_fmad is False:
            parts.append("nofmad")
        return ":".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "reduce_vec": self.reduce_vec,
            "reduce_serial": self.reduce_serial,
            "reduce_butterfly": self.reduce_butterfly,
            "reduce_contract": self.reduce_contract,
            "row_contract": self.row_contract,
            "map_contract": self.map_contract,
            "epilogue_contract": [list(x) for x in self.epilogue_contract],
            "compile_fmad": self.compile_fmad,
        }


def order_of(plan: Plan) -> OrderSpec:
    """Extract the canonical ``OrderSpec`` (declared FP reduction/contraction order) from ``plan``."""
    fmap = {k: f.value for k, f in getattr(plan, "fields", ())}
    fam = str(fmap.get("family") or "gemm")
    epi = tuple(sorted((k, v) for k, v in fmap.items() if _EPI_CONTRACT_RE.match(k)))
    return OrderSpec(
        family=fam,
        reduce_vec=fmap.get("reduce.vec"),
        reduce_serial=fmap.get("reduce.serial"),
        reduce_butterfly=fmap.get("reduce.butterfly"),
        reduce_contract=fmap.get("reduce.contract"),
        row_contract=fmap.get("row.contract"),
        map_contract=fmap.get("map.contract"),
        epilogue_contract=epi,
        compile_fmad=fmap.get("compile.fmad"),
    )


@dataclass(frozen=True)
class Spec:
    """Mathematical kernel specification + declared FP reduction order (B1 / R1)."""

    name: str
    family: str
    core_hash: str
    order: OrderSpec
    inplace: tuple[tuple[str, str], ...] = ()
    params: tuple[tuple[str, Any], ...] = ()

    @property
    def identity(self) -> tuple[str, str, OrderSpec, tuple[tuple[str, str], ...], tuple[tuple[str, Any], ...]]:
        return (self.family, self.core_hash, self.order, self.inplace, self.params)


@dataclass(frozen=True)
class Instance:
    """One compiled/locked realization of a ``Spec`` bound to ``(target, fixed_dims, schedule)``."""

    name: str
    spec: Spec
    target: str
    fixed_dims: tuple[tuple[str, int], ...]
    schedule: tuple[tuple[str, Any], ...]
    plan_hash: str

    @property
    def is_open(self) -> bool:
        return not self.fixed_dims


def _fixed_dims_of(prog, plan: Plan) -> tuple[tuple[str, int], ...]:
    fixed: dict[str, int] = {}
    core = getattr(prog, "core", None)
    dims_obj = getattr(core, "dims", None) if core is not None else None
    if isinstance(dims_obj, dict):
        for k, d in dims_obj.items():
            typ = getattr(d, "typical", None)
            if typ is not None:
                fixed[str(k)] = int(typ)
    fmap = {k: f.value for k, f in getattr(plan, "fields", ())}
    if fmap.get("row.cols") is not None:
        fixed["row.cols"] = int(fmap["row.cols"])
    return tuple(sorted(fixed.items()))


def _schedule_of(plan: Plan) -> tuple[tuple[str, Any], ...]:
    sched = []
    for k, f in getattr(plan, "fields", ()):
        if k in ORDER_FIELDS or _EPI_CONTRACT_RE.match(k):
            continue
        if k in ("family", "target", "program.core"):
            continue
        if any(k == p or k.startswith(p) for p in SCHEDULE_PREFIXES):
            v = f.value
            if isinstance(v, list):
                v = tuple(v)
            sched.append((k, v))
    return tuple(sorted(sched))


_DIM_TYPICAL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=\d+")


def _spec_math_hash(prog, fallback: str = "") -> str:
    """Size- and schedule-independent SHA-256 hash of a program's pure mathematical definition."""
    fn = getattr(prog, "core_text", None)
    if not callable(fn):
        return fallback
    out_lines = []
    for ln in fn(canonical=True).splitlines():
        if ln.startswith("program ") or ln.startswith("pin "):
            continue
        if ln.startswith("dims "):
            ln = _DIM_TYPICAL_RE.sub(r"\1", ln)
        out_lines.append(ln)
    return hashlib.sha256("\n".join(out_lines).encode("utf-8")).hexdigest()[:16]


def instance_of(prog, plan: Plan | None = None, *, spec_name: str | None = None) -> Instance:
    """Build the ``Instance`` (and its ``Spec`` + ``OrderSpec``) for any DSL ``Program``."""
    pl = plan if plan is not None else make_plan(prog)
    ord_spec = order_of(pl)
    fmap = {k: f.value for k, f in getattr(pl, "fields", ())}
    core_hash = _spec_math_hash(prog, fallback=str(fmap.get("program.core", "")))
    target = str(fmap.get("target", getattr(prog, "target", "sm_120a")))
    raw_inplace = getattr(prog, "inplace", None)
    if callable(raw_inplace):
        core = getattr(prog, "core", None)
        raw_inplace = getattr(core, "inplace", None) if core is not None else None
    raw_inplace = raw_inplace or {}
    if isinstance(raw_inplace, dict):
        inp = tuple(sorted((str(k), str(v)) for k, v in raw_inplace.items()))
    else:
        inp = tuple(sorted((str(k), str(v)) for k, v in raw_inplace))
    # Mathematical mode parameters that are not encoded in core_text() (e.g. grouped_gemm.mode: var_m vs var_k)
    math_params = tuple(sorted(
        (k, fmap[k]) for k in ("grouped_gemm.mode", "grouped_gemm.precision") if k in fmap
    ))
    sp = Spec(
        name=spec_name or prog.name,
        family=ord_spec.family,
        core_hash=core_hash,
        order=ord_spec,
        inplace=inp,
        params=math_params,
    )
    return Instance(
        name=prog.name,
        spec=sp,
        target=target,
        fixed_dims=_fixed_dims_of(prog, pl),
        schedule=_schedule_of(pl),
        plan_hash=pl.hash(),
    )


def catalog_instances(cat, names=None) -> dict[str, Instance]:
    """Return ``{program_name: Instance}`` for a catalog (pure Python, no GPU/cutlass)."""
    selected = list(names) if names is not None else list(cat.names())
    return {n: instance_of(cat.program(n)) for n in selected}


def group_by_spec(instances: dict[str, Instance]) -> dict[tuple[str, str, OrderSpec, tuple[tuple[str, str], ...]], list[Instance]]:
    """Group instances that share identical math + declared ``OrderSpec`` + ``inplace`` contract."""
    groups: dict[tuple[str, str, OrderSpec, tuple[tuple[str, str], ...]], list[Instance]] = {}
    for inst in instances.values():
        groups.setdefault(inst.spec.identity, []).append(inst)
    return groups
