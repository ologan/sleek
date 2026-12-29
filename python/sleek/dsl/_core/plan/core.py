# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The plan: a frozen record of every default the generator chose for a program.

Each field carries its provenance: ``derived`` (follows from the program's types, the target or a
stated rule -- the rule is in the reason), ``measured`` (chosen by a measurement -- the reason cites
its evidence id, ``[ev:<id>]``, a file in evidence/), ``synthesised`` (chosen by Peled-POR + ``ptxas``
schedule synthesis with an explicit ``evidence_ref``, optionally silicon-validated on ``evidence_card``),
``arbitrary`` (exists only to reproduce a choice of a hand-written reference kernel, or nothing measured
tells the choices apart) or ``pinned`` (set by the program with ``Program.pin``, with its reason).  The
plan has a canonical text, a hash and a lock file; rebuilding with a lock present fails, naming the field,
if any recomputed default differs.
Pure Python.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .. import expr as _expr
from ..base import CARDS, DEFAULT_CARD, TARGETS, EmitError, Where, default_card_for, dt
from ..reference import ref, take_reads


@dataclass(frozen=True)
class Field:
    value: object
    provenance: str          # derived | measured | inherited | arbitrary | pinned | synthesised
    why: str
    reads: tuple = ()        # reference-table entries its rule read (reference.py)
    evidence_card: str | None = None   # card key in CARDS when provenance is measured, synthesised (on silicon), or inherited (S9)
    rule_name: str | None = None       # named DefaultRule that fired
    evidence_ref: str | None = None    # structured evidence reference (mandatory for synthesised provenance)


@dataclass(frozen=True)
class NumericPlan:
    """Target- and schedule-independent numeric plan: ``program.core`` plus every ``affects=='bits'`` field."""

    fields: tuple[tuple[str, Any], ...]
    reasons: tuple[tuple[str, str], ...] = ()

    def __getitem__(self, key: str):
        for n, v in self.fields:
            if n == key:
                return v
        raise KeyError(key)

    def get(self, key: str, default: Any = None):
        for n, v in self.fields:
            if n == key:
                return v
        return default

    def __contains__(self, key: object) -> bool:
        return any(n == key for n, _ in self.fields)

    def keys(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.fields)

    def canonical(self) -> str:
        return json.dumps({n: _jsonable(v) for n, v in self.fields}, sort_keys=True)

    def hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()[:16]

    def text(self) -> str:
        rmap = dict(self.reasons)
        lines = []
        for n, v in self.fields:
            why = rmap.get(n, "")
            lines.append(
                f"{n} = {json.dumps(_jsonable(v), sort_keys=True)}"
                + (f"  # {why}" if why else "")
            )
        return "\n".join(lines)

    def lock_dict(self) -> dict:
        return {
            "schema": LOCK_SCHEMA,
            "kind": "numeric",
            "hash": self.hash(),
            "fields": {n: _jsonable(v) for n, v in self.fields},
        }

    def check_lock(self, lock: dict):
        schema = lock.get("schema", 1)
        if schema < LOCK_SCHEMA:
            raise EmitError(
                "E-LOCK-SCHEMA",
                f"numeric lock written with plan schema {schema}; this generator writes schema {LOCK_SCHEMA} "
                f"({SCHEMA_HISTORY[LOCK_SCHEMA]})",
                None,
                "python -m sleek.dsl build --migrate <name> rewrites the lock at the new schema",
            )
        if schema > LOCK_SCHEMA:
            raise EmitError(
                "E-LOCK",
                f"numeric lock written with plan schema {schema}, newer than this generator's {LOCK_SCHEMA}",
                None,
                "use the generator that wrote the lock",
            )
        kind = lock.get("kind")
        if kind is not None and kind != "numeric":
            raise EmitError(
                "E-LOCK",
                f"expected numeric lock (kind='numeric'), got kind={kind!r}",
                None,
                "pass the program's .numeric.lock.json lock file",
            )
        want = self.lock_dict()
        raw_old = lock.get("fields", {})
        old, alias_hit = _resolve_lock_fields(raw_old, label="numeric lock")
        mine = want["fields"]
        for n, v in mine.items():
            if n not in old:
                raise EmitError(
                    "E-LOCK",
                    f"numeric plan field {n!r} is missing from the numeric lock file",
                    None,
                    "delete the numeric lock file to accept the new numeric plan, or pin the field",
                )
            if old[n] != v:
                raise EmitError(
                    "E-LOCK",
                    f"numeric plan field {n!r} changed: lock has {old[n]!r}, recomputed {v!r}",
                    None,
                    f"pin {n} in the program, or delete the numeric lock file to accept it",
                )
        for n in old:
            if n not in mine:
                raise EmitError(
                    "E-LOCK",
                    f"numeric lock field {n!r} no longer exists",
                    None,
                    "delete the numeric lock file to accept the new numeric plan",
                )
        raw_hash = hashlib.sha256(json.dumps(raw_old, sort_keys=True).encode("utf-8")).hexdigest()[:16] if alias_hit else None
        if lock.get("hash") != want["hash"] and not (alias_hit and lock.get("hash") == raw_hash):
            raise EmitError(
                "E-LOCK",
                f"numeric lock hash mismatch: lock has {lock.get('hash')!r}, recomputed {want['hash']!r}",
                None,
                "rewrite the numeric lock file",
            )


@dataclass(frozen=True)
class Plan:
    fields: tuple            # ((name, Field), ...) in canonical order
    _schemas: tuple[Any, ...] = field(default=(), compare=False, repr=False, hash=False)
    _feasible: dict[str, tuple[Any, ...]] = field(default_factory=dict, compare=False, repr=False, hash=False)

    def with_meta(
        self,
        schemas: Iterable[Any] = (),
        feasible: dict[str, tuple[Any, ...]] | None = None,
    ) -> Plan:
        """Attach/merge schema provenance and feasible value sets onto this frozen Plan."""
        new_schemas = tuple(schemas) if isinstance(schemas, Iterable) else (schemas,)
        merged_schemas = self._schemas + new_schemas
        merged_feasible = dict(self._feasible)
        if feasible:
            for k, v in feasible.items():
                merged_feasible[k] = tuple(v)
        object.__setattr__(self, "_schemas", merged_schemas)
        object.__setattr__(self, "_feasible", merged_feasible)
        return self

    def feasible_for(self, key: str) -> tuple[Any, ...]:
        """Return feasible values for plan field ``key`` (empty tuple if none recorded)."""
        return tuple(self._feasible.get(key, ()))

    def __getitem__(self, k):
        canon = FIELD_ALIASES.get(k, k)
        for n, f in self.fields:
            if n == k or n == canon:
                return f.value
        raise KeyError(k)

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def text(self):
        return "\n".join(
            f"{n} = {json.dumps(_jsonable(f.value), sort_keys=True)}  "
            f"# {f.provenance}: {f.why}"
            + (f" ({f.evidence_ref})" if f.evidence_ref and f.evidence_ref not in f.why else "")
            + (f" [reference: {', '.join(f.reads)}]" if f.reads else "")
            for n, f in self.fields
        )

    def canonical(self):
        return json.dumps({n: _jsonable(f.value) for n, f in self.fields}, sort_keys=True)

    def hash(self):
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:16]

    def numeric_plan(self) -> NumericPlan:
        from .schema import field_affects
        num_fields = []
        num_reasons = []
        for n, f in self.fields:
            if n == "program.core" or field_affects(n) == "bits":
                num_fields.append((n, f.value))
                num_reasons.append((n, f"{f.provenance}: {f.why}"))
        return NumericPlan(fields=tuple(num_fields), reasons=tuple(num_reasons))

    def numeric_hash(self) -> str:
        return self.numeric_plan().hash()

    def lock_dict(self):
        return {"schema": LOCK_SCHEMA, "hash": self.hash(), "numeric_hash": self.numeric_hash(),
                "fields": {n: _jsonable(f.value) for n, f in self.fields}}

    def schedule_lock_dict(self) -> dict:
        from .schema import field_affects
        return {
            "schema": LOCK_SCHEMA,
            "kind": "schedule",
            "target": self["target"],
            "hash": self.hash(),
            "numeric_hash": self.numeric_hash(),
            "fields": {
                n: _jsonable(f.value)
                for n, f in self.fields
                if n != "program.core" and field_affects(n) != "bits"
            },
        }

    def check_numeric_lock(self, lock: dict):
        self.numeric_plan().check_lock(lock)

    def check_schedule_lock(self, lock: dict):
        schema = lock.get("schema", 1)
        if schema > LOCK_SCHEMA:
            raise EmitError(
                "E-LOCK",
                f"schedule lock written with plan schema {schema}, newer than this generator's {LOCK_SCHEMA}",
                None,
                "use the generator that wrote the lock",
            )
        if schema < LOCK_SCHEMA:
            renamed, added, removed = self.migrate_lock(lock)      # E-LOCK on a changed default
            raise EmitError(
                "E-LOCK-SCHEMA",
                f"schedule lock written with plan schema {schema}; this generator writes schema {LOCK_SCHEMA} "
                f"({SCHEMA_HISTORY[LOCK_SCHEMA]}).  Every value carried over is unchanged except the schema's "
                f"own changes {list(self.changed_by_schema)}; renamed {renamed}, new {added}, removed {removed}",
                None,
                "python -m sleek.dsl build --migrate <name> rewrites the lock at the new schema "
                "(it re-checks that no carried value changed)",
            )
        kind = lock.get("kind")
        if kind is not None and kind != "schedule":
            raise EmitError(
                "E-LOCK",
                f"expected schedule lock (kind='schedule'), got kind={kind!r}",
                None,
                "pass the target's <target>/<name>.lock.json lock file",
            )
        want = self.schedule_lock_dict()
        if lock.get("target") != want["target"]:
            raise EmitError(
                "E-LOCK",
                f"schedule lock target mismatch: lock has {lock.get('target')!r}, recomputed {want['target']!r}",
                None,
                "use the schedule lock for this target",
            )
        if lock.get("numeric_hash") != want["numeric_hash"]:
            raise EmitError(
                "E-LOCK",
                f"schedule lock numeric_hash mismatch: lock has {lock.get('numeric_hash')!r}, "
                f"recomputed {want['numeric_hash']!r}",
                None,
                "rewrite the schedule lock file after updating the numeric plan",
            )
        raw_old = lock.get("fields", {})
        old, alias_hit = _resolve_lock_fields(raw_old, label="schedule lock")
        mine = want["fields"]
        for n, v in mine.items():
            if n not in old:
                raise EmitError(
                    "E-LOCK",
                    f"schedule plan field {n!r} is missing from the schedule lock file",
                    None,
                    "delete the schedule lock file to accept the new plan, or pin the field",
                )
            if old[n] != v:
                raise EmitError(
                    "E-LOCK",
                    f"schedule plan field {n!r} changed: lock has {old[n]!r}, recomputed {v!r}",
                    None,
                    f"pin {n} in the program, or delete the schedule lock file to accept it",
                )
        for n in old:
            if n not in mine:
                raise EmitError(
                    "E-LOCK",
                    f"schedule lock field {n!r} no longer exists",
                    None,
                    "delete the schedule lock file to accept the new plan",
                )
        expected_hash = (
            hashlib.sha256(json.dumps({**{n: _jsonable(f.value) for n, f in self.fields},
                                       **{old_k: _jsonable(self[new_k]) for old_k, new_k in FIELD_ALIASES.items()
                                          if new_k in mine}}, sort_keys=True).encode()).hexdigest()[:16]
            if alias_hit else want["hash"]
        )
        if lock.get("hash") != want["hash"] and not (
            alias_hit
            and lock.get("hash") in {
                want["hash"],
                hashlib.sha256(
                    json.dumps(
                        {
                            (_CANON_TO_ALIAS.get(n, n)): _jsonable(f.value)
                            for n, f in self.fields
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:16],
                expected_hash,
            }
        ):
            raise EmitError(
                "E-LOCK",
                f"schedule lock hash mismatch: lock has {lock.get('hash')!r}, recomputed {want['hash']!r}",
                None,
                "rewrite the schedule lock file",
            )

    def migrate_lock(self, lock: dict):
        """Read an older lock through the renames between schemas.

        Returns (renamed, added, removed).  Raises E-LOCK if any value carried over differs from the
        recomputed one: that is a changed default, whatever happened to the field's name."""
        schema = lock.get("schema", 1)
        names = [n for n, _ in self.fields]
        mine = dict(self.fields)
        fields = dict(lock.get("fields", {}))
        renamed = []
        for s in range(schema, LOCK_SCHEMA):
            for old, new in MIGRATIONS[s](names).items():
                if old in fields and new is not None:
                    fields[new] = fields.pop(old)
                    renamed.append((old, new))
        changed = []
        for s in range(schema + 1, LOCK_SCHEMA + 1):
            for n, (a, b, why) in SCHEMA_CHANGED_DEFAULTS.get(s, {}).items():
                new = _jsonable(mine[n].value) if n in mine else None
                if n in fields and n in mine and fields[n] != new and (a == "*" or fields[n] == a) \
                        and (b == "*" or new == b) and mine[n].provenance != "pinned":
                    changed.append((n, a if a != "*" else fields[n], new, why))
                    fields[n] = new
        object.__setattr__(self, "changed_by_schema", tuple(changed))   # read by build --migrate
        for n in names:
            if n in fields and fields[n] != _jsonable(mine[n].value):
                was = next((o for o, nw in renamed if nw == n), None)
                raise EmitError("E-LOCK", f"plan field {n!r}{f' (schema {schema}: {was!r})' if was else ''} "
                                f"changed: lock has {fields[n]!r}, recomputed {_jsonable(mine[n].value)!r} "
                                f"-- a changed default, not only the schema change {schema} -> {LOCK_SCHEMA}",
                                None, f"pin {n} in the program, or delete the lock file to accept it")
        added = [n for n in names if n not in fields]
        removed = [n for n in fields if n not in mine]
        return renamed, added, removed

    def check_lock(self, lock: dict):
        kind = lock.get("kind")
        if kind == "numeric":
            return self.check_numeric_lock(lock)
        if kind == "schedule":
            return self.check_schedule_lock(lock)
        schema = lock.get("schema", 1)
        if schema > LOCK_SCHEMA:
            raise EmitError("E-LOCK-SCHEMA", f"lock written with plan schema {schema}, newer than this "
                            f"generator's {LOCK_SCHEMA}", None, "use the generator that wrote the lock")
        if schema < LOCK_SCHEMA:
            renamed, added, removed = self.migrate_lock(lock)      # E-LOCK on a changed default
            raise EmitError("E-LOCK-SCHEMA", f"lock written with plan schema {schema}; this generator "
                            f"writes schema {LOCK_SCHEMA} ({SCHEMA_HISTORY[LOCK_SCHEMA]}).  Every value "
                            f"carried over is unchanged except the schema's own changes "
                            f"{list(self.changed_by_schema)}; renamed {renamed}, new {added}, removed {removed}",
                            None, "python -m sleek.dsl build --migrate <name> rewrites the lock at the new "
                            "schema (it re-checks that no carried value changed)")
        old, _alias_hit = _resolve_lock_fields(lock.get("fields", {}), label="lock")
        for n, f in self.fields:
            if n not in old:
                raise EmitError("E-LOCK-NEW", f"plan field {n!r} is not in the lock file", None,
                                "delete the lock file to accept the new plan, or pin the field")
            if old[n] != _jsonable(f.value):
                raise EmitError("E-LOCK", f"plan field {n!r} changed: lock has {old[n]!r}, "
                                f"recomputed {(_jsonable(f.value))!r}", None,
                                f"pin {n} in the program, or delete the lock file to accept it")
        for n in old:
            if n not in dict(self.fields):
                raise EmitError("E-LOCK-GONE", f"lock field {n!r} no longer exists", None,
                                "delete the lock file to accept the new plan")


# Forward-compatible field aliases accepted on lock checks, lookups & pin overrides (preserves canonical plan.hash()).
FIELD_ALIASES: dict[str, str] = {
    "tcgen05.attn_softmax_v2": "tcgen05.attn_ptx_softmax",
}
_CANON_TO_ALIAS: dict[str, str] = {v: k for k, v in FIELD_ALIASES.items()}


def _resolve_lock_fields(raw_fields: dict[str, Any], *, label: str) -> tuple[dict[str, Any], bool]:
    """Translate ``FIELD_ALIASES`` keys to canonical names, failing loud on conflicting pairs."""
    out: dict[str, Any] = {}
    alias_hit = False
    for k, v in dict(raw_fields).items():
        canon = FIELD_ALIASES.get(k, k)
        if canon != k:
            alias_hit = True
        if canon in out and out[canon] != v:
            raise EmitError(
                "E-LOCK",
                f"{label} contains conflicting alias and canonical values for {canon!r}: "
                f"{out[canon]!r} vs {v!r}",
                None,
                f"keep only canonical field {canon!r} in the lock file",
            )
        out[canon] = v
    return out, alias_hit


def _resolve_alias_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize ``overrides`` via ``FIELD_ALIASES``, raising ``EmitError('E-PIN')`` on conflicts."""
    out: dict[str, Any] = {}
    for k, v in dict(overrides or {}).items():
        canon = FIELD_ALIASES.get(k, k)
        if canon in out and out[canon] != v:
            raise EmitError(
                "E-PIN",
                f"conflicting overrides for alias {k!r} and canonical field {canon!r}: "
                f"{out[canon]!r} vs {v!r}",
                None,
                f"supply only canonical field {canon!r}",
            )
        out[canon] = v
    return out

# Lock-file schema = the plan's field set.  A schema change renames, adds or removes fields; it is
# told apart from a changed default by reading the old lock through MIGRATIONS (Plan.check_lock).
LOCK_SCHEMA = 15
SCHEMA_HISTORY = {
    1: "one store and one epilogue: epi_tile, epi_stage, epilogue.expr, epilogue.inputs",
    2: "the emitter walks nodes: per-sink sink.<out>.*, per-epilogue epilogue.<i>.*, recipe.* "
       "(choices that only reproduce the hand-written reference), sf_vec for block-scaled MMAs",
    3: "the schedule is a plan field: shape, backend, tile_order, warps.groups, "
       "threads.epilogue",
    4: "derived fields read no reference constant: regs.launch, and the quantisers' "
       "sink.<q>.xch_floats / v_pitch / v_rows become plan fields; regs.compute / regs.load are derived",
    5: "card facts apart from the architecture: a card field; max_active_clusters is a launch "
       "argument",
    6: "one epilogue path: epilogue.<i>.held for every value on the classic skeletons",
    7: "the program surface: program.core (the core program's hash); aliasing is the plan "
       "field smem.alias (was aliases); a tap's mechanism is tap.<t>.via (taps no longer carries it); a "
       "value's rounding is part of the value (round_to) and an epilogue input is named by its tensor",
    8: "epilogue input load forms: values.<input>.load (direct / staged / tma) for every input of "
       "the value node, values.<input>.tma for a TMA channel; values in single-value programs are named y; "
       "inputs are declared before outputs (the math form's order)",
    9: "one backend: the fields backend, persistent, smem.alias and checker.static_k_tiles are gone",
    10: "extents: the multiple each GEMM dim must be, and why; checked before launch",
    11: "values.<input>.read: how a staged or TMA-loaded input is read from shared memory",
    12: "tile_schedule: how tiles reach the CTAs (static: a fixed sequence per CTA; clc: dynamic, by cluster launch "
        "control), and tile_schedule.ring under clc",
    13: "epilogue.<i>.contract: each addition with a product operand of a GEMM epilogue is one fma, which product fused; "
        "present on the epilogues that have such an addition",
    14: "program.core is target-independent (target moved out of canonical core_text; target lives as its own plan field)",
    15: "split lock files into target-independent numeric lock (<name>.numeric.lock.json) and per-target schedule "
        "lock (<target>/<name>.lock.json), and record numeric_hash",
}
# Defaults a schema deliberately changed (a derivation that differs from a copied value is reported,
# not bent to match).  A migration accepts exactly these transitions and names them.
SCHEMA_CHANGED_DEFAULTS = {
    15: {"recipe.ref": ("*", "*", "neutral wording for BF16 ping-pong reference description")},
    14: {"program.core": ("*", "*", "program.core is target-independent (target moved out of canonical core_text)")},
    4: {"regs.compute": (232, 240, "the launch pool less the load group's (was the examples' 232)"),
        "regs.load": (40, 24, "the setmaxnreg floor, the load role's measured need (was 40)"),
        # "*": any old value, recomputed by the corrected model (classic: mbarriers before the data)
        "smem_map": ("*", "*", "the Storage struct puts the mbarriers first"),
        "smem_bytes": ("*", "*", "the Storage struct puts the mbarriers first")},
    5: {"max_active_clusters": (70, "launch", "the SM count is read at launch, not compiled in"),
        "checker.static_k_tiles": ("*", "*", "a field of the retired Task Scheduling backend: its "
                                   "checker's static K-tile counts")},
    9: {"program.core": ("*", "*", "the plan hashes the core text with values renamed in order")},
    8: {**{f"epilogue.{i}.{k}": ("*", "*", "single values are named y; value order follows the "
                                 "stores") for i in range(4) for k in ("expr", "inputs")},
        "smem_map": ("*", "*", "an input's shared buffer is part of the map in declaration order"),
        "program.core": ("*", "*", "the core text is readable (infix values) and values are named")},
    7: {"taps": ("*", "*", "the tap's mechanism moved to tap.<t>.via"),
        "smem_map": ("*", "*", "a scale tensor is named <tensor>_sf (was sfa / sfb / sfd / s0..)"),
        **{f"epilogue.{i}.{k}": ("*", "*", "a value's rounding is part of the value (round_to); "
                                 "an epilogue input is named by its tensor") for i in range(4)
           for k in ("expr", "inputs")}},
}


def _renames_1_to_2(names):
    """Schema 1 had one store and one epilogue, so each old field maps to exactly one new one."""
    def unique(pattern):
        hits = [n for n in names if re.fullmatch(pattern, n)]
        return hits[0] if len(hits) == 1 else None
    return {"epi_tile": unique(r"sink\.[^.]+\.epi_tile"), "epi_stage": unique(r"sink\.[^.]+\.epi_stage"),
            "epilogue.expr": "epilogue.0.expr", "epilogue.inputs": "epilogue.0.inputs"}


def _renames_6_to_7(names):
    """Schema 7: aliases -> smem.alias; adds program.core and tap.<t>.via.  Names come from the program's
    Python names: the backward site's outputs q0 / q1 / q2 are main / side / act."""
    r = {"aliases": "smem.alias"}
    if any(n.startswith("sink.main.") for n in names):
        for old, new in (("q0", "main"), ("q1", "side"), ("q2", "act")):
            r.update({f"sink.{old}.{k}": f"sink.{new}.{k}" for k in
                      ("blocks", "via", "v_pitch", "v_rows", "xch_floats", "smem")})
    if "values.pre.stage" in names:
        r["values.x.stage"] = "values.pre.stage"
    return r


def _renames_none(names):
    return {}


MIGRATIONS = {
    1: _renames_1_to_2,
    6: _renames_6_to_7,
    **{s: _renames_none for s in (2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14)},
}


def _jsonable(v):
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


# ------------------------------------------------------------------------------ defaults
# Every constant taken from a reference kernel lives in reference.py; a field whose rule reads it is
# ``arbitrary``.  Measured values live here with their evidence id and the card they were measured on
# (a measurement is a fact about the card it ran on).
CARD = "RTX 5070 Ti (SM120, 70 SMs, 48 MiB L2)"
# Tile schedules measured in context (the owner,: "other programs keep their schedule unless measured in
# context"): a program's core hash (program.core) -> (schedule, why, with the evidence of the measurement beside the
# kernels the program runs with). Every other program keeps the static schedule.
SCHEDULE_IN_CONTEXT = {
    # design answer Q-clc (6 Dec 2026) + (CP-10 / G1):
    # Huge-grid standalone GEMMs measured faster in context with CLC + Blackwell PDL. Small-grid / concurrent side-stream
    # GEMMs (wgrads 36-144 tiles, dgrad/down/attn_out 1536 tiles) stay static + PDL to prevent CLC ring pre-cancellation
    # from starving SMs under concurrent main/side streams ([ev:clc-schedule]).
    "7014b8e4b56832d5": ("clc", "evaluation head call screen (5 quiet trials: 0.9910 vs 0.9934 static relative to baseline "
                                f"[ev:clc-schedule]; {CARD}); measured in context with PDL"),
    "8d1089b78e1b961f": ("clc", f"head_lse call sweep (5 trials: tile order M with CLC 1.0589 vs 1.0704 without CLC relative to baseline; "
                                f"[ev:clc-schedule]; {CARD}); measured in context with PDL"),
    "874d119d13860705": ("clc", f"l6 mx8_head_lse (12800 tiles, gemm_first + paced CLC + PDL: 1155.6 us vs 1168.3 us; [ev:clc-schedule]; {CARD})"),
    "15e547eec6ab9c79": ("clc", f"l6 mx8_head_lse (12800 tiles, gemm_first + epi_stage=2 + paced CLC + PDL: 1142.9 us; [ev:clc-schedule]; {CARD})"),
    "65197502229cf185": ("clc", f"l6 down_projection (forward-only s=15, paced CLC + PDL: 0B spills, 8.506 -> 8.443 ms in l6; [ev:clc-schedule]; {CARD})"),
    "de3fd7c91a35a066": ("clc", f"l6 down_projection (TMA+ldmatrix residual + paced CLC + PDL: 487.7 -> 475.9 us; [ev:clc-schedule]; {CARD})"),
    "3ec6759002a33388": ("clc", f"l6 down_projection (TMA+ldmatrix residual + L2 swz=8 + paced CLC + PDL: 485.7 -> 481.8 us; [ev:clc-schedule]; {CARD})"),
    "75bec37c50334367": ("clc", f"l6 down_projection (TMA+ldmatrix residual + L2 swz=8 + epi_stage=2 + paced CLC + PDL: 470.7 -> 469.7 us; [ev:clc-schedule]; {CARD})"),
    "df0e1b3395fa81b6": ("clc", f"l6 attn_out_projection (forward-only s=15, paced CLC + PDL: 0B spills in l6; [ev:clc-schedule]; {CARD})"),
    "c9c9168edac3e076": ("clc", f"l6 attn_out_projection (TMA+ldmatrix residual + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "3c3118d9f84e9bce": ("clc", f"l6 attn_out_projection (TMA+ldmatrix residual + L2 swz=8 + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "782f7813fbc4b835": ("clc", f"l6 attn_out_projection (TMA+ldmatrix residual + L2 swz=8 + gemm_first + paced CLC + PDL: 0B spills, 163.7 -> 162.3 us; [ev:clc-schedule]; {CARD})"),
    "9d3290ff81227218": ("clc", f"mlp_backward (6144 tiles, gemm_first + paced CLC + PDL: 0B spills, 806.7 us; [ev:clc-schedule]; {CARD})"),
    "bde9755003719723": ("clc", f"l6 mlp_backward (6144 tiles, gemm_first + L2 swz=8 + paced CLC + PDL: 0B spills, 815.5 -> 790.5 us; [ev:clc-schedule]; {CARD})"),
    "92f3afda638e0b4d": ("clc", f"l6 wgrad.head mx8_gemm_f32_acc_mn (32-bit TMA c-load + 32x32 epi + CLC + PDL: 1137.5 -> 1081.3 us; [ev:clc-schedule]; {CARD})"),
    "3eaeeae29a5e7e71": ("clc", f"l6 wgrad.head mx8_gemm_f32_acc_mn (32-bit TMA c-load + 32x32 epi + L2 swz=8 + CLC + PDL: 1147.0 -> 1131.1 us; [ev:clc-schedule]; {CARD})"),
    "e179b2bd81693490": ("clc", f"l6 wgrad.head mx8_gemm_f32_mn (2400 tiles, L2 swz=8 + CLC + PDL: 1110.9 -> 1099.5 us; [ev:clc-schedule]; {CARD})"),
    "b2f07752c048f3de": ("clc", f"l6 wgrad.head mx8_gemm_f32_mn (2400 tiles, L2 swz=4 + CLC + PDL: 1068.8 -> 1051.3 us; [ev:clc-schedule]; {CARD})"),
    "45dd63ea00738cb3": ("clc", f"l6 mx8_head_lse_excl (12800 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "11fced9261bce009": ("clc", f"up_projection (6144 tiles, pingpong + paced CLC + PDL: 0.996x baseline; [ev:clc-schedule]; {CARD})"),
    "f6960557b3d828f0": ("clc", f"qkv_qkn_rope_projection (4608 tiles, pingpong + paced CLC + PDL: 0.910x baseline; [ev:clc-schedule]; {CARD})"),
    "f4cd2897686df187": ("clc", f"l6 qkv_qkn_rope_projection (4608 tiles, pingpong + L2 swz=4 + paced CLC + PDL: 444.7 -> 440.1 us; [ev:clc-schedule]; {CARD})"),
    "70ee5c6ecc147198": ("clc", f"l6 muon batched_bf16_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "4b3e268beb939666": ("clc", f"l6 muon batched_bf16_sym (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "8f6358e84332b5ea": ("clc", f"l6 muon batched_bf16_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "7ca0bc09e43109cc": ("clc", f"l6 muon batched_bf16_product (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "342266417f6e504b": ("clc", f"l6 muon batched_bf16_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "1c644f95e238df19": ("clc", f"l6 muon batched_mx_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "4a3437d513cd5af1": ("clc", f"l6 dgrad mx8_gemm (1536 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "305454c880e8a2c5": ("clc", f"l6 dgrad mx8_gemm (L2 swz=8 + pingpong + paced CLC + PDL: head dgrad 1018.2 -> 1012.2 us, qkv dgrad 351.1 -> 349.8 us; [ev:clc-schedule]; {CARD})"),
    "8b679c374f6480b6": ("direct", f"wgrad mx8_gemm_am (144 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "340b471a23b2321d": ("direct", f"wgrad mx8_gemm_bn (108 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "3564487c3da82107": ("direct", f"wgrad mx8_gemm_mn (192 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "8b6c0bba449bf861": ("clc", f"l6 muon batched_mx_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "76ecebafb6e0fe83": ("clc", f"l6 muon batched_mx_poly (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "44712eeda3eb1536": ("clc", f"l6 muon batched_mx_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "41d836e48932ae67": ("clc", f"l6 wgrad.head mx8_gemm_f32_mn (2400 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "f90d00eb9d43f805": ("clc", f"l6 wgrad.head mx8_gemm_f32_acc_mn (2400 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "40a474ef0731dbef": ("clc", f"m0_eval gemm_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "445bb66e7a7032b0": ("clc", f"m0_eval gemm_add_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "d85a08ad95e064c1": ("clc", f"m0_eval gemm_act_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    # Target-independent program.core hashes (Lock Schema 14 — exact 1-to-1 equivalents of the 25 active entries above):
    "11fa8e3da518c94a": ("clc", f"up_projection (6144 tiles, pingpong + paced CLC + PDL: 0.996x baseline; [ev:clc-schedule]; {CARD})"),
    "cd582c89964c5e53": ("clc", f"l6 down_projection (TMA+ldmatrix residual + L2 swz=8 + paced CLC + PDL: 485.7 -> 481.8 us; [ev:clc-schedule]; {CARD})"),
    "ce26a24e0fda3960": ("clc", f"l6 mlp_backward (6144 tiles, gemm_first + L2 swz=8 + paced CLC + PDL: 0B spills, 815.5 -> 790.5 us; [ev:clc-schedule]; {CARD})"),
    "6fc165a2afb95ad7": ("clc", f"l6 qkv_qkn_rope_projection (4608 tiles, pingpong + L2 swz=4 + paced CLC + PDL: 444.7 -> 440.1 us; [ev:clc-schedule]; {CARD})"),
    "870d378bd223dcb2": ("clc", f"m0_eval gemm_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "d0fa0ecb7174552a": ("clc", "evaluation head call screen (5 quiet trials: 0.9910 vs 0.9934 static relative to baseline "
                                f"[ev:clc-schedule]; {CARD}); measured in context with PDL"),
    "d5251d3ae05f13ff": ("clc", f"m0_eval gemm_add_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "4195706012af8490": ("clc", f"m0_eval gemm_act_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "0cc0a5099687b354": ("clc", f"l6 muon batched_mx_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "73602f81e186f56f": ("clc", f"l6 muon batched_mx_poly (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "33b9493696150baa": ("clc", f"l6 muon batched_bf16_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "49a88b0ac43c1e7e": ("clc", f"l6 muon batched_bf16_sym (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "14e0c24c78cbbd81": ("clc", f"l6 muon batched_bf16_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "b70b29adf54466da": ("clc", f"l6 muon batched_mx_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "1c6abb7564e967c1": ("clc", f"l6 muon batched_mx_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "583303ead69a9f09": ("clc", f"l6 muon batched_bf16_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "4152704a9a28a47b": ("clc", f"l6 muon batched_bf16_product (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "66bf41561b6d33a9": ("clc", f"l6 mx8_head_lse (12800 tiles, gemm_first + epi_stage=2 + paced CLC + PDL: 1142.9 us; [ev:clc-schedule]; {CARD})"),
    "d9a2e3d97db5361a": ("clc", f"l6 mx8_head_lse_excl (12800 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "b2428ae4dadfdf87": ("clc", f"l6 dgrad mx8_gemm (1536 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "6fcbbd85837b325b": ("direct", f"wgrad mx8_gemm_am (144 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "31244c6f072eef4c": ("direct", f"wgrad mx8_gemm_bn (108 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "2c72c91814f9890d": ("direct", f"wgrad mx8_gemm_mn (192 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "b68c8f644805d5d8": ("clc", f"l6 wgrad.head mx8_gemm_f32_mn (2400 tiles, L2 swz=8 + CLC + PDL: 1110.9 -> 1099.5 us; [ev:clc-schedule]; {CARD})"),
    "8e2a04c2586f340d": ("clc", f"l6 wgrad.head mx8_gemm_f32_acc_mn (32-bit TMA c-load + 32x32 epi + L2 swz=8 + CLC + PDL: 1147.0 -> 1131.1 us; [ev:clc-schedule]; {CARD})"),
    # Public-catalog neutral-pin-reason aliases (exact 1-to-1 equivalents of the 24 entries above):
    "57633e7c2a10d0a9": ("clc", f"up_projection (6144 tiles, pingpong + paced CLC + PDL: 0.996x baseline; [ev:clc-schedule]; {CARD})"),
    "7b3c5eaf19072d02": ("clc", f"l6 down_projection (TMA+ldmatrix residual + L2 swz=8 + paced CLC + PDL: 485.7 -> 481.8 us; [ev:clc-schedule]; {CARD})"),
    "d83aa3e78ae075ba": ("clc", f"l6 mlp_backward (6144 tiles, gemm_first + L2 swz=8 + paced CLC + PDL: 0B spills, 815.5 -> 790.5 us; [ev:clc-schedule]; {CARD})"),
    "d0af15f12f44a729": ("clc", f"l6 qkv_qkn_rope_projection (4608 tiles, pingpong + L2 swz=4 + paced CLC + PDL: 444.7 -> 440.1 us; [ev:clc-schedule]; {CARD})"),
    "92655c6d6dd85e22": ("clc", f"m0_eval gemm_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "a22b9b4eb9d26866": ("clc", "evaluation head call screen (5 quiet trials: 0.9910 vs 0.9934 static relative to baseline "
                                f"[ev:clc-schedule]; {CARD}); measured in context with PDL"),
    "78fb7d2ec9c1062f": ("clc", f"m0_eval gemm_add_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "7f40d341a7d376cd": ("clc", f"m0_eval gemm_act_bf16_rr (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "08fee392d633a534": ("clc", f"l6 muon batched_mx_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "ac5cab1fd0018e21": ("clc", f"l6 muon batched_mx_poly (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "ad72d1be416de9e4": ("clc", f"l6 muon batched_bf16_gram (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "3d59a7f677f933b8": ("clc", f"l6 muon batched_bf16_sym (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "78ba0a8c5bb1c131": ("clc", f"l6 muon batched_bf16_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "9c5cb4831180908e": ("clc", f"l6 muon batched_mx_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "ffd59a2a4294b6a6": ("clc", f"l6 muon batched_mx_beta (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "a46737f922a2855b": ("clc", f"l6 muon batched_bf16_affine (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "7dd78d9dc3bf0d57": ("clc", f"l6 muon batched_bf16_product (pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "60c11f93dd6f4662": ("clc", f"l6 mx8_head_lse (12800 tiles, gemm_first + epi_stage=2 + paced CLC + PDL: 1142.9 us; [ev:clc-schedule]; {CARD})"),
    "9a395ce763f2a9f3": ("clc", f"l6 dgrad mx8_gemm (1536 tiles, pingpong + paced CLC + PDL; [ev:clc-schedule]; {CARD})"),
    "00c3c758ec840d2b": ("direct", f"wgrad mx8_gemm_am (144 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "5c5ed7f865591e60": ("direct", f"wgrad mx8_gemm_bn (108 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "54038676cfa800e0": ("direct", f"wgrad mx8_gemm_mn (192 tiles, cooperative + direct 1-CTA/tile + PDL; quiet-GPU paired run measured cooperative+CLC regresses full CUDA-Graph step by +6.3 ms/upd by blocking PDL overlap; [ev:clc-schedule]; {CARD})"),
    "5c40d08c435c5f73": ("clc", f"l6 wgrad.head mx8_gemm_f32_mn (2400 tiles, L2 swz=8 + CLC + PDL: 1110.9 -> 1099.5 us; [ev:clc-schedule]; {CARD})"),
    "796b752ca4c1747e": ("clc", f"l6 wgrad.head mx8_gemm_f32_acc_mn (32-bit TMA c-load + 32x32 epi + L2 swz=8 + CLC + PDL: 1147.0 -> 1131.1 us; [ev:clc-schedule]; {CARD})"),
}
SCHEDULES = ("static", "clc", "direct")
CLC_RING = 4
REL_EV = "[ev:release-fence]"
REG_EV = "[ev:register-pool]"
SWEEP_EV = "[ev:pingpong-recipe-sweep]"
EPI_EV = "[ev:epi-and-coop-sweeps]"
MEASURED = {
    # (op, shape, backend) -> main-loop order, where a measurement chose it (a measurement on one
    # backend says nothing about another's instruction stream)
    ("mainloop", "MmaMXF8Op", "pingpong", "classic"): (
        "ldmatrix_first", f"gemm_first costs 5.0 % at the up site and 0.5 % at the backward site ({SWEEP_EV}; {CARD})"),
    ("mainloop", "MmaMXF8Op", "cooperative", "classic"): (
        "ldmatrix_first", f"beats gemm_first by 1.9 % on cooperative MXFP8 (514.4 vs 524.3 us; {EPI_EV}; {CARD})"),
    ("mainloop", "MmaF16BF16Op", "cooperative", "classic"): (
        "ldmatrix_first", f"ties gemm_first on cooperative BF16 (404.5 vs 404.5 us; {EPI_EV}; {CARD})"),
    ("mainloop", "MmaF16BF16Op", "pingpong", "classic"): (
        "ldmatrix_first", f"beats gemm_first by 2.0 % on ping-pong BF16 (388.8 vs 396.7 us; {EPI_EV}; {CARD})"),
    # (op, shape, backend) -> epilogue tile for a 16-bit C: no SM120 rule exists in the library (its Blackwell
    # helper is for SM100's TMEM epilogue), so a measurement over the tiles that fit decides
    ("epi_tile", "MmaMXF8Op", "pingpong", "classic"): (
        (64, 32), f"(32, 32) ties, (128, 32) costs 1.4 % and (64, 64) 3.0 % at the up site ({SWEEP_EV}; {CARD})"),
    ("epi_tile", "MmaMXF8Op", "cooperative", "classic"): (
        (64, 32), f"(32, 32) faults on 4-warp M-span; (64, 32) keeps 4 KiB/stage headroom (515.0 us; {EPI_EV}; {CARD})"),
    ("epi_tile", "MmaF16BF16Op", "cooperative", "classic"): (
        (64, 32), f"(32, 32) faults on 4-warp M-span; (64, 32) ties (128, 32) at 405.1 us ({EPI_EV}; {CARD})"),
    ("epi_tile", "MmaF16BF16Op", "pingpong", "classic"): (
        (64, 32), f"ties (64, 64) at 388.8 us and beats (32, 32) 389.8 us with minimal SMEM/stage ({EPI_EV}; {CARD})"),
    # (op, shape, backend) -> epilogue stage count default (4 where >=2 AB stages fit, else 2)
    ("epi_stage", "MmaMXF8Op", "pingpong", "classic"): (
        4, f"2, 4 and 6 tie within 0.5 % (476.8 / 477.9 / 479.2 us; {EPI_EV}; {SWEEP_EV}; {CARD}); 4 where >=2 AB stages fit else 2"),
    ("epi_stage", "MmaMXF8Op", "cooperative", "classic"): (
        4, f"4 beats 2 by 1.0 % on cooperative MXFP8 (513.0 vs 518.1 us; {EPI_EV}; {CARD}); 2 where 4 leaves <2 AB stages"),
    ("epi_stage", "MmaF16BF16Op", "cooperative", "classic"): (
        4, f"2 and 4 tie on cooperative BF16 (405.1 vs 405.2 us; {EPI_EV}; {CARD}); 2 where 4 leaves <2 AB stages"),
    ("epi_stage", "MmaF16BF16Op", "pingpong", "classic"): (
        4, f"4 ties 2 on ping-pong BF16 (388.8 vs 389.2 us; {EPI_EV}; {CARD}); 2 where 4 leaves <2 AB stages"),
    # (op, shape, backend) -> smem store atom
    ("store_atom", "MmaMXF8Op", "pingpong", "classic"): (
        ("sm120", 2), f"StMatrix x2 beats/ties x4 on ping-pong MXFP8 (478.9 vs 480.4 us; {EPI_EV}; {SWEEP_EV}; {CARD})"),
    ("store_atom", "MmaMXF8Op", "cooperative", "classic"): (
        ("sm120", 2), f"StMatrix x2 (514.7 us); StMatrix x4 faults on cooperative MXFP8 ({EPI_EV}; {CARD})"),
    ("store_atom", "MmaF16BF16Op", "cooperative", "classic"): (
        ("sm90", 4), f"StMatrix x4 ties x2 on cooperative BF16 (405.2 vs 405.1 us; {EPI_EV}; {CARD})"),
    ("store_atom", "MmaF16BF16Op", "pingpong", "classic"): (
        ("sm90", 4), f"StMatrix x4 ties x2 on ping-pong BF16 (389.2 vs 388.8 us; {EPI_EV}; {CARD})"),
}
SHAPE_DEFAULT = {
    "MmaMXF8Op": ("pingpong", "ping-pong beats cooperative by 5.7-8.2 % on the plain GEMM at the up, qkv "
                  "and attn_out shapes, by 5 % with the fused up-projection epilogue, and at the backward site "
                  "(868 vs 1 009 us); the one loss measured is the plain GEMM at the down shape with M fastest "
                  f"(868.4 vs 838.7 us) ([ev:schedule-shape-mxfp8]; {CARD})"),
    "MmaF16BF16Op": ("cooperative", "two lanes measured 0.993-1.009x the single-lane kernel, no "
                     f"gain ([ev:schedule-shape-bf16]; {CARD})"),
}
TIES = {
    ("epi_stage", "MmaMXF8Op", "pingpong", "classic"):
        f"2 and 4 tie at the up site (570.4 / 573.5 us, inside the ~2 % run-to-run spread; {SWEEP_EV}; {CARD}); the "
        "8 KiB that 2 frees buy no operand stage (a third stage needs 33 792 B)",
    ("store_atom", "MmaMXF8Op", "pingpong", "classic"):
        f"StMatrix x2 and x4 tie at the up site (573.5 / 573.5 us; {SWEEP_EV}; {CARD})",
}
# Warp layouts the library's block-scaled partitioning (SFA/SFB copies, the epilogue's tiled copy)
# rejects for a 4-warp MX group: compiled and refused ([ev:atom-layout]).
ATOM_REJECTED = {("MmaMXF8Op", (4, 1, 1)): "the same size in mode-1 expected, got 4 and 1",
                 ("MmaMXF8Op", (1, 4, 1)): "begin < end expected, got 2 >= 2"}


def _atom_candidates(tile, inst, warps):
    """Warp layouts (am, an, 1) that tile the block with the instruction shape: am x an = the group's
    warps, bM divisible by am x inst_m, bN by an x inst_n."""
    return [(am, warps // am, 1) for am in range(1, warps + 1)
            if warps % am == 0 and tile[0] % (am * inst[0]) == 0 and tile[1] % ((warps // am) * inst[1]) == 0]


# setmaxnreg (PTX ISA 8.5 9.7.17.5 / 9.5 9.7.21.5): per warp group, 24..256, multiples of 8, from a
# per-CTA pool; the pool is what the launch gives the CTA.
SETMAXNREG_MIN, SETMAXNREG_MAX, REG_UNIT = 24, 256, 8
# What compiled kernels showed a role needs (the smallest setmaxnreg budget without a spill;
# [ev:register-pool]).  Used only to check a derived budget, never to make one.
REG_NEEDS = {"load": (24, f"no spill at 24 in four kernels of three families ({REG_EV})"),
             ("compute", "MmaMXF8Op", "pingpong"): (232, f"224 spills (STACK 48), 232 does not ({REG_EV})"),
             ("compute", "MmaMXF8Op", "cooperative"): (208, f"200 spills in the cooperative up projection, 208 does not ({REG_EV})"),
             ("compute", "MmaF16BF16Op", "cooperative"): (168, f"no spill at 168 ({REG_EV})")}


def _epi_tile(tile_mn, c_width):
    """The reference epilogue tile, (min(e0, bM), min(e1, bN)) with (e0, e1) the SM90 helper's for a
    non-cooperative 16-bit C."""
    if c_width not in (16, 32):
        raise EmitError("E-PLAN-EPI", f"no epilogue-tile rule for {c_width}-bit outputs yet",
                        None, "use a 16-bit or FP32 output")
    e = ref("epi_tile")
    return (min(e[0], tile_mn[0]), min(e[1], tile_mn[1]))


OP_FAMILY = {"MmaMXF4Op": "MmaMXF8Op", "MmaMXF4NVF4Op": "MmaMXF8Op", "MmaMXF8F6F4Op": "MmaMXF8Op"}


def _mx_tile(tgt, sf_vec, elem_bits=8, scale_bits=8):
    """Block-scaled MMA tile (derived): bK = 4 x sf_vec (one whole 128 x 4 scale atom per stage; bK 64 is
    rejected by the scale smem layout at 32 per scale, [ev:block-scaled-k-tile]); bM, bN multiples of the scale atom's 128 rows, the
    largest area whose two operand stages and their mbarriers fit the target's shared memory."""
    bk = max(4 * sf_vec, 128)       # NVFP4 at bK 64 (one scale atom per stage) runs wrong [ev:block-scaled-k-tile]
    for bm, bn in sorted(((a, b) for a in (256, 128) for b in (256, 128)), key=lambda t: -t[0] * t[1]):
        if bm * bn > 128 * 128:          # one 4-warp math group: at most 128 FP32 accumulators per thread
            continue
        stage = (bm + bn) * bk * elem_bits // 8 + (bm + bn) * bk // sf_vec * scale_bits // 8   # A, B + scales
        if 2 * stage + 2 * 2 * 8 <= tgt.smem_capacity:
            return (bm, bn, bk)
    raise EmitError("E-PLAN-TILE", "no 128-row multiple fits two operand stages", None,
                    "no spelling fixes this: the operand types need a smaller K tile than the plan has a rule for")


def regs_rule(tgt, threads, math_wgs, load_wgs=1):
    """Derived: the launch gives every thread R = floor(regs_per_sm / threads), rounded
    down to the allocation unit (one CTA per SM); setmaxnreg moves registers between warp groups
    within that pool.  The load group keeps the PTX floor (24; its measured need), the math groups
    share the rest.  Returns (R, load, compute)."""
    if threads % 128 or threads > tgt.max_threads:
        raise EmitError("E-REGS", f"{threads} threads: setmaxnreg needs whole warp groups and at most "
                        f"{tgt.max_threads} threads", None, "change the warp-group layout")
    R = min(255, tgt.regs_per_sm // threads) // REG_UNIT * REG_UNIT
    pool = R * threads
    load = SETMAXNREG_MIN
    comp = min(SETMAXNREG_MAX, (pool - 128 * load * load_wgs) // (128 * math_wgs) // REG_UNIT * REG_UNIT)
    if comp < R or load > R:
        raise EmitError("E-REGS", f"register pool {pool} = {R} x {threads}: math groups would get {comp} "
                        f"< the launch's {R} (setmaxnreg.inc must not lower it)", None,
                        "fewer math warp groups, or no register split")
    return R, load, comp


def _xch_floats(tile, vec):
    """Shuffle quantiser (derived): one partial maximum per (block, sharing warp); every 32-element block
    of the (4, 2, 1) map is split across two warps."""
    return tile[0] * tile[1] // vec * 2


def _v_pitch(bn, width_bits):
    """Smem quantiser staging pitch (derived): a row of bN values plus one 16-byte vector, so that
    consecutive rows start 4 banks apart under the 16-byte staging loads."""
    return bn + 128 // width_bits


def _mark(F, name, note):
    """Prefix a field's reason (the plan text shows it next to the value)."""
    for i, (n, f) in enumerate(F):
        if n == name:
            F[i] = (n, Field(f.value, f.provenance, f"{note}. {f.why}", f.reads))


def _as_graph(prog):
    """Return the underlying ``ProgramGraph`` for a ``ProgramGraph``, ``Program``, or legacy object."""
    from ..graph.program import as_program_graph
    return as_program_graph(prog, optional=True)


def _active_pin_where(g, target: str | None = None) -> dict:
    """Return ``{key: Where}`` for pins active on ``target`` (default ``g.target``)."""
    t = g.target if target is None else target
    return {
        k: pw for k, pw in g.pin_where.items()
        if not g.pin_targets.get(k) or t in g.pin_targets[k]
    }


def _effective_mma_op(g, pop, target: str | None = None):
    """Return ``(mma_op, mma_where)`` honoring an active ``mma_op`` pin on ``g``."""
    t = g.target if target is None else target
    ap = g.active_pins_for(t)
    op_where = g.node_where.get(f"op:{pop.op_id}", g.where)
    if "mma_op" in ap:
        return str(ap["mma_op"]), g.pin_where.get("mma_op", op_where)
    return str(pop.mma_op), op_where


def _graph_epilogues(g):
    """Return ``[(vid, restored_root, extra_inputs_gv, where), ...]`` for every GEMM epilogue value."""
    from ..graph.nodes import MapOp, _restore_spans
    span_built = {}
    out = []
    for op in g.ops:
        if isinstance(op, MapOp) and op.is_epilogue:
            w = g.node_where.get(f"op:{op.op_id}", g.where)
            extra = {nm: g.values[nm] for nm in op.inputs if nm != op.acc_name}
            for vid in op.outputs:
                sp_key = f"epi:{op.op_id}:{vid}"
                root = (
                    _restore_spans(op.bodies[vid], g.expr_spans[sp_key], span_built)
                    if sp_key in g.expr_spans
                    else op.bodies[vid]
                )
                out.append((vid, root, extra, w))
    return out


def prepass_specs(prog):
    """L2 step 3b: unique ``ex.spread(ex.block_rstd(ex.blocks(expr, per), eps))`` prepasses used by any epilogue of
    ``prog``, plus which ``rstd`` block-reduction outputs fuse into each prepass."""
    from ..graph.program import ProgramGraph
    if isinstance(prog, ProgramGraph):
        from ..graph.nodes import ReduceOp
        seen, items = {}, []
        epi_roots = {}
        for vid, root, _extra, _w in _graph_epilogues(prog):
            epi_roots[vid] = root
            if root is None:
                continue
            for nd in _expr.nodes_of(root):
                if nd.op == "spread":
                    br = nd.args[0]
                    key = _expr.canonical(br)
                    if key not in seen:
                        per, eps = br.attr
                        inner = br.args[0].args[0]
                        item = {"idx": len(items), "key": key, "inner": inner,
                                "inner_key": _expr.canonical(inner), "per": per, "eps": eps, "outs": [], "where": br.where}
                        seen[key] = item
                        items.append(item)
        fused = set()
        for op in prog.ops:
            if isinstance(op, ReduceOp) and op.kind == "block" and op.reduce_op == "rstd":
                bkey = _expr.canonical(epi_roots[op.source])
                out_vec = prog.values[op.out].vtype.vec
                for item in items:
                    if item["inner_key"] == bkey and item["per"] == out_vec and item["eps"] == op.eps:
                        item["outs"].append(op)
                        fused.add(op.op_id)
                        break
        return items, fused

    seen, items = {}, []
    for e in prog.epilogues:
        if e.root is None:
            continue
        for nd in _expr.nodes_of(e.root):
            if nd.op == "spread":
                br = nd.args[0]
                key = _expr.canonical(br)
                if key not in seen:
                    per, eps = br.attr
                    inner = br.args[0].args[0]
                    item = {"idx": len(items), "key": key, "inner": inner,
                            "inner_key": _expr.canonical(inner), "per": per, "eps": eps, "outs": [], "where": br.where}
                    seen[key] = item
                    items.append(item)
    fused = set()
    for b in getattr(prog, "blockreds", ()):
        if b.op != "rstd":
            continue
        bkey = _expr.canonical(b.value.root)
        for item in items:
            if item["inner_key"] == bkey and item["per"] == b.out.vec and item["eps"] == b.eps:
                item["outs"].append(b)
                fused.add(id(b))
                break
    return items, fused


def value_held(g, vid, root, extra_inputs, vias, pre_fused=()):
    """How the classic skeletons hold epilogue value ``vid`` for the tile: "acc" (the
    accumulator re-viewed), "<dtype>" (registers of the value's dtype, or of the one dtype every
    consumer rounds it to), "f32:<dtype>" (FP32 registers holding values rounded to that dtype: a tap or
    a shuffle quantiser reads FP32), "f32" (consumers that do not round), "tap" (read by taps only:
    reduced while it is computed, not held), or "prepass" (fused into a prepass reduction, not held)."""
    from ..graph.nodes import QuantiseOp, ReduceOp, StoreOp, TapOp
    sinks = [op for op in g.ops if (isinstance(op, StoreOp) or (isinstance(op, QuantiseOp) and op.is_gemm_sink)) and op.source == vid]
    taps = [op for op in g.ops if isinstance(op, TapOp) and op.source == vid]
    blocks = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind in ("block", "col_block") and op.source == vid]
    if not sinks and not taps and blocks and all(b.op_id in pre_fused for b in blocks):
        return "prepass"
    if not sinks and not blocks:                         # read by taps only
        return "tap"
    if blocks:
        return "f32"
    identity = root is not None and root.op == "in" and root.attr[0] == 0 and not extra_inputs
    if identity and all(isinstance(s, StoreOp) for s in sinks):
        return "acc"
    vd = root.dtype
    if vd != dt.f32:
        r = vd                                           # rounded in the program: round_to(x, r)
    else:
        rounds = {(g.values[s.dest].vtype.dtype if isinstance(s, StoreOp) else dt.f32) for s in sinks}
        r = next(iter(rounds)) if len(rounds) == 1 else dt.f32
    n_quants = sum(1 for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink)
    fp32_readers = taps or (n_quants == 1
                            and any(isinstance(s, QuantiseOp) and vias[s.op_id] == "shuffle" for s in sinks))
    if r == dt.f32:
        return "f32"
    return f"f32:{r.name}" if fp32_readers else r.name


def quant_via(g, snk, atom, backend, pins):
    """The block-maximum mechanism of a quantising store: (value, provenance, why, cost)."""
    from ..graph.nodes import QuantiseOp
    codes_gv = g.values[snk.out_codes]
    k = f"sink.{snk.out_codes}.via"
    cost = {"shuffle": "warp shuffles + one exchange with the neighbouring warp through shared memory",
            "smem": "a shared-memory round trip: stage bf16 rows, one barrier per pass"}
    if k in pins:
        v = pins[k][0]
        return v, "pinned", pins[k][1], cost.get(v, "")
    n_quants = sum(1 for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink)
    if tuple(atom) == (2, 2, 1) and codes_gv.vtype.dtype.width == 8 and n_quants == 1:
        return ("shuffle", "measured", f"in-register warp-shuffle + aliased TMA S2G on (2, 2, 1) "
                f"ping-pong (0.964x baseline at up_projection, 0 spill sectors; [ev:quantiser-via]; {CARD})", cost["shuffle"])
    if tuple(atom) != (4, 2, 1):
        return "smem", "derived", "the shuffle map is written for (4, 2, 1) and single-quantiser 8-bit (2, 2, 1) groups; this group is not", cost["smem"]
    if codes_gv.vtype.dtype.width == 4:
        return "smem", "derived", "4-bit outputs use the smem quantiser (each thread stores a whole block without byte-sharing races)", cost["smem"]
    return ("shuffle", "arbitrary", "a near tie with the smem round trip on a retired cooperative kernel at the up "
            "site (616.5 vs 626.7 us in one run; with PRE stored and M fastest the smem form was faster, 743.4 vs "
            f"750.6 us; [ev:quantiser-via]; {CARD}); not measured on cutlass.pipeline", cost["shuffle"])


def v_rows(epi_threads, bn):
    """Rows of the smem quantiser's staging pass: one 32-element span per epilogue thread (1 block for
    32-element formats, 2 blocks for 16-element NVFP4), matching the MMA atom's row tiling."""
    return 32 * epi_threads // bn


def tile_bytes(g, tname, block, tile, *, mma_op=None):
    ext = _tile_extent(block, tile)
    gv = g.values[tname]
    n = ext[0] * ext[1]
    width = gv.vtype.dtype.width
    if gv.kind == "scale":
        n //= gv.vtype.vec
    elif mma_op == "MmaMXF8F6F4Op" and width < 8:
        # kind::mxf8f6f4 TMA expands sub-byte (e2m1) tiles into 8-bit b4x16_p64 SMEM containers.
        width = 8
    return n * width // 8


def sink_out(snk):
    if hasattr(snk, "dest"):
        return snk.dest
    if hasattr(snk, "out_codes"):
        return snk.out_codes
    return snk.out if snk.kind == "store" else snk.codes


def _smem_layout(tile_names, tiles_bytes, stages, sinks_parts, groups, extra_barriers=0, prefix_parts=()):
    """The allocator's walk (the prefix parts, 1024-aligned channel tiles, then the sinks' buffers at their
    alignments) and the mbarriers (2 per stage + 4 order barriers for ping-pong + the input channels' + the clc
    schedule's).  The Storage struct puts the mbarriers first, then the clc schedule's response and ring (the
    prefix), so the first 1024-aligned tile starts at 1 KiB.  Returns (map, data bytes including alignment padding,
    barrier bytes)."""
    barriers = 2 * stages * 8 + (4 * 8 if groups == 2 else 0) + extra_barriers
    smap, off = [], barriers
    for nm, size, al in prefix_parts:
        off = -(-off // al) * al
        smap.append((nm, size, al, off))
        off += size
    for tname, nb in zip(tile_names, tiles_bytes):
        size = nb * stages
        off = -(-off // 1024) * 1024
        smap.append((f"smem_{tname}", size, 1024, off))
        off += size
    for nm, size, al in sinks_parts:
        off = -(-off // al) * al
        smap.append((nm, size, al, off))
        off += size
    return smap, off - barriers, barriers


LOAD_COST = {
    "direct": "per-thread loads in the accumulator layout (2-byte loads, 8 rows apart, for an input contiguous "
              "along M)",
    "staged": "coalesced 16-byte loads into a padded shared buffer a quarter tile at a time, a barrier on each "
              "side; each quarter's loads are waited on at once",
    "tma": "a two-stage TMA channel of quarter tiles (128-byte swizzle), filled by one warp of the math group: "
           "the next quarter loads while this one is computed; a fenced release per quarter",
}


def order_model(prog, bm, bn, l2):
    """DRAM bytes of the two rasters by L2 reuse distance, every global stream counted, at the
    program's typical extents (None if a dim has none).  Sweeping N fastest uses each N-side operand block
    once per row of tiles; between two uses the CTAs touch all of that operand plus one row's share of
    everything else -- if that exceeds the L2, the operand is fetched once per row.  M fastest is the
    mirror.  Returns {"N": (bytes, reuse distance of the N-side operand), "M": (...)}."""
    g = _as_graph(prog)
    h = dict(g.size_hints)
    if not all(d in h for d in "MNK"):
        return None
    ext = dict(h)
    a_side, b_side, rest = 0, 0, 0
    pop = g.product_op()
    for nm in g.ir_input_order:
        gv = g.values[nm]
        if gv.role == "scalar_out":
            rest += 4
            continue
        if gv.role == "scalar_in":
            continue
        if gv.kind == "scale":
            o = g.values[gv.of]
            other = o.vtype.shape[0] if gv.along == o.vtype.shape[1] else o.vtype.shape[1]
            nb = -(-ext[other] // 128) * 128 * -(-(ext[gv.along] // gv.vtype.vec) // 4) * 4
            side_name = gv.of
        else:
            nb = gv.vtype.dtype.width // 8              # any rank (a 1-D input, the head's targets: I64[M], read once per row of tiles)
            for d in gv.vtype.shape:
                nb *= ext[d]
            side_name = nm
        if side_name == pop.a:
            a_side += nb
        elif side_name == pop.b:
            b_side += nb
        else:
            rest += nb
    tm, tn = -(-ext["M"] // bm), -(-ext["N"] // bn)
    d_b = b_side + (a_side + rest) / tm
    d_a = a_side + (b_side + rest) / tn
    n_fast = a_side + b_side * (1 if d_b <= l2 else tm) + rest
    m_fast = b_side + a_side * (1 if d_a <= l2 else tn) + rest
    return {"N": (n_fast, d_b), "M": (m_fast, d_a)}


def _make_schema_planner(plan_schema: str):
    """Build a schema-bound planner callable from ``KernelRule.plan_schema``."""
    def _dispatch(prog, core, tgt, overrides, binding=None):
        from .families import plan_family_schema
        return plan_family_schema(prog, core, overrides, plan_schema=plan_schema, binding=binding)
    _dispatch.__name__ = f"plan_{plan_schema.replace(':', '_')}"
    return _dispatch


def _product_check_view(g, tgt):
    """Lightweight read-only view over a GEMM ``ProgramGraph`` for ``checks.check_program``."""
    from types import SimpleNamespace
    from ..graph.nodes import MapOp, ProductOp, QuantiseOp, StoreOp, TapOp

    tv = {}
    for vid, gv in g.values.items():
        if gv.role == "value":
            continue
        tv[vid] = SimpleNamespace(
            name=gv.vid,
            dtype=gv.vtype.dtype,
            dims=tuple(gv.vtype.shape),
            major="" if gv.vtype.major is None else gv.vtype.major,
            role=gv.role,
            where=g.node_where.get(f"val:{vid}", g.where),
            kind=gv.kind,
            vec=gv.vtype.vec,
            along=gv.along,
            sf_layout=gv.sf_layout,
            batch=gv.batch,
            of=None,
        )
    for vid, gv in g.values.items():
        if gv.role != "value" and gv.of is not None:
            tv[vid].of = tv[gv.of]

    active_pins = g.active_pins_for(tgt.arch)
    active_pw = _active_pin_where(g, tgt.arch)
    mmas, channels, epilogues, sinks, stores, quants, taps = [], [], [], [], [], [], []
    chain = None
    reg_by_name = {}
    for op in g.ops:
        if isinstance(op, ProductOp):
            tiles = [
                SimpleNamespace(tensor=tv[tname], block=blk, where=g.node_where.get(f"tile:{op.op_id}:{ti}", g.where))
                for ti, (tname, blk) in enumerate(op.tile_blocks)
            ]
            ch = SimpleNamespace(
                name=op.channel_name, tiles=tiles, fill=op.channel_fill, drain=op.channel_drain,
                producer=op.channel_producer, consumer=op.channel_consumer, stages=op.channel_stages,
                where=g.node_where.get(f"chan:{op.op_id}", g.where),
            )
            channels.append(ch)
            mma_op, mma_where = _effective_mma_op(g, op, tgt.arch)
            acc_gv = g.values[f"$val:{op.op_id}:{op.out}"]
            acc = SimpleNamespace(dtype=acc_gv.vtype.dtype, owner=op.acc_owner, where=mma_where)
            reg_by_name[op.out] = acc
            scales_tiles = tuple(tiles[2:]) if op.scales else ()
            mmas.append(SimpleNamespace(
                op=mma_op, atom=op.atom, a=tiles[0], b=tiles[1], acc=acc, channel=ch,
                scales=scales_tiles, where=mma_where,
            ))
            if op.chain_v is not None and op.chain_mid is not None:
                chain = SimpleNamespace(where=g.node_where.get(f"chain:{op.op_id}", g.where))
        elif isinstance(op, MapOp) and op.is_epilogue:
            extra = {nm: tv[nm] for nm in op.inputs if nm != op.acc_name}
            ew = g.node_where.get(f"op:{op.op_id}", g.where)
            e_acc = reg_by_name.get(op.acc_name)
            for _vid in op.outputs:
                epilogues.append(SimpleNamespace(acc=e_acc, extra_inputs=extra, where=ew))
        elif isinstance(op, StoreOp):
            st = SimpleNamespace(
                kind="store", out=tv[op.dest], via=op.via, layout_from=op.layout_from,
                role=op.role, where=g.node_where.get(f"op:{op.op_id}", g.where),
            )
            stores.append(st)
            sinks.append(st)
        elif isinstance(op, QuantiseOp) and op.is_gemm_sink:
            q = SimpleNamespace(
                kind="quantize", codes=tv[op.out_codes], scales=tv[op.out_scales],
                via=op.via, round_to=op.round_to, role=op.role, pair_mode=op.pair_mode,
                where=g.node_where.get(f"op:{op.op_id}", g.where),
            )
            quants.append(q)
            sinks.append(q)
        elif isinstance(op, TapOp):
            tk = f"tap.{op.dest}.via"
            tap_via = active_pins[tk] if tk in active_pins else op.via
            tap_where = active_pw[tk] if tk in active_pins else g.node_where.get(f"op:{op.op_id}", g.where)
            taps.append(SimpleNamespace(reduce=op.kind, into=tv[op.dest], via=tap_via, where=tap_where))
    return SimpleNamespace(
        where=g.where, mmas=mmas, channels=channels, epilogues=epilogues,
        sinks=sinks, stores=stores, quantizes=lambda: quants, taps=taps, chain=chain,
    )


def _gemm_plan_context(g, tgt, overrides):
    from .. import checks
    ov = g.active_pin_items_for(tgt.arch)
    ov.update({k: (v, "pinned by the caller") for k, v in (overrides or {}).items()})
    checks.check_program(_product_check_view(g, tgt), tgt)
    pop = g.product_op()
    card_key = default_card_for(g.target)
    card_name = CARDS[card_key].name
    return pop, ov, card_key, card_name


def _plan_dispatch_sm120_gemm(g, core, tgt, overrides, binding=None):
    from .sm12x_gemm import plan_sm120_gemm
    pop, ov, card_key, card_name = _gemm_plan_context(g, tgt, overrides)
    return plan_sm120_gemm(g, core, pop, tgt, ov, card_key, card_name)


def _plan_dispatch_tcgen05_gemm(g, core, tgt, overrides, binding=None):
    from .sm10x_gemm import plan_tcgen05_gemm
    pop, ov, card_key, card_name = _gemm_plan_context(g, tgt, overrides)
    return plan_tcgen05_gemm(g, core, pop, tgt, ov, card_key, card_name)


def _plan_dispatch_tcgen05_chain(g, core, tgt, overrides, binding=None):
    from .sm10x_gemm import plan_tcgen05_chain
    pop, ov, card_key, card_name = _gemm_plan_context(g, tgt, overrides)
    return plan_tcgen05_chain(g, core, pop, tgt, ov, card_key, card_name)


def _build_rule_to_planner() -> dict:
    from ..selection import KERNEL_RULES
    product_planners = {
        "sm120_gemm": _plan_dispatch_sm120_gemm,
        "tcgen05_gemm": _plan_dispatch_tcgen05_gemm,
        "tcgen05_chain": _plan_dispatch_tcgen05_chain,
    }
    return {
        r.name: product_planners.get(r.plan_schema) or _make_schema_planner(r.plan_schema)
        for r in KERNEL_RULES
    }


RULE_TO_PLANNER: dict = _build_rule_to_planner()


def make_plan(prog, overrides=None):
    """Fill every default via declarative ``PlanSchema``; returns a ``Plan``.

    Pins come from ``prog.pins`` (``Program.pin``) and caller ``overrides``.
    Pre-selection rewrites (``rewrite.rules`` / program-declared ``contracts``) run before
    kernel selection and planning when present (default ``()`` -> zero existing catalog diffs).
    Dispatches strictly through ``select_kernel`` and ``RULE_TO_PLANNER``.
    """
    from dataclasses import replace as _dc_replace
    from ..graph.program import ProgramGraph
    from ..selection import select_kernel

    if isinstance(prog, ProgramGraph):
        graph = prog
        core = prog
    elif hasattr(prog, "graph"):
        core = prog
        graph = prog.graph
    else:
        graph = prog.core
        core = prog if hasattr(prog, "core_text") else graph

    tgt = TARGETS.get(graph.target)
    if tgt is None:
        raise EmitError("E-TARGET", f"unknown target {graph.target!r}", graph.where,
                        f"one of {sorted(TARGETS)}")

    # Pre-selection 4-licence rewrite pass: no-op when no rules or contracts active.
    eff_ov = _resolve_alias_overrides(overrides)
    raw_ov = dict(eff_ov)
    rw_pin = raw_ov.pop("rewrite.rules", None)
    active_pins = graph.active_pin_items_for(tgt.arch)
    if rw_pin is None and "rewrite.rules" in active_pins:
        rw_pin = active_pins["rewrite.rules"][0]
    rw_rules = tuple(rw_pin) if rw_pin is not None else ()
    declared_contracts = tuple(graph.contracts or ())
    rw_res = None
    if rw_rules or declared_contracts:
        from ..rewrite import rewrite_program
        graph, rw_res = rewrite_program(graph, rules=rw_rules, contracts=declared_contracts)
        if "rewrite.rules" in graph.pins:
            graph = graph.without_pin("rewrite.rules")
        eff_ov = raw_ov

    def _attach_meta(pl, rule):
        out_pl = pl
        if rw_res is not None:
            extra = []
            if rw_rules:
                extra.append(("rewrite.rules", Field(rw_rules, "pinned", "pre-selection rewrite rules", (), None, "rewrite_rules")))
            if rw_res.contracts_fired:
                extra.append(("contracts", Field(rw_res.contracts_fired, "derived", "OPT_CONTRACT declarations active on this program", (), None, "contracts")))
            out_pl = Plan(pl.fields + tuple(extra), _schemas=pl._schemas, _feasible=dict(pl._feasible)) if extra else pl
            object.__setattr__(out_pl, "_rewritten_graph", graph)
            object.__setattr__(out_pl, "_rewrite_result", rw_res)
        object.__setattr__(out_pl, "_selected_rule", rule)
        return out_pl

    sel_graph = _dc_replace(graph, pins=graph.active_pins_for(tgt.arch))
    if eff_ov:
        merged_pins = dict(sel_graph.pins)
        merged_pins.update(eff_ov)
        sel_graph = _dc_replace(sel_graph, pins=merged_pins)
    rule = select_kernel(sel_graph, target=tgt)
    from ..target_rules import check_target_support
    check_target_support(sel_graph, tgt, rule=rule)
    planner = RULE_TO_PLANNER[rule.name]
    return _attach_meta(planner(graph, core, tgt, eff_ov, binding=rule.binding), rule)


def _symmetric_checks(g, pop, tile, value, sched, where):
    """The symmetric schedule's preconditions, refused at plan time (E-SHAPE)."""
    from ..graph.nodes import QuantiseOp, StoreOp, TapOp
    def no(msg, fix):
        raise EmitError("E-SHAPE", msg, where, fix)
    if value != "symmetric":
        no(f"tile_domain = {value!r}", '"symmetric"')
    if sched not in ("static", "clc", "direct"):
        no(f"the symmetric schedule walks the triangle's tiles in a static, clc or direct sequence; tile_schedule is {sched!r}",
           'pin tile_schedule to "static", "clc" or "direct"')
    if tile[0] != tile[1]:
        no(f"the symmetric schedule needs square tiles; tile_mnk is {tuple(tile)}", "pin a square tile_mnk")
    has_quant = any(isinstance(op, QuantiseOp) and op.is_gemm_sink for op in g.ops)
    has_tap = any(isinstance(op, TapOp) for op in g.ops)
    if has_quant or has_tap:
        no("the symmetric schedule mirrors dense stores; this program quantises or taps its value (a mirrored "
           "block-scaled image or maximum is not defined)", "dense outputs only")
    stores = [op for op in g.ops if isinstance(op, StoreOp)]
    if not stores or any((g.values[s.dest].vtype.major or "") not in ("M", "N") for s in stores):
        no("the symmetric schedule needs a dense store", "store the value")
    if not g.dims:
        no("no dims", "")


def _zero_at_zero(prog):
    """Is every output 0 when the accumulator is 0 (no epilogue inputs)? Evaluated from ``ProgramGraph``."""
    g = _as_graph(prog)
    if g is None:
        return False
    return g.zero_at_zero()


def extent_rules(g, tile, fields):
    """The extents a kernel supports, as ((GEMM dim, program dim, multiple, reason), ...).

    Measured ([ev:extents]: guards around every tensor, against the interpreter): plain stores
    are right at any M and N (TMA clips the partial tile) and a partial K tile is right (TMA zero-fills
    the operands).  At partial M or N tiles the smem quantiser is wrong (its code stores are not
    predicated: rows past M and columns past N are written); a tap and the shuffle quantiser are right
    when the value of a zero accumulator is zero (the padding adds nothing to a maximum); an epilogue
    input read without TMA reads past the tensor (right only because the measurement's guard band was there).
    A quantised output takes whole blocks only: its scale tensor holds
    floor(extent / block) blocks, as every caller allocates it, and a partial block's scale is written past
    them (past the tensor when the blocked layout has no spare slot: 512 bytes at N = 528).
    The 16-byte pitches are TMA's (cuTensorMapEncodeTiled: global strides are multiples of 16 bytes)."""
    from ..graph.nodes import GatherOp, MapOp, QuantiseOp, ReduceOp, TapOp
    names = {d: g.dim_name(d) for d in ("M", "N", "K")}
    rules = {d: [] for d in ("M", "N", "K")}
    pop = g.product_op()
    if pop.scales:
        rules["K"].append((g.values[pop.tile_blocks[2][0]].vtype.vec, "the block length of the block-scaled operands"))
    quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink]
    for q in quants:
        s = g.values[q.out_scales]
        rules[s.along].append((s.vtype.vec, f"whole blocks of the quantised output {q.out_codes} (its scales hold "
                                            f"floor(extent / {s.vtype.vec}) blocks; a partial block's scale is written past them)"))
    for item in prepass_specs(g)[0]:
        rules["N"].append((item["per"], f"whole blocks of prepass block_rstd (blocks of {item['per']} columns)"))
    for b in g.ops:
        if isinstance(b, ReduceOp) and b.kind == "block":
            b_vec = g.values[b.out].vtype.vec
            rules["N"].append((b_vec, f"whole blocks of the block reduction {b.out} (N / {b_vec} values per row; "
                                      "a partial block is not built)"))
    for k in g.ops:
        if isinstance(k, GatherOp) and k.is_gemm_sink:
            rules["N"].append((tile[1], f"whole tiles along N for the pick {k.out} (the padding of a partial tile would "
                                        "match an index at or past N)"))
    for nm in g.ir_input_order:
        gv = g.values[nm]
        if gv.kind != "data" or gv.role not in ("input", "output") or len(gv.vtype.shape) != 2:
            continue
        per = 128 // gv.vtype.dtype.width                      # elements per 16 bytes (32 for FP4)
        size = f"{gv.vtype.dtype.width // 8} B" if gv.vtype.dtype.width >= 8 else f"{gv.vtype.dtype.width} bits"
        rules[gv.vtype.major].append((per, f"TMA: {gv.vid}'s rows are 16-byte multiples ({per} x {size})"))
    whole = []
    for op in g.ops:
        if isinstance(op, MapOp) and op.is_epilogue:
            for k in op.inputs:
                if k == op.acc_name:
                    continue
                gv = g.values[k]
                if gv.role != "scalar_in" and len(gv.vtype.shape) == 2 and fields.get(f"values.{k}.load", "direct") != "tma":
                    if fields.get("partial_tiles") is True and fields.get(f"values.{k}.load", "direct") == "direct":
                        continue  # direct 2-D loads are predicated at (row < M, col < N)
                    whole.append(f"the epilogue input {k} is read without TMA (the reads run past the tensor)")
            # L2: a row / column vector is read element by element, guarded at its extent: no rule
    smem = [q.out_codes for q in quants if fields.get(f"sink.{q.out_codes}.via") == "smem"]
    # smem quantiser predicates both code and scale stores at
    # row < m_dim and col < n_dim, so partial tiles (whole 32-element blocks) never write OOB.
    taps = [op for op in g.ops if isinstance(op, TapOp)]
    maxima = [f"tap {t.dest}" for t in taps] + \
        [f"quantiser {q.out_codes}" for q in quants if q.out_codes not in smem]
    if maxima and not g.zero_at_zero():
        whole.append(f"the maxima of {', '.join(maxima)} would take the padding (the value of a zero "
                     "accumulator is not zero, or it reads an input)")
    if whole:
        why = "whole tiles: " + "; ".join(dict.fromkeys(whole))
        rules["M"].append((tile[0], why))
        rules["N"].append((tile[1], why))
    out = []
    for d in ("M", "N", "K"):
        mult = 1
        for r, _ in rules[d]:
            mult = mult * r // math.gcd(mult, r)
        binding = [w for r, w in rules[d] if r == mult] or [w for r, w in rules[d] if r > 1]
        why = "; ".join(dict.fromkeys(binding)) if mult > 1 else "any extent"
        out.append((d, names[d], mult, why))
    if g.batch:         # independent products or split-K partial slices
        if pop.split_k:
            sk_val = fields.get("split_k", "dynamic")
            if isinstance(sk_val, int) and not isinstance(sk_val, bool):
                out.append(("L", g.dim_name("L"), 1,
                            f"pinned split_k={sk_val}: K-split partial output slices", sk_val))
            else:
                out.append(("L", g.dim_name("L"), 1,
                            "any extent >= 1: dynamic split-K partial output slices (S = c.shape[0])"))
        else:
            out.append(("L", g.dim_name("L"), 1,
                        "any extent: independent products; every tensor's stride along it is a 16-byte multiple (TMA)"))
    return tuple(out)


def _refuse_schedule(g, mma_op, shape, order):
    """Combinations measured not to help, or not validated; each names its reason and the
    line that asked for it (the pin of the schedule field, else the program's construction)."""
    pw = _active_pin_where(g)
    where = next((pw[k] for k in ("shape", "tile_order") if k in pw), g.where)

    def no(msg, fix):
        raise EmitError("E-SHAPE", msg, where, fix)
    # FP4: the SM120 examples' ping-pong ran it. BF16: by a pin only (the default stays cooperative: two lanes measured
    # no gain at five K = 128 shapes, [ev:schedule-shape-bf16]); times it at the evaluation head (K = 768),
    # where reference ping-pong leads the cooperative kernels by 10 %
    if shape == "pingpong" and OP_FAMILY.get(mma_op, mma_op) not in ("MmaMXF8Op", "MmaF16BF16Op"):
        no(f"ping-pong with {mma_op}: validated for MmaMXF8Op and (pinned) MmaF16BF16Op only",
           "p.pin({\"shape\": \"cooperative\"}, why)")
    if order[0] != "raster" or order[1] not in ("M", "N", "launch") or len(order) not in (2, 3) or (
            len(order) == 3 and (order[1] == "launch" or order[2] not in (1, 2, 4, 8))):
        no(f"tile order {order!r}: only plain rasters (optional L2 swizzle 1/2/4/8) are emitted; the library's bands measured "
           "3.0-12.8 % slower than the best raster at every shape (index decode; [ev:tile-order]), and no benchmark shape "
           "needed one", 'p.pin({"tile_order": ("raster", "N")}, why) -- or "M", or ("raster", "N", 8), or "launch"')


def _tile_extent(block, tile):
    names = {"bM": tile[0], "bN": tile[1], "bK": tile[2]}
    return tuple(names[b] for b in block)


from ..target_rules import require_target_form  # noqa: E402,F401 (canonical home: target_rules.py)


def l2_group_auto_expr(
    m: int,
    n: int,
    k: int,
    elem_bytes: int,
    bm: int,
    bn: int,
    l2_bytes: int,
    *,
    fast: str = "N",
    out_bytes: int | None = None,
) -> int:
    """64-bit integer L2 strip-raster group selector derived from ``order_model``.

    Computes the L2 reuse distance (bytes) of the re-read operand across one strip along the slow axis:
      - ``fast == 'N'``: ``(N * K + min(M, bm) * K) * elem_bytes + min(M, bm) * N * out_bytes``
      - ``fast == 'M'``: ``(M * K + min(N, bn) * K) * elem_bytes + min(N, bn) * M * out_bytes``
    Uses 64-bit integers so shapes >= 2^31 bytes (e.g. ``32768 * 32768 * 2``) never overflow Int32.
    Returns ``1`` when the reuse distance fits ``l2_bytes``, else ``4``.
    """
    c_bytes = int(elem_bytes if out_bytes is None else out_bytes)
    eb = int(elem_bytes)
    mi, ni, ki = int(m), int(n), int(k)
    if fast == "N":
        strip_m = mi if mi < int(bm) else int(bm)
        reuse_bytes = (ni * ki + strip_m * ki) * eb + strip_m * ni * c_bytes
    else:
        strip_n = ni if ni < int(bn) else int(bn)
        reuse_bytes = (mi * ki + strip_n * ki) * eb + strip_n * mi * c_bytes
    return 1 if reuse_bytes <= int(l2_bytes) else 4


def l2_group_auto_dsl_lines(
    *,
    fast: str,
    elem_bytes: int,
    out_bytes: int,
    bm: int,
    bn: int,
    l2_bytes: int,
) -> list[str]:
    """Emit the exact 64-bit CuTe DSL prologue lines matching ``l2_group_auto_expr``."""
    lines = [
        "m_i64 = cutlass.Int64(m_dim)",
        "n_i64 = cutlass.Int64(n_dim)",
        "k_i64 = cutlass.Int64(k_dim)",
    ]
    if fast == "N":
        lines.append(f"strip_m_i64 = m_i64 if m_i64 < cutlass.Int64({int(bm)}) else cutlass.Int64({int(bm)})")
        lines.append(
            f"l2_reuse_bytes = (n_i64 * k_i64 + strip_m_i64 * k_i64) * cutlass.Int64({int(elem_bytes)}) "
            f"+ strip_m_i64 * n_i64 * cutlass.Int64({int(out_bytes)})"
        )
    else:
        lines.append(f"strip_n_i64 = n_i64 if n_i64 < cutlass.Int64({int(bn)}) else cutlass.Int64({int(bn)})")
        lines.append(
            f"l2_reuse_bytes = (m_i64 * k_i64 + strip_n_i64 * k_i64) * cutlass.Int64({int(elem_bytes)}) "
            f"+ strip_n_i64 * m_i64 * cutlass.Int64({int(out_bytes)})"
        )
    lines.append(f"l2_group_rt = cutlass.Int32(1) if l2_reuse_bytes <= cutlass.Int64({int(l2_bytes)}) else cutlass.Int32(4)")
    return lines


def tcgen05_cost_model(prog, plan, tgt=None, card_key=None, *, shape=None) -> dict:
    """Analytical SMEM-vs-TC roofline model for tcgen05 BF16 GEMMs.

    Uses published hardware rates from ``Target`` (``provenance='published'`` until measured under C1).
    : removed the wave-efficiency prediction term 's wave tail control
    (4352x4736x4096 vs 4096x4736x4096) rejected it (observed 1.055 vs predicted 0.944), and marked
    ``binding_resource`` as ``'unverified_pending_c1'`` pending C1 clock-normalized confirmation.
    """
    if tgt is None:
        tgt = TARGETS[plan["target"]]
    if card_key is None:
        card_key = default_card_for(tgt.arch)
    card = CARDS[card_key]

    bM, bN, bK = (int(x) for x in plan["tile_mnk"])
    cta_group = int(plan.get("tcgen05.cta_group", 2))
    elem_bytes = 2  # dense BF16/F16 operands
    # Each CTA in a cta_group-CTA cluster holds (bM / cta_group) rows of A and (bN / cta_group) cols of B.
    smem_bytes_per_k_per_sm = ((bM // cta_group) + (bN // cta_group)) * elem_bytes
    smem_clks_per_k = smem_bytes_per_k_per_sm / float(tgt.smem_read_bytes_per_clk)
    # Cluster performs 2 * bM * bN FLOPs per K-element across cta_group SMs -> (2 * bM * bN / cta_group) per SM.
    tc_flops_per_k_per_sm = (2 * bM * bN) / float(cta_group)
    tc_clks_per_k = tc_flops_per_k_per_sm / float(tgt.tc_bf16_flops_per_clk)
    smem_to_tc_ratio = smem_clks_per_k / tc_clks_per_k
    if abs(smem_clks_per_k - tc_clks_per_k) <= 1e-9:
        roofline_binding = "balanced"
    elif tc_clks_per_k > smem_clks_per_k:
        roofline_binding = "tc"
    else:
        roofline_binding = "smem"

    return {
        "target": tgt.arch,
        "card": card_key,
        "provenance": tgt.rate_provenance,
        "cta_group": cta_group,
        "tile_mnk": (bM, bN, bK),
        "l2_bytes": card.l2_bytes,
        "smem_read_bytes_per_clk": tgt.smem_read_bytes_per_clk,
        "tc_bf16_flops_per_clk": tgt.tc_bf16_flops_per_clk,
        "mufu_ops_per_clk": tgt.mufu_ops_per_clk,
        "tmem_cols_used": int(plan.get("tcgen05.tmem_cols", 0)),
        "tmem_cols_cap": tgt.tmem_cols,
        "smem_bytes_per_k_per_sm": smem_bytes_per_k_per_sm,
        "smem_clks_per_k": smem_clks_per_k,
        "tc_clks_per_k": tc_clks_per_k,
        "smem_to_tc_ratio": smem_to_tc_ratio,
        "roofline_binding": roofline_binding,
        "binding_resource": "unverified_pending_c1",
    }

