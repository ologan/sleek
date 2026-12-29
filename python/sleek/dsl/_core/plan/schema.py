# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative PlanField schema, enumerable LegalDomain data, topological DAG evaluator,
and warpgroup CTAPOOL ceiling formula.

Pure Python (standard library only; Layer 4).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal

from ..base import CARDS, DEFAULT_CARD, TARGETS, EmitError, Where, default_card_for


# --------------------------------------------------------------------------- Enumerable LegalDomain data
class LegalDomain:
    """Base class for structured, enumerable plan-field legal value domains."""

    def contains(self, value: Any) -> bool:
        raise NotImplementedError

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        """Return up to ``limit`` representative legal values for B5 search / autotuning."""
        return ()

    def describe(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class ChoiceSet(LegalDomain):
    values: tuple[Any, ...]

    def contains(self, value: Any) -> bool:
        # Guard against Python bool == int (True == 1, False == 0)
        for v in self.values:
            if type(v) is bool or type(value) is bool:
                if type(v) is type(value) and v == value:
                    return True
            elif v == value:
                return True
        return False

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        return self.values[:limit]

    def describe(self) -> str:
        return f"one of {list(self.values)!r}"


@dataclass(frozen=True)
class IntRange(LegalDomain):
    lo: int
    hi: int
    step: int = 1

    def contains(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        if value < self.lo or value > self.hi:
            return False
        return (value - self.lo) % self.step == 0

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        vals = range(self.lo, self.hi + 1, self.step)
        out = []
        for v in vals:
            out.append(v)
            if len(out) >= limit:
                break
        return tuple(out)

    def describe(self) -> str:
        s = f" step {self.step}" if self.step != 1 else ""
        return f"int in [{self.lo}, {self.hi}]{s}"


@dataclass(frozen=True)
class BoolDomain(LegalDomain):
    def contains(self, value: Any) -> bool:
        return isinstance(value, bool)

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        return (False, True)[:limit]

    def describe(self) -> str:
        return "True or False"


@dataclass(frozen=True)
class TupleDomain(LegalDomain):
    elems: tuple[LegalDomain, ...]

    def contains(self, value: Any) -> bool:
        if not isinstance(value, (tuple, list)) or len(value) != len(self.elems):
            return False
        return all(dom.contains(v) for dom, v in zip(self.elems, value))

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        lists = [dom.enumerate(limit=max(1, limit)) for dom in self.elems]
        if any(not lst for lst in lists):
            return ()
        out: list[tuple[Any, ...]] = [()]
        for lst in lists:
            nxt = []
            for prefix in out:
                for item in lst:
                    nxt.append(prefix + (item,))
                    if len(nxt) >= limit:
                        break
                if len(nxt) >= limit:
                    break
            out = nxt
        return tuple(out[:limit])

    def describe(self) -> str:
        return "(" + ", ".join(d.describe() for d in self.elems) + ")"


@dataclass(frozen=True)
class AnyOf(LegalDomain):
    domains: tuple[LegalDomain, ...]

    def contains(self, value: Any) -> bool:
        return any(d.contains(value) for d in self.domains)

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        out: list[Any] = []
        for d in self.domains:
            for v in d.enumerate(limit=limit):
                if v not in out:
                    out.append(v)
                if len(out) >= limit:
                    return tuple(out)
        return tuple(out)

    def describe(self) -> str:
        return " or ".join(d.describe() for d in self.domains)


@dataclass(frozen=True)
class Unbounded(LegalDomain):
    kind: str = "any"

    def contains(self, value: Any) -> bool:
        if self.kind == "str":
            return isinstance(value, str)
        if self.kind == "int":
            return isinstance(value, int) and not isinstance(value, bool)
        if self.kind == "pos_int":
            return isinstance(value, int) and not isinstance(value, bool) and value > 0
        if self.kind == "float":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if self.kind == "nonneg_float":
            return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) >= 0.0
        if self.kind == "pos_float":
            return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0
        if self.kind == "opt_float":
            return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
        if self.kind == "tuple":
            return isinstance(value, tuple)
        if self.kind == "dict":
            return isinstance(value, dict)
        return True

    def enumerate(self, limit: int = 64) -> tuple[Any, ...]:
        return ()

    def describe(self) -> str:
        return self.kind


# --------------------------------------------------------------------------- Warpgroup CTAPOOL ceiling formula
def cta_reg_pool_ceiling(
    total_warps: int,
    reg_pool: int = 65536,
    reg_unit: int = 8,
) -> tuple[int, int, int]:
    """Return ``(cta_wg_threads, launch_regs_per_thr, cta_reg_pool)`` from the warpgroup ceiling formula.

    Matches ``ws/verify.py``:
      - 6..8 warps (256 wg threads): ``256 * 256 = 65,536``
      - 9..12 warps (384 wg threads): ``384 * 168 = 64,512``
      - 13..16 warps (512 wg threads): ``512 * 128 = 65,536`` (FA4 16-warp split)
    """
    if total_warps < 1:
        raise ValueError(f"total_warps must be >= 1, got {total_warps}")
    cta_wg_threads = ((int(total_warps) + 3) // 4) * 128
    launch_regs = ((int(reg_pool) // cta_wg_threads) // int(reg_unit)) * int(reg_unit)
    return cta_wg_threads, launch_regs, cta_wg_threads * launch_regs


# --------------------------------------------------------------------------- Declarative schema records
@dataclass(frozen=True)
class DefaultRule:
    """One named default rule inside a ``PlanField`` (first matching rule wins)."""

    name: str
    when: Callable[[Any], bool]
    value: Any  # literal or Callable[[PlanFacts, dict[str, Any]], Any]
    provenance: Literal["derived", "measured", "arbitrary", "synthesised"]
    reason: str | Callable[[Any, Any, dict[str, Any]], str]
    evidence_card: str | None = None
    evidence_ref: str | None = None


@dataclass(frozen=True)
class ResourceConstraint:
    """One named validation constraint evaluated over resolved plan fields."""

    name: str
    code: str
    fields: tuple[str, ...]
    check: Callable[[Any, dict[str, Any]], str | None]  # None -> ok, str -> error message
    fix: str | Callable[[Any, dict[str, Any]], str] = ""
    resource: Literal["bytes", "regs", "tmem_cols", "stages", "threads", "rule"] = "rule"


FieldClass = Literal["bits", "code", "launch", "diagnostic"]

# Non-pinnable program and target facts that appear in plans and may be read by the reference/oracle.
PROGRAM_FACT_FIELDS: frozenset[str] = frozenset({
    "program.core",
    "target",
    "family",
    "card",
    "extents",
    "compile_route",
    "contracts",
    "symmetric_contract",
    "muon.op",
    "pointer.op",
    "anvil.op",
    "dion.op",
    "attn.op",
    "attn.head_dim",
    "model.op",
    "grouped_gemm.mode",
    "grouped_gemm.precision",
})


@dataclass(frozen=True)
class PlanField:
    """Declarative specification of one plan field."""

    name: str
    stage: Literal["pre_select", "post_select"] = "post_select"
    applies_to: Callable[[Any], bool] = lambda _facts: True
    inputs: tuple[str, ...] = ()
    legal: LegalDomain = field(default_factory=Unbounded)
    extra_check: Callable[[Any, Any, dict[str, Any]], str | None] | None = None
    legal_hint: str = ""
    rules: tuple[DefaultRule, ...] = ()
    constraints: tuple[ResourceConstraint, ...] = ()
    pinnable: bool = True
    omit_when_unpinned: bool = False
    error_code: str = "E-PIN"
    pattern: str | None = None  # optional regex for dynamic field families (e.g. epilogue.*.contract)

    def __post_init__(self) -> None:
        if self.name in PROGRAM_FACT_FIELDS and self.pinnable:
            object.__setattr__(self, "pinnable", False)

    @property
    def affects(self) -> FieldClass:
        """Single-source effect class resolved from ``FIELD_EFFECT_DECLS``."""
        return field_affects(self.name)


# --------------------------------------------------------------------------- Schema registry & spec.py metadata
# Single authoritative source of every plan field's effect class: 'bits' | 'code' | 'launch' | 'diagnostic'.
@dataclass(frozen=True)
class FieldEffectDecl:
    """Static declaration of a plan field (or prefix/regex) effect class."""

    key: str
    affects: FieldClass
    is_prefix: bool = False
    is_regex: bool = False
    stage: Literal["pre_select", "post_select"] = "post_select"


_CORE_SCHEDULE_PREFIXES: tuple[str, ...] = (
    "tile",
    "atom_layout",
    "permutation_mnk",
    "ab_stages",
    "epi_stages",
    "pdl",
    "partial_tiles",
    "recipe.",
    "raster",
    "rows_per_cta",
    "row.cols",
    "row.kept",
    "row.rows_per_warp",
    "row.stream",
    "colred.",
    "elems_per_thread",
    "values.",
    "sink.",
    "mma_op",
    "sf_vec",
)


FIELD_EFFECT_DECLS: tuple[FieldEffectDecl, ...] = (
    # --- Pre-selection fields (evaluated before kernel selection; code-only)
    FieldEffectDecl("rewrite.rules", "code", stage="pre_select"),
    # --- Diagnostic fields: change WHAT a kernel computes/writes (no reference); never swept, refused by verify/update
    FieldEffectDecl("attn.diag_mode", "diagnostic"),
    FieldEffectDecl(r"^[^.]+\.withhold_tile$", "diagnostic", is_regex=True),
    # --- Fields governing floating-point reduction/contraction order or arithmetic semantics (affects="bits")
    FieldEffectDecl("reduce.vec", "bits"),
    FieldEffectDecl("reduce.serial", "bits"),
    FieldEffectDecl("reduce.butterfly", "bits"),
    FieldEffectDecl("reduce.contract", "bits"),
    FieldEffectDecl("row.contract", "bits"),
    FieldEffectDecl("row.threads", "bits"),
    FieldEffectDecl("scan.threads", "bits"),
    FieldEffectDecl("rbk.threads", "bits"),
    FieldEffectDecl("sbk.threads", "bits"),
    FieldEffectDecl("map.contract", "bits"),
    FieldEffectDecl("compile.fmad", "bits"),
    FieldEffectDecl("mma.acc_dtype", "bits"),
    FieldEffectDecl("contracts", "bits"),
    FieldEffectDecl("attn.bwd_nondet_dq", "bits"),
    FieldEffectDecl("attn.bwd_dq_mode", "bits"),
    FieldEffectDecl("attn.fast_softmax", "bits"),
    FieldEffectDecl("attn.ex2_checkerboard", "bits"),
    FieldEffectDecl("attn.causal", "bits"),
    FieldEffectDecl("attn.softcap", "bits"),
    FieldEffectDecl("attn.alibi", "bits"),
    FieldEffectDecl("attn.alibi_scale", "bits"),
    FieldEffectDecl("attn.sink_logit", "bits"),
    FieldEffectDecl("attn.score_mod", "bits"),
    FieldEffectDecl("attn.batched_4d", "bits"),
    FieldEffectDecl("attn.block_mask", "bits"),
    FieldEffectDecl("attn.mask_mod", "bits"),
    FieldEffectDecl("attn.doc_mask", "bits"),
    FieldEffectDecl("attn.key_mask", "bits"),
    FieldEffectDecl("attn.head_bias", "bits"),
    FieldEffectDecl("attn.score_bias", "bits"),
    FieldEffectDecl("attn.score_bias_grad", "bits"),
    FieldEffectDecl("attn.fixed_shift", "bits"),
    FieldEffectDecl("attn.fixed_shift_val", "bits"),
    FieldEffectDecl(r"^epilogue\.\d+\.contract$", "bits", is_regex=True),
    FieldEffectDecl(r"^sink\.[^.]+\.order$", "bits", is_regex=True),
    FieldEffectDecl(r"^gemv\.(warps_per_row|lanes_per_row)$", "bits", is_regex=True),
    # --- Launch-only fields (affects="launch")
    FieldEffectDecl("max_active_clusters", "launch"),
    FieldEffectDecl("grid", "launch"),
    # --- Core schedule / specialization prefixes (preserved in spec.py SCHEDULE_PREFIXES)
    *(FieldEffectDecl(p, "code", is_prefix=True) for p in _CORE_SCHEDULE_PREFIXES),
    # --- Additional tcgen05 / attention / family / program-fact fields (code-only; never change output bits)
    FieldEffectDecl("colred.col_tile", "code"),
    FieldEffectDecl("tcgen05.attn_opt", "code"),
    FieldEffectDecl("pdl", "code"),
    FieldEffectDecl("tma_cache_policy", "code"),
    FieldEffectDecl("tma_prefetch", "code"),
    FieldEffectDecl("split_k", "code"),
    FieldEffectDecl("tcgen05.attn_cta_group", "code"),
    FieldEffectDecl("tcgen05.attn_lpt", "code"),
    FieldEffectDecl("tcgen05.attn_so_stages", "code"),
    FieldEffectDecl("tcgen05.attn_rescale_pipe", "code"),
    FieldEffectDecl("tcgen05.", "code", is_prefix=True),
    FieldEffectDecl("attn.", "code", is_prefix=True),
    FieldEffectDecl("epilogue.", "code", is_prefix=True),
    FieldEffectDecl("arrivals.", "code", is_prefix=True),
    FieldEffectDecl("stages.", "code", is_prefix=True),
    FieldEffectDecl("tma_bytes.", "code", is_prefix=True),
    FieldEffectDecl("regs.", "code", is_prefix=True),
    FieldEffectDecl("warps.", "code", is_prefix=True),
    FieldEffectDecl("threads.", "code", is_prefix=True),
    FieldEffectDecl("tap.", "code", is_prefix=True),
    FieldEffectDecl("compile.min_blocks_per_mp", "code"),
    FieldEffectDecl("compile.", "code", is_prefix=True),
    FieldEffectDecl("program.", "code", is_prefix=True),
    FieldEffectDecl("row.", "code", is_prefix=True),
    FieldEffectDecl("gemv.", "code", is_prefix=True),
    FieldEffectDecl("schedule", "code"),
    FieldEffectDecl("col.", "code", is_prefix=True),
    FieldEffectDecl("map.", "code", is_prefix=True),
    FieldEffectDecl("reduce.", "code", is_prefix=True),
    FieldEffectDecl("anvil.", "code", is_prefix=True),
    FieldEffectDecl("dion.", "code", is_prefix=True),
    FieldEffectDecl("muon.", "code", is_prefix=True),
    FieldEffectDecl("model.", "code", is_prefix=True),
    FieldEffectDecl("pointer.", "code", is_prefix=True),
    FieldEffectDecl("rope.", "code", is_prefix=True),
    FieldEffectDecl("dual.", "code", is_prefix=True),
    FieldEffectDecl("doc_bounds.", "code", is_prefix=True),
    FieldEffectDecl("batched_topk.", "code", is_prefix=True),
    FieldEffectDecl("grouped_gemm.", "code", is_prefix=True),
    FieldEffectDecl("hist.", "code", is_prefix=True),
    FieldEffectDecl("radix_sort.", "code", is_prefix=True),
    FieldEffectDecl("seg_radix_sort.", "code", is_prefix=True),
    FieldEffectDecl("scan.", "code", is_prefix=True),
    FieldEffectDecl("select.", "code", is_prefix=True),
    FieldEffectDecl("rle.", "code", is_prefix=True),
    FieldEffectDecl("ntr.", "code", is_prefix=True),
    FieldEffectDecl("rbk.", "code", is_prefix=True),
    FieldEffectDecl("sbk.", "code", is_prefix=True),
    FieldEffectDecl("ubk.", "code", is_prefix=True),
    FieldEffectDecl("three_way.", "code", is_prefix=True),
    FieldEffectDecl("shape", "code"),
    FieldEffectDecl("threads", "code"),
    FieldEffectDecl("taps", "code"),
    FieldEffectDecl("mma_inst_mnk", "code"),
    FieldEffectDecl("smem_bytes", "code"),
    FieldEffectDecl("smem_capacity", "code"),
    FieldEffectDecl("smem_map", "code"),
    FieldEffectDecl("target", "code"),
    FieldEffectDecl("card", "code"),
    FieldEffectDecl("family", "code"),
    FieldEffectDecl("extents", "code"),
    FieldEffectDecl("compile_route", "code"),
    FieldEffectDecl("symmetric_contract", "code"),
)


_EXACT_EFFECTS: dict[str, FieldClass] = {
    d.key: d.affects for d in FIELD_EFFECT_DECLS if not d.is_prefix and not d.is_regex
}
_REGEX_EFFECTS: tuple[tuple[re.Pattern[str], FieldClass], ...] = tuple(
    (re.compile(d.key), d.affects) for d in FIELD_EFFECT_DECLS if d.is_regex
)
_PREFIX_EFFECTS: tuple[tuple[str, FieldClass], ...] = tuple(
    (d.key, d.affects) for d in FIELD_EFFECT_DECLS if d.is_prefix
)


def derived_order_fields() -> frozenset[str]:
    """Derive exact ``spec.ORDER_FIELDS`` set from schema declarations."""
    return frozenset(
        d.key for d in FIELD_EFFECT_DECLS
        if d.affects == "bits" and not d.is_regex and not d.is_prefix and d.key not in PROGRAM_FACT_FIELDS
    )


def derived_order_regexes() -> tuple[re.Pattern[str], ...]:
    """Derive regex patterns for dynamic bits-affecting fields (``epilogue.<i>.contract`` first)."""
    return tuple(re.compile(d.key) for d in FIELD_EFFECT_DECLS if d.affects == "bits" and d.is_regex)


def derived_schedule_prefixes() -> tuple[str, ...]:
    """Derive ``spec.SCHEDULE_PREFIXES`` tuple from schema declarations."""
    return _CORE_SCHEDULE_PREFIXES


def field_affects(name: str) -> FieldClass:
    """Return ``'bits' | 'code' | 'launch' | 'diagnostic'`` for any declared plan field name.

    Raises ``KeyError`` if ``name`` is not covered by ``FIELD_EFFECT_DECLS``.
    """
    exact = _EXACT_EFFECTS.get(name)
    if exact is not None:
        return exact
    for pat, eff in _REGEX_EFFECTS:
        if pat.match(name):
            return eff
    for pref, eff in _PREFIX_EFFECTS:
        if name.startswith(pref):
            return eff
    raise KeyError(f"undeclared plan field effect class: {name!r}")


def check_no_diagnostic_fields(plan, *, prog_name: str = "", where=None) -> None:
    """Refuse plans carrying any ``diagnostic`` field before device verification or baseline update."""
    for fname, _ in getattr(plan, "fields", ()):
        if field_affects(fname) == "diagnostic":
            who = f"{prog_name}: " if prog_name else ""
            raise EmitError(
                "E-DIAGNOSTIC",
                f"{who}diagnostic field {fname!r} alters kernel output semantics and cannot be verified or recorded",
                where,
                f"remove diagnostic pin {fname!r} before running verify or update",
            )


# --------------------------------------------------------------------------- Topological DAG PlanSchema evaluator
class PlanSchema:
    """Ordered, cycle-checked collection of ``PlanField``s with DAG evaluation."""

    def __init__(self, name: str, fields: Iterable[PlanField], *, constraints: Iterable[ResourceConstraint] = ()):
        self.name = name
        self.fields: tuple[PlanField, ...] = tuple(fields)
        self.by_name: dict[str, PlanField] = {}
        for f in self.fields:
            if f.name in self.by_name:
                raise ValueError(f"PlanSchema({name!r}): duplicate field {f.name!r}")
            self.by_name[f.name] = f
        self.constraints: tuple[ResourceConstraint, ...] = tuple(constraints)
        self.eval_order: tuple[str, ...] = self._toposort()

    def _toposort(self) -> tuple[str, ...]:
        """Topologically sort declared fields by ``inputs``; refuse cycles with ``E-SCHEMA-CYCLE``."""
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        order: list[str] = []
        stack: list[str] = []

        def visit(fname: str) -> None:
            st = state.get(fname, 0)
            if st == 2:
                return
            if st == 1:
                cyc = " -> ".join(stack[stack.index(fname):] + [fname])
                raise EmitError("E-SCHEMA-CYCLE", f"PlanSchema({self.name!r}) dependency cycle: {cyc}", None,
                                "break the cycle in PlanField.inputs")
            state[fname] = 1
            stack.append(fname)
            pf = self.by_name[fname]
            for dep in pf.inputs:
                if dep in self.by_name:
                    visit(dep)
            stack.pop()
            state[fname] = 2
            order.append(fname)

        for pf in self.fields:
            visit(pf.name)
        return tuple(order)

    def evaluate(
        self,
        facts: Any,
        *,
        prog: Any,
        pins: dict[str, tuple[Any, str]],
        card_key: str,
        card_name: str,
        rule_overrides: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
        """Evaluate every applicable field in topological order, returning ``(plan_entries, values_map)``.

        - Never silently lets a pin overwrite a non-pinnable (target-fixed) field.
        - Validates every value against ``PlanField.legal`` + ``extra_check``.
        - Evaluates all field-level and schema-level ``ResourceConstraint``s.
        - Returns entries in the schema's declared canonical display order.
        """
        from .core import Field
        from ..reference import take_reads

        ov = dict(pins)
        ro = dict(rule_overrides or {})
        resolved: dict[str, Any] = {}
        entry_map: dict[str, Field] = {}
        raw_pin_where = getattr(prog, "pin_where", {}) or {}
        pin_targets = getattr(prog, "pin_targets", None)
        prog_target = getattr(prog, "target", None)
        if pin_targets and prog_target is not None:
            pin_where = {
                k: pw for k, pw in raw_pin_where.items()
                if not pin_targets.get(k) or prog_target in pin_targets[k]
            }
        else:
            pin_where = raw_pin_where
        prog_where = getattr(prog, "where", None)

        # First handle pins on non-pinnable fields (never clobber target-fixed fields)
        for fname in list(ov.keys()):
            pf = self.by_name.get(fname)
            if pf is not None and not pf.pinnable:
                raise EmitError(
                    "E-PIN",
                    f"plan field {fname!r} is fixed on target {getattr(prog, 'target', '?')!r} and cannot be pinned",
                    pin_where.get(fname, prog_where),
                    f"remove pin {fname!r}",
                )

        for fname in self.eval_order:
            pf = self.by_name[fname]
            if not pf.applies_to(facts):
                continue
            is_pinned = fname in ov
            if pf.omit_when_unpinned and not is_pinned and fname not in ro:
                # Still expose default value in resolved map for downstream derivations if a rule matches
                for rule in pf.rules:
                    if rule.when(facts):
                        val = rule.value(facts, resolved) if callable(rule.value) else rule.value
                        resolved[fname] = val
                        break
                continue

            take_reads()
            rule_name: str | None = None
            ev_card: str | None = None
            ev_ref: str | None = None
            orig_prov: str | None = None
            if is_pinned:
                val, pwhy = ov.pop(fname)
                prov = "pinned"
                why = f"pinned by the program: {pwhy}"
                rule_name = "pin"
            elif fname in ro:
                val = ro[fname]
                prov = "arbitrary"
                why = f"impact simulation override ({fname}={val!r})"
                rule_name = "impact_override"
            else:
                matched = None
                for rule in pf.rules:
                    if rule.when(facts):
                        matched = rule
                        break
                if matched is None:
                    raise EmitError(
                        "E-SCHEMA",
                        f"PlanSchema({self.name!r}): no default rule matched field {fname!r} on {getattr(prog, 'name', '?')}",
                        prog_where,
                        f"add a DefaultRule for {fname!r}",
                    )
                val = matched.value(facts, resolved) if callable(matched.value) else matched.value
                prov = matched.provenance
                orig_prov = prov
                why = matched.reason(facts, val, resolved) if callable(matched.reason) else matched.reason
                rule_name = matched.name
                if isinstance(matched.evidence_ref, str) and matched.evidence_ref.strip():
                    ev_ref = matched.evidence_ref
                if prov == "measured":
                    card = matched.evidence_card
                    if card is None or card not in CARDS:
                        raise EmitError(
                            "E-PROV",
                            f"plan field {fname!r} (rule {rule_name!r}) is labelled measured without a valid evidence_card (got {card!r})",
                            prog_where,
                            f"set evidence_card to one of {sorted(CARDS)}",
                        )
                    ev_card = card
                    if card != card_key:
                        prov = "inherited"
                        why = f"inherited on {card_name} (evidence from {CARDS[card].name}): {why}"
                elif prov == "synthesised":
                    raw_ev_ref = matched.evidence_ref
                    if not isinstance(raw_ev_ref, str) or not raw_ev_ref.strip():
                        raise EmitError(
                            "E-PROV",
                            f"plan field {fname!r} (rule {rule_name!r}) is labelled synthesised without a non-empty evidence_ref (got {raw_ev_ref!r})",
                            prog_where,
                            "set evidence_ref to a non-empty synthesis provenance string (e.g. '[synth:...]')",
                        )
                    ev_ref = raw_ev_ref
                    card = matched.evidence_card
                    if card is not None:
                        if card not in CARDS:
                            raise EmitError(
                                "E-PROV",
                                f"plan field {fname!r} (rule {rule_name!r}) is labelled synthesised with invalid evidence_card (got {card!r})",
                                prog_where,
                                f"set evidence_card to None (compile-only) or one of {sorted(CARDS)}",
                            )
                        ev_card = card
                        if card != card_key:
                            prov = "inherited"
                            why = f"inherited on {card_name} (synthesised on {CARDS[card].name}): {why}"

            reads = take_reads()
            if (prov == "derived" or orig_prov == "synthesised") and reads:
                lbl = "derived" if prov == "derived" else "synthesised"
                raise EmitError(
                    "E-PROV",
                    f"plan field {fname!r} is labelled {lbl} but its rule read the reference table ({', '.join(reads)})",
                    prog_where,
                    "compute it from the program, target and other plan fields, or label it arbitrary",
                )

            w = pin_where.get(fname, prog_where)
            if not pf.legal.contains(val):
                hint = pf.legal_hint or pf.legal.describe()
                raise EmitError(pf.error_code, f"{fname} = {val!r}: expected {pf.legal.describe()}", w, hint)
            if pf.extra_check is not None:
                err = pf.extra_check(val, facts, resolved)
                if err is not None:
                    hint = pf.legal_hint or pf.legal.describe()
                    raise EmitError(pf.error_code, err, w, hint)

            resolved[fname] = val
            entry_map[fname] = Field(val, prov, why, reads if prov != "pinned" else (), ev_card, rule_name, ev_ref)

        # Evaluate field-level + schema-level resource constraints
        all_constraints = list(self.constraints)
        for pf in self.fields:
            if pf.name in entry_map:
                all_constraints.extend(pf.constraints)
        for c in all_constraints:
            err = c.check(facts, resolved)
            if err is not None:
                msg = err if err.startswith("[") else f"[{c.name}] {err}"
                fix = c.fix(facts, resolved) if callable(c.fix) else c.fix
                f_note = f" [fields: {', '.join(c.fields)}]" if c.fields else ""
                w = next((pin_where[fn] for fn in c.fields if fn in pin_where), prog_where)
                raise EmitError(c.code, f"{msg}{f_note}", w, fix)

        # Refuse any remaining unconsumed pins
        if ov:
            bad_list = sorted(ov)
            raise EmitError(
                "E-PIN",
                f"pinned field(s) {bad_list} do not exist (schema {self.name!r})",
                pin_where.get(bad_list[0], prog_where),
                "pin a field named in explain(p) (its plan section)",
            )

        # Emit entries in schema's canonical display order
        ordered = [(pf.name, entry_map[pf.name]) for pf in self.fields if pf.name in entry_map]
        return ordered, resolved

    def compute_feasible(self, facts: Any, resolved: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
        """Compute feasible candidate tuples for pinnable fields with multiple legal values."""
        from .. import reference as _ref

        def _val_in(val: Any, seq: Iterable[Any]) -> bool:
            for item in seq:
                if type(item) is bool or type(val) is bool:
                    if type(item) is type(val) and item == val:
                        return True
                elif item == val:
                    return True
            return False

        saved_reads = _ref.take_reads()
        out: dict[str, tuple[Any, ...]] = {}
        try:
            for f in self.fields:
                if not f.pinnable or f.name not in resolved or not f.applies_to(facts):
                    continue
                cands = f.legal.enumerate(limit=32)
                if len(cands) < 2:
                    continue

                chosen = resolved[f.name]
                # Collect downstream fields in topological order that transitively depend on f.name.
                dependents: set[str] = {f.name}
                downstream: list[PlanField] = []
                for fname in self.eval_order:
                    if fname == f.name:
                        continue
                    pf = self.by_name[fname]
                    if any(dep in dependents for dep in pf.inputs):
                        dependents.add(fname)
                        if pf.applies_to(facts):
                            downstream.append(pf)

                rel_constraints: list[ResourceConstraint] = list(f.constraints)
                for pf in downstream:
                    rel_constraints.extend(pf.constraints)
                for c in self.constraints:
                    if not c.fields or any(fn in dependents for fn in c.fields):
                        rel_constraints.append(c)

                ok: list[Any] = []
                for v in cands:
                    if _val_in(v, (chosen,)):
                        ok.append(v)
                        continue

                    cand = {**resolved, f.name: v}
                    if f.extra_check is not None:
                        try:
                            if f.extra_check(v, facts, cand) is not None:
                                continue
                        except EmitError:
                            continue

                    valid = True
                    for pf in downstream:
                        if pf.name not in resolved:
                            continue
                        omitted = pf.omit_when_unpinned and not pf.legal.contains(resolved[pf.name])
                        val = None
                        matched = False
                        for rule in pf.rules:
                            if rule.when(facts):
                                try:
                                    val = rule.value(facts, cand) if callable(rule.value) else rule.value
                                except (EmitError, ValueError):
                                    valid = False
                                matched = True
                                break
                        if not valid:
                            break
                        if matched:
                            if not omitted:
                                if not pf.legal.contains(val):
                                    valid = False
                                    break
                                if pf.extra_check is not None:
                                    try:
                                        if pf.extra_check(val, facts, cand) is not None:
                                            valid = False
                                            break
                                    except EmitError:
                                        valid = False
                                        break
                            cand[pf.name] = val
                    if not valid:
                        continue

                    failed = False
                    for c in rel_constraints:
                        try:
                            if c.check(facts, cand) is not None:
                                failed = True
                                break
                        except (EmitError, ValueError):
                            failed = True
                            break
                    if not failed:
                        ok.append(v)

                if not _val_in(chosen, ok):
                    ok.append(chosen)
                if len(ok) >= 2:
                    out[f.name] = tuple(ok)
        finally:
            _ref.take_reads()
            _ref._READS.extend(saved_reads)
        return out


def common_gemm_plan_fields(
    core_hash: str | None,
    tgt: Any,
    mma_op: str,
    *,
    card_name: str | None = None,
    mma_op_legal: LegalDomain | None = None,
) -> list[PlanField]:
    """Build the common leading ``PlanField`` list shared by SM10x and SM12x GEMM schemas."""
    fields: list[PlanField] = []
    if core_hash is not None:
        fields.append(PlanField(
            "program.core", legal=Unbounded("str"), pinnable=False, rules=(DefaultRule(
                "core_canonical_hash", lambda _f: True, core_hash, "derived",
                "the core program's canonical text (the math form desugars to it; the plan hashes it), values "
                "renamed in order (renaming a local does not change the plan)",
            ),),
        ))
    fields.extend([
        PlanField("target", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("target_arch", lambda _f: True, tgt.arch, "derived", "the program's target"),
        )),
        PlanField("smem_capacity", legal=Unbounded("pos_int"), pinnable=False, rules=(
            DefaultRule("target_smem_cap", lambda _f: True, tgt.smem_capacity, "derived",
                        "target's per-block shared memory (explicit, never queried)"),
        )),
        PlanField(
            "mma_op",
            legal=mma_op_legal if mma_op_legal is not None else Unbounded("str"),
            pinnable=mma_op_legal is not None,
            rules=(
                DefaultRule("program_mma_op", lambda _f: True, mma_op, "derived", "the program's MMA"),
            ),
        ),
    ])
    if card_name is not None:
        fields.append(PlanField("card", legal=Unbounded("str"), pinnable=False, rules=(
            DefaultRule("target_card_name", lambda _f: True, card_name, "derived",
                        "the card associated with the target architecture"),
        )))
    return fields
