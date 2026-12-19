# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""A program's pure artefacts: its plan (checked against the lock file), the plan's text and the emitted
module text.  Pure Python: building them imports no ``cutlass``.

A program's locks consist of a target-independent numeric lock (``locks/<name>.numeric.lock.json``)
and a per-target schedule lock (``locks/<target>/<name>.lock.json``).  Building with a lock present
fails, naming the field (E-LOCK), if any recomputed default differs.  A lock from an older plan schema
is refused (E-LOCK-SCHEMA) unless ``migrate`` is given; migration reads it through the schema's renames
and still refuses (E-LOCK) if any carried value changed.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .base import EmitError
from .emit.sm12x.gemm import emit
from .paths import LOCKS
from .plan.core import LOCK_SCHEMA, Plan, make_plan
from .plan.schema import field_affects

# Q3: Curated representative full `.py` reference samples checked into `reference/` (covering every DSL family
# and major schedule variant). Every other catalog program keeps its `reference/<name>.plan.txt` plus its exact
# emitted module SHA-256 in `reference/emitted_sha256.json` (verified on every test run; `python -m sleek.dsl emit`
# prints any program's full source on demand).
CURATED_REFERENCE_PY = frozenset({
    "attn_lowp_fwd",
    "attn_prefill_gqa",
    "attn_prefill_tc_gqa_d64",
    "batched_dual_quantize",
    "batched_topk_u32_max_cub",
    "copy_eos_segments",
    "copy_pointer_tiled_forward",
    "doc_bounds",
    "down_projection",
    "embed_gather_bf16",
    "grouped_bf16_gemm",
    "hist_u8_raw_cub",
    "mean_loss",
    "mlp_backward_vjp",
    "mx8_up_coop",
    "ntr_f32_cub",
    "quantize_rows",
    "radix_sort_u32_asc_cub",
    "rbk_i32_f32_add_cub",
    "rle_f32_cub",
    "rms_norm",
    "rope_eval",
    "sbk_i32_f32_add_inc_cub",
    "scan_f32_add_inc_cub",
    "segmented_radix_sort_u32_asc_cub",
    "select_f32_gt_cub",
    "three_way_f32_lt_gt_cub",
    "ubk_i32_i32_cub",
    "up_projection",
    "up_projection_fp4",
})


def module_sha256(module_text: str) -> str:
    return hashlib.sha256(module_text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Artefacts:
    name: str
    plan: Plan
    module: str          # the emitted module's text
    plan_text: str       # the plan with every field's provenance and reason

    @property
    def lock(self):
        return self.plan.lock_dict()


def refresh_one(args):
    """Worker entry for parallel ``python -m sleek.dsl refresh`` / ``migrate``."""
    from .catalog import load_catalog
    from .explain import explain
    from .paths import REFERENCE, locks_of
    cat_path, name, migrate = args
    cat = load_catalog(cat_path)
    own = getattr(cat, "LOCKS", None) is not None
    p = cat.program(name)
    art = artefacts(p, lock_dir=locks_of(cat), write_lock=True, migrate=migrate)
    if migrate or own:
        if own:
            return (name, None, f"[refresh] {name}: plan hash {art.plan.hash()}, lock in {locks_of(cat)}")
        return (name, None, None)
    if name in CURATED_REFERENCE_PY:
        open(os.path.join(REFERENCE, name + ".py"), "w").write(art.module)
    open(os.path.join(REFERENCE, name + ".plan.txt"), "w").write(art.plan_text)
    ep = cat.explain_path(name)
    os.makedirs(os.path.dirname(ep), exist_ok=True)
    open(ep, "w").write(explain(cat.program(name)))
    return (name, module_sha256(art.module), f"[refresh] {name}: plan hash {art.plan.hash()}, {len(art.module.splitlines())} lines")


def artefacts(prog, *, lock_dir=LOCKS, check_lock=True, write_lock=False, migrate=False, control=False):
    """Plan ``prog``, check its numeric and target schedule locks (if ``check_lock`` and the locks exist),
    and print the module. ``write_lock``: write either lock if it is absent (or rewrite at the current
    schema with ``migrate``). ``control``: True ONLY for ``compile --control`` unfenced control builds."""
    from .paths import lock_path_for, numeric_lock_path_for
    plan = make_plan(prog)
    num_path = numeric_lock_path_for(lock_dir, prog.name)
    sched_path = lock_path_for(lock_dir, prog.name, plan["target"])

    def _write_json(path, payload):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)

    # 1. Target-independent numeric lock: locks/<name>.numeric.lock.json
    if os.path.exists(num_path) and (check_lock or migrate):
        with open(num_path, encoding="utf-8") as fh:
            num_lock = json.load(fh)
        schema = num_lock.get("schema", 1)
        if migrate and schema < LOCK_SCHEMA:
            renamed, added, removed = plan.migrate_lock(num_lock)
            _write_json(num_path, plan.numeric_plan().lock_dict())
            print(f"[migrate] {prog.name} (numeric): schema {schema} -> {LOCK_SCHEMA}; "
                  f"changes {list(plan.changed_by_schema)}; renamed {renamed}; new {added}; removed {removed}")
        else:
            plan.check_numeric_lock(num_lock)
    elif write_lock and not os.path.exists(num_path):
        _write_json(num_path, plan.numeric_plan().lock_dict())

    # 2. Per-target schedule lock: locks/<target>/<name>.lock.json
    legacy_flat = os.path.join(lock_dir, f"{prog.name}.lock.json")
    sched_src = (
        sched_path if os.path.exists(sched_path)
        else legacy_flat if (migrate and plan["target"] == "sm_120a" and os.path.exists(legacy_flat))
        else None
    )
    if sched_src is not None and (check_lock or migrate):
        with open(sched_src, encoding="utf-8") as fh:
            sched_lock = json.load(fh)
        schema = sched_lock.get("schema", 1)
        if migrate and (schema < LOCK_SCHEMA or sched_src != sched_path or sched_lock.get("kind") != "schedule"):
            renamed, added, removed = plan.migrate_lock(sched_lock)   # E-LOCK if a carried value changed
            _write_json(sched_path, plan.schedule_lock_dict())
            if not os.path.exists(num_path):
                _write_json(num_path, plan.numeric_plan().lock_dict())
            print(f"[migrate] {prog.name} ({plan['target']}): schema {schema} -> {LOCK_SCHEMA}; every carried value "
                  f"unchanged except the schema's declared changes {list(plan.changed_by_schema)}; "
                  f"renamed {renamed}; new {added}; removed {removed}")
        else:
            plan.check_schedule_lock(sched_lock)
    elif write_lock and not os.path.exists(sched_path):
        _write_json(sched_path, plan.schedule_lock_dict())

    rw_g = getattr(plan, "_rewritten_graph", None)
    if rw_g is not None:
        from .lang import Program
        emit_prog = Program(rw_g)
    else:
        emit_prog = prog
    return Artefacts(prog.name, plan, emit(emit_prog, plan, control=control), plan.text() + "\n")


# --------------------------------------------------------------------------- Impact analyzer
def _strip_comments(src: str) -> str:
    return "\n".join(ln.rstrip() for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def parse_cli_value(raw: str) -> Any:
    """Parse a CLI ``--set field=value`` value (JSON literal, Python bool/int/float/tuple, or raw str)."""
    s = raw.strip()
    if s == "True":
        return True
    if s == "False":
        return False
    if s == "None":
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    if s.startswith("(") and s.endswith(")"):
        parts = [p.strip() for p in s[1:-1].split(",") if p.strip()]
        return tuple(parse_cli_value(p) for p in parts)
    return s


def analyze_impact(
    overrides: dict[str, Any],
    *,
    targets: Iterable[str] = ("sm_120a", "sm_100f"),
    catalog_paths: Iterable[str | None] = (None,),
) -> dict[str, Any]:
    """Compute the exact impact of changing default plan field(s) across catalogs and targets.

    Reports per target:
      - ``plan_moved``: programs whose plan hash changes when ``overrides`` are applied as defaults
        (i.e. NOT overriding explicit program pins, or changing the default rule output).
      - ``module_moved``: programs whose comment-stripped emitted module text changes.
      - ``unreachable_records``: committed ``baselines/<target>/*.json`` records whose ``plan`` hash
        matches the current default build and no longer matches under ``overrides``.
      - ``severity``: ``"digests"`` if any override field has ``affects == "bits"``, else ``"code"`` / ``"launch"``.
    """
    from .catalog import load_catalog
    from .paths import BASELINES, baselines_of

    severities = {field_affects(k) for k in overrides}
    severity = (
        "diagnostic" if "diagnostic" in severities else
        "digests" if "bits" in severities else
        "code" if "code" in severities else
        "launch"
    )

    # Separate default-rule overrides by applying only when the program does NOT explicitly pin that key
    # and the field is actually present in the program's base plan (so a tcgen05.* override never hits sm_120a).
    report: dict[str, Any] = {
        "overrides": {k: repr(v) for k, v in sorted(overrides.items())},
        "severity": severity,
        "by_target": {},
    }

    for tgt in targets:
        plan_moved: list[str] = []
        module_moved: list[str] = []
        unreachable_records: list[str] = []

        for cpath in catalog_paths:
            cat = load_catalog(cpath)
            bdir = Path(baselines_of(cat) if cpath is not None else BASELINES)
            tdir = bdir / tgt
            # Index committed baseline records by plan hash
            rec_by_plan: dict[str, list[str]] = {}
            if tdir.is_dir():
                for jf in sorted(tdir.glob("*.json")):
                    try:
                        data = json.loads(jf.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    ph = data.get("plan")
                    if isinstance(ph, str) and ph:
                        rec_by_plan.setdefault(ph, []).append(jf.stem)

            for name in sorted(cat.names()):
                p0 = cat.program(name)
                p0.target = tgt
                try:
                    a0 = artefacts(p0)
                except EmitError:
                    continue
                fmap0 = {k: f for k, f in a0.plan.fields}
                # Determine which overrides apply as default changes on this program+target:
                # (1) field exists in base plan, (2) not explicitly pinned by program, (3) value differs
                eff_ov: dict[str, Any] = {}
                for k, new_val in overrides.items():
                    if k in fmap0 and fmap0[k].provenance != "pinned" and fmap0[k].value != new_val:
                        eff_ov[k] = new_val
                if not eff_ov:
                    continue

                # Re-run full pipeline with effective overrides applied
                p1 = cat.program(name)
                p1.target = tgt
                p1.pin(eff_ov, "impact override")
                try:
                    a1 = artefacts(p1, check_lock=False)
                except EmitError:
                    plan_moved.append(name)
                    module_moved.append(name)
                    for rname in rec_by_plan.get(a0.plan.hash(), ()):
                        if rname not in unreachable_records:
                            unreachable_records.append(rname)
                    continue

                if a1.plan.hash() != a0.plan.hash():
                    plan_moved.append(name)
                    for rname in rec_by_plan.get(a0.plan.hash(), ()):
                        if rname not in unreachable_records:
                            unreachable_records.append(rname)
                if _strip_comments(a1.module) != _strip_comments(a0.module):
                    module_moved.append(name)

        report["by_target"][tgt] = {
            "plan_moved": sorted(set(plan_moved)),
            "module_moved": sorted(set(module_moved)),
            "unreachable_records": sorted(set(unreachable_records)),
        }
    return report
