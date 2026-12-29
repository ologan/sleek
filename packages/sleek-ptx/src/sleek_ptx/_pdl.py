# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static Programmatic Dependent Launch (PDL) ordering lint rules. Standard library only."""
from __future__ import annotations

import re

from ._cfg import _forward, blocks_of
from ._parse import instructions, opcode, split_functions

PDL_WAIT = re.compile(r"^griddepcontrol\.wait\b")
PDL_LAUNCH = re.compile(r"^griddepcontrol\.launch_dependents\b")
GLOBAL_READ = re.compile(r"^(?:ld(?:\.[a-z0-9.:]+)*\.global\b|cp\.async(?:\.[a-z0-9.:]+)*\.global\b)")
BULK_GLOBAL_STORE = re.compile(
    r"^cp\.(?:async|reduce\.async)\.bulk(?:\.(?:tensor(?:\.[1-5]d)?|relaxed|acquire|release|gpu|cta|cluster|sys))*"
    r"\.global\.[^ ]*shared"
)
GLOBAL_STORE = re.compile(
    r"^(?:st(?:\.[a-z0-9_.:]+)*\.global\b|red(?:\.[a-z0-9_.:]+)*\.global\b"
    r"|cp\.(?:async|reduce\.async)\.bulk(?:\.(?:tensor(?:\.[1-5]d)?|relaxed|acquire|release|gpu|cta|cluster|sys))*"
    r"\.global\.[^ ]*shared)"
)
BULK_STORE_DRAIN = re.compile(
    r"^(?:cp\.async\.bulk\.wait_group\b|fence\.(?:acq_rel|sc)\.(?:gpu|sys)\b)"
)


def lint_pdl(ins, blocks, preds):
    """Static PDL entry-wait and primary-drain checks:
      * SLK-PDL-001: unpredicated ``griddepcontrol.wait`` must execute on every path from entry
        before the first global memory read (``ld.*.global`` or ``cp.async.*.global``).
      * SLK-PDL-002: ``griddepcontrol.wait`` must not appear after ``griddepcontrol.launch_dependents``.
      * SLK-PDL-003: ``griddepcontrol.launch_dependents`` must not fire before primary global output
        stores (``st.global`` / ``red.global`` / ``cp.async.bulk*.global``) or before bulk TMA output
        stores drain via ``cp.async.bulk.wait_group`` / ``fence.acq_rel.gpu``.
    """
    waits = 0
    launches = 0
    for _, kind, stmt in ins:
        if kind != "ins":
            continue
        op = opcode(stmt)[0]
        if PDL_WAIT.match(op):
            waits += 1
        elif PDL_LAUNCH.match(op):
            launches += 1
    if waits == 0 and launches == 0:
        return {"active": False, "waits": 0, "launches": 0, "violations": [], "drain_violations": []}
    if not blocks:
        return {"active": True, "waits": waits, "launches": launches, "violations": [], "drain_violations": []}

    block_starts = {s0 for s0, _ in blocks}
    stopped_block = False

    def pdl_step(st, i, rep):
        nonlocal stopped_block
        waited, launched = st
        if rep is not None and i in block_starts:
            stopped_block = False
        _, kind, stmt = ins[i]
        if kind != "ins":
            return st
        op = opcode(stmt)[0]
        if PDL_WAIT.match(op):
            if rep is not None and launched:
                rep(i, "griddepcontrol.wait appears after griddepcontrol.launch_dependents")
            if not stmt.lstrip().startswith("@"):
                return (True, launched)
            return st
        if PDL_LAUNCH.match(op):
            return (waited, True)
        if not waited and GLOBAL_READ.match(op):
            if rep is not None and not stopped_block:
                rep(i, "griddepcontrol.wait before first global memory read in PDL kernel")
                stopped_block = True
        return st

    found = _forward(
        ins,
        blocks,
        preds,
        (False, False),
        pdl_step,
        lambda a, b: (a[0] and b[0], a[1] or b[1]),
    )
    violations = [{"index": i, "line": ins[i][2], "missing": msg} for i, msg in sorted(found)]

    # SLK-PDL-003: forward may-state (launched_dependents, undrained_bulk_store)
    drain_found: set[tuple[int, str]] = set()
    if launches > 0:
        def drain_step(st, i, rep):
            launched, bulk_dirty = st
            _, kind, stmt = ins[i]
            if kind != "ins":
                return st
            op = opcode(stmt)[0]
            if PDL_LAUNCH.match(op):
                if rep is not None and bulk_dirty:
                    rep(
                        i,
                        "cp.async.bulk.wait_group / fence.acq_rel.gpu draining bulk global stores "
                        "before griddepcontrol.launch_dependents",
                    )
                return (True, bulk_dirty)
            if BULK_STORE_DRAIN.match(op):
                return (launched, False)
            if GLOBAL_STORE.match(op):
                if rep is not None and launched:
                    rep(
                        i,
                        "primary global store executes after griddepcontrol.launch_dependents "
                        "(move griddepcontrol.launch_dependents after output stores drain)",
                    )
                if BULK_GLOBAL_STORE.match(op):
                    return (launched, True)
            return (launched, bulk_dirty)

        drain_found = _forward(
            ins,
            blocks,
            preds,
            (False, False),
            drain_step,
            lambda a, b: (a[0] or b[0], a[1] or b[1]),
        )
    drain_violations = [{"index": i, "line": ins[i][2], "missing": msg} for i, msg in sorted(drain_found)]

    return {
        "active": True,
        "waits": waits,
        "launches": launches,
        "entry_wait_ok": (waits >= 1 and not violations),
        "violations": violations,
        "drain_violations": drain_violations,
    }


def pdl_lint_text(text):
    """Static Programmatic Dependent Launch (PDL) summary & ordering linter over raw PTX text.

    Returns a dict with ``verdict`` (``"inactive" | "pass" | "fail"``), ``wait_count``,
    ``launch_count``, ``entry_wait_ok``, ``violations``, ``drain_violations``, and
    ``inactive_entries``. Fails closed when a module mixes active PDL kernels with inactive
    ``.entry`` kernels or reports any ``SLK-PDL-003`` drain violation.
    """
    per_fn = []
    for kind, name, body in split_functions(text):
        ins = instructions(body)
        blocks, _bid, preds = blocks_of(ins)
        per_fn.append((kind, name, lint_pdl(ins, blocks, preds)))
    waits = sum(int(p.get("waits", 0)) for _, _, p in per_fn)
    launches = sum(int(p.get("launches", 0)) for _, _, p in per_fn)
    violations = [
        {"function": fn, "line": v["line"], "reason": v["missing"]}
        for _, fn, p in per_fn
        for v in p.get("violations", ())
    ]
    drain_violations = [
        {"function": fn, "line": v["line"], "reason": v["missing"]}
        for _, fn, p in per_fn
        for v in p.get("drain_violations", ())
    ]
    entry_fns = [(fn, p) for kind, fn, p in per_fn if kind == "entry"]
    inactive_entries = [fn for fn, p in entry_fns if not p.get("active", False)]
    if waits == 0 and launches == 0:
        v_str = "inactive"
        entry_wait_ok = False
    else:
        entry_wait_ok = (
            not inactive_entries
            and all(p.get("entry_wait_ok", False) for _, _, p in per_fn if p.get("active"))
        )
        v_str = "fail" if (violations or drain_violations or inactive_entries) else "pass"
    return {
        "verdict": v_str,
        "wait_count": waits,
        "launch_count": launches,
        "entry_wait_ok": entry_wait_ok,
        "violations": violations,
        "drain_violations": drain_violations,
        "inactive_entries": inactive_entries,
    }
