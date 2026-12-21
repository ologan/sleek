# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static Programmatic Dependent Launch (PDL) ordering lint rules. Standard library only."""
from __future__ import annotations

import re

from ._cfg import _forward, blocks_of
from ._parse import functions, instructions, opcode

PDL_WAIT = re.compile(r"^griddepcontrol\.wait\b")
PDL_LAUNCH = re.compile(r"^griddepcontrol\.launch_dependents\b")
GLOBAL_READ = re.compile(r"^(?:ld(?:\.[a-z0-9.:]+)*\.global\b|cp\.async(?:\.[a-z0-9.:]+)*\.global\b)")


def lint_pdl(ins, blocks, preds):
    """Static PDL entry-wait check: in any kernel that emits Blackwell PDL instructions
    (``griddepcontrol.launch_dependents`` or ``griddepcontrol.wait``), an unpredicated
    ``griddepcontrol.wait`` must execute on every path from entry before the first global
    memory read (``ld.*.global`` or ``cp.async.*.global``)."""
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
        return {"active": False, "waits": 0, "launches": 0, "violations": []}
    if not blocks:
        return {"active": True, "waits": waits, "launches": launches, "violations": []}

    block_starts = {s0 for s0, _ in blocks}
    seen_launch = False
    stopped_block = False

    def pdl_step(waited, i, rep):
        nonlocal seen_launch, stopped_block
        if rep is not None and i in block_starts:
            seen_launch = False
            stopped_block = False
        _, kind, stmt = ins[i]
        if kind != "ins":
            return waited
        op = opcode(stmt)[0]
        if not stmt.lstrip().startswith("@") and PDL_WAIT.match(op):
            if rep is not None and not stopped_block and seen_launch:
                rep(i, "griddepcontrol.wait appears after griddepcontrol.launch_dependents in same block")
            return True
        if PDL_LAUNCH.match(op):
            if rep is not None and not stopped_block:
                seen_launch = True
            return waited
        if not waited and GLOBAL_READ.match(op):
            if rep is not None and not stopped_block:
                rep(i, "griddepcontrol.wait before first global memory read in PDL kernel")
                stopped_block = True
        return waited

    found = _forward(ins, blocks, preds, False, pdl_step, lambda a, b: a and b)
    violations = [{"line": ins[i][2], "missing": msg} for i, msg in sorted(found)]
    return {
        "active": True,
        "waits": waits,
        "launches": launches,
        "entry_wait_ok": (waits >= 1 and not violations),
        "violations": violations,
    }


def pdl_lint_text(text):
    """Static Programmatic Dependent Launch (PDL) summary & ordering linter over raw PTX text.

    Returns a dict with ``verdict`` (``"inactive" | "pass" | "fail"``), ``wait_count``,
    ``launch_count``, ``entry_wait_ok``, and ``violations``.
    """
    per_fn = []
    for name, body in functions(text):
        ins = instructions(body)
        blocks, _bid, preds = blocks_of(ins)
        per_fn.append((name, lint_pdl(ins, blocks, preds)))
    waits = sum(int(p.get("waits", 0)) for _, p in per_fn)
    launches = sum(int(p.get("launches", 0)) for _, p in per_fn)
    violations = [
        {"function": fn, "line": v["line"], "reason": v["missing"]}
        for fn, p in per_fn
        for v in p.get("violations", ())
    ]
    if waits == 0 and launches == 0:
        v_str = "inactive"
    else:
        v_str = "fail" if violations else "pass"
    return {
        "verdict": v_str,
        "wait_count": waits,
        "launch_count": launches,
        "entry_wait_ok": all(p.get("entry_wait_ok", False) for _, p in per_fn if p.get("active")),
        "violations": violations,
    }
