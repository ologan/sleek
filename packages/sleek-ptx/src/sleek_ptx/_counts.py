# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Phase-by-phase mbarrier arrival-count and expect_tx byte-count lint rules. Standard library only."""
from __future__ import annotations

import re

from ._cfg import Lin, _dominators, _succs, evaluate, key_of
from ._parse import BRANCH, BULK_LOAD, EXPECT, TRYWAIT, opcode, operands

INIT = re.compile(r"^mbarrier\.init\b")
EXPECT_ONLY = re.compile(r"^mbarrier\.expect_tx\b")
ARRIVE_ANY = re.compile(r"^mbarrier\.arrive(_drop)?\b")
COMPLETE_TX = re.compile(r"complete_tx")

_DEC_RE = re.compile(r"-?\d+")
_HEX_RE = re.compile(r"0[xX][0-9a-fA-F]+")
_GUARD_RE = re.compile(r"^@(!?)(%\w+)\s")


def terms(defs, cache, x, depth=0):
    """A byte or arrival count as ``(atoms, constant)``: ``atoms {register: coefficient}`` after
    following ``add``, ``sub``, ``mov`` and ``cvt``; any other definition (``min``, ``selp``,
    a load, a parameter) is an atom of its own."""
    x = x.strip()
    if _DEC_RE.fullmatch(x):
        return {}, int(x)
    if _HEX_RE.fullmatch(x):
        return {}, int(x, 16)
    if not x.startswith("%") or depth > 64:
        return {x: 1}, 0
    if x in cache:
        return cache[x]
    cache[x] = ({x: 1}, 0)  # a cycle (a loop's value) stays an atom
    d = defs.get(x)
    out = ({x: 1}, 0)
    if d and len(d) == 1:  # a register defined more than once is an atom
        op, src = d[0]
        base = op.split(".")[0]
        if base in ("add", "sub") and len(src) >= 2:
            (a, ca), (b, cb) = terms(defs, cache, src[0], depth + 1), terms(defs, cache, src[1], depth + 1)
            sign = -1 if base == "sub" else 1
            at = dict(a)
            for k, v in b.items():
                at[k] = at.get(k, 0) + sign * v
            out = ({k: v for k, v in at.items() if v}, ca + sign * cb)
        elif base in ("mov", "cvt") and src:
            out = terms(defs, cache, src[0], depth + 1)
    cache[x] = out
    return out


def _implies_tid0(defs, cache, p, value, depth=0):
    """Whether predicate register ``p`` equal to ``value`` implies ``threadIdx.x == 0``."""
    d = defs.get(p)
    if not d or depth > 16:
        return False
    if len(d) > 1:
        return all(_def_implies_tid0(defs, cache, op, src, value, depth) for op, src in d)
    return _def_implies_tid0(defs, cache, d[0][0], d[0][1], value, depth)


def _def_implies_tid0(defs, cache, op, src, value, depth):
    if op.startswith("mov.pred") and src:
        s = src[0].strip()
        if s.startswith("%"):
            return _implies_tid0(defs, cache, s, value, depth + 1)
        return s in ("0", "1", "-1") and (s != "0") != value  # a constant that never equals `value`
    if op.startswith("setp.") and len(src) >= 2:
        cmp = op.split(".")[1]
        a, b = src[0].strip(), src[1].strip()
        x = a if b == "0" else (b if a == "0" else None)
        if x is None or cmp not in ("eq", "ne"):
            return False
        lin = evaluate(defs, cache, x) if x.startswith("%") else Lin(x, 0)
        if lin.root != "%tid.x" or lin.const != 0:
            return False
        return value == (cmp == "eq")
    if op.startswith("or.pred") and len(src) >= 2 and value is False:
        return any(_implies_tid0(defs, cache, q.strip(), False, depth + 1) for q in src[:2])
    if op.startswith("and.pred") and len(src) >= 2 and value is True:
        return any(_implies_tid0(defs, cache, q.strip(), True, depth + 1) for q in src[:2])
    if op.startswith("not.pred") and src:
        return _implies_tid0(defs, cache, src[0].strip(), not value, depth + 1)
    return False


def _guard(stmt):
    """``(predicate register, value under which the instruction runs)`` of a guarded instruction, else ``None``."""
    m = _GUARD_RE.match(stmt)
    return (m.group(2), m.group(1) != "!") if m else None


def _single_thread_blocks(ins, defs, cache, blocks, preds):
    """The blocks only ``threadIdx.x == 0`` reaches (one-dimensional thread blocks assumed)."""
    succ = _succs(preds)
    entries = set()
    for k, (_st, en) in enumerate(blocks):
        kind, stmt = ins[en - 1][1], ins[en - 1][2]
        g = _guard(stmt) if kind == "ins" else None
        if not g or not opcode(stmt)[1].startswith("bra"):
            continue
        p, taken = g
        m = BRANCH.match(opcode(stmt)[0])
        fall = k + 1 if k + 1 < len(blocks) else None
        target = next((t for t in succ[k] if t != fall), None) if m else None
        for t, v in ((target, taken), (fall, not taken)):
            if t is not None and preds[t] == {k} and _implies_tid0(defs, cache, p, v):
                entries.add(t)
    if not entries:
        return set()
    dom = _dominators(blocks, preds)
    return {b for b in range(len(blocks)) if dom[b] & entries}


def _bar_operand(ops):
    return next((o for o in reversed(ops) if o.startswith("[") and "{" not in o), None)


def lint_counts(ins, defs, cache, blocks, bid, preds):
    """Arrival and byte counts, per barrier key, phase by phase (the instructions on a key between
    two waits on it, in program order). Each check ends proven (equal), refused (provably different)
    or unproven."""
    tcache = {}
    single = _single_thread_blocks(ins, defs, cache, blocks, preds)
    init, phases = {}, {}

    def ph(k):
        return phases.setdefault(k, [{"expect": [], "deliver": [], "arrive": [], "lines": []}])

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        s, op = opcode(stmt)
        ops = operands(stmt)
        if INIT.match(s):
            k = key_of(defs, cache, ops[0]) if ops else None
            if k:
                init[k] = (terms(defs, tcache, ops[1]) if len(ops) > 1 else ({"?": 1}, 0), stmt)
            continue
        if TRYWAIT.match(s):
            k = key_of(defs, cache, _bar_operand(ops) or "")
            if k and k in phases and any(phases[k][-1][f] for f in ("expect", "deliver", "arrive")):
                phases[k].append({"expect": [], "deliver": [], "arrive": [], "lines": []})
            continue
        g = _guard(stmt)
        mult = 1 if (bid[i] in single or (g and _implies_tid0(defs, cache, g[0], g[1]))) else None
        if EXPECT.match(s) or EXPECT_ONLY.match(s):
            k = key_of(defs, cache, _bar_operand(ops) or "")
            if not k:
                continue
            cur = ph(k)[-1]
            cur["expect"].append((terms(defs, tcache, ops[-1]), mult))
            cur["lines"].append(stmt)
            if EXPECT.match(s):
                cur["arrive"].append((1, mult, "shared::cluster" in op))
            continue
        if ARRIVE_ANY.match(s):
            k = key_of(defs, cache, _bar_operand(ops) or "")
            if not k:
                continue
            cnt = terms(defs, tcache, ops[2]) if len(ops) > 2 and not ops[2].startswith("[") else ({}, 1)
            n = cnt[1] if not cnt[0] else None
            drop = "_drop" in op
            ph(k)[-1]["arrive"].append((None if drop else n, mult, "shared::cluster" in op))
            ph(k)[-1]["lines"].append(stmt)
            continue
        if COMPLETE_TX.search(s):
            k = key_of(defs, cache, _bar_operand(ops) or "")
            if not k:
                continue
            sized = BULK_LOAD.match(s) and len(ops) >= 4
            ph(k)[-1]["deliver"].append(terms(defs, tcache, ops[2]) if sized else None)
            ph(k)[-1]["lines"].append(stmt)
    out = {"bytes": {"proven": 0, "unproven": 0}, "arrivals": {"proven": 0, "unproven": 0}, "refused": []}
    for k, groups in phases.items():
        for g in groups:
            if g["expect"]:
                if any(m != 1 for _, m in g["expect"]) or any(d is None for d in g["deliver"]) or not g["deliver"]:
                    out["bytes"]["unproven"] += 1
                else:
                    ea, ec, da, dc = {}, 0, {}, 0
                    for (a, c), _ in g["expect"]:
                        ec += c
                        for x, v in a.items():
                            ea[x] = ea.get(x, 0) + v
                    for a, c in g["deliver"]:
                        dc += c
                        for x, v in a.items():
                            da[x] = da.get(x, 0) + v
                    ea, da = {x: v for x, v in ea.items() if v}, {x: v for x, v in da.items() if v}
                    if ea == da and ec == dc:
                        out["bytes"]["proven"] += 1
                    elif ea == da:
                        out["refused"].append(
                            (
                                g["lines"][0],
                                f"expect_tx byte count {ec - dc:+d} bytes against the copies "
                                f"completing on the barrier",
                            )
                        )
                    else:
                        out["bytes"]["unproven"] += 1
            if g["arrive"] and k in init:
                (ia, ic), _ = init[k]
                if ia or any(n is None or m != 1 or remote for n, m, remote in g["arrive"]):
                    out["arrivals"]["unproven"] += 1
                else:
                    got = sum(n for n, _, _ in g["arrive"])
                    if got == ic:
                        out["arrivals"]["proven"] += 1
                    else:
                        out["refused"].append(
                            (
                                init[k][1],
                                f"mbarrier.init arrival count {ic} but {got} arrival(s) of one "
                                f"thread reach it in a phase",
                            )
                        )
            elif g["arrive"]:
                out["arrivals"]["unproven"] += 1
    return out
