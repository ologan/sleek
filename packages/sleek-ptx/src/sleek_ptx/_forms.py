# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Plain ``cp.async`` and 1-D bulk copy forward dataflow lint rules. Standard library only."""
from __future__ import annotations

import re

from ._cfg import _forward, key_of
from ._parse import BARSYNC, BULK_LOAD, EXPECT, FENCE, READ, TRYWAIT, opcode, operands

CP_PLAIN = re.compile(r"^cp\.async\.(ca|cg)\.shared\.global\b")
CP_COMMIT = re.compile(r"^cp\.async\.commit_group\b")
CP_WAIT = re.compile(r"^cp\.async\.wait_(group|all)\b\s*(\d+)?")
_WATCHDOG_LOAD = re.compile(r"^ld\.(relaxed|volatile)(\.gpu)?\.global")


def lint_forms(ins, defs, cache, blocks, preds, full, ringed, bid=None):
    """Plain ``cp.async`` and 1-D bulk copy forward dataflow checks.

    Returns ``{"cp_async": {...}, "bulk": {...}}`` with the fills seen and the violations,
    each ``{"line": the instruction, "missing": what is absent, "index": position}``.

    Which tile a read touches: a data address is evaluated as ``(root, constant)`` with ``mad``
    keeping its addend (``key_of(..., mad=True)``). Two accesses may alias unless both roots are
    known and differ (a static and the dynamic shared array are distinct objects). Plain ``cp.async``
    fills are split into regions, one per distinct constant offset of a root, a region being one
    fill granule (the smallest gap between the constants) wide; a read touches a region when its
    constant lies in it, and any read with an unknown root touches all.
    """
    dcache = {}
    ops_ = [opcode(x[2])[0] if x[1] == "ins" else "" for x in ins]
    memo = {}

    def op_of(i):
        return ops_[i]

    def cached(f):
        def g(i, **kw):
            k = (f.__name__, i, tuple(sorted(kw.items())))
            if k not in memo:
                memo[k] = f(i, **kw)
            return memo[k]

        return g

    def addr_of(i, nth=0, last=False):
        ops = [o for o in operands(ins[i][2]) if o.startswith("[")]
        return ops[-1] if (last and ops) else (ops[nth] if len(ops) > nth else None)

    @cached
    def dkey(i, **kw):
        a = addr_of(i, **kw)
        k = key_of(defs, dcache, a, mad=True) if a else None
        return None if k is None or k[0] is None or k[0].startswith("%") else k  # a register root: unknown

    @cached
    def bar_key(i):
        a = addr_of(i, last=True) if BULK_LOAD.match(op_of(i)) else addr_of(i)
        return key_of(defs, cache, a) if a else None

    def build_regions(fills):
        """Regions of the fills' destinations: one per distinct constant offset of a known root,
        one granule wide, plus one wildcard region for unresolved destinations."""
        regs, of = [], {}
        keys = {i: dkey(i) for i in fills}
        by_root = {}
        for k in keys.values():
            if k is not None:
                by_root.setdefault(k[0], set()).add(k[1])
        for root, cs in sorted(by_root.items()):
            known = sorted(cs)
            gap = min((b2 - a2 for a2, b2 in zip(known, known[1:], strict=False)), default=None)
            for c in known:
                regs.append((root, c, c + gap if gap else None))
        if any(k is None for k in keys.values()):
            regs.append((None, None, None))
        for i, k in keys.items():
            of[i] = (
                regs.index((None, None, None))
                if k is None
                else next(n for n, r in enumerate(regs) if r[0] == k[0] and r[1] == k[1])
            )
        return regs, of

    def touches(i, region):
        """May the read at i touch the region?"""
        k = dkey(i)
        root, lo, hi = region
        if k is None or root is None:
            return True
        if k[0] != root:
            return False
        return lo <= k[1] and (hi is None or k[1] < hi)

    # ---- plain cp.async: per region (uncommitted, age of the oldest pending group, waited-unordered, reads)
    plain = [i for i in range(len(ins)) if CP_PLAIN.match(op_of(i))]
    regions, fill_region = build_regions(plain) if plain else ([], {})

    AGE_CAP = 8
    zero = (False, 0, False, False)

    def cp_step(st, i, rep):
        op = op_of(i)
        if not op:
            return st
        if CP_PLAIN.match(op):
            ri = fill_region[i]
            u, c, w, r = st[ri]
            if r and rep:
                rep(i, "bar.sync between the reads of the tile and its refill")
            return st[:ri] + ((True, c, w, r),) + st[ri + 1:]
        if CP_COMMIT.match(op):
            out = []
            for u, c, w, r in st:
                if u:
                    c = min(c + 1, AGE_CAP) if c else 1
                elif c:
                    c = min(c + 1, AGE_CAP)
                out.append((False, c, w, r))
            return tuple(out)
        m = CP_WAIT.match(op)
        if m:
            n = 0 if m.group(1) == "all" else int(m.group(2) or 0)
            return tuple((u, 0, w or True, r) if c > n else (u, c, w, r) for u, c, w, r in st)
        if BARSYNC.match(op):
            return tuple((u, c, False, False) for u, c, w, r in st)
        if READ.match(op):
            out = []
            for ri, (u, c, w, r) in enumerate(st):
                if touches(i, regions[ri]):
                    if rep:
                        if u:
                            rep(i, "cp.async.commit_group before the read of the staged tile")
                        elif c:
                            rep(i, "cp.async.wait_group covering the copy's group before the read")
                        elif w:
                            rep(i, "bar.sync after cp.async.wait_group before the read")
                    r = True
                out.append((u, c, w, r))
            return tuple(out)
        return st

    def cp_join(a, b):
        def j(x, y):
            c = y[1] if not x[1] else x[1] if not y[1] else min(x[1], y[1])
            return (x[0] or y[0], c, x[2] or y[2], x[3] or y[3])

        return tuple(j(x, y) for x, y in zip(a, b, strict=True))

    cp_bad = _forward(ins, blocks, preds, tuple(zero for _ in regions), cp_step, cp_join) if plain else set()

    # ---- 1-D bulk loads: state (in-flight (barrier, dst root), armed barriers, ordered by barrier, fence, done)
    bulk = [i for i in range(len(ins)) if BULK_LOAD.match(op_of(i))]
    bregions, bfill = build_regions(bulk) if bulk else ([], {})
    # the debug watchdog: an abort-flag load just before a wait on K lets a thread past K once the run has
    # already failed; it discharges K only where the try_wait follows it (a control without it is refused)
    if bid is None:
        bid = {i: k for k, (b0, b1) in enumerate(blocks) for i in range(b0, b1)}
    watchdog = {}
    for i in range(len(ins)):
        if ins[i][1] == "ins" and _WATCHDOG_LOAD.match(op_of(i)):
            nxt = blocks[min(bid[i] + 1, len(blocks) - 1)][1]  # the load's block and the fall-through block
            ks = {bar_key(j) for j in range(i + 1, nxt) if TRYWAIT.match(op_of(j))}
            if ks:
                watchdog[i] = ks

    def bk_step(st, i, rep):
        fl, armed, bo, fo, done = st
        op = op_of(i)
        if not op:
            return st
        if i in watchdog:
            ks = watchdog[i]
            return (
                frozenset(x for x in fl if x[0] not in ks),
                armed - ks,
                bo,
                fo,
                done | {x[0] for x in fl if x[0] in ks},
            )
        if EXPECT.match(op):
            k = bar_key(i)
            return (fl, armed | {k}, bo, fo, done) if k in full else st
        if BULK_LOAD.match(op):
            k = bar_key(i)
            if rep:
                if k not in armed:
                    rep(i, "mbarrier.arrive.expect_tx on the fill's barrier before the copy")
                if k in done and k not in ringed:
                    if not bo:
                        rep(
                            i,
                            "bar.sync between the reads of the stage and its refill (no mbarrier.try_wait on an "
                            "empty barrier either)",
                        )
                    if not fo:
                        rep(
                            i,
                            "fence.proxy.async between the reads of the stage and its refill (no mbarrier.try_wait "
                            "on an empty barrier either)",
                        )
            return (fl | {(k, bfill[i])}, armed, bo, fo, done)
        if TRYWAIT.match(op):
            k = bar_key(i)
            if any(x[0] == k for x in fl):  # a round completes: the epoch of the next refill starts
                return (frozenset(x for x in fl if x[0] != k), armed - {k}, False, False, done | {k})
            return (fl, armed - {k}, bo, fo, done)
        if BARSYNC.match(op):
            return (fl, armed, True, fo, done)
        if FENCE.match(op):
            return (fl, armed, bo, True, done)
        if READ.match(op):
            if rep:
                if any(touches(i, bregions[x[1]]) for x in fl):
                    rep(i, "mbarrier.try_wait on the fill's barrier before the read of the staged tile")
            return (fl, armed, False, False, done)
        return st

    def bk_join(a, b):  # in flight, armed, rounds completed: may; ordered by barrier / fence: must
        return (a[0] | b[0], a[1] | b[1], a[2] and b[2], a[3] and b[3], a[4] | b[4])

    bk_bad = (
        _forward(ins, blocks, preds, (frozenset(), frozenset(), False, False, frozenset()), bk_step, bk_join)
        if bulk
        else set()
    )

    # ---- the ring's consumer side: a fill of a ring stage that no wait on its full barrier ever follows.
    waited = {bar_key(i) for i in range(len(ins)) if TRYWAIT.match(op_of(i))}
    for i in bulk:
        k = bar_key(i)
        if k in ringed and k not in waited:
            bk_bad.add((i, "mbarrier.try_wait on the full barrier (no consumer waits for this fill)"))

    def rows(bad):
        return [{"index": i, "line": ins[i][2], "missing": m} for i, m in sorted(bad)]

    return {
        "cp_async": {"fills": len(plain), "violations": rows(cp_bad)},
        "bulk": {
            "fills": len(bulk),
            "ring_refills": sum(1 for i in bulk if bar_key(i) in ringed),
            "violations": rows(bk_bad),
        },
    }
