# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The fence lint: a structural check on the PTX of a compiled kernel.  Standard library only.

Rule.  Every *release* of a shared-memory stage that an asynchronous copy refills must be preceded,
on every control-flow path that reaches it, by a ``fence.proxy.async`` that comes after the last
*generic-proxy read* of shared memory on that path.

What counts (per ``.entry`` / ``.func``):

  refill        ``cp.async.bulk.tensor.*.shared::c*.global.*.mbarrier::complete_tx::bytes`` -- a TMA
                load into shared memory; its last operand is the stage's *full* barrier.
  barrier key   the address of an ``mbarrier.*`` operand, evaluated as root + constant offset: ``add``,
                ``sub``, ``mov``, ``cvt``/``cvta`` and ``shfl.sync.idx`` are followed, terms scaled by a
                constant (``shl``, ``mul``) are a dynamic stage index and dropped.  One barrier array
                indexed by stage therefore has one key per role (full: +0, empty: +8 S, ...).
  empty key     the key of the nearest ``mbarrier.try_wait`` before an ``mbarrier.arrive.expect_tx`` on a
                full key, within 64 instructions in program order: the producer's acquire.  (The nearest:
                an epilogue-side acquire can put an order barrier's wait inside the window.)
  release       a plain ``mbarrier.arrive`` (not ``.expect_tx``, not ``_drop``) on an empty key.
  generic read  ``ldmatrix`` and ``ld.shared`` / ``ld.*shared*`` (any width).  Which stage it reads is
                not resolved: every such read counts (conservative).
  fence         ``fence.proxy.async`` (any state-space qualifier).

Control flow: labels and branches (``bra``, ``@p bra``, ``bra.uni``) make the basic blocks; inline
``{ ... }`` scopes get their own labels; ``ret`` and ``exit`` end a path.  From each release the walk
goes backwards over every predecessor path until it meets a fence (the path is fenced), a generic read
(a violation), or a block it has already walked.

Also reported: whether a ``bar.warp.sync`` lies between the fence and the release on every path
(the memory model's order between the lanes' reads and the one lane's arrive).

What it cannot see: it is a pattern check on PTX, not a proof about the hardware.  It does not
resolve which stage a read touches, so a fence placed after an unrelated read still passes; it trusts
that a fence on every path orders the reads that matter; it does not look at SASS (ptxas could, in
principle, move instructions -- the fence is a memory barrier it must respect); a kernel whose refill
is not a TMA tensor load (``cp.async``, plain ``st.shared``) has no refills and passes vacuously.

Two further forms (``lint_forms``, a forward dataflow over the same basic blocks):

  plain cp.async   ``cp.async.{ca,cg}.shared.global`` fills a staged tile.  State per point: fills not yet committed,
                   committed groups not yet waited (min(p, N) after ``wait_group N``), waited copies not yet ordered by
                   a barrier, generic reads since the last barrier.  A generic read is refused while any of the first
                   three holds (missing ``cp.async.commit_group`` / ``cp.async.wait_group`` / ``bar.sync`` after the
                   wait); a refill is refused while the last holds (missing ``bar.sync`` between the reads and the
                   refill).  ``bar.sync`` / ``barrier.sync`` of any id counts as a barrier.
  1-D bulk copy    ``cp.async.bulk.shared::c*.global.mbarrier::complete_tx`` (no ``.tensor``).  A fill needs an
                   ``mbarrier.arrive.expect_tx`` on its barrier before it (missing ``expect_tx``); a generic read is
                   refused while a fill is in flight (missing ``mbarrier.try_wait`` on its barrier).  Refill: where the
                   barrier has a recognised empty barrier (a ring), the release rule above applies unchanged (1-D loads
                   now count as refills); where it has none, a refill after a generic read needs ``bar.sync`` and
                   ``fence.proxy.async`` since that read.
  Stage addresses are still not resolved: any read counts against any fill (conservative).

Counts.  Per barrier key, phase by phase (the instructions on the key between two
waits on it, in program order), ``lint_counts`` compares (1) the bytes an ``expect_tx`` announces with the sizes of the 1-D bulk copies
that complete on the barrier, as linear terms (registers followed through add, sub, mov and cvt), and (2) a constant
``mbarrier.init`` arrival count with the arrivals of one thread (an arrive under a ``tid.x == 0`` guard, or in a block only that
thread reaches) in the phase.  Each check ends proven, refused or unproven.  REFUSED only when provably wrong: the same terms with
another constant ("expect_tx byte count +16 bytes ..."), or a known number of single-thread arrivals other than the init count; a
refusal fails the verdict and is listed in ``reasons``.  UNPROVEN where the evaluator cannot equate the terms (a size computed
through min or a load; a copy of variable size missing: the remainder may be 0), a copy of unknown size (a tensor TMA load), or
arrivals by an unknown number of threads (elected, cluster-wide, unguarded): the order verdict stands there.  On a corpus of
5,380 PTX files of hand-written kernels no order verdict changed.  Where a kernel's counts are proven, builds with a wrong byte count
or a wrong arrival count are refused; where a copy is sized through ``min()`` and the arrivals are elected, the counts stay unproven
and such a fault is not caught here (a missing release still is).

Kernels with ``tcgen05`` instructions and kernels with Programmatic Dependent Launch have rules of their own: ``lint_tcgen05``
and ``lint_pdl``.

Usage:  sleek-ptx lint FILE.ptx [...] [--json]
"""
import re

READ = re.compile(r"^(ldmatrix\b|ld\.shared\b|ld\.[a-z.:]*shared)")
FENCE = re.compile(r"^fence\.proxy\.async\b")
WARPSYNC = re.compile(r"^bar\.warp\.sync\b")
TMA_LOAD = re.compile(r"^cp\.async\.bulk\.tensor\.[^ ]*\.shared::c[a-z]*\.global\.[^ ]*mbarrier::complete_tx")
BULK_LOAD = re.compile(r"^cp\.async\.bulk\.shared::c[a-z]*\.global\.[^ ]*mbarrier::complete_tx")
CP_PLAIN = re.compile(r"^cp\.async\.(ca|cg)\.shared\.global\b")
CP_COMMIT = re.compile(r"^cp\.async\.commit_group\b")
CP_WAIT = re.compile(r"^cp\.async\.wait_(group|all)\b\s*(\d+)?")
BARSYNC = re.compile(r"^(bar|barrier)(\.cta)?\.sync\b")
ARRIVE = re.compile(r"^mbarrier\.arrive(?!\.expect_tx|_drop)\b[^ ]*")
EXPECT = re.compile(r"^mbarrier\.arrive\.expect_tx\b")
TRYWAIT = re.compile(r"^mbarrier\.(try_wait|test_wait)\b")
BRANCH = re.compile(r"^bra(\.uni)?\s+([$\w]+)")
LABEL = re.compile(r"^([$\w]+):\s*$")
PDL_WAIT = re.compile(r"^griddepcontrol\.wait\b")
PDL_LAUNCH = re.compile(r"^griddepcontrol\.launch_dependents\b")
GLOBAL_READ = re.compile(r"^(?:ld(?:\.[a-z0-9.:]+)*\.global\b|cp\.async(?:\.[a-z0-9.:]+)*\.global\b)")
TCGEN05_MMA = re.compile(r"^tcgen05\.mma\b")
TCGEN05_CP = re.compile(r"^tcgen05\.cp\b")
TCGEN05_COMMIT = re.compile(r"^tcgen05\.commit\b")
TCGEN05_ALLOC = re.compile(r"^tcgen05\.alloc\b")
TCGEN05_DEALLOC = re.compile(r"^tcgen05\.dealloc\b")
TCGEN05_RELINQ = re.compile(r"^tcgen05\.relinquish_alloc_permit\b")
TCGEN05_LD = re.compile(r"^tcgen05\.ld\b")
TCGEN05_ST = re.compile(r"^tcgen05\.st\b")
TCGEN05_WAIT_LD = re.compile(r"^tcgen05\.wait::ld\b")
TCGEN05_WAIT_ST = re.compile(r"^tcgen05\.wait::st\b")
TMA_STORE = re.compile(r"^cp\.async\.bulk\.tensor\.[^ ]*\.global\.[^ ]*shared::cta\b")
SMEM_WRITE = re.compile(r"^(?:st\.shared\b|st\.[a-z.:]*shared|stmatrix\b)")
MBAR_INIT = re.compile(r"^mbarrier\.init\b")
FENCE_MBAR_INIT = re.compile(r"^fence\.mbarrier_init\.release\.cluster\b")
CTA_GROUP_RE = re.compile(r"\bcta_group::(1|2)\b")


def functions(text):
    """(name, body lines) of every .entry / .func."""
    out, cur, name, depth = [], None, None, 0
    for ln in text.splitlines():
        if cur is None:
            m = re.search(r"\.(entry|func)\s+(?:\([^)]*\)\s*)?([$\w]+)", ln)
            if m:
                name, cur, depth = m.group(2), [], 0
            continue
        cur.append(ln)
        depth += ln.count("{") - ln.count("}")
        if depth <= 0 and "}" in ln and any("{" in x for x in cur):
            out.append((name, cur))
            cur = None
    return out


def instructions(body):
    """[(scope, kind, text)]: kind 'label' | 'ins'; predicates kept in text; comments stripped."""
    out, scopes, nxt = [], [0], 1
    for raw in body:
        ln = re.sub(r"//.*", "", raw).strip()
        while ln:
            if ln.startswith("{"):
                scopes.append(nxt)
                nxt += 1
                ln = ln[1:].strip()
                continue
            if ln.startswith("}"):
                if len(scopes) > 1:
                    scopes.pop()
                ln = ln[1:].strip()
                continue
            m = re.match(r"^([$\w]+):", ln)
            if m and not ln.startswith("."):
                out.append((scopes[-1], "label", m.group(1)))
                ln = ln[m.end():].strip()
                continue
            stmt, _, rest = ln.partition(";")
            stmt = stmt.strip()
            if stmt and not stmt.startswith("."):
                out.append((scopes[-1], "ins", stmt))
            ln = rest.strip()
            if "}" in stmt or "{" in stmt:
                break
    return out


def opcode(stmt):
    s = re.sub(r"^@!?%?\w+\s+", "", stmt)
    return s, s.split()[0] if s else ""


def operands(stmt):
    s, op = opcode(stmt)
    return [o.strip() for o in s[len(op):].split(",")]


class Lin:
    """root + const (dynamic terms dropped)."""
    def __init__(self, root=None, const=0):
        self.root, self.const = root, const


def build_defs(ins):
    defs = {}
    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        s, op = opcode(stmt)
        ops = operands(stmt)
        if not ops or not ops[0].startswith("%"):
            continue
        if op.startswith(("st.", "mbarrier", "cp.", "bar.", "fence", "bra", "ret", "exit", "@")):
            continue
        defs.setdefault(ops[0], []).append((op, ops[1:]))
    return defs


def evaluate(defs, cache, reg, depth=0, mad=False):
    """mad=True (data addresses of the cp.async and 1-D bulk forms): ``mad.lo a, b, c`` is a scaled index plus ``c``, so it keeps
    the root of ``c``; the barrier keys above keep mad as a dropped dynamic term."""
    if reg in cache:
        return cache[reg]
    if depth > 64:
        return Lin(reg, 0)
    cache[reg] = Lin(reg, 0)              # cycles (loop phis) fall back to an opaque root
    d = defs.get(reg)
    if not d:
        r = Lin(reg, 0)
    else:
        op, src = d[0]

        def val(x):
            x = x.strip()
            if re.fullmatch(r"-?\d+", x):
                return Lin(None, int(x))
            if re.fullmatch(r"0[xX][0-9a-fA-F]+", x):
                return Lin(None, int(x, 16))
            if x.startswith("%"):
                return evaluate(defs, cache, x, depth + 1, mad)
            return Lin(x, 0)                 # a symbol (__dynamic_shmem__0)
        base = op.split(".")[0]
        if base in ("add", "sub") and len(src) >= 2:
            a, b = val(src[0]), val(src[1])
            sign = -1 if base == "sub" else 1
            if a.root and b.root and mad:
                # data addresses: the base is the root that is a symbol (a shared array), the other an index term
                known = [x for x in (a, b) if not x.root.startswith("%")]
                r = Lin(known[0].root, a.const + sign * b.const) if known else Lin(a.root, a.const)
            elif a.root and b.root:
                r = Lin(a.root, a.const)         # two roots: keep the first (an index term)
            else:
                r = Lin(a.root or b.root, a.const + sign * b.const)
        elif base in ("mov", "cvt", "cvta", "shfl", "mapa") and src:
            r = val(src[0])
        elif base == "mad" and mad and len(src) >= 3:
            r = val(src[2])
        elif base == "xor" and mad and len(src) >= 2:
            # 128-byte SMEM swizzle (`and.b32 %m, ..., 112; xor.b32 %p, %m, %base`): preserves stage base & offset
            def _is_small_mask(x):
                dx = defs.get(x.strip())
                if dx and dx[0][0].split(".")[0] == "and" and len(dx[0][1]) >= 2:
                    m = dx[0][1][1].strip()
                    if re.fullmatch(r"\d+", m) and 0 <= int(m) < 128:
                        return True
                    if re.fullmatch(r"0[xX][0-9a-fA-F]+", m) and 0 <= int(m, 16) < 128:
                        return True
                return False
            if _is_small_mask(src[0]):
                r = val(src[1])
            elif _is_small_mask(src[1]):
                r = val(src[0])
            else:
                r = Lin(reg, 0)
        elif base in ("shl", "mul", "mad"):
            r = Lin(None, 0)                     # a scaled stage index: dynamic, dropped
        else:
            r = Lin(reg, 0)
    cache[reg] = r
    return r


def key_of(defs, cache, addr, mad=False):
    m = re.match(r"\[\s*([%$\w]+)\s*(?:\+\s*(-?\d+))?\s*\]", addr.strip())
    if not m:
        return None
    base, off = m.group(1), int(m.group(2) or 0)
    if base.startswith("%"):
        lin = evaluate(defs, cache, base, 0, mad)
        return (lin.root, lin.const + off)
    return (base, off)


def blocks_of(ins):
    """Basic blocks: list of [start, end) over ins, successors, label map."""
    starts = {0}
    labels = {}
    for i, (scope, kind, stmt) in enumerate(ins):
        if kind == "label":
            starts.add(i)
            labels[(scope, stmt)] = i
        else:
            s, op = opcode(stmt)
            if op.startswith(("bra", "ret", "exit")):
                starts.add(i + 1)
    starts = sorted(x for x in starts if x < len(ins))
    bid = {}
    blocks = []
    for k, st in enumerate(starts):
        en = starts[k + 1] if k + 1 < len(starts) else len(ins)
        blocks.append([st, en])
        for i in range(st, en):
            bid[i] = k

    def resolve(scope_chain_scope, name):
        for (sc, nm), idx in labels.items():
            if nm == name and sc == scope_chain_scope:
                return idx
        for (sc, nm), idx in labels.items():
            if nm == name:
                return idx
        return None
    succ = [set() for _ in blocks]
    for k, (st, en) in enumerate(blocks):
        last = en - 1
        scope, kind, stmt = ins[last]
        s, op = opcode(stmt) if kind == "ins" else ("", "")
        pred = kind == "ins" and stmt.startswith("@")
        if op.startswith("bra"):
            m = BRANCH.match(s)
            tgt = resolve(scope, m.group(2)) if m else None
            if tgt is not None:
                succ[k].add(bid[tgt])
            if pred and k + 1 < len(blocks):
                succ[k].add(k + 1)
        elif op.startswith(("ret", "exit")):
            if pred and k + 1 < len(blocks):
                succ[k].add(k + 1)
        elif k + 1 < len(blocks):
            succ[k].add(k + 1)
    preds = [set() for _ in blocks]
    for k, ss in enumerate(succ):
        for t in ss:
            preds[t].add(k)
    return blocks, bid, preds


def _succs(preds):
    succ = [set() for _ in preds]
    for k, ps in enumerate(preds):
        for p in ps:
            succ[p].add(k)
    return succ


def _forward(ins, blocks, preds, init, step, join):
    """Forward dataflow over the basic blocks.  step(state, i, report) -> state; report(i, missing) records a
    violation.  Returns (violations {(i, missing)}) after the fixed point (states only grow, so it ends)."""
    succ = _succs(preds)
    state_in = [None] * len(blocks)
    state_in[0] = init
    work = [0]
    while work:
        b = work.pop()
        st = state_in[b]
        for i in range(blocks[b][0], blocks[b][1]):
            st = step(st, i, None)
        for t in succ[b]:
            new = st if state_in[t] is None else join(state_in[t], st)
            if new != state_in[t]:
                state_in[t] = new
                work.append(t)
    found = set()
    for b, (s0, e0) in enumerate(blocks):
        st = state_in[b]
        if st is None:
            continue                      # unreachable
        for i in range(s0, e0):
            st = step(st, i, lambda i_, m: found.add((i_, m)))
    return found


def lint_forms(ins, defs, cache, blocks, preds, full, ringed):
    """Plain ``cp.async`` and the 1-D bulk copy (module docstring).  Returns {"cp_async": {...}, "bulk": {...}} with
    the fills seen and the violations, each {"line": the instruction, "missing": what is absent, "index": position}.

    Which tile a read touches: a data address is evaluated as (root, constant) with ``mad`` keeping its addend
    (``key_of(..., mad=True)``).  Two accesses may alias unless both roots are known and differ (a static and the
    dynamic shared array are distinct objects).  Plain cp.async fills are split into regions, one per distinct
    constant offset of a root, a region being one fill granule (the smallest gap between the constants) wide; a
    read touches a region when its constant lies in it, any read with an unknown root touches all.  The dynamic
    part of an address is assumed to stay inside its granule (not checked; the lint's documented limit)."""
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
        return None if k is None or k[0] is None or k[0].startswith("%") else k     # a register root: unknown

    @cached
    def bar_key(i):
        a = addr_of(i, last=True) if BULK_LOAD.match(op_of(i)) else addr_of(i)
        return key_of(defs, cache, a) if a else None

    def build_regions(fills):
        """Regions of the fills' destinations: one per distinct constant offset of a known root, one granule (the
        smallest gap between the constants of that root) wide; one wildcard region for a destination not resolved.
        Returns (regions [(root, lo, hi)], {fill index: region index})."""
        regs, of = [], {}
        keys = {i: dkey(i) for i in fills}
        by_root = {}
        for i, k in keys.items():
            if k is not None:
                by_root.setdefault(k[0], set()).add(k[1])
        for root, cs in sorted(by_root.items()):
            known = sorted(cs)
            gap = min((b2 - a2 for a2, b2 in zip(known, known[1:])), default=None)
            for c in known:
                regs.append((root, c, c + gap if gap else None))
        if any(k is None for k in keys.values()):
            regs.append((None, None, None))
        for i, k in keys.items():
            of[i] = regs.index((None, None, None)) if k is None else \
                next(n for n, r in enumerate(regs) if r[0] == k[0] and r[1] == k[1])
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
        return tuple(j(x, y) for x, y in zip(a, b))
    cp_bad = _forward(ins, blocks, preds, tuple(zero for _ in regions), cp_step, cp_join) if plain else set()

    # ---- 1-D bulk loads: state (in-flight (barrier, dst root), armed barriers, read since barrier, since fence)
    bulk = [i for i in range(len(ins)) if BULK_LOAD.match(op_of(i))]
    bregions, bfill = build_regions(bulk) if bulk else ([], {})
    # the debug watchdog: an abort-flag load just before a wait on K lets a thread past K once the run has
    # already failed; it discharges K only where the try_wait follows it (a control without it is refused)
    bid = {}
    for k, (b0, b1) in enumerate(blocks):
        for i in range(b0, b1):
            bid[i] = k
    watchdog = {}
    for i in range(len(ins)):
        if ins[i][1] == "ins" and re.match(r"^ld\.(relaxed|volatile)(\.gpu)?\.global", op_of(i)):
            nxt = blocks[min(bid[i] + 1, len(blocks) - 1)][1]      # the load's block and the fall-through block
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
            return (frozenset(x for x in fl if x[0] not in ks), armed - ks, bo, fo,
                    done | {x[0] for x in fl if x[0] in ks})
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
                        rep(i, "bar.sync between the reads of the stage and its refill (no mbarrier.try_wait on an "
                               "empty barrier either)")
                    if not fo:
                        rep(i, "fence.proxy.async between the reads of the stage and its refill (no mbarrier.try_wait "
                               "on an empty barrier either)")
            return (fl | {(k, bfill[i])}, armed, bo, fo, done)
        if TRYWAIT.match(op):
            k = bar_key(i)
            if any(x[0] == k for x in fl):          # a round completes: the epoch of the next refill starts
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

    def bk_join(a, b):                 # in flight, armed, rounds completed: may; ordered by barrier / fence: must
        return (a[0] | b[0], a[1] | b[1], a[2] and b[2], a[3] and b[3], a[4] | b[4])
    bk_bad = _forward(ins, blocks, preds, (frozenset(), frozenset(), False, False, frozenset()), bk_step, bk_join) \
        if bulk else set()

    # ---- the ring's consumer side: a fill of a ring stage that no wait on its full barrier ever follows.  (The
    # consumers sit in other warp roles: the paths of the producer and of the readers do not meet, so which read is
    # ordered by which wait is not visible to a pattern check; that a wait exists is.)
    waited = {bar_key(i) for i in range(len(ins)) if TRYWAIT.match(op_of(i))}
    for i in bulk:
        k = bar_key(i)
        if k in ringed and k not in waited:
            bk_bad.add((i, "mbarrier.try_wait on the full barrier (no consumer waits for this fill)"))

    def rows(bad):
        return [{"index": i, "line": ins[i][2], "missing": m} for i, m in sorted(bad)]
    return {"cp_async": {"fills": len(plain), "violations": rows(cp_bad)},
            "bulk": {"fills": len(bulk), "ring_refills": sum(1 for i in bulk if bar_key(i) in ringed),
                     "violations": rows(bk_bad)}}


# ----------------------------------------------------------------------------------------------------------- counts
INIT = re.compile(r"^mbarrier\.init\b")
EXPECT_ONLY = re.compile(r"^mbarrier\.expect_tx\b")
ARRIVE_ANY = re.compile(r"^mbarrier\.arrive(_drop)?\b")
COMPLETE_TX = re.compile(r"complete_tx")


def terms(defs, cache, x, depth=0):
    """A byte or arrival count as (atoms, constant): atoms {register: coefficient} after following add, sub, mov and cvt;
    any other definition (min, selp, a load, a parameter) is an atom of its own."""
    x = x.strip()
    if re.fullmatch(r"-?\d+", x):
        return {}, int(x)
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", x):
        return {}, int(x, 16)
    if not x.startswith("%") or depth > 64:
        return {x: 1}, 0
    if x in cache:
        return cache[x]
    cache[x] = ({x: 1}, 0)                       # a cycle (a loop's value) stays an atom
    d = defs.get(x)
    out = ({x: 1}, 0)
    if d and len(d) == 1:                        # a register defined more than once is an atom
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


def _dominators(blocks, preds):
    n = len(blocks)
    dom = [set(range(n)) for _ in range(n)]
    dom[0] = {0}
    changed = True
    while changed:
        changed = False
        for b in range(1, n):
            ps = [dom[q] for q in preds[b]]
            new = (set.intersection(*ps) if ps else set()) | {b}
            if new != dom[b]:
                dom[b], changed = new, True
    return dom


def _implies_tid0(defs, cache, p, value, depth=0):
    """Whether predicate register `p` equal to `value` implies threadIdx.x == 0 (setp.eq/ne against 0 of a value whose root
    is %tid.x, through or.pred, and.pred, not.pred and mov.pred).  A predicate with several definitions (the compiler's phi:
    a debug build that guards an arming by `(tid == 0) & (a wait completed)` reaches ptxas as a predicate set by mov.pred
    on each exit of the bounded wait) implies it only if every definition does; a definition by a
    constant that cannot give `value` implies it vacuously."""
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
        return s in ("0", "1", "-1") and (s != "0") != value          # a constant that never equals `value`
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
    """(predicate register, value under which the instruction runs) of a guarded instruction, else None."""
    m = re.match(r"^@(!?)(%\w+)\s", stmt)
    return (m.group(2), m.group(1) != "!") if m else None


def _single_thread_blocks(ins, defs, cache, blocks, preds):
    """The blocks only threadIdx.x == 0 reaches: dominated by the successor of a branch whose edge implies it (the successor
    entered from that branch alone). One-dimensional thread blocks are assumed."""
    succ = _succs(preds)
    entries = set()
    for k, (st, en) in enumerate(blocks):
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
    """Arrival and byte counts, per barrier key, phase by phase (the instructions on a key between two waits on it,
    in program order). Each check ends proven (equal), refused (provably different: the same terms and another constant, or a
    known number of arrivals that differs from the init count) or unproven (terms the evaluator cannot equate, a delivery of
    unknown size such as a tensor copy, an arrival by an unknown number of threads)."""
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
                        out["refused"].append((g["lines"][0], f"expect_tx byte count {ec - dc:+d} bytes against the copies "
                                                              f"completing on the barrier"))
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
                        out["refused"].append((init[k][1], f"mbarrier.init arrival count {ic} but {got} arrival(s) of one "
                                                           f"thread reach it in a phase"))
            elif g["arrive"]:
                out["arrivals"]["unproven"] += 1
    return out


def lint_function(name, body):
    ins = instructions(body)
    defs, cache = build_defs(ins), {}
    full, empty, ringed, pair = set(), set(), set(), {}
    for i, (_, kind, stmt) in enumerate(ins):
        if kind == "ins" and (TMA_LOAD.match(opcode(stmt)[0]) or BULK_LOAD.match(opcode(stmt)[0])):
            ops = operands(stmt)
            bar = next((o for o in reversed(ops) if o.startswith("[") and "{" not in o), None)
            k = key_of(defs, cache, bar) if bar else None
            if k:
                full.add(k)
    for i, (_, kind, stmt) in enumerate(ins):
        if kind == "ins" and EXPECT.match(opcode(stmt)[0]):
            bar = next((o for o in operands(stmt) if o.startswith("[")), None)
            if key_of(defs, cache, bar) in full:
                # the producer's acquire: the nearest wait before the arm, within 64 instructions, on a
                # barrier that is not a full barrier (an order barrier's wait may sit further up)
                for j in range(i - 1, max(0, i - 64) - 1, -1):
                    if ins[j][1] == "ins" and TRYWAIT.match(opcode(ins[j][2])[0]):
                        wb = next((o for o in operands(ins[j][2]) if o.startswith("[")), None)
                        wk = key_of(defs, cache, wb) if wb else None
                        if wk and wk not in full:
                            empty.add(wk)
                            ringed.add(key_of(defs, cache, bar))
                            pair[key_of(defs, cache, bar)] = wk
                            break
    releases = []
    for i, (_, kind, stmt) in enumerate(ins):
        if kind == "ins" and ARRIVE.match(opcode(stmt)[0]):
            bar = next((o for o in operands(stmt) if o.startswith("[")), None)
            if bar and key_of(defs, cache, bar) in empty:
                releases.append(i)
    blocks, bid, preds = blocks_of(ins)
    results = []
    for r in releases:
        bad, unsynced = [], False
        # walk backwards: (block, position to start scanning from), sync_seen since the release
        stack = [(bid[r], r - 1, False)]
        seen = set()
        while stack:
            b, pos, sync = stack.pop()
            st = blocks[b][0]
            ended = False
            for i in range(pos, st - 1, -1):
                sc, kind, stmt = ins[i]
                if kind != "ins":
                    continue
                op = opcode(stmt)[0]
                if FENCE.match(op):
                    unsynced |= not sync
                    ended = True
                    break
                if WARPSYNC.match(op):
                    sync = True
                if READ.match(op):
                    bad.append(i)
                    ended = True
                    break
            if ended:
                continue
            for p in preds[b]:
                if (p, sync) not in seen:
                    seen.add((p, sync))
                    stack.append((p, blocks[p][1] - 1, sync))
        results.append({"line": ins[r][2], "fenced": not bad, "warp_sync": not unsynced and not bad,
                        "missing": None if not bad else "fence.proxy.async between the last read of the stage and "
                                                         "this release",
                        "unfenced_reads": [ins[i][2] for i in bad[:3]]})
    forms = lint_forms(ins, defs, cache, blocks, preds, full, ringed)
    counts = lint_counts(ins, defs, cache, blocks, bid, preds)
    pdl = lint_pdl(ins, blocks, preds)
    tcgen05 = lint_tcgen05(ins, blocks, bid, preds, len(full))
    return {"function": name, "refill_barriers": len(full), "empty_barriers": len(empty),
            "releases": len(releases), "fenced": sum(x["fenced"] for x in results),
            "warp_synced": sum(x["warp_sync"] for x in results), "details": results, "counts": counts,
            "pdl": pdl, "tcgen05": tcgen05, **forms}


def lint_tcgen05(ins, blocks, bid, preds, refill_barriers):
    """Static safety rules for Blackwell datacenter ``tcgen05`` / TMEM kernels.

    Derived from PTX 8.8/9.0 ISA and verified SM100/SM103 reference PTX dumps:
      1. TMEM lifecycle balance: ``tcgen05.alloc`` paired with ``tcgen05.dealloc`` and
         ``tcgen05.relinquish_alloc_permit`` using a consistent ``cta_group::{1,2}`` width.
      2. Async MMA / CP stage release: any kernel with ``tcgen05.mma`` or ``tcgen05.cp`` must
         release stages via ``tcgen05.commit`` carrying ``mbarrier::arrive::one`` with matching
         ``cta_group`` width (and ``multicast::cluster`` when ``cta_group::2``).
      3. Epilogue TMA store proxy fence: every ``cp.async.bulk.tensor.*.global.shared::cta``
         store after ``st.shared``/``stmatrix``/``tcgen05.ld`` must be preceded on every path
         by ``fence.proxy.async``.
      4. Barrier initialization release fence: ``mbarrier.init`` in a ``tcgen05`` kernel must
         be accompanied by ``fence.mbarrier_init.release.cluster``.
      5. TMEM load wait: any kernel with ``tcgen05.ld`` must contain
         ``tcgen05.wait::ld`` (e.g. ``tcgen05.wait::ld.sync.aligned``), and on a backward CFG walk
         from every plain ``mbarrier.arrive`` (not ``.expect_tx`` / ``_drop``) inside the same
         entry function, any reachable ``tcgen05.ld`` must be separated from the arrive by
         ``tcgen05.wait::ld``. (Static CFG/text check: does not resolve which barrier address
         belongs to the accumulator vs another pipeline, so warp-role branches are separate.)
      6. TMEM store wait: any kernel with ``tcgen05.st`` must contain
         ``tcgen05.wait::st`` (e.g. ``tcgen05.wait::st.sync.aligned``), and on a backward CFG walk
         from every plain ``mbarrier.arrive`` inside the same entry function, any reachable
         ``tcgen05.st`` must be separated from the arrive by ``tcgen05.wait::st``.
    """
    counts = {
        "mma": 0, "cp": 0, "commit": 0, "alloc": 0, "dealloc": 0, "relinquish": 0,
        "ld": 0, "st": 0, "wait_ld": 0, "wait_st": 0, "tma_store": 0, "fence_proxy_async": 0,
        "mbar_init": 0, "fence_mbar_init": 0,
    }
    cta_groups: dict[str, set[str]] = {"alloc": set(), "dealloc": set(), "relinquish": set(),
                                       "mma": set(), "commit": set(), "cp": set()}
    commit_lines: list[tuple[int, str]] = []
    tma_stores: list[int] = []
    plain_arrives: list[int] = []

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        op = opcode(stmt)[0]
        if TCGEN05_MMA.match(op):
            counts["mma"] += 1
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["mma"].add(m.group(1))
        elif TCGEN05_CP.match(op):
            counts["cp"] += 1
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["cp"].add(m.group(1))
        elif TCGEN05_COMMIT.match(op):
            counts["commit"] += 1
            commit_lines.append((i, stmt))
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["commit"].add(m.group(1))
        elif TCGEN05_ALLOC.match(op):
            counts["alloc"] += 1
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["alloc"].add(m.group(1))
        elif TCGEN05_DEALLOC.match(op):
            counts["dealloc"] += 1
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["dealloc"].add(m.group(1))
        elif TCGEN05_RELINQ.match(op):
            counts["relinquish"] += 1
            m = CTA_GROUP_RE.search(op)
            if m:
                cta_groups["relinquish"].add(m.group(1))
        elif TCGEN05_LD.match(op):
            counts["ld"] += 1
        elif TCGEN05_ST.match(op):
            counts["st"] += 1
        elif TCGEN05_WAIT_LD.match(op):
            counts["wait_ld"] += 1
        elif TCGEN05_WAIT_ST.match(op):
            counts["wait_st"] += 1
        elif TMA_STORE.match(op):
            counts["tma_store"] += 1
            tma_stores.append(i)
        elif FENCE.match(op):
            counts["fence_proxy_async"] += 1
        elif MBAR_INIT.match(op):
            counts["mbar_init"] += 1
        elif FENCE_MBAR_INIT.match(op):
            counts["fence_mbar_init"] += 1
        elif ARRIVE.match(op):
            plain_arrives.append(i)

    active = any(counts[k] > 0 for k in ("mma", "cp", "commit", "alloc", "dealloc", "relinquish", "ld", "st"))
    if not active:
        return {"active": False, "counts": counts, "violations": []}

    violations: list[dict] = []

    # Rule 1: TMEM alloc / dealloc / relinquish balance + consistent cta_group
    if counts["mma"] > 0 or counts["alloc"] > 0 or counts["dealloc"] > 0:
        if counts["alloc"] == 0:
            violations.append({"line": None, "missing": "tcgen05.alloc missing in tcgen05 kernel"})
        if counts["dealloc"] == 0:
            violations.append({"line": None, "missing": "tcgen05.dealloc missing for tcgen05.alloc"})
        if counts["relinquish"] == 0:
            violations.append({"line": None, "missing": "tcgen05.relinquish_alloc_permit missing for tcgen05.alloc"})
    core_groups = cta_groups["alloc"] | cta_groups["dealloc"] | cta_groups["relinquish"] | cta_groups["mma"] | cta_groups["commit"]
    if len(core_groups) > 1:
        violations.append({
            "line": None,
            "missing": f"mismatched tcgen05 cta_group widths across lifecycle/mma/commit: {sorted(core_groups)}",
        })

    # Rule 2: Async MMA / CP stage release via tcgen05.commit
    if counts["mma"] > 0 or counts["cp"] > 0:
        if counts["commit"] == 0:
            violations.append({"line": None, "missing": "tcgen05.commit missing for tcgen05.mma/cp stage release"})
        for _, stmt in commit_lines:
            op = opcode(stmt)[0]
            if "mbarrier::arrive::one" not in op:
                violations.append({"line": stmt, "missing": "mbarrier::arrive::one qualifier on tcgen05.commit"})
            if "2" in cta_groups["mma"] and "multicast::cluster" not in op:
                violations.append({"line": stmt, "missing": "multicast::cluster on cta_group::2 tcgen05.commit"})

    # Rule 3: Epilogue TMA store proxy fence (backwards CFG walk from every TMA_STORE)
    for ts in tma_stores:
        bad = []
        stack = [(bid[ts], ts - 1)]
        seen = set()
        while stack:
            b, pos = stack.pop()
            st = blocks[b][0]
            ended = False
            for i in range(pos, st - 1, -1):
                _, kind, stmt = ins[i]
                if kind != "ins":
                    continue
                op = opcode(stmt)[0]
                if FENCE.match(op):
                    ended = True
                    break
                if SMEM_WRITE.match(op) or TCGEN05_LD.match(op):
                    bad.append(ins[i][2])
                    ended = True
                    break
            if ended:
                continue
            for p in preds[b]:
                if p not in seen:
                    seen.add(p)
                    stack.append((p, blocks[p][1] - 1))
        if bad:
            violations.append({
                "line": ins[ts][2],
                "missing": "fence.proxy.async.shared::cta between epilogue smem write/tcgen05.ld and TMA store",
            })

    # Rule 4: mbarrier.init release fence
    if counts["mbar_init"] > 0 and counts["fence_mbar_init"] == 0:
        violations.append({"line": None, "missing": "fence.mbarrier_init.release.cluster missing after mbarrier.init in tcgen05 kernel"})

    # Rule 5: TMEM load wait (tcgen05.wait::ld) before accumulator mbarrier.arrive release
    if counts["ld"] > 0:
        if counts["wait_ld"] == 0:
            violations.append({"line": None, "missing": "tcgen05.wait::ld missing for tcgen05.ld before accumulator release"})
        else:
            for ar in plain_arrives:
                bad_ld = []
                stack = [(bid[ar], ar - 1)]
                seen = set()
                while stack:
                    b, pos = stack.pop()
                    st = blocks[b][0]
                    ended = False
                    for i in range(pos, st - 1, -1):
                        _, kind, stmt = ins[i]
                        if kind != "ins":
                            continue
                        op = opcode(stmt)[0]
                        if TCGEN05_WAIT_LD.match(op):
                            ended = True
                            break
                        if TCGEN05_LD.match(op):
                            bad_ld.append(stmt)
                            ended = True
                            break
                    if ended:
                        continue
                    for p in preds[b]:
                        if p not in seen:
                            seen.add(p)
                            stack.append((p, blocks[p][1] - 1))
                if bad_ld:
                    violations.append({
                        "line": ins[ar][2],
                        "missing": "tcgen05.wait::ld between tcgen05.ld and mbarrier.arrive release",
                    })

    # Rule 6: TMEM store wait (tcgen05.wait::st) before threads->MMA mbarrier.arrive commit
    if counts["st"] > 0:
        if counts["wait_st"] == 0:
            violations.append({"line": None, "missing": "tcgen05.wait::st missing for tcgen05.st before producer commit"})
        else:
            for ar in plain_arrives:
                bad_st = []
                stack = [(bid[ar], ar - 1)]
                seen = set()
                while stack:
                    b, pos = stack.pop()
                    st = blocks[b][0]
                    ended = False
                    for i in range(pos, st - 1, -1):
                        _, kind, stmt = ins[i]
                        if kind != "ins":
                            continue
                        op = opcode(stmt)[0]
                        if TCGEN05_WAIT_ST.match(op):
                            ended = True
                            break
                        if TCGEN05_ST.match(op):
                            bad_st.append(stmt)
                            ended = True
                            break
                    if ended:
                        continue
                    for p in preds[b]:
                        if p not in seen:
                            seen.add(p)
                            stack.append((p, blocks[p][1] - 1))
                if bad_st:
                    violations.append({
                        "line": ins[ar][2],
                        "missing": "tcgen05.wait::st between tcgen05.st and mbarrier.arrive commit",
                    })

    return {
        "active": True,
        "counts": counts,
        "cta_groups": sorted(core_groups),
        "commits": counts["commit"],
        "violations": violations,
    }


def lint_pdl(ins, blocks, preds):
    """Static PDL entry-wait check: in any kernel that emits Blackwell PDL
    instructions (``griddepcontrol.launch_dependents`` or ``griddepcontrol.wait``), an
    unpredicated ``griddepcontrol.wait`` must execute on every path from entry before the
    first global memory read (``ld.*.global`` or ``cp.async.*.global``)."""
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

    succs = {b: [] for b in range(len(blocks))}
    for b, ps in enumerate(preds):
        for p in ps:
            succs[p].append(b)
    reachable = {0}
    q = [0]
    while q:
        cur = q.pop()
        for nxt in succs[cur]:
            if nxt not in reachable:
                reachable.add(nxt)
                q.append(nxt)

    def _block_has_unpred_wait(b):
        st, en = blocks[b]
        for i in range(st, en):
            _, kind, stmt = ins[i]
            if kind == "ins" and not stmt.lstrip().startswith("@") and PDL_WAIT.match(opcode(stmt)[0]):
                return True
        return False

    has_wait = {b: _block_has_unpred_wait(b) for b in reachable}
    entry_w = {b: (False if b == 0 else True) for b in reachable}
    exit_w = {b: (entry_w[b] or has_wait[b]) for b in reachable}
    changed = True
    while changed:
        changed = False
        for b in sorted(reachable):
            if b == 0:
                nw = False
            else:
                rpreds = [p for p in preds[b] if p in reachable]
                nw = all(exit_w[p] for p in rpreds) if rpreds else False
            nx = nw or has_wait[b]
            if nw != entry_w[b] or nx != exit_w[b]:
                entry_w[b] = nw
                exit_w[b] = nx
                changed = True

    violations = []
    for b in sorted(reachable):
        w = entry_w[b]
        st, en = blocks[b]
        for i in range(st, en):
            _, kind, stmt = ins[i]
            if kind != "ins":
                continue
            op = opcode(stmt)[0]
            if not stmt.lstrip().startswith("@") and PDL_WAIT.match(op):
                w = True
            elif not w and GLOBAL_READ.match(op):
                violations.append({
                    "line": stmt,
                    "missing": "griddepcontrol.wait before first global memory read in PDL kernel",
                })
                break
    return {
        "active": True,
        "waits": waits,
        "launches": launches,
        "entry_wait_ok": (waits >= 1 and not violations),
        "violations": violations,
    }


def lint_text(text):
    return [lint_function(n, b) for n, b in functions(text)]


_ASYNC = re.compile(r"\b(cp\.async|cp\.reduce\.async|st\.async|red\.async|fence\.proxy\.async|tcgen05\.(?:mma|cp|commit|alloc|dealloc|ld|st))\b"
                    r"|expect_tx|complete_tx")


def async_free(text):
    """True when the PTX holds no asynchronous traffic into shared memory -- no ``cp.async`` of any kind (TMA's
    ``cp.async.bulk.tensor`` included), ``cp.reduce.async``, ``st.async`` / ``red.async``, mbarrier transaction count
    (``expect_tx`` / ``complete_tx``) or ``fence.proxy.async``: nothing whose release the lint checks.  ``bar.sync``
    and plain barriers do not count: a row kernel reducing across warps through shared memory needs them, and that is
    not the hazard."""
    return _ASYNC.search(text) is None


def lint_accepts(lint, control, releases, family, free_of_async):
    """The shipping rule of the fence lint.  A GEMM kernel: the lint passes it and fails its unfenced
    control.  A kernel without a product with no asynchronous shared-memory traffic:
    no stage to release -- the lint is vacuous with no release and no control can be built.  A kernel without a
    product that has any such traffic gets the GEMM's rule: the full lint and its control."""
    if family != "gemm" and free_of_async:
        return lint == "vacuous" and control == "not built" and releases == 0
    return lint == "pass" and control == "fail"


def reasons(reports, *, require_pdl_entry_wait=False):
    """Why a kernel is refused: [(function, instruction or None, what is missing)], empty when it is not."""
    out = []
    for r in reports:
        for f in ("cp_async", "bulk"):
            out += [(r["function"], v["line"], v["missing"]) for v in r[f]["violations"]]
        if require_pdl_entry_wait:
            pdl = r.get("pdl", {})
            if pdl.get("violations"):
                out += [(r["function"], v["line"], v["missing"]) for v in pdl["violations"]]
            elif pdl.get("waits", 0) == 0:
                out.append((r["function"], None, "griddepcontrol.wait missing in entry-wait PDL kernel"))
        out += [(r["function"], d["line"], d["missing"]) for d in r["details"] if d["missing"]]
        out += [(r["function"], line, why) for line, why in r.get("counts", {}).get("refused", [])]
        tc5 = r.get("tcgen05", {})
        if tc5.get("active"):
            out += [(r["function"], v["line"], v["missing"]) for v in tc5.get("violations", [])]
        tc5_commits = tc5.get("commits", 0) if tc5.get("active") else 0
        if r["refill_barriers"] and not r["releases"] and not tc5_commits and (not r["bulk"]["fills"] or r["bulk"]["ring_refills"]):
            out.append((r["function"], None, "no release recognised for the refilled stage: the producer's "
                        "mbarrier.try_wait on the empty barrier or the consumers' mbarrier.arrive is missing"))
    return out


def verdict(reports, *, require_pdl_entry_wait=False):
    """'pass' (every refilled stage released after a fence, every plain cp.async tile and 1-D bulk fill ordered),
    'fail', or 'vacuous' (no refilled stage, no staged copy).

    When ``require_pdl_entry_wait=True`` (for ``pdl=True`` kernels whose contract requires waiting on predecessor
    writes before any global memory read), refuses any function lacking an unpredicated ``griddepcontrol.wait``
    before its first global read (``ld.*.global`` / ``cp.async.*.global``)."""
    if any(r.get("counts", {}).get("refused") for r in reports):
        return "fail"                      # a count provably wrong
    if any(r.get("tcgen05", {}).get("violations") for r in reports):
        return "fail"                      # tcgen05 TMEM/commit/fence rule violated
    if require_pdl_entry_wait:
        if any(not r.get("pdl", {}).get("entry_wait_ok", False) for r in reports):
            return "fail"                  # PDL entry-wait contract violated
    rel = sum(r["releases"] for r in reports)
    tc5_active = any(r.get("tcgen05", {}).get("active") for r in reports)
    tc5_commits = sum(r.get("tcgen05", {}).get("commits", 0) for r in reports if r.get("tcgen05", {}).get("active"))
    refill = sum(r["refill_barriers"] for r in reports)
    cps = sum(r["cp_async"]["fills"] for r in reports)
    bulk = sum(r["bulk"]["fills"] for r in reports)
    if refill == 0 and cps == 0 and bulk == 0 and not tc5_active:
        return "vacuous"
    if any(r["cp_async"]["violations"] or r["bulk"]["violations"] for r in reports):
        return "fail"
    ring = sum(r["bulk"]["ring_refills"] for r in reports)
    if refill and rel == 0 and tc5_commits == 0 and (not bulk or ring):
        return "fail"                      # refilled stages but no release recognised: cannot certify
    return "pass" if all(r["fenced"] == r["releases"] for r in reports) else "fail"
