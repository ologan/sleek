# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CFG construction, def-use address evaluation, and dataflow helpers. Standard library only."""
from __future__ import annotations

import re

from ._parse import BRANCH, opcode, operands

_DEC_RE = re.compile(r"-?\d+")
_HEX_RE = re.compile(r"0[xX][0-9a-fA-F]+")
_ADDR_RE = re.compile(r"\[\s*([%$\w]+)\s*(?:\+\s*(-?\d+))?\s*\]")


class Lin:
    """Linear address/value approximation: ``root + const`` (dynamic terms dropped)."""

    def __init__(self, root=None, const=0):
        self.root, self.const = root, const


def build_defs(ins):
    """Map destination virtual registers to their defining ``(opcode, src_operands)`` pairs."""
    defs = {}
    for _, kind, stmt in ins:
        if kind != "ins":
            continue
        _s, op = opcode(stmt)
        ops = operands(stmt)
        if not ops or not ops[0].startswith("%"):
            continue
        if op.startswith(("st.", "mbarrier", "cp.", "bar.", "fence", "bra", "ret", "exit", "@")):
            continue
        defs.setdefault(ops[0], []).append((op, ops[1:]))
    return defs


def evaluate(defs, cache, reg, depth=0, mad=False):
    """Evaluate a register to ``Lin(root, const)``.

    With ``mad=True`` (data addresses for ``cp.async`` and 1-D bulk forms): ``mad.lo a, b, c``
    is a scaled index plus ``c``, so it keeps the root of ``c``; barrier keys keep ``mad`` as
    a dropped dynamic term.
    """
    if reg in cache:
        return cache[reg]
    if depth > 64:
        return Lin(reg, 0)
    cache[reg] = Lin(reg, 0)  # cycles (loop phis) fall back to an opaque root
    d = defs.get(reg)
    if not d:
        r = Lin(reg, 0)
    else:
        op, src = d[0]

        def val(x):
            x = x.strip()
            if _DEC_RE.fullmatch(x):
                return Lin(None, int(x))
            if _HEX_RE.fullmatch(x):
                return Lin(None, int(x, 16))
            if x.startswith("%"):
                return evaluate(defs, cache, x, depth + 1, mad)
            return Lin(x, 0)  # a symbol (__dynamic_shmem__0)

        base = op.split(".")[0]
        if base in ("add", "sub") and len(src) >= 2:
            a, b = val(src[0]), val(src[1])
            sign = -1 if base == "sub" else 1
            if a.root and b.root and mad:
                # data addresses: the base is the root that is a symbol (a shared array), the other an index term
                known = [x for x in (a, b) if not x.root.startswith("%")]
                r = Lin(known[0].root, a.const + sign * b.const) if known else Lin(a.root, a.const)
            elif a.root and b.root:
                r = Lin(a.root, a.const)  # two roots: keep the first (an index term)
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
                    if m.isdigit() and 0 <= int(m) < 128:
                        return True
                    if _HEX_RE.fullmatch(m) and 0 <= int(m, 16) < 128:
                        return True
                return False

            if _is_small_mask(src[0]):
                r = val(src[1])
            elif _is_small_mask(src[1]):
                r = val(src[0])
            else:
                r = Lin(reg, 0)
        elif base in ("shl", "mul", "mad"):
            r = Lin(None, 0)  # a scaled stage index: dynamic, dropped
        else:
            r = Lin(reg, 0)
    cache[reg] = r
    return r


def key_of(defs, cache, addr, mad=False):
    """Resolve an address operand ``[base+off]`` to ``(root, offset)`` or ``None``."""
    m = _ADDR_RE.match(addr.strip())
    if not m:
        return None
    base, off = m.group(1), int(m.group(2) or 0)
    if base.startswith("%"):
        lin = evaluate(defs, cache, base, 0, mad)
        return (lin.root, lin.const + off)
    return (base, off)


def _preds(succ):
    """Invert a successor adjacency list into predecessor sets."""
    preds = [set() for _ in succ]
    for k, ss in enumerate(succ):
        for t in ss:
            preds[t].add(k)
    return preds


def _succs(preds):
    """Invert a predecessor adjacency list into successor sets."""
    succ = [set() for _ in preds]
    for k, ps in enumerate(preds):
        for p in ps:
            succ[p].add(k)
    return succ


def blocks_of(ins):
    """Build basic blocks: returns ``(blocks [[start, end], ...], bid {ins_idx: block_id}, preds)``."""
    starts = {0}
    labels = {}
    for i, (scope, kind, stmt) in enumerate(ins):
        if kind == "label":
            starts.add(i)
            labels[(scope, stmt)] = i
        else:
            _s, op = opcode(stmt)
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
        for (_sc, nm), idx in labels.items():
            if nm == name:
                return idx
        return None

    succ = [set() for _ in blocks]
    for k, (_st, en) in enumerate(blocks):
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
    return blocks, bid, _preds(succ)


def _dominators(blocks, preds):
    """Compute the dominator set for every basic block (entry = block 0)."""
    n = len(blocks)
    if n == 0:
        return []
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


def _forward(ins, blocks, preds, init, step, join):
    """Forward dataflow over the basic blocks.

    ``step(state, i, report) -> state``; ``report(i, missing)`` records a violation.
    Returns ``{(i, missing)}`` after the fixed point. Unreachable blocks are skipped.
    """
    if not blocks:
        return set()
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
            continue  # unreachable
        for i in range(s0, e0):
            st = step(st, i, lambda i_, m: found.add((i_, m)))
    return found


def _backward_reaches(
    ins,
    blocks,
    bid,
    preds,
    start_idx: int,
    *,
    barrier,
    target,
    mid=None,
    unpredicated_barrier: bool = False,
) -> tuple[list[int], bool]:
    """Walk backwards over the CFG from ``start_idx - 1`` until ``barrier(op)`` or ``target(op)``.

    When ``unpredicated_barrier=True``, predicate-guarded statements (``@%p ...`` / ``@!%p ...``)
    do not satisfy ``barrier``.

    Returns ``(hits, mid_missing)``:
      * ``hits``: instruction indices where ``target(op)`` was reached without an intervening
        ``barrier(op)``.
      * ``mid_missing``: ``True`` if ``mid`` was given and some ``barrier(op)`` was reached
        along a path from ``start_idx`` that did not pass through ``mid(op)`` first.
    """
    hits: list[int] = []
    mid_missing = False
    stack = [(bid[start_idx], start_idx - 1, False)]
    seen: set[tuple[int, bool]] = set()
    while stack:
        b, pos, saw_mid = stack.pop()
        st = blocks[b][0]
        ended = False
        for i in range(pos, st - 1, -1):
            _, kind, stmt = ins[i]
            if kind != "ins":
                continue
            op = opcode(stmt)[0]
            if (not unpredicated_barrier or not stmt.lstrip().startswith("@")) and barrier(op):
                if mid is not None and not saw_mid:
                    mid_missing = True
                ended = True
                break
            if mid is not None and mid(op):
                saw_mid = True
            if target(op):
                hits.append(i)
                ended = True
                break
        if ended:
            continue
        for p in preds[b]:
            key = (p, saw_mid)
            if key not in seen:
                seen.add(key)
                stack.append((p, blocks[p][1] - 1, saw_mid))
    return hits, mid_missing
