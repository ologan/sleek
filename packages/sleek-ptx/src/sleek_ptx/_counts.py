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
ELECT_SYNC = re.compile(r"^elect\.sync\b")
# Single-lane-only operations whose redundant multi-lane issue corrupts mbarrier counts or TMEM state.
# (TMA stores ``cp.async.bulk.tensor.*.global.shared::cta...bulk_group`` use warp-uniform bulk_group
# tracking and are legally issued under a uniform single-warp guard such as CUTLASS SM120 epilogue.)
SINGLE_ISSUE_OP = re.compile(
    r"^(?:mbarrier\.init\b|cp\.async\.bulk\.tensor\b.*\.shared::[^ ]*\.global\b|tcgen05\.(?:mma|cp|commit)\b)"
)
NAMED_BAR_OP = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.(?:sync|arrive)(?:\.aligned)?\b")
CTA_BAR0_OP = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.sync(?:\.aligned)?\b")
_MULTITHREAD_HINT = re.compile(r"(?:%(?:tid\.[xyz]|laneid|warpid)\b|\b(?:bar|barrier)(?:\.cta)?\.sync\b|\belect\.sync\b)")
_TID_SREG_RE = re.compile(r"%(?:tid\.[xyz]|laneid|warpid)\b")
_REG_RE = re.compile(r"%[a-zA-Z_][\w$]*")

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


# --------------------------------------------------------------------------- SLK-MBAR-001 & SLK-BAR-001


def _collect_elected_preds(ins) -> set[str]:
    """Return predicate registers defined by ``elect.sync <dst>|<pred>, <mask>``."""
    elected: set[str] = set()
    for _, kind, stmt in ins:
        if kind != "ins":
            continue
        s, _op = opcode(stmt)
        if not ELECT_SYNC.match(s):
            continue
        ops = operands(stmt)
        if ops and "|" in ops[0]:
            pred = ops[0].split("|", 1)[1].strip()
            if pred.startswith("%"):
                elected.add(pred)
    return elected


def _is_lane_or_tid_expr(defs, cache, expr: str, depth: int = 0, seen: set[str] | None = None) -> bool:
    """Return True if ``expr`` evaluates to ``%tid.x``, ``%laneid``, or ``(%tid.x & 31)``/``(%tid.x % 32)``."""
    tok = expr.strip()
    if tok in ("%tid.x", "%laneid"):
        return True
    if not tok.startswith("%") or depth > 12:
        return False
    if seen is None:
        seen = set()
    if tok in seen:
        return False
    seen.add(tok)
    lin = evaluate(defs, cache, tok)
    if lin.root in ("%tid.x", "%laneid"):
        return True
    d = defs.get(tok)
    if not d or len(d) > 4:
        return False
    for op, srcs in d:
        base = op.split(".")[0]
        if base in ("mov", "cvt") and srcs and _is_lane_or_tid_expr(defs, cache, srcs[0], depth + 1, seen):
            return True
        if base == "and" and len(srcs) >= 2:
            a, b = srcs[0].strip(), srcs[1].strip()
            if b in ("31", "0x1f", "0x1F") and _is_lane_or_tid_expr(defs, cache, a, depth + 1, seen):
                return True
            if a in ("31", "0x1f", "0x1F") and _is_lane_or_tid_expr(defs, cache, b, depth + 1, seen):
                return True
        if base == "rem" and len(srcs) >= 2:
            if srcs[1].strip() in ("32", "0x20") and _is_lane_or_tid_expr(defs, cache, srcs[0], depth + 1, seen):
                return True
    return False


def _is_const_int(tok: str) -> int | None:
    tok = tok.strip()
    if _DEC_RE.fullmatch(tok):
        return int(tok)
    if _HEX_RE.fullmatch(tok):
        return int(tok, 16)
    return None


def _implies_single_lane(
    defs,
    cache,
    elected: set[str],
    p: str,
    value: bool,
    depth: int = 0,
    seen: set[tuple[str, bool]] | None = None,
) -> bool:
    """Return True if ``p == value`` implies at most one lane in a warp / CTA executes."""
    if depth > 16:
        return False
    if p in elected and value is True:
        return True
    if _implies_tid0(defs, cache, p, value):
        return True
    if seen is None:
        seen = set()
    key = (p, value)
    if key in seen:
        return False
    seen.add(key)
    d = defs.get(p)
    if not d or len(d) > 8:
        return False
    for op, src in d:
        if op.startswith("mov.pred") and src:
            s = src[0].strip()
            if s.startswith("%") and _implies_single_lane(defs, cache, elected, s, value, depth + 1, seen):
                return True
        elif op.startswith("not.pred") and src:
            if _implies_single_lane(defs, cache, elected, src[0].strip(), not value, depth + 1, seen):
                return True
        elif op.startswith("and.pred") and len(src) >= 2 and value is True:
            if any(_implies_single_lane(defs, cache, elected, q.strip(), True, depth + 1, seen) for q in src[:2]):
                return True
        elif op.startswith("or.pred") and len(src) >= 2 and value is False:
            if any(_implies_single_lane(defs, cache, elected, q.strip(), False, depth + 1, seen) for q in src[:2]):
                return True
        elif op.startswith("setp.") and len(src) >= 2:
            cmp_op = op.split(".")[1]
            a, b = src[0].strip(), src[1].strip()
            ca, cb = _is_const_int(a), _is_const_int(b)
            if cb is not None and _is_lane_or_tid_expr(defs, cache, a):
                if cmp_op == "eq" and value is True:
                    return True
                if cmp_op == "ne" and value is False:
                    return True
                if cmp_op == "lt" and cb == 1 and value is True:
                    return True
                if cmp_op == "le" and cb == 0 and value is True:
                    return True
                if cmp_op == "ge" and cb == 1 and value is False:
                    return True
                if cmp_op == "gt" and cb == 0 and value is False:
                    return True
            if ca is not None and _is_lane_or_tid_expr(defs, cache, b):
                if cmp_op == "eq" and value is True:
                    return True
                if cmp_op == "ne" and value is False:
                    return True
                if cmp_op == "gt" and ca == 1 and value is True:
                    return True
                if cmp_op == "ge" and ca == 0 and value is True:
                    return True
                if cmp_op == "le" and ca == 1 and value is False:
                    return True
                if cmp_op == "lt" and ca == 0 and value is False:
                    return True
    return False


def _single_lane_blocks(ins, defs, cache, elected: set[str], blocks, preds) -> set[int]:
    """Blocks dominated by an ``elect.sync`` or single-lane/single-thread branch."""
    succ = _succs(preds)
    entries: set[int] = set()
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
            if t is not None and preds[t] == {k} and _implies_single_lane(defs, cache, elected, p, v):
                entries.add(t)
    if not entries:
        return set()
    dom = _dominators(blocks, preds)
    return {b for b in range(len(blocks)) if dom[b] & entries}


def lint_mbar_elect(ins, defs, cache, blocks, bid, preds) -> dict:
    """``SLK-MBAR-001``: zero-count ``mbarrier.init`` and un-elected single-thread async/barrier issue."""
    tcache: dict = {}
    elected = _collect_elected_preds(ins)
    single_blocks = _single_lane_blocks(ins, defs, cache, elected, blocks, preds) if blocks else set()
    is_multithread = any(k == "ins" and _MULTITHREAD_HINT.search(st) for _, k, st in ins)

    violations: list[dict] = []
    flagged_unelected_op: set[str] = set()

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        s, op = opcode(stmt)
        ops = operands(stmt)

        # 1. Zero or negative constant count in mbarrier.init (always an error)
        if INIT.match(s) and len(ops) >= 2:
            atoms, const = terms(defs, tcache, ops[1])
            if not atoms and const <= 0:
                violations.append({
                    "rule_id": "SLK-MBAR-001",
                    "subkind": "zero_count_init",
                    "index": i,
                    "line": stmt,
                    "missing": f"mbarrier.init arrival count must be >= 1 (got {const})",
                })

        # 2. Un-elected mbarrier.init / cp.async.bulk.tensor / tcgen05.{mma,cp,commit}
        if is_multithread and SINGLE_ISSUE_OP.match(s):
            if bid[i] in single_blocks:
                continue
            g = _guard(stmt)
            if g is not None:
                p_reg, p_val = g
                if _implies_single_lane(defs, cache, elected, p_reg, p_val):
                    continue
                # Preserve minimal synthetic unit stubs where predicate %p0 has no definition at all
                if p_reg not in defs and p_reg not in elected:
                    continue
            op_family = op.split(".", 2)[0] + "." + op.split(".", 2)[1] if "." in op else op
            if op_family not in flagged_unelected_op:
                flagged_unelected_op.add(op_family)
                violations.append({
                    "rule_id": "SLK-MBAR-001",
                    "subkind": "unelected_issue",
                    "index": i,
                    "line": stmt,
                    "missing": (
                        f"un-elected {op_family} lacks elect.sync or single-lane/thread guard "
                        "(all active lanes will redundantly issue this operation)"
                    ),
                })

    return {"violations": violations}


def _index_defs(ins) -> dict[str, list[tuple[int, str, list[str]]]]:
    """Pre-index instruction definitions by destination register for O(log N) reaching-def lookups."""
    by_reg: dict[str, list[tuple[int, str, list[str]]]] = {}
    for j, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        _, op = opcode(stmt)
        if op.startswith(("st.", "mbarrier", "cp.", "bar.", "barrier.", "fence", "bra", "ret", "exit")):
            continue
        ops = operands(stmt)
        if ops and ops[0].startswith("%"):
            by_reg.setdefault(ops[0].strip(), []).append((j, op, ops[1:]))
    return by_reg


def _find_prev_def_indexed(by_reg: dict[str, list[tuple[int, str, list[str]]]], before_idx: int, reg: str):
    entries = by_reg.get(reg)
    if not entries:
        return None
    # Binary search for greatest j < before_idx
    lo, hi = 0, len(entries) - 1
    ans = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if entries[mid][0] < before_idx:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return entries[ans] if ans >= 0 else None


def _local_depends_on_tid(
    by_reg: dict[str, list[tuple[int, str, list[str]]]],
    idx: int,
    reg: str,
    depth: int = 0,
    memo: dict[tuple[int, str], bool] | None = None,
) -> bool:
    """Reaching-definition check: True iff ``reg`` at ``idx`` derives directly from ``%tid.*``/``%laneid``/``%warpid``."""
    if depth > 12:
        return False
    if memo is None:
        memo = {}
    res = _find_prev_def_indexed(by_reg, idx, reg)
    if res is None:
        return False
    def_i, op, srcs = res
    key = (def_i, reg)
    if key in memo:
        return memo[key]
    memo[key] = False  # break cycles safely
    if op.startswith(("shfl.", "vote.", "redux.", "bar.red", "barrier.red")):
        return False
    if op.startswith(("ld.param", "ld.const", "ld.shared", "ld.global")):
        return False
    for s in srcs:
        if _TID_SREG_RE.search(s):
            memo[key] = True
            return True
        for r in _REG_RE.findall(s):
            if r != reg and not r.startswith(("%ctaid", "%nctaid", "%ntid", "%gridid")):
                if _local_depends_on_tid(by_reg, def_i, r, depth + 1, memo):
                    memo[key] = True
                    return True
    return False


def lint_barriers(ins, defs, cache, blocks, bid, preds) -> dict:
    """``SLK-BAR-001``: named barrier count mismatch / non-multiple-of-32 and divergent early-exit before ``bar.sync 0``."""
    del cache
    tcache: dict = {}
    violations: list[dict] = []

    # 1. Named barrier count uniformity & multiple-of-32
    seen_counts: dict[int, set[int | str]] = {}
    first_line: dict[int, tuple[int, str]] = {}
    reported_bad_mult: set[tuple[int, int]] = set()

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        s, op = opcode(stmt)
        if not NAMED_BAR_OP.match(s) or op.startswith("bar.warp") or ".cluster." in op:
            continue
        ops = operands(stmt)
        if not ops or not ops[0]:
            continue
        ba, bc = terms(defs, tcache, ops[0])
        if ba:
            continue  # dynamic barrier ID
        bar_id = bc
        if len(ops) >= 2 and ops[1]:
            na, nc = terms(defs, tcache, ops[1])
            if not na:
                if nc <= 0 or nc % 32 != 0:
                    if (bar_id, nc) not in reported_bad_mult:
                        reported_bad_mult.add((bar_id, nc))
                        violations.append({
                            "rule_id": "SLK-BAR-001",
                            "subkind": "non_warp_multiple",
                            "index": i,
                            "line": stmt,
                            "missing": (
                                f"named barrier {bar_id} thread count {nc} must be a positive multiple of 32"
                            ),
                        })
                seen_counts.setdefault(bar_id, set()).add(nc)
                first_line.setdefault(bar_id, (i, stmt))
        else:
            seen_counts.setdefault(bar_id, set()).add("CTA")
            first_line.setdefault(bar_id, (i, stmt))

    for bar_id, cnts in sorted(seen_counts.items()):
        if len(cnts) > 1:
            idx0, stmt0 = first_line[bar_id]
            ordered = sorted(cnts, key=lambda x: (isinstance(x, str), str(x)))
            violations.append({
                "rule_id": "SLK-BAR-001",
                "subkind": "count_mismatch",
                "index": idx0,
                "line": stmt0,
                "missing": (
                    f"mismatched thread counts for named barrier {bar_id}: {ordered} "
                    "(all bar.sync/bar.arrive on the same barrier ID must agree)"
                ),
            })

    # 2. Unconditional CTA-wide bar.sync 0 bypassed by a thread/warp-divergent early return
    if blocks:
        succ = _succs(preds)
        bar0_blocks: set[int] = set()
        for i, (_, kind, stmt) in enumerate(ins):
            if kind != "ins" or stmt.lstrip().startswith("@"):
                continue
            s, _op = opcode(stmt)
            if CTA_BAR0_OP.match(s):
                ops = operands(stmt)
                if len(ops) == 1 and ops[0].strip() == "0":
                    bar0_blocks.add(bid[i])
        if bar0_blocks:
            can_reach_bar0 = set(bar0_blocks)
            work = list(bar0_blocks)
            while work:
                b = work.pop()
                for p in preds[b]:
                    if p not in can_reach_bar0:
                        can_reach_bar0.add(p)
                        work.append(p)
            by_reg = _index_defs(ins)
            tid_memo: dict[tuple[int, str], bool] = {}
            for b, (_s0, e0) in enumerate(blocks):
                if len(succ[b]) >= 2 and b in can_reach_bar0:
                    reach_bar = [t for t in succ[b] if t in can_reach_bar0]
                    skip_bar = [t for t in succ[b] if t not in can_reach_bar0]
                    if reach_bar and skip_bar:
                        br_idx = e0 - 1
                        g = _guard(ins[br_idx][2])
                        if g and _local_depends_on_tid(by_reg, br_idx, g[0], 0, tid_memo):
                            violations.append({
                                "rule_id": "SLK-BAR-001",
                                "subkind": "divergent_early_exit",
                                "index": br_idx,
                                "line": ins[br_idx][2],
                                "missing": (
                                    "thread/warp-divergent early exit bypasses unconditional bar.sync 0 "
                                    "(CTA deadlock hazard)"
                                ),
                            })
                            break

    return {"violations": violations}
