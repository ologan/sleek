# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Phase-by-phase mbarrier arrival-count and expect_tx byte-count lint rules. Standard library only."""
from __future__ import annotations

import re
from bisect import bisect_right

from ._cfg import Lin, _dominators, _succs, evaluate, key_of
from ._parse import BAR_SMEM_WRITE, BRANCH, BULK_LOAD, EXPECT, READ, TRYWAIT, opcode, operands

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


# --------------------------------------------------------------------------- SLK-BAR-002

_PP_ADDR_OPS = frozenset((
    "add", "sub", "shl", "shr", "mul", "mad", "mov", "cvt", "cvta", "xor", "and", "or", "not", "selp", "setp",
))
_CTA_BAR_RED_OP = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.red(?:\.aligned)?\.")
_ATOM_SHARED_RE = re.compile(r"^atom\.(?:[a-zA-Z0-9_.:]*\.)?shared\b")
_SREG_ROOT_RE = re.compile(r"^%(?:tid|laneid|warpid|ctaid|ntid|nctaid|gridid)(?:\.|$)")
_ARENA_ROOT_RE = re.compile(r"^__(?:dynamic|static)_shmem__\d+$")
_VEC_WIDTH_RE = re.compile(r"\.v([248])\.")
_ADDR_BASE_RE = re.compile(r"^\[\s*([%$\w]+)\s*(?:\+\s*-?\d+\s*)?\]$")


def _smem_addr_operand(ops: list[str]) -> str | None:
    return next((o for o in ops if o.startswith("[") and "{" not in o), None)


def _addr_base_reg(addr: str) -> str | None:
    m = _ADDR_BASE_RE.match(addr.strip())
    return m.group(1) if m else None


def _smem_access_width(op: str) -> int:
    if op.startswith(("ldmatrix", "stmatrix")):
        return 16
    mv = _VEC_WIDTH_RE.search(op)
    vec = int(mv.group(1)) if mv else 1
    tail = op.rsplit(".", 1)[-1].lower()
    if tail in ("b8", "u8", "s8"):
        elem = 1
    elif tail in ("b16", "u16", "s16", "f16", "bf16", "e4m3", "e5m2"):
        elem = 2
    elif tail in ("b32", "u32", "s32", "f32", "bf16x2", "f16x2", "b16x2"):
        elem = 4
    elif tail in ("b64", "u64", "s64", "f64", "f32x2"):
        elem = 8
    elif tail == "b128":
        elem = 16
    else:
        elem = 4
    return vec * elem


def _smem_region_key(defs, dcache, addr: str | None) -> tuple[str, int] | None:
    if not addr:
        return None
    k = key_of(defs, dcache, addr, mad=True)
    if not k or k[0] is None or _SREG_ROOT_RE.match(k[0]):
        return None
    return (k[0], int(k[1]))


def _natural_loop(blocks, preds, tail: int, head: int) -> set[int]:
    loop = {head}
    if tail != head:
        stack = [tail]
        while stack:
            x = stack.pop()
            if x not in loop:
                loop.add(x)
                for p in preds[x]:
                    if p not in loop:
                        stack.append(p)
    return loop


def _is_cta_barrier_stmt(stmt: str) -> bool:
    s, _op = opcode(stmt)
    ops = operands(stmt)
    if CTA_BAR0_OP.match(s):
        return len(ops) == 1 and bool(ops[0].strip())
    if _CTA_BAR_RED_OP.match(s):
        return len(ops) == 3 and all(bool(o.strip()) for o in ops)
    return False


def _is_uncond_cta_bar(stmt: str) -> bool:
    return (not stmt.lstrip().startswith("@")) and _is_cta_barrier_stmt(stmt)


def _is_pred_cta_bar(stmt: str) -> bool:
    return stmt.lstrip().startswith("@") and _is_cta_barrier_stmt(stmt)


def _depends_on_tid(defs, addr: str, max_depth: int = 16) -> bool:
    base = _addr_base_reg(addr)
    if not base or not base.startswith("%"):
        return False
    seen: set[str] = set()
    stack = [(base, 0)]
    while stack:
        reg, depth = stack.pop()
        if reg in seen or depth > max_depth:
            continue
        seen.add(reg)
        if _TID_SREG_RE.match(reg):
            return True
        for op, srcs in defs.get(reg, ()):
            if op.split(".")[0] not in _PP_ADDR_OPS:
                continue
            for s in srcs:
                if _TID_SREG_RE.search(s):
                    return True
                for tok in _REG_RE.findall(s):
                    if tok not in seen and not tok.startswith(("%ctaid", "%nctaid", "%ntid", "%gridid")):
                        stack.append((tok, depth + 1))
    return False


def _direct_pp_toggles(
    ins, blocks, loop: set[int]
) -> tuple[dict[str, set[str]], dict[str, list[tuple[tuple[int, int], tuple[int, int]]]]]:
    """Direct cyclic self-toggle registers (``xor``/``sub`` const) inside ``loop`` and their commit sites.

    Returns ``(reg_to_groups, group_updates)``, where ``group_updates[g]`` holds ``(compute_site, commit_site)``
    pairs for each logical toggle update. Predicated definitions and cross-block/reordered copy-aliased updates
    are rejected.
    """
    in_loop_defs: dict[str, list[tuple[int, int, str, list[str], bool]]] = {}
    for b in sorted(loop):
        for i in range(blocks[b][0], blocks[b][1]):
            _, kind, stmt = ins[i]
            if kind != "ins":
                continue
            _s, op = opcode(stmt)
            if op.startswith(("st.", "mbarrier", "cp.", "bar.", "barrier.", "fence", "bra", "ret", "exit", "red.", "atom.")):
                continue
            ops = operands(stmt)
            if ops and ops[0].startswith("%"):
                is_pred = stmt.lstrip().startswith("@")
                in_loop_defs.setdefault(ops[0].strip(), []).append((b, i, op, [x.strip() for x in ops[1:]], is_pred))

    copies_from: dict[str, tuple[int, int, str]] = {}
    for reg, ds in in_loop_defs.items():
        if len(ds) != 1:
            continue
        b, i, op, srcs, is_pred = ds[0]
        if not is_pred and op.split(".")[0] in ("mov", "cvt") and len(srcs) == 1 and srcs[0].startswith("%"):
            copies_from[reg] = (b, i, srcs[0])

    def _alias_entries(reg: str) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        seen: set[str] = set()
        cur: str | None = reg
        while cur is not None and cur not in seen:
            seen.add(cur)
            nxt = copies_from.get(cur)
            if nxt is None:
                out.append((cur, -1, -1))
                break
            out.append((cur, nxt[0], nxt[1]))
            cur = nxt[2]
        return out

    reg_to_groups: dict[str, set[str]] = {}
    group_updates: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}
    for reg, ds in in_loop_defs.items():
        if len(ds) != 1:
            continue
        b, i, op, srcs, is_pred = ds[0]
        if is_pred:
            continue
        base = op.split(".")[0]
        s_reg: str | None = None
        if base == "xor" and len(srcs) >= 2:
            for cand_r, cand_c in ((srcs[0], srcs[1]), (srcs[1], srcs[0])):
                c = _is_const_int(cand_c)
                if c is not None and c != 0 and cand_r.startswith("%"):
                    entries = _alias_entries(cand_r)
                    if any(nm == reg for nm, _, _ in entries):
                        s_reg = cand_r
                        break
        elif base == "sub" and len(srcs) >= 2 and srcs[1].startswith("%"):
            c = _is_const_int(srcs[0])
            if c is not None and c != 0:
                entries = _alias_entries(srcs[1])
                if any(nm == reg for nm, _, _ in entries):
                    s_reg = srcs[1]
        if s_reg is None:
            continue
        grp = s_reg
        if reg == s_reg:
            reg_to_groups.setdefault(reg, set()).add(grp)
            group_updates.setdefault(grp, []).append(((b, i), (b, i)))
        else:
            # Copy-aliased update: every copy link is unpredicated and must live in the same block ordered i < ... < ci.
            chain: list[tuple[int, int]] = []
            entries = _alias_entries(s_reg)
            for nm, cb, ci in entries:
                if nm == reg:
                    break
                chain.append((cb, ci))
            # Reverse consumer->producer chain to producer->consumer order.
            ordered_steps = [(b, i)] + list(reversed(chain))
            if not all(sb == b for sb, _ in ordered_steps):
                continue
            if not all(ordered_steps[k][1] < ordered_steps[k + 1][1] for k in range(len(ordered_steps) - 1)):
                continue
            reg_to_groups.setdefault(reg, set()).add(grp)
            reg_to_groups.setdefault(s_reg, set()).add(grp)
            for nm, _, _ in entries:
                reg_to_groups.setdefault(nm, set()).add(grp)
                if nm == reg:
                    break
            group_updates.setdefault(grp, []).append((ordered_steps[0], ordered_steps[-1]))

    changed = True
    while changed:
        changed = False
        for reg, (_b, _i, src) in copies_from.items():
            s_grps = reg_to_groups.get(src)
            if not s_grps:
                continue
            r_grps = reg_to_groups.setdefault(reg, set())
            before = len(r_grps)
            r_grps |= s_grps
            if len(r_grps) > before:
                changed = True

    return reg_to_groups, group_updates


def _has_path_no_bar(
    succ,
    loop: set[int],
    bar_blocks: set[int],
    bar_pos_by_blk: dict[int, list[int]],
    head: int,
    w_blk: int,
    w_idx: int,
    r_blk: int,
    r_idx: int,
) -> bool:
    """True iff an intra-iteration path in ``loop`` (never crossing back to ``head``) goes ``w -> r`` without ``bar_blocks``."""
    if w_blk == r_blk and w_idx < r_idx:
        pos = bar_pos_by_blk.get(w_blk)
        if not pos:
            return True
        j = bisect_right(pos, w_idx)
        if j >= len(pos) or pos[j] >= r_idx:
            return True
    w_pos = bar_pos_by_blk.get(w_blk)
    if w_pos and w_pos[-1] > w_idx:
        return False
    r_pos = bar_pos_by_blk.get(r_blk)
    if r_pos and r_pos[0] < r_idx:
        return False
    seen: set[int] = set()
    stack = [t for t in succ[w_blk] if t in loop and t != head]
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        if b == r_blk:
            return True
        if b in bar_blocks:
            continue
        for t in succ[b]:
            if t in loop and t != head and t not in seen:
                stack.append(t)
    return False


def _merge_pos_by_blk(
    a: dict[int, list[int]],
    b: dict[int, list[int]],
) -> dict[int, list[int]]:
    out = {k: list(v) for k, v in a.items()}
    for k, v in b.items():
        if k in out:
            out[k] = sorted(set(out[k]) | set(v))
        else:
            out[k] = list(v)
    return out


def _ping_pong_toggle_regs(ins, blocks, loop: set[int]) -> set[str]:
    """Registers defined inside ``loop`` solely as a cyclic stage toggle (``xor``/``sub`` const,
    ``iter & mask``, or ``iter % m``), resolving single-def in-loop ``mov``/``cvt`` aliases."""
    in_loop_defs: dict[str, list[tuple[str, list[str], bool]]] = {}
    for b in loop:
        for i in range(blocks[b][0], blocks[b][1]):
            _, kind, stmt = ins[i]
            if kind != "ins":
                continue
            _s, op = opcode(stmt)
            if op.startswith(("st.", "mbarrier", "cp.", "bar.", "barrier.", "fence", "bra", "ret", "exit", "red.", "atom.")):
                continue
            ops = operands(stmt)
            if ops and ops[0].startswith("%"):
                is_pred = stmt.lstrip().startswith("@")
                in_loop_defs.setdefault(ops[0].strip(), []).append((op, [x.strip() for x in ops[1:]], is_pred))

    copies_from: dict[str, str] = {}
    for reg, ds in in_loop_defs.items():
        if len(ds) != 1:
            continue
        op, srcs, is_pred = ds[0]
        if not is_pred and op.split(".")[0] in ("mov", "cvt") and len(srcs) == 1 and srcs[0].startswith("%"):
            copies_from[reg] = srcs[0]

    def _alias_chain(reg: str) -> set[str]:
        out: set[str] = set()
        cur: str | None = reg
        while cur is not None and cur not in out:
            out.add(cur)
            cur = copies_from.get(cur)
        return out

    def _copy_equiv(a: str, b: str) -> bool:
        return a == b or b in _alias_chain(a) or a in _alias_chain(b)

    def _loop_counter_step(reg: str) -> int | None:
        for cand in _alias_chain(reg):
            ds = in_loop_defs.get(cand)
            if not ds or len(ds) != 1:
                continue
            op, srcs, is_pred = ds[0]
            if is_pred:
                continue
            base = op.split(".")[0]
            if base not in ("add", "sub") or len(srcs) < 2:
                continue
            if _copy_equiv(srcs[0], cand):
                c = _is_const_int(srcs[1])
                if c is not None and c != 0:
                    return c
            if base == "add" and _copy_equiv(srcs[1], cand):
                c = _is_const_int(srcs[0])
                if c is not None and c != 0:
                    return c
        return None

    pp_regs: set[str] = set()
    for reg, ds in in_loop_defs.items():
        if len(ds) != 1:
            continue
        op, srcs, is_pred = ds[0]
        if is_pred:
            continue
        base = op.split(".")[0]
        if base == "xor" and len(srcs) >= 2:
            for s_reg, s_cst in ((srcs[0], srcs[1]), (srcs[1], srcs[0])):
                c = _is_const_int(s_cst)
                if c is not None and c != 0 and s_reg.startswith("%") and _copy_equiv(reg, s_reg):
                    pp_regs.add(reg)
                    pp_regs.add(s_reg)
        elif base == "sub" and len(srcs) >= 2 and srcs[1].startswith("%"):
            c = _is_const_int(srcs[0])
            if c is not None and c != 0 and _copy_equiv(reg, srcs[1]):
                pp_regs.add(reg)
                pp_regs.add(srcs[1])
        elif base == "and" and len(srcs) >= 2:
            for s_reg, s_cst in ((srcs[0], srcs[1]), (srcs[1], srcs[0])):
                c = _is_const_int(s_cst)
                if c is not None and c >= 1:
                    step = _loop_counter_step(s_reg)
                    if step is not None:
                        lsb = abs(step) & -abs(step)
                        if (c & lsb) != 0:
                            pp_regs.add(reg)
        elif base == "rem" and len(srcs) >= 2:
            c = _is_const_int(srcs[1])
            if c is not None and c >= 2:
                step = _loop_counter_step(srcs[0])
                if step is not None and (abs(step) % c) != 0:
                    pp_regs.add(reg)

    # Propagate toggle membership forward through single-def in-loop mov/cvt aliases.
    changed = True
    while changed:
        changed = False
        for reg, src in copies_from.items():
            if src in pp_regs and reg not in pp_regs:
                pp_regs.add(reg)
                changed = True
    return pp_regs


def _addr_deps(defs, addr: str, max_depth: int = 16) -> set[str]:
    """Transitive register dependencies of an address operand through pure address arithmetic."""
    base_tok = _addr_base_reg(addr)
    if not base_tok or not base_tok.startswith("%"):
        return set()
    deps: set[str] = set()
    stack = [(base_tok, 0)]
    while stack:
        reg, depth = stack.pop()
        if reg in deps or depth > max_depth:
            continue
        deps.add(reg)
        for op, srcs in defs.get(reg, ()):
            if op.split(".")[0] not in _PP_ADDR_OPS:
                continue
            for s in srcs:
                for tok in _REG_RE.findall(s):
                    if tok not in deps and not tok.startswith(("%tid", "%laneid", "%warpid", "%ctaid", "%nctaid", "%ntid")):
                        stack.append((tok, depth + 1))
    return deps


def _can_reach_tail_no_bar(
    succ,
    loop: set[int],
    bar_blocks: set[int],
    bar_pos_by_blk: dict[int, list[int]],
    head: int,
    tails: set[int],
    r_blk: int,
    r_idx: int,
    blk_cache: dict[int, int | None] | None = None,
) -> int | None:
    """Return a back-edge tail reachable from ``r_idx`` inside ``loop`` without crossing ``bar_blocks``, else None."""
    pos = bar_pos_by_blk.get(r_blk)
    if pos and pos[-1] > r_idx:
        return None
    if r_blk in tails:
        return r_blk
    if blk_cache is not None and r_blk in blk_cache:
        return blk_cache[r_blk]
    seen: set[int] = set()
    stack = [t for t in succ[r_blk] if t in loop and t != head]
    ans: int | None = None
    while stack:
        b = stack.pop()
        if b in seen or b in bar_blocks:
            continue
        seen.add(b)
        if b in tails:
            ans = b
            break
        for t in succ[b]:
            if t in loop and t != head and t not in seen:
                stack.append(t)
    if blk_cache is not None:
        blk_cache[r_blk] = ans
    return ans


def _can_reach_from_head_no_bar(
    succ,
    loop: set[int],
    bar_blocks: set[int],
    bar_pos_by_blk: dict[int, list[int]],
    head: int,
    w_blk: int,
    w_idx: int,
    blk_cache: dict[int, bool] | None = None,
) -> bool:
    pos = bar_pos_by_blk.get(w_blk)
    if pos and pos[0] < w_idx:
        return False
    if w_blk == head:
        return True
    if blk_cache is not None and w_blk in blk_cache:
        return blk_cache[w_blk]
    if head in bar_blocks:
        if blk_cache is not None:
            blk_cache[w_blk] = False
        return False
    seen = {head}
    stack = [head]
    ans = False
    while stack:
        b = stack.pop()
        for t in succ[b]:
            if t not in loop or t in seen:
                continue
            if t == w_blk:
                ans = True
                break
            if t in bar_blocks:
                continue
            seen.add(t)
            stack.append(t)
        if ans:
            break
    if blk_cache is not None:
        blk_cache[w_blk] = ans
    return ans


def _has_bar_between(
    succ,
    loop: set[int],
    bar_blocks: set[int],
    bar_pos_by_blk: dict[int, list[int]],
    head: int,
    w_blk: int,
    w_idx: int,
    r_blk: int,
    r_idx: int,
    memo: dict[tuple[int, bool, int, bool], bool],
) -> bool:
    """True iff an intra-iteration path in ``loop`` (never crossing back to ``head``) goes ``w -> bar -> r``."""
    if w_blk == r_blk and w_idx < r_idx:
        pos = bar_pos_by_blk.get(w_blk)
        if pos:
            j = bisect_right(pos, w_idx)
            if j < len(pos) and pos[j] < r_idx:
                return True
    w_pos = bar_pos_by_blk.get(w_blk)
    after_w_bar = bool(w_pos and w_pos[-1] > w_idx)
    r_pos = bar_pos_by_blk.get(r_blk)
    before_r_bar = bool(r_pos and r_pos[0] < r_idx)
    key = (w_blk, after_w_bar, r_blk, before_r_bar)
    cached = memo.get(key)
    if cached is not None:
        return cached
    seen: set[tuple[int, bool]] = set()
    stack: list[tuple[int, bool]] = [
        (t, after_w_bar) for t in succ[w_blk] if t in loop and t != head
    ]
    ans = False
    while stack:
        b, saw = stack.pop()
        st_key = (b, saw)
        if st_key in seen:
            continue
        seen.add(st_key)
        if b == r_blk and (saw or before_r_bar):
            ans = True
            break
        nxt_saw = saw or (b in bar_blocks)
        for t in succ[b]:
            if t in loop and t != head and (t, nxt_saw) not in seen:
                stack.append((t, nxt_saw))
    memo[key] = ans
    return ans


def _has_bar_to_tail(
    succ,
    loop: set[int],
    bar_blocks: set[int],
    bar_pos_by_blk: dict[int, list[int]],
    head: int,
    tails: set[int],
    r_blk: int,
    r_idx: int,
    memo: dict[tuple[int, bool], bool],
) -> bool:
    """True iff some intra-iteration path from ``r_idx`` to a back-edge tail crosses ``bar_blocks``."""
    r_pos = bar_pos_by_blk.get(r_blk)
    after_r_bar = bool(r_pos and r_pos[-1] > r_idx)
    key = (r_blk, after_r_bar)
    cached = memo.get(key)
    if cached is not None:
        return cached
    if r_blk in tails and after_r_bar:
        memo[key] = True
        return True
    seen: set[tuple[int, bool]] = set()
    stack: list[tuple[int, bool]] = [(t, after_r_bar) for t in succ[r_blk] if t in loop and t != head]
    ans = False
    while stack:
        b, saw = stack.pop()
        st_key = (b, saw)
        if st_key in seen:
            continue
        seen.add(st_key)
        nxt_saw = saw or (b in bar_blocks)
        if b in tails and nxt_saw:
            ans = True
            break
        for t in succ[b]:
            if t in loop and t != head and (t, nxt_saw) not in seen:
                stack.append((t, nxt_saw))
    memo[key] = ans
    return ans


def _regions_alias(
    root: str,
    off_w: int,
    width_w: int,
    w_base: str | None,
    w_tid_dep: bool,
    off_r: int,
    width_r: int,
    r_base: str | None,
) -> bool:
    if off_w < off_r + width_r and off_r < off_w + width_w:
        return True
    if (
        not _ARENA_ROOT_RE.match(root)
        and w_base is not None
        and w_base.startswith("%")
        and w_base == r_base
        and w_tid_dep
    ):
        return True
    return False


def lint_loop_bar_war(ins, defs, cache, blocks, bid, preds) -> dict:
    """``SLK-BAR-002``: loop back-edge shared-memory WAR race without an unconditional CTA ``bar.sync``.

    Groups reachable CFG back-edges ``(tail -> head)`` by ``head`` and merges their natural loops.
    Skips ``mbarrier.try_wait``/``test_wait`` pipelines and cyclic ping-pong stage buffers when
    every path through the loop executes an unconditional CTA ``bar.sync``. Flags any aliased
    shared-memory write/read pair where ``read -> ... -> tail -> head -> ... -> write`` crosses
    zero unconditional CTA ``bar.sync`` AND either:
      (a) a predicated CTA ``bar.sync`` or skipped ``bar.sync`` exists inside the loop, or
      (b) an unconditional CTA ``bar.sync`` separates ``write -> read`` intra-iteration.
    """
    del cache  # never read or mutate caller's mad=False address cache
    if not blocks:
        return {"violations": []}

    has_any_bar = has_any_read = has_any_write = False
    for _, kind, stmt in ins:
        if kind != "ins":
            continue
        s, _op = opcode(stmt)
        if not has_any_bar and _is_cta_barrier_stmt(stmt):
            has_any_bar = True
        if not has_any_read and (READ.match(s) or _ATOM_SHARED_RE.match(s)):
            has_any_read = True
        if not has_any_write and BAR_SMEM_WRITE.match(s):
            has_any_write = True
        if has_any_bar and has_any_read and has_any_write:
            break
    if not (has_any_bar and has_any_read and has_any_write):
        return {"violations": []}

    succ = _succs(preds)
    dom = _dominators(blocks, preds)
    tails_by_head: dict[int, list[int]] = {}
    for tail in range(len(blocks)):
        if 0 not in dom[tail]:
            continue
        for head in sorted(succ[tail]):
            if head in dom[tail]:
                tails_by_head.setdefault(head, []).append(tail)
    if not tails_by_head:
        return {"violations": []}

    dcache: dict = {}
    violations: list[dict] = []
    reported: set[tuple[int, int, int]] = set()
    deps_cache: dict[str, set[str]] = {}
    tid_cache: dict[str, bool] = {}

    def _deps_of(ao: str) -> set[str]:
        cached = deps_cache.get(ao)
        if cached is None:
            cached = _addr_deps(defs, ao)
            deps_cache[ao] = cached
        return cached

    def _is_tid_dep(ao: str) -> bool:
        cached = tid_cache.get(ao)
        if cached is None:
            cached = _depends_on_tid(defs, ao)
            tid_cache[ao] = cached
        return cached

    for head, tail_list in sorted(tails_by_head.items()):
        tail_set = set(tail_list)
        loop: set[int] = set()
        for tail in tail_list:
            loop |= _natural_loop(blocks, preds, tail, head)

        has_trywait = False
        bar0_pos_by_blk: dict[int, list[int]] = {}
        pred_bar_pos_by_blk: dict[int, list[int]] = {}
        reads_by_root: dict[str, list[tuple[int, int, int, int, str, str | None]]] = {}
        writes: list[tuple[int, int, str, int, int, str, str | None]] = []

        for b in sorted(loop):
            for i in range(blocks[b][0], blocks[b][1]):
                _, kind, stmt = ins[i]
                if kind != "ins":
                    continue
                s, op = opcode(stmt)
                if TRYWAIT.match(s):
                    has_trywait = True
                    break
                if _is_uncond_cta_bar(stmt):
                    bar0_pos_by_blk.setdefault(b, []).append(i)
                elif _is_pred_cta_bar(stmt):
                    pred_bar_pos_by_blk.setdefault(b, []).append(i)
                is_write = bool(BAR_SMEM_WRITE.match(s))
                is_read = bool(READ.match(s) or _ATOM_SHARED_RE.match(s))
                if not is_read and not is_write:
                    continue
                ao = _smem_addr_operand(operands(stmt))
                rk = _smem_region_key(defs, dcache, ao)
                if not ao or rk is None:
                    continue
                root, off = rk
                width = _smem_access_width(op)
                base_reg = _addr_base_reg(ao)
                if is_read:
                    reads_by_root.setdefault(root, []).append((i, b, off, width, ao, base_reg))
                if is_write:
                    writes.append((i, b, root, off, width, ao, base_reg))
            if has_trywait:
                break

        if has_trywait or not reads_by_root or not writes:
            continue

        bar0_blocks = set(bar0_pos_by_blk.keys())
        pred_bar_blocks = set(pred_bar_pos_by_blk.keys())
        has_pred_bar = bool(pred_bar_blocks)
        if not bar0_blocks and not has_pred_bar:
            continue

        any_path_no_bar0 = bool(bar0_blocks) and (
            _can_reach_tail_no_bar(
                succ, loop, bar0_blocks, bar0_pos_by_blk, head, tail_set, head, blocks[head][0] - 1
            )
            is not None
        )
        can_use_pp = not has_pred_bar and not any_path_no_bar0
        pp_regs = _ping_pong_toggle_regs(ins, blocks, loop) if (can_use_pp and bar0_blocks) else set()
        direct_pp_map: dict[str, set[str]] = {}
        direct_pp_r_merged: dict[str, tuple[set[int], dict[int, list[int]]]] = {}
        direct_pp_w_merged: dict[str, tuple[set[int], dict[int, list[int]]]] = {}
        w_direct_grps_by_idx: dict[int, set[str]] = {}
        r_direct_info_by_root: dict[str, list[tuple[int, int, int, str | None, set[str]]]] = {}
        if not can_use_pp and not has_pred_bar and bar0_blocks:
            direct_pp_map, direct_pp_updates = _direct_pp_toggles(ins, blocks, loop)
            for grp, updates in direct_pp_updates.items():
                grp_bad = False
                for (u_sb, u_si), (u_eb, u_ei) in updates:
                    if (
                        (
                            _can_reach_from_head_no_bar(succ, loop, bar0_blocks, bar0_pos_by_blk, head, u_sb, u_si)
                            and _can_reach_tail_no_bar(
                                succ, loop, bar0_blocks, bar0_pos_by_blk, head, tail_set, u_sb, u_si
                            )
                            is not None
                        )
                        or (
                            (u_eb, u_ei) != (u_sb, u_si)
                            and _can_reach_from_head_no_bar(succ, loop, bar0_blocks, bar0_pos_by_blk, head, u_eb, u_ei)
                            and _can_reach_tail_no_bar(
                                succ, loop, bar0_blocks, bar0_pos_by_blk, head, tail_set, u_eb, u_ei
                            )
                            is not None
                        )
                    ):
                        grp_bad = True
                        break
                    for (u2_sb, u2_si), _u2_end in updates:
                        if _has_path_no_bar(succ, loop, set(), {}, head, u_eb, u_ei, u2_sb, u2_si):
                            grp_bad = True
                            break
                    if grp_bad:
                        break
                if grp_bad:
                    continue
                start_pos: dict[int, list[int]] = {}
                end_pos: dict[int, list[int]] = {}
                for (u_sb, u_si), (u_eb, u_ei) in updates:
                    start_pos.setdefault(u_sb, []).append(u_si)
                    end_pos.setdefault(u_eb, []).append(u_ei)
                for pos in start_pos.values():
                    pos.sort()
                for pos in end_pos.values():
                    pos.sort()
                r_merged = _merge_pos_by_blk(bar0_pos_by_blk, start_pos)
                w_merged = _merge_pos_by_blk(bar0_pos_by_blk, end_pos)
                direct_pp_r_merged[grp] = (set(r_merged.keys()), r_merged)
                direct_pp_w_merged[grp] = (set(w_merged.keys()), w_merged)
            if direct_pp_map:
                for w_i, _wb, _wrt, _wo, _wwd, w_a, _wbs in writes:
                    gs: set[str] = set()
                    for dep_r in _deps_of(w_a):
                        grps = direct_pp_map.get(dep_r)
                        if grps:
                            gs |= grps
                    if gs:
                        w_direct_grps_by_idx[w_i] = gs
                for r_rt, r_list in reads_by_root.items():
                    for r_i, _rb, r_o, r_wd, r_a, r_bs in r_list:
                        gs = set()
                        for dep_r in _deps_of(r_a):
                            grps = direct_pp_map.get(dep_r)
                            if grps:
                                gs |= grps
                        r_direct_info_by_root.setdefault(r_rt, []).append((r_i, r_o, r_wd, r_bs, gs))

        w_blk_reach_cache: dict[int, bool] = {}
        r_blk_reach_cache: dict[int, int | None] = {}
        war_memo: dict[tuple[int, bool, int, bool], bool] = {}
        pred_war_memo: dict[tuple[int, bool, int, bool], bool] = {}
        r_bar_tail_memo: dict[tuple[int, bool], bool] = {}
        r_pred_tail_memo: dict[tuple[int, bool], bool] = {}

        for w_idx, w_blk, root, w_off, w_width, w_ao, w_base in writes:
            cand_reads = reads_by_root.get(root)
            if not cand_reads:
                continue
            if not _can_reach_from_head_no_bar(
                succ, loop, bar0_blocks, bar0_pos_by_blk, head, w_blk, w_idx, w_blk_reach_cache
            ):
                continue
            w_tid_dep = _is_tid_dep(w_ao) if (not _ARENA_ROOT_RE.match(root) and w_base and w_base.startswith("%")) else False
            w_deps = _deps_of(w_ao) if pp_regs else set()
            w_has_pp = bool(pp_regs and (w_deps & pp_regs))
            w_direct_grps = w_direct_grps_by_idx.get(w_idx, set())
            for r_idx, r_blk, r_off, r_width, r_ao, r_base in cand_reads:
                if not _regions_alias(root, w_off, w_width, w_base, w_tid_dep, r_off, r_width, r_base):
                    continue
                hit_tail = _can_reach_tail_no_bar(
                    succ, loop, bar0_blocks, bar0_pos_by_blk, head, tail_set, r_blk, r_idx, r_blk_reach_cache
                )
                if hit_tail is None:
                    continue
                if w_has_pp and (_deps_of(r_ao) & pp_regs):
                    continue
                if w_direct_grps:
                    r_direct_grps: set[str] = set()
                    for dep_r in _deps_of(r_ao):
                        grps = direct_pp_map.get(dep_r)
                        if grps:
                            r_direct_grps |= grps
                    shared_grps = w_direct_grps & r_direct_grps
                    if shared_grps and not _has_path_no_bar(
                        succ, loop, bar0_blocks, bar0_pos_by_blk, head, w_blk, w_idx, r_blk, r_idx
                    ):
                        arm_safe = False
                        for grp in shared_grps:
                            if grp not in direct_pp_r_merged:
                                continue
                            rm_blks, rm_pos = direct_pp_r_merged[grp]
                            wm_blks, wm_pos = direct_pp_w_merged[grp]
                            r_blocked = (
                                _can_reach_tail_no_bar(succ, loop, rm_blks, rm_pos, head, tail_set, r_blk, r_idx)
                                is None
                            )
                            w_blocked = not _can_reach_from_head_no_bar(
                                succ, loop, wm_blks, wm_pos, head, w_blk, w_idx
                            )
                            if not (r_blocked or w_blocked):
                                continue
                            has_untoggled_w = any(
                                w2_rt == root
                                and grp not in w_direct_grps_by_idx.get(w2_i, ())
                                and _regions_alias(
                                    root,
                                    w2_o,
                                    w2_wd,
                                    w2_bs,
                                    _is_tid_dep(w2_a)
                                    if (not _ARENA_ROOT_RE.match(root) and w2_bs and w2_bs.startswith("%"))
                                    else False,
                                    r_off,
                                    r_width,
                                    r_base,
                                )
                                for w2_i, _w2b, w2_rt, w2_o, w2_wd, w2_a, w2_bs in writes
                            )
                            has_untoggled_r = any(
                                grp not in r2_gs
                                and _regions_alias(root, w_off, w_width, w_base, w_tid_dep, r2_o, r2_wd, r2_bs)
                                for _r2i, r2_o, r2_wd, r2_bs, r2_gs in r_direct_info_by_root.get(root, ())
                            )
                            if not has_untoggled_w and not has_untoggled_r:
                                arm_safe = True
                                break
                        if arm_safe:
                            continue
                if bar0_blocks:
                    war_sep = _has_bar_between(
                        succ, loop, bar0_blocks, bar0_pos_by_blk, head, w_blk, w_idx, r_blk, r_idx, war_memo
                    )
                    if war_sep:
                        r_also_crosses_bar0 = _has_bar_to_tail(
                            succ, loop, bar0_blocks, bar0_pos_by_blk, head, tail_set, r_blk, r_idx, r_bar_tail_memo
                        )
                        is_cond = has_pred_bar or any_path_no_bar0 or r_also_crosses_bar0
                    elif pred_bar_blocks and _has_bar_between(
                        succ, loop, pred_bar_blocks, pred_bar_pos_by_blk, head, w_blk, w_idx, r_blk, r_idx, pred_war_memo
                    ):
                        war_sep = True
                        is_cond = True
                    else:
                        continue
                else:
                    war_sep = _has_bar_between(
                        succ, loop, pred_bar_blocks, pred_bar_pos_by_blk, head, w_blk, w_idx, r_blk, r_idx, pred_war_memo
                    )
                    pred_after_r = _has_bar_to_tail(
                        succ, loop, pred_bar_blocks, pred_bar_pos_by_blk, head, tail_set, r_blk, r_idx, r_pred_tail_memo
                    )
                    if not war_sep and not pred_after_r:
                        continue
                    is_cond = True
                if w_idx == r_idx and not war_sep:
                    continue
                dedup_key = (head, r_idx, w_idx)
                if dedup_key in reported:
                    continue
                reported.add(dedup_key)
                subkind = "conditional_barrier" if is_cond else "barrierless_backedge"
                reason = (
                    "loop skips or predicates bar.sync 0 before the back-edge"
                    if is_cond
                    else "unconditional bar.sync 0 separates write -> read but no bar.sync 0 guards the back-edge"
                )
                violations.append({
                    "rule_id": "SLK-BAR-002",
                    "subkind": subkind,
                    "index": w_idx,
                    "line": ins[w_idx][2],
                    "missing": (
                        f"loop back-edge (b{hit_tail}->b{head}) shared-memory WAR race on {root}+{w_off} "
                        f"({reason}; read: {ins[r_idx][2]})"
                    ),
                })
                break

    return {"violations": violations}
