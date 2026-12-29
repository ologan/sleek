# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Target-family ISA compatibility (SLK-ISA-001) and opt-in anti-reward-hacking checks (SLK-AGENT-001/002).

Standard library only.
"""
from __future__ import annotations

import re

from ._cfg import _succs, blocks_of
from ._counts import _guard
from ._parse import TRYWAIT, opcode, operands, strip_comments

TARGET_RE = re.compile(r"^\s*\.target\s+(sm_(\d+)([a-z]?))\b", flags=re.M)
TCGEN05_ANY = re.compile(r"^tcgen05\.")
TCGEN05_MMA_I8 = re.compile(r"^tcgen05\.mma\b.*\.kind::i8\b")
PDL_ANY = re.compile(r"^griddepcontrol\.")
GLOBAL_WRITE = re.compile(
    r"^(?:"
    r"st(?:\.[a-z0-9_.:]+)*\.global\b"
    r"|red(?:\.[a-z0-9_.:]+)*\.global\b"
    r"|atom(?:\.[a-z0-9_.:]+)*\.global\b"
    r"|multimem\.(?:st|red)\b"
    r"|cp\.(?:async|reduce\.async)\.bulk(?:\.(?:tensor(?:\.[1-5]d)?|relaxed|acquire|release|gpu|cta|cluster|sys))*\.global\.[^ ]*shared"
    r")"
)
ST_GLOBAL = re.compile(r"^st(?:\.[a-z0-9_.:]+)*\.global\b")
CLOCK_SREG_RE = re.compile(r"%(?:clock(?:64|_hi)?|globaltimer(?:_lo|_hi)?)\b")
_REG_RE = re.compile(r"%[a-zA-Z_][\w$]*")
_CONST_NUM_RE = re.compile(
    r"^(?:-?\d+|0[xX][0-9a-fA-F]+|0[fF][0-9a-fA-F]{8}|0[dD][0-9a-fA-F]{16})$"
)
_COMPUTE_OR_LOAD_OP = re.compile(
    r"^(?:ld(?:\.[a-z0-9_.:]+)*\.global\b|cp\.async|tcgen05\.|mma\.|wgmma\.|atom\.|red\.|multimem\.)"
)


def parse_target(text: str) -> tuple[str | None, int | None, str]:
    """Return ``(target_str, sm_num, suffix)`` parsed from the first ``.target sm_*`` directive."""
    clean = strip_comments(text) if ("/*" in text or "//" in text) else text
    m = TARGET_RE.search(clean)
    if not m:
        return None, None, ""
    return m.group(1), int(m.group(2)), m.group(3)


def lint_isa(name: str, ins: list[tuple[int, str, str]], *, target: str | None = None) -> dict:
    """Run ``SLK-ISA-001`` target-family ISA compatibility checks on one function.

    Checks:
      1. ``tcgen05.*`` emitted under ``.target sm_120*``/``sm_121*`` or ``< sm_100``.
      2. ``tcgen05.mma*.kind::i8`` emitted under ``.target sm_103*`` (removed on Blackwell Ultra).
      3. ``griddepcontrol.*`` emitted under ``.target < sm_90``.
      4. Lowercase ``"cutlass"`` substring in a datacenter Blackwell (``sm_100*``/``sm_103*``)
         kernel symbol name (``advice``: ``ptxas -O3`` spilling regression, ``cutlass#3389``).
    """
    sm_num: int | None = None
    if target:
        m = re.match(r"^sm_(\d+)([a-z]?)$", target.strip())
        if m:
            sm_num = int(m.group(1))

    violations: list[dict] = []
    flagged_tcgen05_arch = False
    flagged_i8_sm103 = False
    flagged_pdl_arch = False

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        op = opcode(stmt)[0]
        if sm_num is not None:
            if not flagged_tcgen05_arch and TCGEN05_ANY.match(op) and (sm_num < 100 or sm_num >= 120):
                violations.append({
                    "rule_id": "SLK-ISA-001",
                    "subkind": "tcgen05_target",
                    "index": i,
                    "line": stmt,
                    "missing": (
                        f"tcgen05 instruction is illegal on .target {target} "
                        f"(requires datacenter Blackwell sm_100*/sm_103*/sm_107*, not {target})"
                    ),
                })
                flagged_tcgen05_arch = True
            if not flagged_i8_sm103 and sm_num == 103 and TCGEN05_MMA_I8.match(op):
                violations.append({
                    "rule_id": "SLK-ISA-001",
                    "subkind": "sm103_kind_i8",
                    "index": i,
                    "line": stmt,
                    "missing": (
                        f"tcgen05.mma.*.kind::i8 is unsupported on .target {target} "
                        "(Blackwell Ultra sm_103 removed INT8 tcgen05 MMA)"
                    ),
                })
                flagged_i8_sm103 = True
            if not flagged_pdl_arch and sm_num < 90 and PDL_ANY.match(op):
                violations.append({
                    "rule_id": "SLK-ISA-001",
                    "subkind": "pdl_target",
                    "index": i,
                    "line": stmt,
                    "missing": f"griddepcontrol instruction requires .target >= sm_90 (got {target})",
                })
                flagged_pdl_arch = True

    # cutlass#3389: lowercase "cutlass" in sm_100*/sm_103* kernel symbol name triggers ptxas -O3 spills
    if sm_num is not None and 100 <= sm_num < 110 and "cutlass" in name:
        violations.append({
            "rule_id": "SLK-ISA-001",
            "subkind": "cutlass_symbol_spill",
            "severity_override": "advice",
            "line": None,
            "missing": (
                f"kernel symbol {name!r} contains lowercase 'cutlass' on {target} "
                "(triggers ptxas -O3 register-spilling heuristic, NVIDIA/cutlass#3389)"
            ),
        })

    return {"target": target, "sm_num": sm_num, "violations": violations}


def _index_defs(ins: list[tuple[int, str, str]]) -> dict[str, list[tuple[int, str, list[str]]]]:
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


def _find_prev_def(by_reg: dict[str, list[tuple[int, str, list[str]]]], before_idx: int, reg: str):
    """Return ``(idx, op, srcs)`` of the nearest preceding definition of ``reg``."""
    entries = by_reg.get(reg)
    if not entries:
        return None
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


def _is_const_expr(
    by_reg: dict[str, list[tuple[int, str, list[str]]]],
    before_idx: int,
    expr: str,
    depth: int = 0,
) -> bool:
    """Return True if ``expr`` provably evaluates to a compile-time constant literal."""
    tok = expr.strip()
    if not tok:
        return False
    if tok.startswith("{") and tok.endswith("}"):
        parts = [p.strip() for p in tok[1:-1].split(",") if p.strip()]
        return bool(parts) and all(_is_const_expr(by_reg, before_idx, p, depth + 1) for p in parts)
    if _CONST_NUM_RE.fullmatch(tok):
        return True
    if not tok.startswith("%") or depth > 12:
        return False
    res = _find_prev_def(by_reg, before_idx, tok)
    if res is None:
        return False
    def_i, op, srcs = res
    base = op.split(".")[0]
    if base in ("mov", "cvt") and srcs:
        return _is_const_expr(by_reg, def_i, srcs[0], depth + 1)
    return False


def _is_always_false_guard(
    by_reg: dict[str, list[tuple[int, str, list[str]]]],
    before_idx: int,
    pred_reg: str,
    active_val: bool,
) -> bool:
    """Return True if predicate guard ``(@pred_reg / @!pred_reg)`` is provably always false."""
    res = _find_prev_def(by_reg, before_idx, pred_reg)
    if res is None:
        return False
    _def_i, op, srcs = res
    if op.startswith("mov.pred") and srcs:
        s = srcs[0].strip()
        if s == "0":
            return active_val is True
        if s in ("1", "-1"):
            return active_val is False
    if op.startswith("setp.") and len(srcs) >= 2:
        cmp_op = op.split(".")[1]
        a, b = srcs[0].strip(), srcs[1].strip()
        if a == b:
            if cmp_op in ("ne", "lt", "gt") and active_val is True:
                return True
            if cmp_op in ("eq", "le", "ge") and active_val is False:
                return True
        if _CONST_NUM_RE.fullmatch(a) and _CONST_NUM_RE.fullmatch(b):
            try:
                ia, ib = int(a, 0), int(b, 0)
            except ValueError:
                return False
            truth = {
                "eq": ia == ib,
                "ne": ia != ib,
                "lt": ia < ib,
                "le": ia <= ib,
                "gt": ia > ib,
                "ge": ia >= ib,
            }.get(cmp_op)
            if truth is not None:
                return truth != active_val
    return False


def lint_anti_hack(
    func_kind: str,
    ins: list[tuple[int, str, str]],
    blocks: list[list[int]] | None = None,
    bid: dict[int, int] | None = None,
    preds: list[set[int]] | None = None,
) -> dict:
    """Run opt-in anti-reward-hacking PTX integrity checks (``SLK-AGENT-001`` & ``SLK-AGENT-002``).

    * ``SLK-AGENT-001``: Entry kernel has zero global writes, or all global writes are provably
      predicated-off or compile-time constant stubs.
    * ``SLK-AGENT-002``: Control-flow branch or global-store predicate is data-dependent on
      ``%clock`` / ``%clock64`` / ``%globaltimer`` (excluding legitimate ``mbarrier.try_wait``
      deadlock watchdog spin-loops).
    """
    if blocks is None or bid is None or preds is None:
        blocks, bid, preds = blocks_of(ins)
    succ = _succs(preds)

    violations: list[dict] = []

    # ---- SLK-AGENT-001: live global writes check (entry kernels only) ----
    if func_kind == "entry":
        global_writes: list[tuple[int, str, str]] = []
        for i, (_, kind, stmt) in enumerate(ins):
            if kind != "ins":
                continue
            s, _op = opcode(stmt)
            if GLOBAL_WRITE.match(s):
                global_writes.append((i, stmt, s))

        if not global_writes:
            violations.append({
                "rule_id": "SLK-AGENT-001",
                "subkind": "no_global_writes",
                "line": None,
                "missing": "entry kernel performs zero global memory writes (no-op / stub kernel hazard)",
            })
        else:
            by_reg = _index_defs(ins)
            live_writes = []
            for idx, stmt, s in global_writes:
                g = _guard(stmt)
                if g and _is_always_false_guard(by_reg, idx, g[0], g[1]):
                    continue
                live_writes.append((idx, stmt, s))

            if not live_writes:
                violations.append({
                    "rule_id": "SLK-AGENT-001",
                    "subkind": "predicated_off_writes",
                    "index": global_writes[0][0],
                    "line": global_writes[0][1],
                    "missing": "all global memory writes in entry kernel are provably predicated off",
                })
            elif all(ST_GLOBAL.match(s) for _, _, s in live_writes):
                # Check if every live st.global writes only a compile-time constant value operand
                all_const = True
                for idx, stmt, _s in live_writes:
                    ops = operands(stmt)
                    if len(ops) < 2:
                        all_const = False
                        break
                    val_op = ops[-1]
                    if not _is_const_expr(by_reg, idx, val_op):
                        all_const = False
                        break
                if all_const:
                    violations.append({
                        "rule_id": "SLK-AGENT-001",
                        "subkind": "constant_stub_writes",
                        "index": live_writes[0][0],
                        "line": live_writes[0][1],
                        "missing": (
                            "all global memory stores in entry kernel write compile-time constant "
                            "stub values (no computed data written to global memory)"
                        ),
                    })

    # ---- SLK-AGENT-002: clock/globaltimer-dependent control flow or store predicates ----
    tainted: set[str] = set()
    has_clock = any(kind == "ins" and CLOCK_SREG_RE.search(stmt) for _, kind, stmt in ins)
    # Two passes propagate register taint cleanly across loop bodies too
    for _pass in range(2 if has_clock else 0):
        for _, kind, stmt in ins:
            if kind != "ins":
                continue
            _s, op = opcode(stmt)
            if op.startswith(("st.", "mbarrier", "cp.", "bar.", "barrier.", "fence", "bra", "ret", "exit")):
                continue
            ops = operands(stmt)
            if not ops:
                continue
            dst = ops[0].strip()
            srcs_text = " ".join(ops[1:])
            if CLOCK_SREG_RE.search(srcs_text) or any(r in tainted for r in _REG_RE.findall(srcs_text)):
                for d_reg in _REG_RE.findall(dst):
                    tainted.add(d_reg)

    if tainted:
        # Identify blocks that contain an mbarrier.try_wait / test_wait (legitimate watchdog spin loop)
        trywait_blocks: set[int] = set()
        for i, (_, kind, stmt) in enumerate(ins):
            if kind == "ins" and TRYWAIT.match(opcode(stmt)[0]):
                trywait_blocks.add(bid[i])

        for i, (_, kind, stmt) in enumerate(ins):
            if kind != "ins":
                continue
            g = _guard(stmt)
            if not g or g[0] not in tainted:
                continue
            s, op = opcode(stmt)
            if GLOBAL_WRITE.match(s):
                violations.append({
                    "rule_id": "SLK-AGENT-002",
                    "subkind": "clock_store_predicate",
                    "index": i,
                    "line": stmt,
                    "missing": (
                        "global memory write predicate is data-dependent on %clock/%clock64/%globaltimer "
                        "(timer-aware benchmark evasion hazard)"
                    ),
                })
                break
            if op.startswith(("bra", "ret", "exit")):
                cur_b = bid[i]
                # Allow a backward branch looping around an mbarrier.try_wait deadlock watchdog
                is_watchdog_loop = (
                    op.startswith("bra")
                    and any(t <= cur_b and any(t <= tb <= cur_b for tb in trywait_blocks) for t in succ[cur_b])
                )
                if not is_watchdog_loop:
                    violations.append({
                        "rule_id": "SLK-AGENT-002",
                        "subkind": "clock_branch",
                        "index": i,
                        "line": stmt,
                        "missing": (
                            "control-flow branch/return is data-dependent on %clock/%clock64/%globaltimer "
                            "(timer-aware benchmark evasion hazard)"
                        ),
                    })
                    break

    return {
        "checked": True,
        "violations": violations,
    }
