# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The fence lint: a structural check on the PTX of a compiled kernel.  Standard library only.

Rule.  Every *release* of a shared-memory stage that an asynchronous copy refills must be preceded,
on every control-flow path that reaches it, by a ``fence.proxy.async`` that comes after the last
*generic-proxy read* of shared memory on that path.

Rule modules:
  * ``_parse``   -- shared PTX lexical/syntactic parser (functions, comments, labels, opcodes)
  * ``_cfg``     -- basic blocks, dominators, linear address evaluator, forward/backward CFG walks
  * ``_forms``   -- plain ``cp.async`` and 1-D ``cp.async.bulk`` forward dataflow rules
  * ``_counts``  -- mbarrier phase arrival-count and ``expect_tx`` byte-count verification
  * ``_tcgen05`` -- Blackwell datacenter ``tcgen05`` / TMEM lifecycle, commit, wait and fence rules
  * ``_pdl``     -- Programmatic Dependent Launch (``griddepcontrol``) ordering rules

Usage:  sleek-ptx lint FILE.ptx [...] [--json]
"""
from __future__ import annotations

import re

from ._cfg import (
    Lin,
    _backward_reaches as _backward_reaches,
    _dominators as _dominators,
    _forward as _forward,
    _preds as _preds,
    _succs as _succs,
    blocks_of,
    build_defs,
    evaluate,
    key_of,
)
from ._counts import (
    ARRIVE_ANY,
    COMPLETE_TX,
    EXPECT_ONLY,
    INIT,
    _bar_operand as _bar_operand,
    _def_implies_tid0 as _def_implies_tid0,
    _guard as _guard,
    _implies_tid0 as _implies_tid0,
    _single_thread_blocks as _single_thread_blocks,
    lint_counts,
    terms,
)
from ._forms import CP_COMMIT, CP_PLAIN, CP_WAIT, lint_forms
from ._parse import (
    ARRIVE,
    BARSYNC,
    BRANCH,
    BULK_LOAD,
    EXPECT,
    FENCE,
    LABEL,
    READ,
    TMA_LOAD,
    TRYWAIT,
    WARPSYNC,
    functions,
    instructions,
    opcode,
    operands,
)
from ._pdl import GLOBAL_READ, PDL_LAUNCH, PDL_WAIT, lint_pdl, pdl_lint_text
from ._tcgen05 import (
    CTA_GROUP_RE,
    FENCE_MBAR_INIT,
    MBAR_INIT,
    SMEM_WRITE,
    TCGEN05_ALLOC,
    TCGEN05_COMMIT,
    TCGEN05_CP,
    TCGEN05_DEALLOC,
    TCGEN05_LD,
    TCGEN05_MMA,
    TCGEN05_RELINQ,
    TCGEN05_ST,
    TCGEN05_WAIT_LD,
    TCGEN05_WAIT_ST,
    TMA_STORE,
    lint_tcgen05,
)

BULK_WAIT_RESTRICT = re.compile(r"^cp\.async\.bulk\.wait_group(?:\.sync_restrict::proxy::async)?\b")
FENCE_ALIAS = re.compile(r"^fence\.alias(?:\.sync_restrict::[a-z_]+)?\b")
PTX95_LOCALITY_SREG = re.compile(r"%(locality_domain_id|locality_domain_supplemental_sm)\b")
_ASYNC = re.compile(
    r"\b(cp\.async|cp\.reduce\.async|st\.async|red\.async|fence\.proxy\.async"
    r"|tcgen05\.(?:mma|cp|commit|alloc|dealloc|ld|st))\b"
    r"|expect_tx|complete_tx"
)

__all__ = [
    "ARRIVE",
    "ARRIVE_ANY",
    "BARSYNC",
    "BRANCH",
    "BULK_LOAD",
    "BULK_WAIT_RESTRICT",
    "COMPLETE_TX",
    "CP_COMMIT",
    "CP_PLAIN",
    "CP_WAIT",
    "CTA_GROUP_RE",
    "EXPECT",
    "EXPECT_ONLY",
    "FENCE",
    "FENCE_ALIAS",
    "FENCE_MBAR_INIT",
    "GLOBAL_READ",
    "INIT",
    "LABEL",
    "Lin",
    "MBAR_INIT",
    "PDL_LAUNCH",
    "PDL_WAIT",
    "PTX95_LOCALITY_SREG",
    "READ",
    "SMEM_WRITE",
    "TCGEN05_ALLOC",
    "TCGEN05_COMMIT",
    "TCGEN05_CP",
    "TCGEN05_DEALLOC",
    "TCGEN05_LD",
    "TCGEN05_MMA",
    "TCGEN05_RELINQ",
    "TCGEN05_ST",
    "TCGEN05_WAIT_LD",
    "TCGEN05_WAIT_ST",
    "TMA_LOAD",
    "TMA_STORE",
    "TRYWAIT",
    "WARPSYNC",
    "async_free",
    "blocks_of",
    "build_defs",
    "evaluate",
    "functions",
    "instructions",
    "key_of",
    "lint_accepts",
    "lint_counts",
    "lint_forms",
    "lint_function",
    "lint_pdl",
    "lint_tcgen05",
    "lint_text",
    "opcode",
    "operands",
    "pdl_lint_text",
    "reasons",
    "terms",
    "verdict",
]


def lint_function(name, body):
    """Run all fence, form, count, PDL, tcgen05, and PTX 9.5 lint passes on one function."""
    ins = instructions(body)
    defs, cache = build_defs(ins), {}
    full, empty, ringed, pair = set(), set(), set(), {}
    for _, kind, stmt in ins:
        if kind == "ins" and (TMA_LOAD.match(opcode(stmt)[0]) or BULK_LOAD.match(opcode(stmt)[0])):
            ops = operands(stmt)
            bar = next((o for o in reversed(ops) if o.startswith("[") and "{" not in o), None)
            k = key_of(defs, cache, bar) if bar else None
            if k:
                full.add(k)
    for i, (_, kind, stmt) in enumerate(ins):
        if kind == "ins" and EXPECT.match(opcode(stmt)[0]):
            bar = next((o for o in operands(stmt) if o.startswith("[")), None)
            if bar and key_of(defs, cache, bar) in full:
                # the producer's acquire: the nearest wait before the arm, within 64 instructions, on a
                # barrier that is not a full barrier (an order barrier's wait may sit further up)
                for j in range(i - 1, max(0, i - 64) - 1, -1):
                    if ins[j][1] == "ins" and TRYWAIT.match(opcode(ins[j][2])[0]):
                        wb = next((o for o in operands(ins[j][2]) if o.startswith("[")), None)
                        wk = key_of(defs, cache, wb) if wb else None
                        if wk and wk not in full:
                            empty.add(wk)
                            fk = key_of(defs, cache, bar)
                            ringed.add(fk)
                            pair[fk] = wk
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
        bad, unsynced = _backward_reaches(
            ins,
            blocks,
            bid,
            preds,
            r,
            barrier=FENCE.match,
            target=READ.match,
            mid=WARPSYNC.match,
        )
        results.append({
            "line": ins[r][2],
            "fenced": not bad,
            "warp_sync": not unsynced and not bad,
            "missing": None
            if not bad
            else "fence.proxy.async between the last read of the stage and this release",
            "unfenced_reads": [ins[i][2] for i in bad[:3]],
        })
    forms = lint_forms(ins, defs, cache, blocks, preds, full, ringed, bid=bid)
    counts = lint_counts(ins, defs, cache, blocks, bid, preds)
    pdl = lint_pdl(ins, blocks, preds)
    tcgen05 = lint_tcgen05(ins, blocks, bid, preds, len(full))
    ptx95 = {
        "bulk_wait_sync_restrict": sum(
            1
            for _, k, st in ins
            if k == "ins" and BULK_WAIT_RESTRICT.match(opcode(st)[0]) and "sync_restrict" in opcode(st)[0]
        ),
        "fence_alias": sum(1 for _, k, st in ins if k == "ins" and FENCE_ALIAS.match(opcode(st)[0])),
        "locality_sregs": sum(len(PTX95_LOCALITY_SREG.findall(st)) for _, k, st in ins if k == "ins"),
    }
    return {
        "function": name,
        "refill_barriers": len(full),
        "empty_barriers": len(empty),
        "releases": len(releases),
        "fenced": sum(x["fenced"] for x in results),
        "warp_synced": sum(x["warp_sync"] for x in results),
        "details": results,
        "counts": counts,
        "pdl": pdl,
        "tcgen05": tcgen05,
        "ptx95": ptx95,
        **forms,
    }


def lint_text(text):
    return [lint_function(n, b) for n, b in functions(text)]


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
    """Why a kernel is refused: ``[(function, instruction or None, what is missing)]``, empty when it is not."""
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
        if (
            r["refill_barriers"]
            and not r["releases"]
            and not tc5_commits
            and (not r["bulk"]["fills"] or r["bulk"]["ring_refills"])
        ):
            out.append((
                r["function"],
                None,
                "no release recognised for the refilled stage: the producer's "
                "mbarrier.try_wait on the empty barrier or the consumers' mbarrier.arrive is missing",
            ))
    return out


def verdict(reports, *, require_pdl_entry_wait=False):
    """'pass' (every refilled stage released after a fence, every plain cp.async tile and 1-D bulk fill ordered),
    'fail', or 'vacuous' (no refilled stage, no staged copy).

    When ``require_pdl_entry_wait=True`` (for ``pdl=True`` kernels whose contract requires waiting on predecessor
    writes before any global memory read), refuses any function lacking an unpredicated ``griddepcontrol.wait``
    before its first global read (``ld.*.global`` / ``cp.async.*.global``)."""
    if any(r.get("counts", {}).get("refused") for r in reports):
        return "fail"  # a count provably wrong
    if any(r.get("tcgen05", {}).get("violations") for r in reports):
        return "fail"  # tcgen05 TMEM/commit/fence rule violated
    if require_pdl_entry_wait:
        if any(not r.get("pdl", {}).get("entry_wait_ok", False) for r in reports):
            return "fail"  # PDL entry-wait contract violated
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
        return "fail"  # refilled stages but no release recognised: cannot certify
    return "pass" if all(r["fenced"] == r["releases"] for r in reports) else "fail"
