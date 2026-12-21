# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static safety rules for Blackwell datacenter ``tcgen05`` / TMEM kernels. Standard library only."""
from __future__ import annotations

import re

from ._cfg import _backward_reaches
from ._parse import ARRIVE, FENCE, opcode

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

_CTA_GROUP_OPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mma", TCGEN05_MMA),
    ("cp", TCGEN05_CP),
    ("commit", TCGEN05_COMMIT),
    ("alloc", TCGEN05_ALLOC),
    ("dealloc", TCGEN05_DEALLOC),
    ("relinquish", TCGEN05_RELINQ),
)

_COUNT_ONLY_OPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ld", TCGEN05_LD),
    ("st", TCGEN05_ST),
    ("wait_ld", TCGEN05_WAIT_LD),
    ("wait_st", TCGEN05_WAIT_ST),
    ("fence_proxy_async", FENCE),
    ("mbar_init", MBAR_INIT),
    ("fence_mbar_init", FENCE_MBAR_INIT),
)

_WAIT_RULES: tuple[tuple[str, str, re.Pattern[str], re.Pattern[str], str, str], ...] = (
    (
        "ld",
        "wait_ld",
        TCGEN05_LD,
        TCGEN05_WAIT_LD,
        "tcgen05.wait::ld missing for tcgen05.ld before accumulator release",
        "tcgen05.wait::ld between tcgen05.ld and mbarrier.arrive release",
    ),
    (
        "st",
        "wait_st",
        TCGEN05_ST,
        TCGEN05_WAIT_ST,
        "tcgen05.wait::st missing for tcgen05.st before producer commit",
        "tcgen05.wait::st between tcgen05.st and mbarrier.arrive commit",
    ),
)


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
      5. TMEM load wait: any kernel with ``tcgen05.ld`` must contain ``tcgen05.wait::ld`` and
         separate every reachable ``tcgen05.ld`` from a plain ``mbarrier.arrive`` release.
      6. TMEM store wait: any kernel with ``tcgen05.st`` must contain ``tcgen05.wait::st`` and
         separate every reachable ``tcgen05.st`` from a plain ``mbarrier.arrive`` commit.
    """
    del refill_barriers
    counts = {
        "mma": 0, "cp": 0, "commit": 0, "alloc": 0, "dealloc": 0, "relinquish": 0,
        "ld": 0, "st": 0, "wait_ld": 0, "wait_st": 0, "tma_store": 0, "fence_proxy_async": 0,
        "mbar_init": 0, "fence_mbar_init": 0,
    }
    cta_groups: dict[str, set[str]] = {key: set() for key, _ in _CTA_GROUP_OPS}
    commit_lines: list[tuple[int, str]] = []
    tma_stores: list[int] = []
    plain_arrives: list[int] = []

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        op = opcode(stmt)[0]
        matched = False
        for key, pat in _CTA_GROUP_OPS:
            if pat.match(op):
                counts[key] += 1
                if key == "commit":
                    commit_lines.append((i, stmt))
                m = CTA_GROUP_RE.search(op)
                if m:
                    cta_groups[key].add(m.group(1))
                matched = True
                break
        if matched:
            continue
        if TMA_STORE.match(op):
            counts["tma_store"] += 1
            tma_stores.append(i)
        elif ARRIVE.match(op):
            plain_arrives.append(i)
        else:
            for key, pat in _COUNT_ONLY_OPS:
                if pat.match(op):
                    counts[key] += 1
                    break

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
    core_groups = (
        cta_groups["alloc"] | cta_groups["dealloc"] | cta_groups["relinquish"] | cta_groups["mma"] | cta_groups["commit"]
    )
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
        bad, _ = _backward_reaches(
            ins,
            blocks,
            bid,
            preds,
            ts,
            barrier=FENCE.match,
            target=lambda op: bool(SMEM_WRITE.match(op) or TCGEN05_LD.match(op)),
        )
        if bad:
            violations.append({
                "line": ins[ts][2],
                "missing": "fence.proxy.async.shared::cta between epilogue smem write/tcgen05.ld and TMA store",
            })

    # Rule 4: mbarrier.init release fence
    if counts["mbar_init"] > 0 and counts["fence_mbar_init"] == 0:
        violations.append({
            "line": None,
            "missing": "fence.mbarrier_init.release.cluster missing after mbarrier.init in tcgen05 kernel",
        })

    # Rules 5 & 6: TMEM load/store waits before mbarrier.arrive release/commit
    for op_key, wait_key, op_pat, wait_pat, missing_msg, order_msg in _WAIT_RULES:
        if counts[op_key] > 0:
            if counts[wait_key] == 0:
                violations.append({"line": None, "missing": missing_msg})
            else:
                for ar in plain_arrives:
                    bad, _ = _backward_reaches(
                        ins,
                        blocks,
                        bid,
                        preds,
                        ar,
                        barrier=wait_pat.match,
                        target=op_pat.match,
                    )
                    if bad:
                        violations.append({"line": ins[ar][2], "missing": order_msg})

    return {
        "active": True,
        "counts": counts,
        "cta_groups": sorted(core_groups),
        "commits": counts["commit"],
        "violations": violations,
    }
