# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static safety rules for Blackwell datacenter ``tcgen05`` / TMEM kernels. Standard library only."""
from __future__ import annotations

import re

from ._cfg import _backward_reaches, _forward, key_of
from ._parse import ARRIVE, FENCE, TRYWAIT, opcode, operands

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
TCGEN05_FENCE_AFTER = re.compile(r"^tcgen05\.fence::after_thread_sync\b")
TCGEN05_FENCE_BEFORE = re.compile(r"^tcgen05\.fence::before_thread_sync\b")
TCGEN05_DATA_OP = re.compile(r"^tcgen05\.(?:ld|st|mma|cp)\b")
CLUSTER_ARRIVE = re.compile(r"^barrier\.cluster\.arrive\b")
CLUSTER_WAIT = re.compile(r"^barrier\.cluster\.wait\b")
BAR_SYNC_ANY = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.sync\b")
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
    ("fence_after", TCGEN05_FENCE_AFTER),
    ("fence_before", TCGEN05_FENCE_BEFORE),
    ("cluster_arrive", CLUSTER_ARRIVE),
    ("cluster_wait", CLUSTER_WAIT),
    ("fence_proxy_async", FENCE),
    ("mbar_init", MBAR_INIT),
    ("fence_mbar_init", FENCE_MBAR_INIT),
)

_WAIT_RULES: tuple[tuple[str, str, str, re.Pattern[str], re.Pattern[str], str, str], ...] = (
    (
        "SLK-TCGEN05-005",
        "ld",
        "wait_ld",
        TCGEN05_LD,
        TCGEN05_WAIT_LD,
        "tcgen05.wait::ld missing for tcgen05.ld before accumulator release",
        "tcgen05.wait::ld between tcgen05.ld and mbarrier.arrive release",
    ),
    (
        "SLK-TCGEN05-006",
        "st",
        "wait_st",
        TCGEN05_ST,
        TCGEN05_WAIT_ST,
        "tcgen05.wait::st missing for tcgen05.st before producer commit",
        "tcgen05.wait::st between tcgen05.st and mbarrier.arrive commit",
    ),
)


def _is_cta_wide_bar_sync(stmt: str, op: str) -> bool:
    if stmt.lstrip().startswith("@") or not BAR_SYNC_ANY.match(op):
        return False
    ops = operands(stmt)
    return len(ops) == 1 and ops[0].strip() == "0"


def _named_bar_sync_threads(stmt: str, op: str) -> int | None:
    """Return constant thread count ``N`` for an unconditional named ``bar.sync <id>, <N>``, else ``None``."""
    if stmt.lstrip().startswith("@") or not BAR_SYNC_ANY.match(op):
        return None
    ops = operands(stmt)
    if len(ops) != 2:
        return None
    try:
        n_thr = int(ops[1].strip(), 0)
    except ValueError:
        return None
    return n_thr if n_thr > 0 else None


def _tmem_read_keys(stmt: str, defs, cache) -> list[tuple | None]:
    """Return TMEM address keys for read operands ``[...]`` of ``tcgen05.mma`` (excluding dst operand 0)."""
    if defs is None or cache is None:
        return []
    ops = operands(stmt)
    # Operand 0 is TMEM destination [d]; remaining bracketed operands are TMEM A or scale-factor reads
    return [key_of(defs, cache, o) for o in ops[1:] if o.startswith("[")]


def _check_cp_mma_war(ins, blocks, bid, preds, cp_i: int, defs, cache) -> int | None:
    """Return an offending ``tcgen05.mma`` index if ``cp_i`` can overwrite TMEM read by in-flight MMA
    without an intervening ``tcgen05.commit`` followed by ``mbarrier.try_wait``."""
    cp_ops = operands(ins[cp_i][2])
    cp_addr = next((o for o in cp_ops if o.startswith("[")), None)
    cp_key = key_of(defs, cache, cp_addr) if (cp_addr and defs is not None and cache is not None) else None

    stack = [(bid[cp_i], cp_i - 1, False)]
    seen: set[tuple[int, bool]] = set()
    while stack:
        b, pos, saw_wait = stack.pop()
        st = blocks[b][0]
        ended = False
        for i in range(pos, st - 1, -1):
            _, kind, stmt = ins[i]
            if kind != "ins":
                continue
            op = opcode(stmt)[0]
            if TRYWAIT.match(op):
                saw_wait = True
                continue
            if TCGEN05_COMMIT.match(op):
                if saw_wait:
                    ended = True
                    break
                continue
            if TCGEN05_MMA.match(op):
                if cp_key is not None and cp_key[0] is not None:
                    mma_keys = _tmem_read_keys(stmt, defs, cache)
                    # Provably disjoint static double-buffered TMEM scale-factor slots on same root
                    if mma_keys and all(
                        mk is not None and mk[0] == cp_key[0] and mk[1] != cp_key[1] for mk in mma_keys
                    ):
                        continue
                return i
        if ended:
            continue
        for p in preds[b]:
            key = (p, saw_wait)
            if key not in seen:
                seen.add(key)
                stack.append((p, blocks[p][1] - 1, saw_wait))
    return None


def lint_tcgen05(ins, blocks, bid, preds, refill_barriers, *, defs=None, cache=None):
    """Static safety rules for Blackwell datacenter ``tcgen05`` / TMEM kernels.

    Derived from PTX 8.8/9.0+ ISA and verified SM100/SM103 reference PTX dumps:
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
      5. TMEM load wait: any kernel with ``tcgen05.ld`` should contain ``tcgen05.wait::ld`` and
         separate every reachable ``tcgen05.ld`` from a plain ``mbarrier.arrive`` release
         (advice by default; error under ``--strict``).
      6. TMEM store wait: any kernel with ``tcgen05.st`` must contain ``tcgen05.wait::st`` and
         separate every reachable ``tcgen05.st`` from a plain ``mbarrier.arrive`` commit.
      7. Cross-warp TMEM transfer fences (``SLK-TCGEN05-007``, advice / error under ``--strict``):
         ``tcgen05.fence::after_thread_sync`` after thread sync before ``tcgen05.{ld,st,mma,cp}``
         and ``tcgen05.fence::before_thread_sync`` before ``mbarrier.arrive`` releasing TMEM.
      8. Scale-factor WAR hazard (``SLK-TCGEN05-008``): ``tcgen05.cp`` reachable from an in-flight
         ``tcgen05.mma`` without intervening ``tcgen05.commit`` + ``mbarrier.try_wait``.
      9. Dealloc & commit safety (``SLK-TCGEN05-009``): ``tcgen05.dealloc`` must be synchronized
         across CTA/cluster after active TMEM ops, and ``tcgen05.commit`` must not fire on a path
         with zero preceding ``tcgen05.mma``/``cp``.
    """
    del refill_barriers
    counts = {
        "mma": 0, "cp": 0, "commit": 0, "alloc": 0, "dealloc": 0, "relinquish": 0,
        "ld": 0, "st": 0, "wait_ld": 0, "wait_st": 0,
        "fence_after": 0, "fence_before": 0,
        "cluster_arrive": 0, "cluster_wait": 0,
        "tma_store": 0, "fence_proxy_async": 0,
        "mbar_init": 0, "fence_mbar_init": 0,
    }
    cta_groups: dict[str, set[str]] = {key: set() for key, _ in _CTA_GROUP_OPS}
    alloc_indices: list[int] = []
    commit_lines: list[tuple[int, str]] = []
    cp_indices: list[int] = []
    dealloc_indices: list[int] = []
    ld_st_indices: list[int] = []
    mma_cp_indices: list[int] = []
    tma_stores: list[int] = []
    plain_arrives: list[int] = []
    has_trywait = False

    for i, (_, kind, stmt) in enumerate(ins):
        if kind != "ins":
            continue
        op = opcode(stmt)[0]
        matched = False
        for key, pat in _CTA_GROUP_OPS:
            if pat.match(op):
                counts[key] += 1
                if key == "alloc":
                    alloc_indices.append(i)
                elif key == "commit":
                    commit_lines.append((i, stmt))
                elif key == "cp":
                    cp_indices.append(i)
                    mma_cp_indices.append(i)
                elif key == "mma":
                    mma_cp_indices.append(i)
                elif key == "dealloc":
                    dealloc_indices.append(i)
                m = CTA_GROUP_RE.search(op)
                if m:
                    cta_groups[key].add(m.group(1))
                matched = True
                break
        if matched:
            continue
        if TRYWAIT.match(op):
            has_trywait = True
        if TMA_STORE.match(op):
            counts["tma_store"] += 1
            tma_stores.append(i)
        elif ARRIVE.match(op):
            plain_arrives.append(i)
        else:
            for key, pat in _COUNT_ONLY_OPS:
                if pat.match(op):
                    counts[key] += 1
                    if key in ("ld", "st"):
                        ld_st_indices.append(i)
                    break

    active = any(counts[k] > 0 for k in ("mma", "cp", "commit", "alloc", "dealloc", "relinquish", "ld", "st"))
    if not active:
        return {"active": False, "counts": counts, "violations": []}

    violations: list[dict] = []

    # Rule 1: TMEM alloc / dealloc / relinquish balance + consistent cta_group
    if counts["mma"] > 0 or counts["alloc"] > 0 or counts["dealloc"] > 0:
        if counts["alloc"] == 0:
            violations.append({
                "rule_id": "SLK-TCGEN05-001",
                "line": None,
                "missing": "tcgen05.alloc missing in tcgen05 kernel",
            })
        if counts["dealloc"] == 0:
            violations.append({
                "rule_id": "SLK-TCGEN05-001",
                "line": None,
                "missing": "tcgen05.dealloc missing for tcgen05.alloc",
            })
        if counts["relinquish"] == 0:
            violations.append({
                "rule_id": "SLK-TCGEN05-001",
                "line": None,
                "missing": "tcgen05.relinquish_alloc_permit missing for tcgen05.alloc",
            })
    core_groups = (
        cta_groups["alloc"] | cta_groups["dealloc"] | cta_groups["relinquish"] | cta_groups["mma"] | cta_groups["commit"]
    )
    if len(core_groups) > 1:
        violations.append({
            "rule_id": "SLK-TCGEN05-001",
            "line": None,
            "missing": f"mismatched tcgen05 cta_group widths across lifecycle/mma/commit: {sorted(core_groups)}",
        })

    # Rule 2: Async MMA / CP stage release via tcgen05.commit
    if counts["mma"] > 0 or counts["cp"] > 0:
        if counts["commit"] == 0:
            violations.append({
                "rule_id": "SLK-TCGEN05-002",
                "line": None,
                "missing": "tcgen05.commit missing for tcgen05.mma/cp stage release",
            })
        for ci, stmt in commit_lines:
            op = opcode(stmt)[0]
            if "mbarrier::arrive::one" not in op:
                violations.append({
                    "rule_id": "SLK-TCGEN05-002",
                    "index": ci,
                    "line": stmt,
                    "missing": "mbarrier::arrive::one qualifier on tcgen05.commit",
                })
            if "2" in cta_groups["mma"] and "multicast::cluster" not in op:
                violations.append({
                    "rule_id": "SLK-TCGEN05-002",
                    "index": ci,
                    "line": stmt,
                    "missing": "multicast::cluster on cta_group::2 tcgen05.commit",
                })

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
                "rule_id": "SLK-TCGEN05-003",
                "index": ts,
                "line": ins[ts][2],
                "missing": "fence.proxy.async.shared::cta between epilogue smem write/tcgen05.ld and TMA store",
            })

    # Rule 4: mbarrier.init release fence
    if counts["mbar_init"] > 0 and counts["fence_mbar_init"] == 0:
        violations.append({
            "rule_id": "SLK-TCGEN05-004",
            "line": None,
            "missing": "fence.mbarrier_init.release.cluster missing after mbarrier.init in tcgen05 kernel",
        })

    # Rules 5 & 6: TMEM load/store waits before mbarrier.arrive release/commit
    for rule_id, op_key, wait_key, op_pat, wait_pat, missing_msg, order_msg in _WAIT_RULES:
        if counts[op_key] > 0:
            if counts[wait_key] == 0:
                violations.append({
                    "rule_id": rule_id,
                    "subkind": "missing",
                    "line": None,
                    "missing": missing_msg,
                })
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
                        violations.append({
                            "rule_id": rule_id,
                            "subkind": "order",
                            "index": ar,
                            "line": ins[ar][2],
                            "missing": order_msg,
                        })

    # Rule 7 (SLK-TCGEN05-007, advice / error under --strict):
    # Cross-warp TMEM transfer fences (after_thread_sync and before_thread_sync)
    if has_trywait:
        # 7a: after_thread_sync between mbarrier.try_wait and tcgen05.{ld,st} (always) or
        #     between mbarrier.try_wait and tcgen05.{mma,cp} when no after_thread_sync exists
        check_after_ops = ld_st_indices + (mma_cp_indices if counts["fence_after"] == 0 else [])
        for op_i in check_after_ops:
            bad, _ = _backward_reaches(
                ins,
                blocks,
                bid,
                preds,
                op_i,
                barrier=lambda op: bool(TCGEN05_FENCE_AFTER.match(op) or TCGEN05_DATA_OP.match(op)),
                target=TRYWAIT.match,
            )
            if bad:
                violations.append({
                    "rule_id": "SLK-TCGEN05-007",
                    "subkind": "after_thread_sync",
                    "index": op_i,
                    "line": ins[op_i][2],
                    "missing": "tcgen05.fence::after_thread_sync between mbarrier.try_wait and TMEM access",
                })
                break

        # 7b: before_thread_sync between tcgen05.{ld,st,mma,cp} and mbarrier.arrive releasing TMEM
        for ar in plain_arrives:
            bad, _ = _backward_reaches(
                ins,
                blocks,
                bid,
                preds,
                ar,
                barrier=lambda op: bool(
                    TCGEN05_FENCE_BEFORE.match(op) or TRYWAIT.match(op) or TCGEN05_ALLOC.match(op)
                ),
                target=TCGEN05_DATA_OP.match,
            )
            if bad:
                violations.append({
                    "rule_id": "SLK-TCGEN05-007",
                    "subkind": "before_thread_sync",
                    "index": ar,
                    "line": ins[ar][2],
                    "missing": "tcgen05.fence::before_thread_sync between TMEM access and mbarrier.arrive release",
                })
                break

    # Build elected-lane CFG predecessor map once for Rules 8 & 9b: drops compiler-emitted
    # `elect.sync` non-elected-lane skip edges (`elect.sync %r|%p; not.pred %q, %p; @%q bra L_join;
    # <mma/cp/commit>; L_join:`) so elected-lane analyses do not traverse synthetic skip paths taken
    # only by non-elected lanes.
    eff_preds: list[list[int]] = [list(ps) for ps in preds]
    if blocks and (counts["mma"] > 0 or counts["cp"] > 0 or counts["commit"] > 0):
        elect_preds: set[str] = set()
        for _, kind, stmt in ins:
            if kind != "ins":
                continue
            op = opcode(stmt)[0]
            if op.startswith("elect.sync"):
                m_el = re.search(r"\|(%p\w+)", stmt)
                if m_el:
                    elect_preds.add(m_el.group(1))
            elif op.startswith("not.pred"):
                m_np = re.match(r"^(?:@!?%p\w+\s+)?not\.pred\s+(%p\w+)\s*,\s*(%p\w+)", stmt)
                if m_np and m_np.group(2) in elect_preds:
                    elect_preds.add(m_np.group(1))

        block_has_elected_tc5 = [
            any(
                ins[i][1] == "ins"
                and (
                    TCGEN05_MMA.match(opcode(ins[i][2])[0])
                    or TCGEN05_CP.match(opcode(ins[i][2])[0])
                    or TCGEN05_COMMIT.match(opcode(ins[i][2])[0])
                )
                for i in range(b_st, b_en)
            )
            for b_st, b_en in blocks
        ]
        for bi, (b_st, b_en) in enumerate(blocks):
            last_ins = None
            for i in range(b_en - 1, b_st - 1, -1):
                if ins[i][1] == "ins":
                    last_ins = ins[i][2]
                    break
            if not last_ins:
                continue
            m_br = re.match(r"^@!?((?:%p\w+))\s+bra(?:\.\w+)*\s+(\S+)", last_ins)
            if not m_br or m_br.group(1) not in elect_preds:
                continue
            if bi + 1 < len(blocks) and block_has_elected_tc5[bi + 1]:
                for tgt_b, ps in enumerate(eff_preds):
                    if tgt_b != bi + 1 and bi in ps and (bi + 1) in ps:
                        eff_preds[tgt_b] = [p for p in ps if p != bi]

    # Rule 8 (SLK-TCGEN05-008): tcgen05.cp scale-factor WAR overwrite during in-flight tcgen05.mma
    if counts["cp"] > 0 and counts["mma"] > 0:
        for cp_i in cp_indices:
            hit_mma = _check_cp_mma_war(ins, blocks, bid, eff_preds, cp_i, defs, cache)
            if hit_mma is not None:
                violations.append({
                    "rule_id": "SLK-TCGEN05-008",
                    "subkind": "cp_war_overwrite",
                    "index": cp_i,
                    "line": ins[cp_i][2],
                    "missing": (
                        "tcgen05.commit + mbarrier.try_wait between in-flight tcgen05.mma and "
                        "subsequent tcgen05.cp TMEM overwrite"
                    ),
                })

    # Rule 9 (SLK-TCGEN05-009):
    # 9a: Premature tcgen05.dealloc lacking CTA/cluster sync.
    # For early-exit warp-specialized 1-CTA kernels (where padding warps exit before TMEM usage and
    # all active TMEM-participating threads N sync via a named retrieval barrier `barrier.sync id, N`
    # immediately after `tcgen05.alloc`), an unconditional named exit barrier with the exact same
    # thread count N (>= 64 and >= all other named barriers in the kernel) synchronizes all TMEM warps.
    max_named_bar_thr = 0
    for _, kind, stmt in ins:
        if kind != "ins":
            continue
        nt = _named_bar_sync_threads(stmt, opcode(stmt)[0])
        if nt is not None and nt > max_named_bar_thr:
            max_named_bar_thr = nt
    tmem_active_bar_threads: int | None = None
    if alloc_indices and max_named_bar_thr >= 64:
        ret_counts: set[int] = set()
        for a_i in alloc_indices:
            for j in range(a_i + 1, len(ins)):
                _, kind, stmt = ins[j]
                if kind != "ins":
                    continue
                op_j = opcode(stmt)[0]
                if TCGEN05_DATA_OP.match(op_j) or TCGEN05_DEALLOC.match(op_j):
                    break
                nt = _named_bar_sync_threads(stmt, op_j)
                if nt is not None and nt >= 64 and nt == max_named_bar_thr:
                    ret_counts.add(nt)
                    break
        if len(ret_counts) == 1:
            tmem_active_bar_threads = next(iter(ret_counts))

    for d_i in dealloc_indices:
        d_op = opcode(ins[d_i][2])[0]
        is_2cta = ("2" in core_groups) or ("cta_group::2" in d_op)
        # Multi-warp / async-MMA kernels require an explicit CTA/cluster sync barrier before
        # tcgen05.dealloc. In pure single-warp TMEM load/store PTX (no mma/cp/try_wait/cluster),
        # tcgen05.wait::{ld,st} completes synchronous TMEM loads/stores before dealloc.
        multi_warp_sync = (
            counts["mma"] > 0
            or counts["cp"] > 0
            or has_trywait
            or counts["cluster_arrive"] > 0
            or counts["cluster_wait"] > 0
        )
        if is_2cta and multi_warp_sync:
            # 2-CTA tcgen05.dealloc synchronizes across peer CTAs via EITHER
            # barrier.cluster.arrive + barrier.cluster.wait OR a cluster-scope mbarrier.try_wait
            # (e.g. CUTLASS TmemAllocator.free() tmem_dealloc_mbar handshake) / CTA-wide bar.sync 0.
            bad, _ = _backward_reaches(
                ins,
                blocks,
                bid,
                preds,
                d_i,
                barrier=lambda op: bool(CLUSTER_WAIT.match(op) or TRYWAIT.match(op)),
                target=TCGEN05_DATA_OP.match,
            )
            has_cluster_or_mbar_sync = counts["cluster_arrive"] > 0 or has_trywait
            if bad or (counts["mma"] + counts["cp"] + counts["ld"] + counts["st"] > 0 and not has_cluster_or_mbar_sync):
                violations.append({
                    "rule_id": "SLK-TCGEN05-009",
                    "subkind": "dealloc_cluster_sync",
                    "index": d_i,
                    "line": ins[d_i][2],
                    "missing": (
                        "barrier.cluster.arrive + barrier.cluster.wait (or mbarrier.try_wait) before "
                        "cta_group::2 tcgen05.dealloc"
                    ),
                })
        else:
            # Walk backward from dealloc requiring CTA-wide sync (bar.sync 0 / cluster wait / try_wait),
            # or tcgen05.wait::{ld,st} in minimal single-warp PTX without mbarrier.try_wait.
            stack = [(bid[d_i], d_i - 1)]
            seen_b: set[int] = set()
            unsynced_dealloc = False
            while stack and not unsynced_dealloc:
                b, pos = stack.pop()
                st0 = blocks[b][0]
                ended = False
                for i in range(pos, st0 - 1, -1):
                    _, kind, stmt = ins[i]
                    if kind != "ins":
                        continue
                    op = opcode(stmt)[0]
                    if (
                        _is_cta_wide_bar_sync(stmt, op)
                        or (
                            tmem_active_bar_threads is not None
                            and _named_bar_sync_threads(stmt, op) == tmem_active_bar_threads
                        )
                        or CLUSTER_WAIT.match(op)
                        or TRYWAIT.match(op)
                    ):
                        ended = True
                        break
                    if not multi_warp_sync and (TCGEN05_WAIT_LD.match(op) or TCGEN05_WAIT_ST.match(op)):
                        ended = True
                        break
                    if TCGEN05_DATA_OP.match(op):
                        unsynced_dealloc = True
                        ended = True
                        break
                if ended:
                    continue
                for p in preds[b]:
                    if p not in seen_b:
                        seen_b.add(p)
                        stack.append((p, blocks[p][1] - 1))
            if unsynced_dealloc:
                violations.append({
                    "rule_id": "SLK-TCGEN05-009",
                    "subkind": "dealloc_cta_sync",
                    "index": d_i,
                    "line": ins[d_i][2],
                    "missing": (
                        "CTA-wide synchronization (bar.sync 0 or mbarrier.try_wait) before "
                        "tcgen05.dealloc after active TMEM operations"
                    ),
                })

    # 9b: tcgen05.commit firing with zero preceding tcgen05.mma/cp (JAX Mosaic GPU multi-CTA hang).
    # Unconditional zero-MMA commits (no reaching path has tcgen05.mma/cp; may-analysis `a or b`) are hard errors.
    # Conditional loop-skip bypasses where a main path HAS tcgen05.mma/cp (`may == True`) but a dynamic K-loop
    # guard can skip straight to commit (`must == False`, standard in dynamic-K CUTLASS/CuTe GEMMs) emit as
    # advice by default and escalate to error under `--strict`.
    if counts["commit"] > 0 and blocks:
        def _commit_step(seen_mma_cp, i, rep):
            _, kind, stmt = ins[i]
            if kind != "ins":
                return seen_mma_cp
            op = opcode(stmt)[0]
            if TCGEN05_MMA.match(op) or TCGEN05_CP.match(op):
                return True
            if TCGEN05_COMMIT.match(op) and not seen_mma_cp and rep is not None:
                rep(i, "tcgen05.commit executed with zero preceding tcgen05.mma/cp on reaching path")
            return seen_mma_cp

        never_mma_commits = {ci for ci, _ in _forward(ins, blocks, eff_preds, False, _commit_step, lambda a, b: a or b)}
        empty_commits = _forward(ins, blocks, eff_preds, False, _commit_step, lambda a, b: a and b)
        for ci, msg in sorted(empty_commits):
            v = {
                "rule_id": "SLK-TCGEN05-009",
                "subkind": "commit_without_mma",
                "index": ci,
                "line": ins[ci][2],
                "missing": msg,
            }
            if ci not in never_mma_commits:
                v["severity_override"] = "advice"
            violations.append(v)

    return {
        "active": True,
        "counts": counts,
        "cta_groups": sorted(core_groups),
        "commits": counts["commit"],
        "violations": violations,
    }
