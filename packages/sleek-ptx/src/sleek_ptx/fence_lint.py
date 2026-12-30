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
    lint_barriers,
    lint_counts,
    lint_loop_bar_war,
    lint_mbar_elect,
    terms,
)
from ._forms import BULK_STORE, CP_COMMIT, CP_PLAIN, CP_WAIT, lint_forms
from ._isa import lint_anti_hack, lint_isa, parse_target
from ._parse import (
    ARRIVE,
    BAR_SMEM_WRITE,
    BARSYNC,
    BRANCH,
    BULK_LOAD,
    EXPECT,
    FENCE,
    FUNC_HEAD_RE,
    LABEL,
    LABEL_RE,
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
from ._rules import classify_tcgen05_rule, get_rule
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

block_successors = _succs

BULK_WAIT_RESTRICT = re.compile(r"^cp\.async\.bulk\.wait_group(?:\.sync_restrict::proxy::async)?\b")
FENCE_ALIAS = re.compile(r"^fence\.alias(?:\.sync_restrict::[a-z_]+)?\b")
PTX95_LOCALITY_SREG = re.compile(r"%(locality_domain_id|locality_domain_supplemental_sm)\b")
_ASYNC = re.compile(
    r"\b(cp\.async|cp\.reduce\.async|st\.async|red\.async|fence\.proxy\.async"
    r"|tcgen05\.(?:mma|cp|commit|alloc|dealloc|ld|st)|wgmma\.mma_async|tensormap\.replace)\b"
    r"|expect_tx|complete_tx"
)

__all__ = [
    "ARRIVE",
    "ARRIVE_ANY",
    "BAR_SMEM_WRITE",
    "BARSYNC",
    "BRANCH",
    "BULK_LOAD",
    "BULK_STORE",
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
    "block_successors",
    "blocks_of",
    "build_defs",
    "diagnostics",
    "evaluate",
    "functions",
    "instructions",
    "key_of",
    "lint_accepts",
    "lint_counts",
    "lint_forms",
    "lint_function",
    "lint_loop_bar_war",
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


_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", flags=re.S)
_NON_NL_RE = re.compile(r"[^\n]+")


def _strip_comments_preserve_lines(text: str) -> str:
    """Strip ``// ...`` and ``/* ... */`` comments in one pass while keeping exact 1-based line numbers."""
    if "/*" not in text and "//" not in text:
        return text
    return _COMMENT_RE.sub(lambda m: _NON_NL_RE.sub(lambda s: " " * len(s.group(0)), m.group(0)), text)


def _split_functions_with_meta(text: str):
    """Yield ``(kind, name, body_lines, header_line_1based, body_start_line_1based)`` preserving line numbers."""
    clean = _strip_comments_preserve_lines(text) if ("/*" in text or "//" in text) else text
    lines = clean.splitlines()
    i = 0
    while i < len(lines):
        m = FUNC_HEAD_RE.match(lines[i])
        if not m:
            i += 1
            continue
        kind, name = m.group(1), m.group(2)
        header_line = i + 1
        j = i
        while j < len(lines) and "{" not in lines[j]:
            if lines[j].strip().endswith(";"):
                break
            j += 1
        if j >= len(lines) or "{" not in lines[j]:
            i = j + 1
            continue
        body_start_line = j + 1
        first = lines[j][lines[j].index("{"):]
        depth = first.count("{") - first.count("}")
        body = [first]
        k = j
        while depth > 0 and k + 1 < len(lines):
            k += 1
            depth += lines[k].count("{") - lines[k].count("}")
            body.append(lines[k])
        yield kind, name, body, header_line, body_start_line
        i = k + 1


def _split_functions_with_lines(text: str):
    """Yield ``(name, body_lines, header_line_1based, body_start_line_1based)`` preserving line numbers."""
    for _kind, name, body, header_line, body_start_line in _split_functions_with_meta(text):
        yield name, body, header_line, body_start_line


def _instruction_line_numbers(body: list[str], body_start_line: int) -> list[int]:
    """Return 1-based PTX line numbers parallel to ``instructions(body)``."""
    lines = (
        _strip_comments_preserve_lines("\n".join(body)).splitlines()
        if any("/*" in ln or "//" in ln for ln in body)
        else body
    )
    out: list[int] = []
    for offset, raw in enumerate(lines):
        ln_no = body_start_line + offset
        ln = raw.strip()
        while ln:
            if ln.startswith("{") or ln.startswith("}"):
                ln = ln[1:].strip()
                continue
            m = LABEL_RE.match(ln)
            if m and not ln.startswith("."):
                out.append(ln_no)
                ln = ln[m.end():].strip()
                continue
            stmt, _, rest = ln.partition(";")
            stmt = stmt.strip()
            if stmt and not stmt.startswith("."):
                out.append(ln_no)
            ln = rest.strip()
            if stmt.count("{") != stmt.count("}"):
                break
    return out


def _attach_line_numbers(
    ins: list[tuple[int, str, str]],
    ins_lines: list[int],
    start_line: int | None,
    results: list[dict],
    releases: list[int],
    forms: dict,
    pdl: dict,
    tcgen05: dict,
    counts: dict,
    mbar_elect: dict,
    barriers: dict,
    bar_war: dict,
    isa: dict,
    anti_hack: dict,
) -> list[int | None]:
    """Attach 1-based PTX line numbers to report items and return line numbers for ``counts['refused']``."""
    def _line_at(idx: int | None) -> int | None:
        if idx is not None and 0 <= idx < len(ins_lines):
            return ins_lines[idx]
        return start_line

    stmt_lines: dict[str, list[int]] = {}
    for idx, (_, kind, stmt) in enumerate(ins):
        if kind == "ins" and idx < len(ins_lines):
            stmt_lines.setdefault(stmt, []).append(ins_lines[idx])

    def _find_stmt_line(stmt: str | None) -> int | None:
        if not stmt:
            return start_line
        hits = stmt_lines.get(stmt)
        return hits[0] if hits else start_line

    def _attach_list(items):
        for v in items:
            if "index" in v:
                v["line_number"] = _line_at(v.get("index"))
            elif v.get("line"):
                v["line_number"] = _find_stmt_line(v.get("line"))
            else:
                v["line_number"] = start_line

    for r_idx, d in zip(releases, results, strict=True):
        d["line_number"] = _line_at(r_idx)

    for key in ("cp_async", "bulk", "proxy_fence", "tensormap"):
        _attach_list(forms.get(key, {}).get("violations", ()))

    _attach_list(pdl.get("violations", ()))
    _attach_list(pdl.get("drain_violations", ()))
    _attach_list(tcgen05.get("violations", ()))
    _attach_list(mbar_elect.get("violations", ()))
    _attach_list(barriers.get("violations", ()))
    _attach_list(bar_war.get("violations", ()))
    _attach_list(isa.get("violations", ()))
    _attach_list(anti_hack.get("violations", ()))

    return [_find_stmt_line(line) for line, _ in counts.get("refused", ())]


def lint_function(
    name,
    body,
    *,
    _start_line=None,
    _body_start_line=None,
    _target=None,
    _func_kind="entry",
):
    """Run all fence, form, count, barrier, PDL, tcgen05, ISA, anti-hack, and PTX 9.5 lint passes on one function."""
    ins = instructions(body)
    ins_lines = _instruction_line_numbers(body, _body_start_line) if _body_start_line is not None else []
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
    mbar_elect = lint_mbar_elect(ins, defs, cache, blocks, bid, preds)
    barriers = lint_barriers(ins, defs, cache, blocks, bid, preds)
    bar_war = lint_loop_bar_war(ins, defs, cache, blocks, bid, preds)
    pdl = lint_pdl(ins, blocks, preds)
    tcgen05 = lint_tcgen05(ins, blocks, bid, preds, len(full), defs=defs, cache=cache)
    isa = lint_isa(name, ins, target=_target)
    anti_hack = lint_anti_hack(_func_kind, ins, blocks, bid, preds)
    count_refused_lines: list[int | None] = []
    if ins_lines or _start_line is not None:
        count_refused_lines = _attach_line_numbers(
            ins,
            ins_lines,
            _start_line,
            results,
            releases,
            forms,
            pdl,
            tcgen05,
            counts,
            mbar_elect,
            barriers,
            bar_war,
            isa,
            anti_hack,
        )
    ptx95 = {
        "bulk_wait_sync_restrict": sum(
            1
            for _, k, st in ins
            if k == "ins" and BULK_WAIT_RESTRICT.match(opcode(st)[0]) and "sync_restrict" in opcode(st)[0]
        ),
        "fence_alias": sum(1 for _, k, st in ins if k == "ins" and FENCE_ALIAS.match(opcode(st)[0])),
        "locality_sregs": sum(len(PTX95_LOCALITY_SREG.findall(st)) for _, k, st in ins if k == "ins"),
    }
    rep = {
        "function": name,
        "kind": _func_kind,
        "target": _target,
        "refill_barriers": len(full),
        "empty_barriers": len(empty),
        "releases": len(releases),
        "fenced": sum(x["fenced"] for x in results),
        "warp_synced": sum(x["warp_sync"] for x in results),
        "details": results,
        "counts": counts,
        "mbar_elect": mbar_elect,
        "barriers": barriers,
        "bar_war": bar_war,
        "pdl": pdl,
        "tcgen05": tcgen05,
        "isa": isa,
        "anti_hack": anti_hack,
        "ptx95": ptx95,
        **forms,
    }
    if _start_line is not None:
        rep["start_line"] = _start_line
    if count_refused_lines:
        rep["count_refused_lines"] = count_refused_lines
    return rep


def lint_text(text):
    target, _, _ = parse_target(text)
    return [
        lint_function(
            name,
            body,
            _start_line=hdr_ln,
            _body_start_line=body_ln,
            _target=target,
            _func_kind=kind,
        )
        for kind, name, body, hdr_ln, body_ln in _split_functions_with_meta(text)
    ]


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


def reasons(
    reports,
    *,
    require_pdl_entry_wait=False,
    include_pdl_active=False,
    strict=False,
    severity_mode="default",
    pdl_expected=False,
    anti_hack=False,
):
    """Why a kernel is refused: ``[(function, instruction or None, what is missing)]``, empty when it is not."""
    diags = diagnostics(
        reports,
        require_pdl_entry_wait=require_pdl_entry_wait,
        strict=strict,
        include_pdl_active=include_pdl_active,
        severity_mode=severity_mode,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
    )
    return [(d["function"], d["line"], d["message"]) for d in diags if d["severity"] == "error"]


def diagnostics(
    reports,
    *,
    require_pdl_entry_wait: bool = False,
    strict: bool = False,
    source_file: str | None = None,
    include_pdl_active: bool = False,
    severity_mode: str = "default",
    pdl_expected: bool = False,
    anti_hack: bool = False,
) -> list[dict]:
    """Return structured lint findings with stable rule IDs, severities, line numbers, and fixes.

    Each finding is a dict with keys:
      ``rule_id``, ``severity`` (``"error"`` | ``"advice"``), ``function``, ``line``,
      ``line_number`` (1-based line in PTX if recoverable, else ``None``), ``message``, ``fix``,
      and ``source_file``.
    """
    eff_strict = bool(strict or severity_mode == "strict")
    out: list[dict] = []

    def _add(
        rule_id: str,
        fn: str,
        line: str | None,
        line_no: int | None,
        message: str,
        *,
        sev_override: str | None = None,
    ):
        rule = get_rule(rule_id)
        base_sev = sev_override if sev_override is not None else rule.default_severity
        eff_sev = "error" if eff_strict else base_sev
        out.append({
            "rule_id": rule.rule_id,
            "severity": eff_sev,
            "function": fn,
            "line": line,
            "line_number": line_no,
            "message": message,
            "fix": rule.fix,
            "source_file": source_file,
        })

    for r in reports:
        fn = r["function"]
        fn_line = r.get("start_line")

        for v in r["cp_async"]["violations"]:
            _add("SLK-FENCE-003", fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for v in r["bulk"]["violations"]:
            rid = "SLK-FENCE-001" if "fence.proxy.async" in v["missing"] else "SLK-FENCE-003"
            _add(rid, fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for v in r.get("proxy_fence", {}).get("violations", ()):
            _add("SLK-FENCE-005", fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for v in r.get("tensormap", {}).get("violations", ()):
            _add("SLK-FENCE-006", fn, v["line"], v.get("line_number", fn_line), v["missing"])

        pdl = r.get("pdl", {})
        check_pdl = require_pdl_entry_wait or (include_pdl_active and pdl.get("active"))
        if check_pdl:
            if pdl.get("violations"):
                for v in pdl["violations"]:
                    rid = "SLK-PDL-002" if "after griddepcontrol.launch_dependents" in v["missing"] else "SLK-PDL-001"
                    _add(rid, fn, v["line"], v.get("line_number", fn_line), v["missing"])
            elif require_pdl_entry_wait and pdl.get("waits", 0) == 0:
                _add("SLK-PDL-001", fn, None, fn_line, "griddepcontrol.wait missing in entry-wait PDL kernel")
        if include_pdl_active and pdl.get("active"):
            for v in pdl.get("drain_violations", ()):
                _add("SLK-PDL-003", fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for d in r["details"]:
            if d["missing"]:
                _add("SLK-FENCE-001", fn, d["line"], d.get("line_number", fn_line), d["missing"])
            elif not d.get("warp_sync", True):
                _add(
                    "SLK-FENCE-002",
                    fn,
                    d["line"],
                    d.get("line_number", fn_line),
                    "bar.warp.sync between fence.proxy.async and this stage release",
                )

        refused_lines = r.get("count_refused_lines") or []
        for idx, (line, why) in enumerate(r.get("counts", {}).get("refused", [])):
            rid = "SLK-COUNT-001" if why.startswith("expect_tx byte count") else "SLK-COUNT-002"
            ln_no = refused_lines[idx] if idx < len(refused_lines) else fn_line
            _add(rid, fn, line, ln_no, why)

        for v in r.get("mbar_elect", {}).get("violations", ()):
            _add(v.get("rule_id", "SLK-MBAR-001"), fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for v in r.get("barriers", {}).get("violations", ()):
            _add(v.get("rule_id", "SLK-BAR-001"), fn, v["line"], v.get("line_number", fn_line), v["missing"])

        for v in r.get("bar_war", {}).get("violations", ()):
            _add(v.get("rule_id", "SLK-BAR-002"), fn, v["line"], v.get("line_number", fn_line), v["missing"])

        tc5 = r.get("tcgen05", {})
        if tc5.get("active") or tc5.get("violations"):
            for v in tc5.get("violations", []):
                rid = classify_tcgen05_rule(v["missing"], v.get("rule_id"))
                sev_override = v.get("severity_override")
                # SLK-TCGEN05-005 defaults to advice across BOTH missing & order subkinds
                # (escalating to error under strict=True / severity_mode="strict")
                if rid == "SLK-TCGEN05-005" and sev_override is None:
                    sev_override = "advice"
                _add(
                    rid,
                    fn,
                    v["line"],
                    v.get("line_number", fn_line),
                    v["missing"],
                    sev_override=sev_override,
                )

        for v in r.get("isa", {}).get("violations", ()):
            _add(
                v.get("rule_id", "SLK-ISA-001"),
                fn,
                v["line"],
                v.get("line_number", fn_line),
                v["missing"],
                sev_override=v.get("severity_override"),
            )

        if pdl_expected and pdl.get("waits", 0) == 0:
            _add(
                "SLK-ISA-001",
                fn,
                None,
                fn_line,
                "griddepcontrol.wait missing despite --pdl-expected (silently compiled-out PDL hazard)",
            )

        if anti_hack:
            for v in r.get("anti_hack", {}).get("violations", ()):
                _add(v["rule_id"], fn, v["line"], v.get("line_number", fn_line), v["missing"])

        tc5_commits = tc5.get("commits", 0) if tc5.get("active") else 0
        if (
            r["refill_barriers"]
            and not r["releases"]
            and not tc5_commits
            and (not r["bulk"]["fills"] or r["bulk"]["ring_refills"])
        ):
            _add(
                "SLK-FENCE-004",
                fn,
                None,
                fn_line,
                "no release recognised for the refilled stage: the producer's "
                "mbarrier.try_wait on the empty barrier or the consumers' mbarrier.arrive is missing",
            )

    return out


def verdict(
    reports,
    *,
    require_pdl_entry_wait=False,
    strict=False,
    include_pdl_active=False,
    severity_mode="default",
    pdl_expected=False,
    anti_hack=False,
):
    """'pass' (every refilled stage released after a fence, every plain cp.async tile and 1-D bulk fill ordered),
    'fail', or 'vacuous' (no refilled stage, no staged copy).

    When ``require_pdl_entry_wait=True`` (for ``pdl=True`` kernels whose contract requires waiting on predecessor
    writes before any global memory read), refuses any function lacking an unpredicated ``griddepcontrol.wait``
    before its first global read (``ld.*.global`` / ``cp.async.*.global``).

    When ``include_pdl_active=True``, kernels that actively emit ``griddepcontrol.*`` instructions are
    also checked for ``SLK-PDL-001`` / ``SLK-PDL-002`` / ``SLK-PDL-003`` violations without requiring
    ``require_pdl_entry_wait``.

    When ``strict=True`` (or ``severity_mode="strict"``), advisory findings (such as ``SLK-FENCE-002``,
    ``SLK-TCGEN05-005``, ``SLK-TCGEN05-007``, and ``cutlass`` symbol spill warnings) escalate to ``'fail'``.
    """
    diags = diagnostics(
        reports,
        require_pdl_entry_wait=require_pdl_entry_wait,
        strict=strict,
        include_pdl_active=include_pdl_active,
        severity_mode=severity_mode,
        pdl_expected=pdl_expected,
        anti_hack=anti_hack,
    )
    if any(d["severity"] == "error" for d in diags):
        return "fail"
    tc5_active = any(r.get("tcgen05", {}).get("active") for r in reports)
    refill = sum(r["refill_barriers"] for r in reports)
    cps = sum(r["cp_async"]["fills"] for r in reports)
    bulk = sum(r["bulk"]["fills"] + r["bulk"].get("stores", 0) for r in reports)
    proxy_ops = sum(r.get("proxy_fence", {}).get("async_ops", 0) for r in reports)
    tmap_ops = sum(r.get("tensormap", {}).get("updates", 0) for r in reports)
    if refill == 0 and cps == 0 and bulk == 0 and not tc5_active and proxy_ops == 0 and tmap_ops == 0:
        return "vacuous"
    return "pass"
