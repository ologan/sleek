# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Evidence ids: ``[ev:<id>]`` in a plan reason, a comment or a document names the file
``evidence/<id>.md``.  ``python -m sleek.dsl evidence`` writes evidence/INDEX.md (every id, its label and claim,
and everything that cites it: plan fields by name, files by path); ``--check`` fails if INDEX.md is stale
or a citation names no file.  Pure Python; the catalog is passed in."""
import os
import re

CITE = re.compile(r"\[ev:([a-z0-9-]+)\]")


def _root():
    from .paths import ROOT                  # Sleek: the repository root
    return ROOT


def files_citing(root):
    """{id: [relative paths]} over the package's text files (evidence/ itself excluded)."""
    from .paths import TREE
    out = {}
    for d, dirs, files in (w for t in TREE if t != "evidence"                 # Sleek: the package's files only
                           for w in os.walk(os.path.join(root, t))):
        dirs[:] = sorted(x for x in dirs if not x.startswith((".", "__")) and x not in ("build", "evidence"))
        for f in sorted(files):
            if not f.endswith((".py", ".md", ".txt", ".json")):
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            if rel.startswith("reference" + os.sep) or rel.startswith(os.path.join("tests", "dsl", "explain")) \
                    or rel.startswith(os.path.join("examples", "dsl", "explain")):
                continue                     # generated text: cited through the plan fields below
            for m in set(CITE.findall(open(p, encoding="utf-8", errors="replace").read())):
                out.setdefault(m, []).append(rel)
    return out


def fields_citing(catalog):
    """{id: sorted plan field names} over every catalog program's plan."""
    out = {}
    if catalog is None:
        return out
    from .plan.core import make_plan
    for n in catalog.names():
        for name, f in make_plan(catalog.program(n)).fields:
            for m in CITE.findall(f.why):
                out.setdefault(m, set()).add(re.sub(r"\.(c|q|t|r|pre|main|side|act)\.", ".<x>.", name))
    return {k: sorted(v) for k, v in out.items()}


def _meta(path):
    text = open(path, encoding="utf-8").read()
    label = re.search(r"\*\*Label\.\*\*\s*(.+)", text)
    claim = re.search(r"\*\*Claim\.\*\*\s*(.+?)(\n\n|$)", text, re.S)
    first = lambda s: " ".join(s.split())       # noqa: E731
    lab = first(label.group(1)) if label else "?"
    cl = first(claim.group(1)) if claim else "?"
    return lab, cl


def index_text(catalog, root=None):
    root = root or _root()
    ev = os.path.join(root, "evidence")
    ids = sorted(f[:-3] for f in os.listdir(ev) if f.endswith(".md") and f != "INDEX.md")
    by_file, by_field = files_citing(root), fields_citing(catalog)
    lines = ["# Evidence index", "",
             "Every evidence id, its label, its claim, and what cites it. Written by `python -m sleek.dsl evidence`;",
             "`tests/test_evidence.py` fails if it is stale, if a citation names no file, or if any text in",
             "the package names a path outside it.", "",
             "Each evidence file quotes the lines of the run logs that support its claim and names each log by its",
             "base name; the logs themselves are not shipped. Counts of programs in an evidence file are of the",
             "catalog at the time of that run (it had 24 programs, one since dropped as a duplicate). The",
             "package's own verification runs are kept in baselines/runs/.", ""]
    for i in ids:
        lab, cl = _meta(os.path.join(ev, i + ".md"))
        lines += [f"## {i}", "", f"- label: {lab}", f"- claim: {cl}"]
        fl = by_field.get(i, [])
        lines.append("- plan fields: " + (", ".join(f"`{x}`" for x in fl) if fl else "none"))
        ff = by_file.get(i, [])
        lines.append("- cited in: " + (", ".join(f"`{x}`" for x in ff) if ff else "none"))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def missing(catalog, root=None):
    """Cited ids with no evidence file: [(id, where)]."""
    root = root or _root()
    ev = os.path.join(root, "evidence")
    out = []
    for i, where in sorted(files_citing(root).items()):
        if not os.path.exists(os.path.join(ev, i + ".md")):
            out.append((i, where))
    for i, where in sorted(fields_citing(catalog).items()):
        if not os.path.exists(os.path.join(ev, i + ".md")):
            out.append((i, where))
    return out


def main(catalog, args):
    root = _root()
    path = os.path.join(root, "evidence", "INDEX.md")
    miss = missing(catalog, root)
    for i, where in miss:
        print(f"[evidence] {i}: NO FILE (cited by {where})")
    text = index_text(catalog, root)
    if "--check" in args:
        stale = not os.path.exists(path) or open(path).read() != text
        if stale:
            print("[evidence] evidence/INDEX.md is stale: python -m sleek.dsl evidence")
        return 1 if (stale or miss) else 0
    open(path, "w").write(text)
    print(f"[evidence] wrote evidence/INDEX.md ({text.count(chr(10) + '## ')} ids)")
    return 1 if miss else 0

