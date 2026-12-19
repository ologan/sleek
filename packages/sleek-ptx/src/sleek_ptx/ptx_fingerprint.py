# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Structural PTX fingerprint.  Standard library only.

For every ``.entry`` / ``.func`` in a PTX file it reports:
  * instruction counts by class (see CLASSES), plus the total;
  * three hashes, from strictest to loosest:
      raw    -- the function text with comments and blank lines stripped;
      norm   -- additionally with names normalised: the function's own name, called
                functions and global symbols -> S<n>, labels -> L<n>, virtual registers
                renumbered per register class in order of first use (%r17 -> %r<k>), and
                hex/decimal literals kept (they carry tile sizes and byte counts);
      bag    -- the sorted multiset of normalised instruction lines: equal ``bag`` but
                different ``norm`` means the same instructions in a different order.
Two compiles whose ``norm`` hashes match differ only in names; equal class counts with a
different ``bag`` mean operand-level changes (e.g. addressing) with the same mix.

Usage:
  sleek-ptx fingerprint FILE.ptx [FILE2.ptx ...] [--json]
  sleek-ptx diff A.ptx B.ptx        (instruction-multiset difference, registers erased)
"""

import hashlib
import re
from collections import Counter, OrderedDict

# (class name, regex on the opcode with predicate guard removed)
CLASSES = [
    ("mma.sync", r"^mma\.sync\b"),
    ("ldmatrix", r"^ldmatrix\b"),
    ("stmatrix", r"^stmatrix\b"),
    ("ld.shared", r"^ld\.shared\b|^ld\.[a-z.:]*shared"),
    ("st.shared", r"^st\.shared\b|^st\.[a-z.:]*shared"),
    ("ld.global", r"^ld\.global\b|^ld\.[a-z.:]*global"),
    ("st.global", r"^st\.global\b|^st\.[a-z.:]*global"),
    ("cp.async.bulk.tensor", r"^cp\.async\.bulk\.tensor\b"),
    ("cp.async.bulk(other)", r"^cp\.async\.bulk\.(?!tensor)"),
    ("cp.async(non-bulk)", r"^cp\.async\.(?!bulk)"),
    ("mbarrier.*", r"^mbarrier\."),
    ("shfl.sync", r"^shfl\.sync\b"),
    ("bar/barrier", r"^(bar|barrier)\.(sync|arrive|red|cta)"),
    ("setmaxnreg", r"^setmaxnreg\b"),
    ("cvt", r"^cvt\b|^cvt\."),
    ("fence", r"^fence\b|^fence\."),
    ("elect.sync", r"^elect\.sync\b"),
    ("prefetch.tensormap", r"^prefetch\.(tensormap|global\.tensormap)|^prefetch\.[a-z.:]*tensormap"),
    ("bra", r"^bra\b|^bra\."),
    ("call", r"^call\b"),
]
_CLASS_RE = [(n, re.compile(p)) for n, p in CLASSES]

_FUNC_HEAD = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+|\.extern\s+)*\.(entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)")
# A label is a bare identifier followed by a single ':' -- not "shared::cta" inside an opcode
# (an earlier version matched that and silently dropped every instruction with a :: qualifier).
_LABEL = re.compile(r"^\s*([$\w]+):(?!:)")
_REG = re.compile(r"%([a-z]+)(\d+)\b")
_IDENT = re.compile(r"\b([A-Za-z_$][\w$]*)\b")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return "\n".join(l.split("//", 1)[0].rstrip() for l in text.splitlines())


def split_functions(text):
    """Yield (kind, name, body_lines) for every .entry/.func; body = text between braces."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = _FUNC_HEAD.match(lines[i])
        if not m:
            i += 1
            continue
        kind, name = m.group(1), m.group(2)
        # find the opening brace (after the parameter list), then match braces
        j = i
        while j < len(lines) and "{" not in lines[j]:
            if lines[j].strip().endswith(";") and j > i:  # a declaration (prototype), no body
                break
            j += 1
        if j >= len(lines) or "{" not in lines[j]:
            i = j + 1
            continue
        depth, body = 0, []
        k = j
        while k < len(lines):
            depth += lines[k].count("{") - lines[k].count("}")
            body.append(lines[k])
            if depth == 0:
                break
            k += 1
        yield kind, name, body
        i = k + 1


def opcode_of(stmt):
    s = stmt.strip()
    s = re.sub(r"^@!?%\w+\s+", "", s)  # predicate guard
    return s.split(None, 1)[0].rstrip(";") if s else ""


def statements(body):
    """Instruction statements (no directives, labels or braces), one per ';'."""
    out = []
    for line in body:
        line = line.strip()
        if not line or line in ("{", "}"):
            continue
        lm = _LABEL.match(line)
        if lm:
            line = line[lm.end():].strip()
            if not line:
                continue
        for st in line.split(";"):
            st = st.strip().strip("{}").strip()
            if not st or st.startswith("."):
                continue
            out.append(st)
    return out


def normalise(body, own_name, global_names):
    regmap, labmap, symmap = {}, {}, {own_name: "S0"}
    per_class = {}      # registers numbered so far per class: each new one takes the next (a count per new register was quadratic)
    out = []

    def reg(m):
        key = (m.group(1), m.group(2))
        if key not in regmap:
            regmap[key] = per_class.get(key[0], 0)
            per_class[key[0]] = regmap[key] + 1
        return f"%{m.group(1)}{regmap[key]}"

    for line in body:
        line = line.strip()
        if not line:
            continue
        lm = _LABEL.match(line)
        if lm and lm.group(1) not in labmap:
            labmap[lm.group(1)] = f"L{len(labmap)}"
        out.append(line)
    # second pass: label uses can precede definitions
    for line in body:
        for tok in re.findall(r"\$L__[\w$]+|\bLBB[\w$]+", line):
            labmap.setdefault(tok, f"L{len(labmap)}")
    # Kernel parameters (<own name>_param_<i>) are renumbered by first use, like registers: two
    # kernels whose unused parameters differ then compare equal on the parameters they read.
    parmap = {}
    par_re = re.compile(re.escape(own_name) + r"_param_(\d+)")

    def par(m):
        parmap.setdefault(m.group(1), len(parmap))
        return f"P{parmap[m.group(1)]}"

    res = []
    for line in out:
        line = par_re.sub(par, line)
        line = _REG.sub(reg, line)
        for k, v in labmap.items():
            line = line.replace(k, v)

        def ident(m):
            w = m.group(1)
            if w in symmap:
                return symmap[w]
            if w in global_names:
                symmap[w] = f"S{len(symmap)}"
                return symmap[w]
            return w

        res.append(_IDENT.sub(ident, line))
    return res


def h(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def fingerprint(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        raw_text = fh.read()
    text = strip_comments(raw_text)
    funcs = list(split_functions(text))
    global_names = {name for _, name, _ in funcs}
    global_names |= set(re.findall(r"^\s*\.(?:global|shared|const|extern)\b[^;]*?\b([A-Za-z_$][\w$]*)\s*(?:\[|;)",
                                   text, flags=re.M))
    result = OrderedDict()
    for kind, name, body in funcs:
        stmts = statements(body)
        counts = Counter()
        for st in stmts:
            op = opcode_of(st)
            for cname, rx in _CLASS_RE:
                if rx.search(op):
                    counts[cname] += 1
                    break
        mb = Counter(opcode_of(s) for s in stmts if opcode_of(s).startswith("mbarrier."))
        norm = normalise(body, name, global_names)
        norm_stmts = statements(norm)
        result[name] = OrderedDict(
            kind=kind,
            total=len(stmts),
            classes=OrderedDict((c, counts.get(c, 0)) for c, _ in CLASSES),
            mbarrier_ops=dict(sorted(mb.items())),
            regs=dict(sorted(Counter(re.findall(r"\.reg\s+\.(\w+)\s+%\w+<(\d+)>", "\n".join(body))).items())),
            hash_raw=h([l.strip() for l in body if l.strip()]),
            hash_norm=h(norm),
            hash_bag=h(sorted(norm_stmts)),
        )
    return result


def bag_diff(path_a, path_b, limit=25, *, return_counts=False):
    """Multiset difference of normalised instruction lines across every `.entry` in A and B
    (accepts a `.ptx` file or a directory of `.ptx` files), with register numbers erased."""
    import glob as _glob
    import os as _os

    def _ptx_list(p):
        if _os.path.isdir(p):
            return sorted(_glob.glob(_os.path.join(p, "*.ptx")))
        return [p]

    def bag(path):
        c = Counter()
        for fpath in _ptx_list(path):
            with open(fpath, encoding="utf-8", errors="replace") as fh:
                text = strip_comments(fh.read())
            funcs = list(split_functions(text))
            names = {n for _, n, _ in funcs}
            entries = [(n, body) for kind, n, body in funcs if kind == "entry"]
            if not entries and funcs:
                entries = [(funcs[0][1], funcs[0][2])]
            for name, body in entries:
                c.update(re.sub(r"%([a-z]+)\d+", r"%\1", s) for s in statements(normalise(body, name, names)))
        return c

    a, b = bag(path_a), bag(path_b)
    only_a, only_b = a - b, b - a
    if return_counts:
        return only_a, only_b
    print(f"only in A ({sum(only_a.values())} lines):")
    for line, c in only_a.most_common(limit):
        print(f"  {c:4d}  {line}")
    print(f"only in B ({sum(only_b.values())} lines):")
    for line, c in only_b.most_common(limit):
        print(f"  {c:4d}  {line}")
