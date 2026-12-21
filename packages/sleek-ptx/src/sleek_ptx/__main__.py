# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The ``sleek-ptx`` command: lint, fingerprint, diff and inspect compiled GPU kernels.

Exit status: 0 when every file was read (and, for ``lint``, none failed); 1 when ``lint`` failed a file;
2 for a usage error, a file that cannot be read, or a missing CUDA tool.
"""

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

from . import __version__
from .fence_lint import lint_text, reasons, verdict
from .ptx_fingerprint import bag_diff, fingerprint
from .sass_stats import inspect_object, inspect_symbols


def _lint(args):
    rc = 0
    for f in args.files:
        with open(f) as fh:
            reps = lint_text(fh.read())
        v = verdict(reps, require_pdl_entry_wait=args.pdl_entry_wait)
        why = reasons(reps, require_pdl_entry_wait=args.pdl_entry_wait)
        rc |= v == "fail"
        if args.json:
            print(json.dumps({"file": f, "verdict": v, "missing": [w for _, _, w in why], "functions": reps}))
        else:
            for r in reps:
                print(f"[lint] {f}: {r['function'][:60]}: refills {r['refill_barriers']}, empty barriers "
                      f"{r['empty_barriers']}, releases {r['releases']}, fenced {r['fenced']}, "
                      f"fence+warp-sync {r['warp_synced']}")
            for fn, line, w in why:
                print(f"[lint] {f}: {fn[:40]}: missing {w}" + (f" (at: {line[:90]})" if line else ""))
            print(f"[lint] {f}: {v.upper()}")
    return int(rc)


def _json_safe(fp):
    """The fingerprint with its register declarations keyed by text ("b32<96>") instead of (type, count) pairs."""
    return OrderedDict((name, OrderedDict((k, {f"{t}<{n}>": c for (t, n), c in v.items()} if k == "regs" else v)
                                          for k, v in f.items())) for name, f in fp.items())


def _fingerprint(args):
    out = OrderedDict((p, fingerprint(p)) for p in args.files)
    if args.json:
        print(json.dumps(OrderedDict((p, _json_safe(f)) for p, f in out.items()), indent=1))
        return 0
    for p, funcs in out.items():
        print(f"== {p}")
        for name, fp in funcs.items():
            short = name if len(name) <= 60 else name[:28] + "..." + name[-28:]
            nz = {k: v for k, v in fp["classes"].items() if v}
            print(f"  {fp['kind']} {short}: total={fp['total']} raw={fp['hash_raw']} "
                  f"norm={fp['hash_norm']} bag={fp['hash_bag']}")
            print(f"    {nz}")
            if fp["mbarrier_ops"]:
                print(f"    mbarrier: {fp['mbarrier_ops']}")
    return 0


def _diff(args):
    bag_diff(args.a, args.b, args.limit)
    return 0


def _sass(args):
    try:
        out = {f: inspect_object(f, with_sass=not args.no_sass, with_symbols=args.symbols) for f in args.files}
    except (FileNotFoundError, RuntimeError) as e:
        print(f"sleek-ptx sass: error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for f, rep in out.items():
        t = rep["tracked"]
        print(
            f"{Path(f).name}: elfs={rep['device_elfs']} REG={rep['max_reg']} STACK={rep['max_stack']} "
            f"insns={rep['total_instructions']} UTCHMMA={t['UTCHMMA']} UTMALDG={t['UTMALDG']} "
            f"UTMASTG={t['UTMASTG']} LDTM={t['LDTM']} ELECT={t['ELECT']} BAR={t['BAR']} SYNCS={t['SYNCS']} FENCE={t['FENCE']}"
        )
    return 0


def _symbols(args):
    try:
        out = {f: inspect_symbols(f) for f in args.files}
    except (FileNotFoundError, RuntimeError) as e:
        print(f"sleek-ptx symbols: error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    for f, rep in out.items():
        print(f"{Path(f).name}: elfs={rep['device_elfs']} symbols={rep['symbol_count']} entries={rep['entry_kernels']}")
        for s in rep["symbols"]:
            print(f"  {s['type']:7s} {s['bind']:7s} {s['section']:16s} {s['name']}")
    return 0


def parser():
    p = argparse.ArgumentParser(
        prog="sleek-ptx",
        description="Check the PTX and the device code of compiled GPU kernels. Standard library only; "
                    "'sass' also needs the CUDA tools cuobjdump and nvdisasm on PATH.",
        epilog="Exit status: 0 ok; 1 a lint verdict is FAIL; 2 usage error, unreadable file or missing tool.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("lint", help="fence lint: is every refilled shared-memory stage released safely?",
                       description="Lint PTX files. Prints the counters per function and a verdict per file: "
                                   "PASS, FAIL or VACUOUS (nothing asynchronous to check).")
    s.add_argument("files", nargs="+", metavar="FILE.ptx")
    s.add_argument("--json", action="store_true", help="one JSON object per file")
    s.add_argument("--pdl-entry-wait", action="store_true",
                   help="also require an unpredicated griddepcontrol.wait before the first global read")
    s.set_defaults(run=_lint)

    s = sub.add_parser("fingerprint", help="instruction classes and raw, norm and bag hashes per function",
                       description="Fingerprint PTX files: per function, instruction classes and three hashes "
                                   "(raw text; normalised names and registers; multiset of instructions).")
    s.add_argument("files", nargs="+", metavar="FILE.ptx")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.set_defaults(run=_fingerprint)

    s = sub.add_parser("diff", help="the instructions two PTX files (or folders of them) do not share",
                       description="Multiset difference of the normalised instructions of every kernel entry "
                                   "in A and in B, register numbers erased.")
    s.add_argument("a", metavar="A")
    s.add_argument("b", metavar="B")
    s.add_argument("--limit", type=int, default=25, help="lines shown per side (default 25)")
    s.set_defaults(run=_diff)

    s = sub.add_parser("sass", help="registers, stack and SASS instruction counts of a compiled object",
                       description="Inspect the CUDA device code embedded in an object (.o, .so, .cubin).")
    s.add_argument("files", nargs="+", metavar="FILE")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.add_argument("--no-sass", action="store_true", help="resource usage only; does not need nvdisasm")
    s.add_argument("--symbols", action="store_true", help="also parse CUDA 13.5 cuobjdump --dump-elf-symbols")
    s.set_defaults(run=_sass)

    s = sub.add_parser("symbols", help="human-readable ELF symbol table of a compiled CUDA object (CUDA 13.5+)",
                       description="Inspect embedded CUDA device ELF symbols via cuobjdump --dump-elf-symbols.")
    s.add_argument("files", nargs="+", metavar="FILE")
    s.add_argument("--json", action="store_true", help="the whole result as JSON")
    s.set_defaults(run=_symbols)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    paths = getattr(args, "files", None) or [args.a, args.b]
    for f in paths:
        ok = os.path.exists(f) if args.command == "diff" else os.path.isfile(f)
        if not ok:
            p.error(f"{args.command}: no such file: {f}")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
