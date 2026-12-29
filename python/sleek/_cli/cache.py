# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-6 CLI for Sleek's unified CAS store: ``sleek cache {status,gc,push,pull,export,import}``."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from sleek._cas import CasStore, pull_from_tier, push_to_tier, tier_from_uri


def register_cache_parser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the ``cache`` subcommand group on an existing CLI parser."""
    p = subparsers.add_parser("cache", help="Manage Sleek's unified two-level content-addressed artifact store.")
    sub = p.add_subparsers(dest="cache_cmd", required=True)

    p_st = sub.add_parser("status", help="Show CAS entry counts, blob bytes, and legacy cache sizes.")
    p_st.add_argument("--root", type=Path, default=None)
    p_st.add_argument("--no-legacy", action="store_true")
    p_st.add_argument("--json", dest="json_out", action="store_true")

    p_gc = sub.add_parser("gc", help="Run generation + age + LRU garbage collection on CAS.")
    p_gc.add_argument("--root", type=Path, default=None)
    p_gc.add_argument("--max-bytes", type=int, default=None)
    p_gc.add_argument("--max-gib", type=float, default=None)
    p_gc.add_argument("--max-days", type=float, default=None)
    p_gc.add_argument("--keep-generations", type=int, default=None)
    p_gc.add_argument("--dry-run", action="store_true")
    p_gc.add_argument("--json", dest="json_out", action="store_true")

    p_push = sub.add_parser("push", help="Push a closed set of CAS entries/blobs to a remote tier.")
    p_push.add_argument("uri", help="Target tier URI (file://, modal://<vol>[/<pfx>], http(s)://, s3://).")
    p_push.add_argument("--root", type=Path, default=None)
    p_push.add_argument("--target", default=None)
    p_push.add_argument("--record", type=Path, default=None)
    p_push.add_argument("--key", action="append", default=[])
    p_push.add_argument("--json", dest="json_out", action="store_true")

    p_pull = sub.add_parser("pull", help="Pull CAS entries/blobs from a remote tier with SHA-256 verification.")
    p_pull.add_argument("uri", help="Source tier URI (file://, modal://<vol>[/<pfx>], http(s)://, s3://).")
    p_pull.add_argument("--root", type=Path, default=None)
    p_pull.add_argument("--record", type=Path, default=None)
    p_pull.add_argument("--key", action="append", default=[])
    p_pull.add_argument("--json", dest="json_out", action="store_true")

    p_exp = sub.add_parser("export", help="Export a self-contained CAS closure tarball.")
    p_exp.add_argument("out", type=Path, help="Output .tar.gz path.")
    p_exp.add_argument("--closure", action="store_true", help="Include full L1+L2+blob closure.")
    p_exp.add_argument("--root", type=Path, default=None)
    p_exp.add_argument("--target", default=None)
    p_exp.add_argument("--record", type=Path, default=None)
    p_exp.add_argument("--key", action="append", default=[])
    p_exp.add_argument("--json", dest="json_out", action="store_true")

    p_imp = sub.add_parser("import", help="Import a CAS closure tarball with SHA-256 verification.")
    p_imp.add_argument("archive", type=Path)
    p_imp.add_argument("--root", type=Path, default=None)
    p_imp.add_argument("--json", dest="json_out", action="store_true")

    return p


def _emit(rep: dict, *, json_out: bool, label: str) -> None:
    if json_out:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(f"[sleek cache {label}] " + " ".join(f"{k}={v}" for k, v in rep.items() if k != "legacy"))
        leg = rep.get("legacy")
        if isinstance(leg, dict):
            for name, info in sorted(leg.items()):
                mb = info["size_bytes"] / (1024 * 1024)
                print(f"  {name:16s} {mb:8.2f} MiB  files={info['files']}  path={info['path']}")


def dispatch(args: argparse.Namespace) -> int:
    store = CasStore(args.root)
    cmd = args.cache_cmd
    if cmd == "status":
        rep = store.status(include_legacy=not args.no_legacy)
        _emit(rep, json_out=args.json_out, label="status")
        return 0
    if cmd == "gc":
        max_b = args.max_bytes
        if max_b is None and args.max_gib is not None:
            max_b = int(float(args.max_gib) * (1024**3))
        rep = store.gc(
            max_bytes=max_b,
            max_age_days=args.max_days,
            keep_generations=args.keep_generations,
            dry_run=bool(args.dry_run),
        )
        _emit(rep, json_out=args.json_out, label="gc")
        return 0
    if cmd == "push":
        tier = tier_from_uri(args.uri)
        rep = push_to_tier(
            store,
            tier,
            l1_keys=(args.key or None),
            target=args.target,
            record_path=args.record,
        )
        _emit(rep, json_out=args.json_out, label="push")
        return 0
    if cmd == "pull":
        tier = tier_from_uri(args.uri)
        rep = pull_from_tier(
            store,
            tier,
            l1_keys=(args.key or None),
            record_path=args.record,
        )
        _emit(rep, json_out=args.json_out, label="pull")
        return 0 if not rep.get("missing") else 1
    if cmd == "export":
        rep = store.export_closure(
            args.out,
            l1_keys=(args.key or None),
            target=args.target,
            record_path=args.record,
        )
        _emit(rep, json_out=args.json_out, label="export")
        return 0
    if cmd == "import":
        rep = store.import_closure(args.archive)
        _emit(rep, json_out=args.json_out, label="import")
        return 0
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sleek")
    sub = ap.add_subparsers(dest="top", required=True)
    register_cache_parser(sub)
    args = ap.parse_args(["cache", *(argv if argv is not None else [])])
    return dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
