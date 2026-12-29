# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI command for ``sleek bisect {snapshot,compare,run}``."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from .bench import load_callable_spec

__all__ = ["add_bisect_subparser", "cmd_bisect"]


def _load_inputs(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    with np.load(path, allow_pickle=False) as data:
        return {k: np.ascontiguousarray(data[k]) for k in data.files}


def add_bisect_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "bisect",
        help="Bit-exact snapshot & first-divergent-node bisect across configs, targets, or commits",
    )
    bsub = p.add_subparsers(dest="bisect_action", required=True)

    sn = bsub.add_parser("snapshot", help="Capture per-node output digests and bits into a .npz snapshot")
    sn.add_argument("spec", metavar="MOD.py::FN", help="StepGraph, node list, or callable to snapshot")
    sn.add_argument("--inputs", default=None, metavar="INPUTS.npz", help="Input tensors (.npz)")
    sn.add_argument("--out", required=True, metavar="SNAP.npz", help="Destination snapshot path")
    sn.add_argument("--name", default="", help="Snapshot label")
    sn.add_argument("--target", default=None, help="Target metadata label")
    sn.add_argument("--no-bits", action="store_true", help="Store SHA-256 digests only (omit raw arrays)")

    cp = bsub.add_parser("compare", help="Compare two saved snapshot .npz files to find first divergent node")
    cp.add_argument("snap_a", metavar="SNAP_A.npz")
    cp.add_argument("snap_b", metavar="SNAP_B.npz")
    cp.add_argument("--linear", action="store_true", help="Use linear scan instead of binary search")
    cp.add_argument("--json", action="store_true", help="Emit JSON report")

    rn = bsub.add_parser("run", help="Run two specs on identical inputs and bisect the first divergent node")
    rn.add_argument("spec_a", metavar="MOD_A.py::FN")
    rn.add_argument("spec_b", metavar="MOD_B.py::FN")
    rn.add_argument("--inputs", default=None, metavar="INPUTS.npz", help="Input tensors (.npz)")
    rn.add_argument("--save-dir", default=None, help="Optional directory to persist snap_a.npz & snap_b.npz")
    rn.add_argument("--linear", action="store_true", help="Use linear scan instead of binary search")
    rn.add_argument("--json", action="store_true", help="Emit JSON report")

    return p


def cmd_bisect(args: argparse.Namespace) -> int:
    from sleek import bisect as _bisect

    action = args.bisect_action
    if action == "snapshot":
        lbl, obj = load_callable_spec(args.spec, require_callable=False)
        inputs = _load_inputs(args.inputs)
        snap = _bisect.snapshot(
            obj,
            inputs,
            args.out,
            name=args.name or lbl,
            target=args.target,
            save_bits=not bool(args.no_bits),
        )
        print(f"[bisect snapshot] saved {len(snap.nodes)} node(s) -> {args.out}")
        return 0

    if action == "compare":
        rep = _bisect.compare_snapshots(
            args.snap_a,
            args.snap_b,
            binary_search=not bool(args.linear),
        )
        if args.json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(rep.explain())
        return 0 if rep.exact_match else 1

    if action == "run":
        la, obj_a = load_callable_spec(args.spec_a, require_callable=False)
        lb, obj_b = load_callable_spec(args.spec_b, require_callable=False)
        inputs = _load_inputs(args.inputs)
        rep = _bisect.bisect(
            obj_a,
            obj_b,
            inputs,
            label_a=la,
            label_b=lb,
            binary_search=not bool(args.linear),
            save_dir=args.save_dir,
        )
        if args.json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(rep.explain())
        return 0 if rep.exact_match else 1

    raise ValueError(f"Unknown bisect action: {action!r}")
