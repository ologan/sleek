# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI command for ``sleek probe show <run.npz>``."""
from __future__ import annotations

import argparse
import json

__all__ = ["add_probe_subparser", "cmd_probe"]


def add_probe_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "probe",
        help="Inspect saved in-graph numerics telescope snapshots (.npz)",
    )
    psub = p.add_subparsers(dest="probe_action", required=True)
    sh = psub.add_parser("show", help="Print per-tensor amax, NaN/Inf, saturation, underflow, and exponent histograms")
    sh.add_argument("path", metavar="RUN.npz", help="Path to ProbeRing .npz file")
    sh.add_argument("--top", type=int, default=20, help="Maximum recent records to display (default: 20)")
    sh.add_argument("--tensor", default=None, help="Filter to a single tensor name")
    sh.add_argument("--alerts", action="store_true", help="Show only records with NaN/Inf/saturation alerts")
    sh.add_argument("--json", action="store_true", help="Emit JSON records")
    return p


def cmd_probe(args: argparse.Namespace) -> int:
    from sleek import probe as _probe

    action = args.probe_action
    if action != "show":
        raise ValueError(f"Unknown probe action: {action!r}")
    ring = _probe.load_npz(args.path)
    recs = ring.records(tensor_name=args.tensor, only_alerts=bool(args.alerts))
    if args.json:
        print(
            json.dumps(
                {
                    "capacity": ring.capacity,
                    "slots": list(ring.slot_names),
                    "records": [r.to_dict() for r in recs],
                },
                indent=2,
            )
        )
        return 0
    print(_probe.show(ring, top=int(args.top), tensor_name=args.tensor, only_alerts=bool(args.alerts)))
    return 0
