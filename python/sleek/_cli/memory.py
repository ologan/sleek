# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI handlers for ``sleek mem show`` (Wave 3 wires this module into ``sleek.__main__``)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def register_memory_parser(sub: Any) -> argparse.ArgumentParser:
    """Attach the ``mem`` subcommand group (``sleek mem show <plan.json>``)."""
    mem_p = sub.add_parser("mem", help="Inspect and visualize Sleek memory slab plans")
    msub = mem_p.add_subparsers(dest="mem_command", required=True)
    sh = msub.add_parser("show", help="Render a saved MemoryPlan JSON as terminal text or SVG")
    sh.add_argument("plan", help="Path to a JSON file saved by MemoryPlan.save_json()")
    sh.add_argument("--format", choices=("text", "svg"), default="text", help="Output format")
    sh.add_argument("--out", default=None, help="Optional output file path (defaults to stdout)")
    sh.add_argument("--width", type=int, default=40, help="Bar width for terminal text output")
    return mem_p


def cmd_mem(args: argparse.Namespace) -> int:
    """Execute ``sleek mem show``."""
    from sleek.memory import MemoryPlan

    mp = MemoryPlan.load_json(args.plan)
    rendered = mp.show(format=args.format, width=args.width)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


__all__ = ["cmd_mem", "register_memory_parser"]
