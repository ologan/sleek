# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI entrypoint for ``python -m sleek._compile_daemon`` (``sleekd``)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ._server import CompileDaemon, DaemonConfig, rebuild_stale, shutdown_daemon, status


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sleekd", description="Sleek machine-wide Unix-socket compile daemon.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Run sleekd in the foreground.")
    p_start.add_argument("--socket", type=Path, default=None)
    p_start.add_argument("--workers", type=int, default=None)
    p_start.add_argument("--watch-interval", type=float, default=0.0)

    p_stop = sub.add_parser("stop", help="Shut down running sleekd.")
    p_stop.add_argument("--socket", type=Path, default=None)

    p_status = sub.add_parser("status", help="Query running sleekd status.")
    p_status.add_argument("--socket", type=Path, default=None)

    p_reb = sub.add_parser("rebuild-stale", help="Rebuild invalidated recently-used specs.")
    p_reb.add_argument("--socket", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "start":
        cfg = DaemonConfig(
            socket_path=args.socket,
            max_workers=args.workers,
            watch_interval_s=args.watch_interval,
        )
        CompileDaemon(cfg).serve_forever()
        return 0
    if args.cmd == "stop":
        print(json.dumps(shutdown_daemon(socket_path=args.socket), indent=2))
        return 0
    if args.cmd == "status":
        print(json.dumps(status(socket_path=args.socket), indent=2))
        return 0
    if args.cmd == "rebuild-stale":
        rep = rebuild_stale(socket_path=args.socket)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
