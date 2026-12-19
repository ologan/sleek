# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compatibility facade re-exporting ``sleek_ptx.fence_lint``."""
from __future__ import annotations

import json
import sys

from sleek_ptx import fence_lint as _impl
from sleek_ptx.fence_lint import *  # noqa: F401,F403
from sleek_ptx.fence_lint import lint_text, reasons, verdict


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str]) -> int:
    as_json = "--json" in argv
    rc = 0
    for f in [a for a in argv if not a.startswith("--")]:
        with open(f, encoding="utf-8", errors="replace") as fh:
            reps = lint_text(fh.read())
        v = verdict(reps)
        rc |= v == "fail"
        if as_json:
            print(json.dumps({"file": f, "verdict": v, "missing": [w for _, _, w in reasons(reps)], "functions": reps}))
        else:
            for r in reps:
                print(
                    f"[lint] {f}: {r['function'][:60]}: refills {r['refill_barriers']}, empty barriers "
                    f"{r['empty_barriers']}, releases {r['releases']}, fenced {r['fenced']}, "
                    f"fence+warp-sync {r['warp_synced']}"
                )
            for fn, line, why in reasons(reps):
                print(f"[lint] {f}: {fn[:40]}: missing {why}" + (f" (at: {line[:90]})" if line else ""))
            print(f"[lint] {f}: {v.upper()}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
