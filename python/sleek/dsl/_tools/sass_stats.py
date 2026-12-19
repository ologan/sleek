# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compatibility facade re-exporting ``sleek_ptx.sass_stats``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from sleek_ptx import sass_stats as _impl
from sleek_ptx.sass_stats import *  # noqa: F401,F403
from sleek_ptx.sass_stats import inspect_object


def __getattr__(name: str):
    return getattr(_impl, name)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    no_sass = "--no-sass" in args
    files = [a for a in args if not a.startswith("--")]
    if not files:
        print("usage: python -m sleek.dsl._tools.sass_stats FILE [.o|.so|.cubin ...] [--json] [--no-sass]", file=sys.stderr)
        return 2
    out = {f: inspect_object(f, with_sass=not no_sass) for f in files}
    if as_json:
        print(json.dumps(out, indent=2))
    else:
        for f, rep in out.items():
            t = rep["tracked"]
            print(
                f"{Path(f).name}: elfs={rep['device_elfs']} REG={rep['max_reg']} STACK={rep['max_stack']} "
                f"insns={rep['total_instructions']} UTCHMMA={t['UTCHMMA']} UTMALDG={t['UTMALDG']} "
                f"UTMASTG={t['UTMASTG']} LDTM={t['LDTM']} ELECT={t['ELECT']} BAR={t['BAR']} SYNCS={t['SYNCS']} FENCE={t['FENCE']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
