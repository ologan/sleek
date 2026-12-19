# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compatibility facade re-exporting ``sleek_ptx.ptx_fingerprint``."""
from __future__ import annotations

import json
import sys
from collections import OrderedDict

from sleek_ptx import ptx_fingerprint as _impl
from sleek_ptx.ptx_fingerprint import *  # noqa: F401,F403
from sleek_ptx.ptx_fingerprint import bag_diff, fingerprint


def __getattr__(name: str):
    return getattr(_impl, name)


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--diff":
        bag_diff(sys.argv[2], sys.argv[3])
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    as_json = "--json" in sys.argv
    out = OrderedDict((p, fingerprint(p)) for p in args)
    if as_json:
        json_out = OrderedDict()
        for p, funcs in out.items():
            json_funcs = OrderedDict()
            for name, fp in funcs.items():
                entry = OrderedDict(fp)
                entry["regs"] = {f"{ty}<{cnt}>": v for (ty, cnt), v in fp["regs"].items()}
                json_funcs[name] = entry
            json_out[p] = json_funcs
        print(json.dumps(json_out, indent=1))
        return
    for p, funcs in out.items():
        print(f"== {p}")
        for name, fp in funcs.items():
            short = name if len(name) <= 60 else name[:28] + "..." + name[-28:]
            nz = {k: v for k, v in fp["classes"].items() if v}
            print(
                f"  {fp['kind']} {short}: total={fp['total']} raw={fp['hash_raw']} "
                f"norm={fp['hash_norm']} bag={fp['hash_bag']}"
            )
            print(f"    {nz}")
            if fp["mbarrier_ops"]:
                print(f"    mbarrier: {fp['mbarrier_ops']}")


if __name__ == "__main__":
    main()
