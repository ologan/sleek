# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pageable host-to-device copies of 8 MB or more (`_native.host_to_device`): a process's first such copy goes
through the driver's pageable path while the staging pool is page-locked on another thread; later copies use the pool; a copy
that finds the pool taken goes through the driver. Every copy must equal its source. GPU (a fresh process per test)."""
import json
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.gpu


def run(code):
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_large_pageable_copies_are_exact_first_and_later():
    out = run('''
        import json, time, numpy as np, sleek
        rng = np.random.default_rng(3)
        ok = []
        for i in range(6):                     # the first through the driver; later ones through the pool once it is ready
            a = rng.integers(0, 256, size=(24 << 20) + 4096 * i + 7, dtype=np.uint8)
            ok.append(bool(np.array_equal(sleek.from_numpy(a).to("cuda").cpu().numpy(), a)))
            time.sleep(0.2)
        print(json.dumps({"ok": ok}))''')
    assert out["ok"] == [True] * 6


def test_concurrent_large_copies_are_exact():
    out = run('''
        import json, threading, numpy as np, sleek
        rng = np.random.default_rng(4)
        srcs = [rng.integers(0, 256, size=40 << 20, dtype=np.uint8) for _ in range(4)]
        res = [None] * 4
        def go(i):
            for _ in range(3):
                d = sleek.from_numpy(srcs[i]).to("cuda")
                res[i] = bool(np.array_equal(d.cpu().numpy(), srcs[i])) and res[i] is not False
        ts = [threading.Thread(target=go, args=(i,)) for i in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]
        print(json.dumps({"ok": res}))''')
    assert out["ok"] == [True] * 4
