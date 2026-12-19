# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.timing`: interleaved short graph replays, median of at least five rounds, rotated inputs."""
import numpy as np
import pytest

import sleek
from sleek import timing

from _kernels import N, axpy

pytestmark = pytest.mark.gpu


def test_compare_times_interleaved_graph_replays():
    f = axpy()
    sets = timing.rotation(2 * N * 4)
    assert sets >= 2
    xs = [sleek.from_numpy(np.full(N, 1.0, np.float32)).to("cuda") for _ in range(sets)]
    ys = [sleek.zeros(N, device="cuda") for _ in range(sets)]
    before = sleek._native.memory_stats()["allocations"]

    def once(i):
        f(xs[i], ys[i], 1.0)

    def twice(i):
        f(xs[i], ys[i], 1.0)
        f(xs[i], ys[i], 1.0)

    def allocates(i):
        f(sleek.empty(N, device="cuda"), ys[i], 1.0)

    res = timing.compare({"once": once, "twice": twice, "allocates": allocates}, sets=sets, rounds=5)
    assert sleek._native.memory_stats()["allocations"] == before + 1      # the warm-up's, none during capture
    assert len(res["once"].samples_us) == 5 and res["once"].launches == max(8, sets)
    assert res["once"].min_us <= res["once"].median_us
    assert 1.3 < res["twice"].median_us / res["once"].median_us < 3.0
    assert "allocates during capture" in res["allocates"].error and not res["allocates"].samples_us
    with pytest.raises(ValueError):
        timing.compare({"once": once}, rounds=3)
