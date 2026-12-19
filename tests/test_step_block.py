# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The generation step building block (examples/generation_step.py): k graph replays carrying state on the
device equal k eager steps bit for bit, with one host read at the end."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import generation_step as G  # noqa: E402

pytestmark = pytest.mark.gpu


def test_k_replays_equal_k_eager_steps():
    for k in (1, 5, 32, 64):
        a, b = G.eager(k), G.graphed(k)
        assert np.array_equal(a, b), (k, a, b)
    assert len(set(G.eager(64).tolist())) > 4  # the toy actually moves


def test_state_stays_on_the_device():
    d = G.Decoder(3, 99)
    import sleek
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        d.step()
    n0 = sleek._native.memory_stats()["allocations"]
    for _ in range(10):
        g.replay()
    sleek.cuda.synchronize()
    assert sleek._native.memory_stats()["allocations"] == n0
    assert d.pos.item() == 10   # the counter advanced on the device, once per replay
