# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""`sleek.timing`: thin Layer-1 GPU timing shim (use `sleek.bench` for full A/B roofline benchmarking).

Retained at Layer 1 for low-level runtime callers (`sleek.kernel._handle.bench` and `tests/test_timing.py`)
because `sleek.bench` lives at Layer 5. New code should prefer `sleek.bench.bench(...)`.

The protocol: each candidate's launches are captured once as a short CUDA graph (`launches` back-to-back calls,
each on the next of several input sets, so consecutive calls do not find their inputs in L2), then the graphs are
replayed **interleaved**: every round replays every candidate once, between two events, in an order that rotates
from round to round. A candidate's time per call is the **median over at least five rounds** (the minimum is
reported too). Interleaving spreads clock and power drift (the GPU sits at its power limit, and the desktop takes
slices of it) over all candidates alike; graphs take the host out of the measurement.

    sets = sleek.timing.rotation(bytes_per_call)       # how many input sets exceed L2 twice over
    res = sleek.timing.compare({"a": lambda i: f(x[i], y[i]), "b": lambda i: g(x[i], y[i])}, sets=sets)
    res["a"].median_us, res["a"].min_us, res["a"].samples_us

A launch callable takes the input-set index `i` and launches one call on Sleek's current stream (TVM-FFI kernels
do). It must not allocate: allocation during capture raises `sleek.CaptureError`; such a candidate is reported with
`error` set and no time. Each candidate is called once eagerly first (`warmup`), so lazily built plans and
workspaces exist before capture. The caller owns correctness: this module only times.
"""
import dataclasses
import statistics

from . import cuda
from ._errors import CaptureError

__all__ = ["Result", "compare", "rotation"]


@dataclasses.dataclass
class Result:
    name: str
    median_us: float = float("nan")    # GPU time per call, median over the rounds
    min_us: float = float("nan")
    samples_us: list = dataclasses.field(default_factory=list)
    launches: int = 0                  # calls per replay
    error: str = ""                    # why the candidate could not be timed (empty if it was)


def rotation(bytes_per_call, factor=2, at_least=2, at_most=64):
    """The number of input sets to rotate through so that one replay's working set exceeds `factor` times L2."""
    l2 = cuda.get_device_properties().L2_cache_size
    n = -(-int(factor * l2) // max(1, int(bytes_per_call)))
    return max(at_least, min(at_most, n))


def compare(candidates, *, sets=1, launches=None, rounds=7, warmup=1, stream=None):
    """Time each candidate (a mapping name -> launch(i)). Returns {name: Result}. `launches` defaults to the number
    of input sets, rounded up to at least 8 calls per replay. At least five rounds."""
    if rounds < 5:
        raise ValueError("the protocol needs the median of at least five rounds")
    if launches is None:
        launches = max(8, sets)
    s = stream if stream is not None else cuda.Stream()
    results, graphs = {}, {}
    for name, launch in candidates.items():
        r = results[name] = Result(name, launches=launches)
        try:
            with cuda.stream(s):
                for i in range(warmup):
                    launch(i % sets)
            s.synchronize()
            g = cuda.CUDAGraph()
            with cuda.graph(g, stream=s):
                for i in range(launches):
                    launch(i % sets)
            graphs[name] = g
        except CaptureError as e:
            r.error = f"allocates during capture: {e}"
        except Exception as e:  # a candidate that fails to build or launch is reported, not fatal
            r.error = f"{type(e).__name__}: {e}"
    names = list(graphs)
    if not names:
        return results
    with cuda.stream(s):
        for g in graphs.values():          # one replay each before timing
            g.replay()
        s.synchronize()
        pairs = []
        for k in range(rounds):
            order = names[k % len(names):] + names[:k % len(names)]
            for name in order:
                a, b = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
                a.record(s)
                graphs[name].replay()
                b.record(s)
                pairs.append((name, a, b))
        s.synchronize()
    for name, a, b in pairs:
        results[name].samples_us.append(a.elapsed_time(b) * 1000.0 / launches)
    for name in names:
        r = results[name]
        r.median_us = statistics.median(r.samples_us)
        r.min_us = min(r.samples_us)
    return results
