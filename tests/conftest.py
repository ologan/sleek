# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek's tests. The `gpu`-marked ones need an NVIDIA GPU; the others run anywhere, with CUDA hidden or not.

  everything:            python -m pytest -q tests
  a CPU-only job:        SLEEK_TESTS_HOST=1 CUDA_VISIBLE_DEVICES= python -m pytest -q -m "not gpu" tests
  its GPU job:           python -m pytest -q -m gpu tests

In a CPU-only job a test that skips for want of a GPU fails instead, naming the missing marker; one that needs the GPU
without saying so fails on its own (no device). Tests that compare with real torch skip where torch is not installed.
"""
import importlib.util
import os
import re

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs real torch (the reference)")
no_torch = pytest.mark.skipif(HAS_TORCH, reason="needs an environment without torch")


NO_GPU = re.compile(r"no GPU|no CUDA|CUDA device|CUDA_ERROR_NO_DEVICE|No CUDA GPUs|cudaError 100", re.I)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs the GPU: a CPU-only job deselects it (-m 'not gpu')")
    if os.environ.get("SLEEK_TESTS_HOST") and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise pytest.UsageError("SLEEK_TESTS_HOST: a CPU-only job runs with CUDA hidden (CUDA_VISIBLE_DEVICES=)")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """In a CPU-only job, a skip for want of a GPU is a failure: the test needs the `gpu` marker (else it would never run)."""
    rep = (yield).get_result()
    if rep.skipped and os.environ.get("SLEEK_TESTS_HOST") and not item.get_closest_marker("gpu"):
        reason = rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
        if NO_GPU.search(reason):
            rep.outcome = "failed"
            rep.longrepr = (f"{item.nodeid}: skipped for want of a GPU in a CPU-only job ({reason}); it needs "
                            f"@pytest.mark.gpu, or it would run nowhere")
