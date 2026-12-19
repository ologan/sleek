# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The process's first Sleek allocation, made while torch captures a CUDA graph on another
stream in global mode, is refused by the driver (the memory pool's setup during a capture); a later allocation, outside the
capture, must work. It used to fail with the same error for the rest of the process (the failed setup was remembered)."""
import subprocess
import sys

import pytest

from conftest import needs_torch

pytestmark = pytest.mark.gpu

CODE = r"""
import torch, sleek
torch.zeros(1, device="cuda")                  # torch's context, no Sleek allocation yet
s = torch.cuda.Stream()
inside = "allocated"
try:
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=s):
        try:
            sleek.zeros(4, dtype=sleek.int32, device="cuda")
        except Exception as e:
            inside = type(e).__name__
except Exception:
    pass                                         # the capture may be invalidated: not this test's concern
z = sleek.zeros(4, dtype=sleek.int32, device="cuda").fill_(3)
sleek.cuda.synchronize()
print(inside, z.cpu().numpy().tolist())
"""


@needs_torch
def test_a_refused_first_allocation_does_not_poison_later_ones():
    r = subprocess.run([sys.executable, "-I", "-c", CODE], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-4:] == ["[3,", "3,", "3,", "3]"], r.stdout
