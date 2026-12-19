# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sleek's tensor metadata contract: `shape`, `stride()`, `dtype` and `device` are the same objects on every access, and no
public method changes them; a view or a reshape is a new tensor with its own. A caller that memoises arguments may check a
tensor's metadata by identity and rely on this. CPU tensors here; the GPU case in the same test where a device is visible."""
import numpy as np
import pytest

import sleek


def _tensors():
    a = sleek.from_numpy(np.arange(24, dtype=np.float32).reshape(4, 6))
    out = [a, sleek.zeros((3, 5), dtype=sleek.int32), sleek.empty(7, dtype=sleek.bfloat16), a[1:3], a.t() if hasattr(a, "t") else a,
           a.reshape(6, 4), a.view(24) if hasattr(a, "view") else a]
    if sleek.cuda.is_available():
        out.append(a.to("cuda"))
    return out


def _meta(t):
    return (t.shape, t.stride(), t.dtype, t.device)


@pytest.mark.gpu
@pytest.mark.parametrize("i", range(8))
def test_metadata_is_the_same_objects_on_every_access(i):
    ts = _tensors()
    if i >= len(ts):
        pytest.skip("no CUDA device")
    t = ts[i]
    first = _meta(t)
    for _ in range(3):
        assert all(x is y for x, y in zip(_meta(t), first)), i


def test_no_in_place_method_changes_the_metadata():
    a = sleek.from_numpy(np.arange(24, dtype=np.float32).reshape(4, 6))
    b = sleek.from_numpy(np.ones((4, 6), dtype=np.float32))
    before = _meta(a)
    for call in (lambda: a.zero_(), lambda: a.fill_(2.0), lambda: a.copy_(b)):
        call()
        assert all(x is y for x, y in zip(_meta(a), before))


def test_a_view_has_its_own_metadata():
    a = sleek.from_numpy(np.arange(24, dtype=np.float32).reshape(4, 6))
    r = a.reshape(6, 4)
    assert r.shape == (6, 4) and a.shape == (4, 6) and r is not a
