# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Empty tensors in a flat file: `save` writes them (no bytes, an empty range in the header) and `read` returns them with
their dtype and shape. Host only."""
import numpy as np
import pytest

import sleek
from sleek import io


@pytest.mark.parametrize("shape", [(0,), (0, 8), (3, 0, 2)])
def test_an_empty_tensor_saves_and_reads(tmp_path, shape):
    before = np.arange(6, dtype=np.float32)
    tensors = {"before": sleek.from_numpy(before), "empty": sleek.zeros(shape, dtype=sleek.bfloat16),
               "after": sleek.from_numpy(before[::-1].copy())}
    io.save(tmp_path / "f", tensors)
    entries, _, _ = io.read_header(tmp_path / "f")
    assert entries["empty"] == {"dtype": "BF16", "shape": list(shape), "data_offsets": [24, 24]}
    flat = io.read(tmp_path / "f")
    e = flat.array("empty")
    assert e.dtype is sleek.bfloat16 and e.shape == shape and e.numel() == 0
    assert flat.array("before").numpy().tolist() == before.tolist()
    assert flat.array("after").numpy().tolist() == before[::-1].tolist()
