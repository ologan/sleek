# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for zero-pickle sleek.autograd checkpointing and AdamW state serialization."""
import numpy as np
import pytest

import sleek.autograd as ag


def test_zero_pickle_checkpoint_and_adamw_resume_exact(tmp_path):
    rng = np.random.default_rng(590)
    p0 = {
        "w": (rng.standard_normal((8, 12)) * 0.3).astype(np.float32),
        "b": (rng.standard_normal((8,)) * 0.1).astype(np.float32),
    }
    grads_seq = [
        {
            "w": (rng.standard_normal((8, 12)) * 0.4).astype(np.float32),
            "b": (rng.standard_normal((8,)) * 0.4).astype(np.float32),
        }
        for _ in range(10)
    ]

    p_ref = {k: v.copy() for k, v in p0.items()}
    opt_ref = ag.AdamW(p_ref, lr=1e-2, weight_decay=0.01, max_grad_norm=0.8)
    for idx, g in enumerate(grads_seq):
        opt_ref.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_ref.step(g)

    p_res = {k: v.copy() for k, v in p0.items()}
    opt_res = ag.AdamW(p_res, lr=1e-2, weight_decay=0.01, max_grad_norm=0.8)
    for idx in range(5):
        opt_res.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_res.step(grads_seq[idx])

    ckpt = ag.save_checkpoint(tmp_path / "mid.npz", p_res, opt_res, meta={"step": 5})
    with np.load(ckpt, allow_pickle=False) as z:
        assert "param.w" in z.files and "opt.m.w" in z.files and "__meta_json__" in z.files

    p_res["w"][...] = -999.0
    opt_res.reset_step_state()
    meta = ag.load_checkpoint(ckpt, p_res, opt_res)
    assert meta == {"step": 5} and opt_res.step_count == 5

    for idx in range(5, 10):
        opt_res.set_lr(ag.cosine_lr(idx, warmup_steps=2, total_steps=10, max_lr=1e-2, min_lr=1e-3))
        opt_res.step(grads_seq[idx])

    for k in p0:
        np.testing.assert_array_equal(p_res[k], p_ref[k])


def test_checkpoint_validation_errors(tmp_path):
    p = {"w": np.zeros((4, 4), dtype=np.float32)}
    ckpt = ag.save_checkpoint(tmp_path / "p.npz", p)
    with pytest.raises(ValueError, match="shape"):
        ag.load_checkpoint(ckpt, {"w": np.zeros((4, 8), dtype=np.float32)})
    with pytest.raises(ValueError, match="missing parameter"):
        ag.load_checkpoint(ckpt, {"other": np.zeros((4, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="optimizer state"):
        ag.load_checkpoint(ckpt, p, ag.AdamW(p, lr=1e-2))
