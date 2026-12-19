# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for static-graph activation checkpointing (sleek.autograd.checkpoint) and multi-layer Trainer kwargs."""
from __future__ import annotations

import numpy as np
import pytest

from sleek import autograd as ag


def test_activation_checkpoint_4layer_swiglu_vram_and_parity():
    m, d, f, layers = 32, 16, 48, 4

    def layer_fn(x, g, wg, wu, wd):
        h = ag.rms_norm(x, g, eps=1e-5)
        return x + ag.linear(ag.swiglu(ag.linear(h, wg), ag.linear(h, wu)), wd)

    def _build(use_ckpt: bool) -> ag.AutogradStep:
        def loss_fn(*args):
            x, target = args[0], args[-1]
            for li in range(layers):
                g, wg, wu, wd = args[1 + 4 * li : 1 + 4 * (li + 1)]
                x = ag.checkpoint(layer_fn, x, g, wg, wu, wd) if use_ckpt else layer_fn(x, g, wg, wu, wd)
            return ag.mse_loss(x, target)

        specs: dict[str, tuple[tuple[int, ...], str]] = {"x": ((m, d), "float64")}
        for li in range(layers):
            specs[f"g{li}"] = ((d,), "float64")
            specs[f"wg{li}"] = ((f, d), "float64")
            specs[f"wu{li}"] = ((f, d), "float64")
            specs[f"wd{li}"] = ((d, f), "float64")
        specs["target"] = ((m, d), "float64")
        return ag.value_and_grad(loss_fn, specs=specs, argnums=tuple(range(1 + 4 * layers)))

    s_base = _build(False)
    s_ckpt = _build(True)
    assert s_ckpt.slab_plan.planned_transient_bytes < s_base.slab_plan.planned_transient_bytes * 0.55

    # Dead-recomputation pruning: trailing linear(wd) & residual add are not recomputed
    recomp_kinds = [m["kind"] for m in s_ckpt.block_meta if m.get("phase_mode") == "recompute"]
    assert "add" not in recomp_kinds
    assert recomp_kinds.count("linear") == 2 * layers

    rng = np.random.default_rng(101)
    inp = {"x": rng.standard_normal((m, d)) * 0.4, "target": rng.standard_normal((m, d)) * 0.4}
    for li in range(layers):
        inp[f"g{li}"] = 1.0 + 0.1 * rng.standard_normal((d,))
        inp[f"wg{li}"] = rng.standard_normal((f, d)) * (1.0 / np.sqrt(d))
        inp[f"wu{li}"] = rng.standard_normal((f, d)) * (1.0 / np.sqrt(d))
        inp[f"wd{li}"] = rng.standard_normal((d, f)) * (1.0 / np.sqrt(f))

    lb, gb = s_base.run_numpy(inp)
    lc, gc = s_ckpt.run_numpy(inp)
    assert np.isclose(lb, lc, rtol=1e-13, atol=1e-13)
    for k in gb:
        assert np.allclose(gb[k], gc[k], rtol=1e-12, atol=1e-12)


def test_activation_checkpoint_trainer_kwargs_and_errors():
    with pytest.raises(RuntimeError, match="sleek.autograd"):
        ag.checkpoint(lambda x: x, 1)

    with pytest.raises(ValueError, match="nested checkpoints"):
        ag.value_and_grad(
            lambda x: ag.checkpoint(lambda a: ag.checkpoint(lambda b: ag.silu(b), a), x).sum(),
            specs={"x": ((4,), "float64")},
        )

    rng = np.random.default_rng(202)
    m, d = 16, 8
    x_np = rng.standard_normal((m, d)).astype(np.float32) * 0.5
    t_np = rng.standard_normal((m, d)).astype(np.float32) * 0.5
    p_init = {f"w_{i}": (rng.standard_normal((d, d)) * 0.25).astype(np.float32) for i in range(3)}

    def _run(use_ckpt: bool):
        def block(h, w):
            return h + ag.silu(ag.linear(h, w))

        def loss_fn(x, target, **w):
            h = x
            for i in range(3):
                h = ag.checkpoint(block, h, w[f"w_{i}"]) if use_ckpt else block(h, w[f"w_{i}"])
            return ag.mse_loss(h, target)

        tr = ag.Trainer(
            loss_fn,
            params={k: v.copy() for k, v in p_init.items()},
            batch_specs={"x": ((m, d), "float32"), "target": ((m, d), "float32")},
            lr=1e-2,
        )
        losses = [tr.step({"x": x_np, "target": t_np}) for _ in range(4)]
        return tr.summary()["slab_peak_bytes"], losses

    sb, lb = _run(False)
    sc, lc = _run(True)
    assert sc < sb
    assert np.allclose(lb, lc, rtol=1e-6, atol=1e-6)
