# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Autograd verification helper for Sleek G5 ``Block`` backward rules."""
from __future__ import annotations

from typing import Any, Callable

from .._core.graph.slabs import Block


def check_block_autograd(block: Block, torch_forward: Callable[..., Any],
                         torch_inputs: dict[str, Any], *,
                         run_block_bwd: Callable[[dict[str, Any], Any], dict[str, Any]],
                         atol: float = 1e-2, rtol: float = 1e-2) -> dict[str, float]:
    """Compare a ``Block``'s backward outputs against an autograd reference on ``torch_inputs``.

    Duck-types the caller's autograd tensors (e.g. from a reference test venv) so
    ``sleek.dsl._verify`` itself imports zero PyTorch.
    """
    cloned = {k: v.detach().clone().requires_grad_(v.is_floating_point()) for k, v in torch_inputs.items()}
    out = torch_forward(**cloned)
    loss = out.float().sum()
    loss.backward()
    ones_out = out.detach().clone().fill_(1)
    got = run_block_bwd(torch_inputs, ones_out)
    diffs: dict[str, float] = {}
    for k, g_got in got.items():
        g_ref = cloned[k].grad
        assert g_ref is not None, f"Block({block.name!r}): reference produced no grad for {k!r}"
        diff = float((g_got.float() - g_ref.float()).abs().max().item())
        scale = float(g_ref.float().abs().max().item())
        tol = atol + rtol * scale
        assert diff <= tol, f"Block({block.name!r}) grad {k!r}: max_abs={diff:.6g} > tol={tol:.6g}"
        diffs[k] = diff
    return diffs
