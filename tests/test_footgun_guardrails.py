# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Guardrail tests ensuring silent PyTorch-style footguns fail loudly at CPU plan/trace/capture time."""
from __future__ import annotations

import numpy as np
import pytest

import sleek
import sleek.autograd as ag
from sleek import _capture


class _FakeRequiresGradProducer:
    """Minimal torch-free DLPack producer mimicking a PyTorch tensor with ``requires_grad=True``."""

    def __init__(self, arr: np.ndarray, *, requires_grad: bool) -> None:
        self._arr = arr
        self.requires_grad = requires_grad

    def __dlpack__(self, *args, **kwargs):
        return self._arr.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self._arr.__dlpack_device__()


def test_trainer_refuses_disconnected_params_by_default():
    rng = np.random.default_rng(0)

    def loss_fn(x, w_used, **extra):
        return ag.mean_all(ag.linear(x, w_used))

    params = {
        "w_used": rng.standard_normal((4, 4)).astype(np.float32),
        "w_forgotten": rng.standard_normal((4, 4)).astype(np.float32),
    }
    with pytest.raises(ValueError, match="w_forgotten"):
        ag.Trainer(
            loss_fn,
            params=params,
            batch_specs={"x": ((2, 4), "float32")},
        )

    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={"x": ((2, 4), "float32")},
        allow_unused_params=True,
    )
    assert tr.compiled.unused_wrt_names == ("w_forgotten",)
    loss = tr.step({"x": rng.standard_normal((2, 4)).astype(np.float32)})
    assert isinstance(loss, float) and np.isfinite(loss)


def test_autograd_refuses_implicit_outer_product_broadcasts():
    # (N, 1) + (N,) silently expands to (N, N) in PyTorch; Sleek refuses at CPU trace time.
    for s1, s2 in [((4, 1), (4,)), ((3, 1), (1, 3)), ((5, 1), (5,))]:
        with pytest.raises(ValueError, match="outer-product broadcast"):
            ag.value_and_grad(
                lambda a, b: ag.mean_all(a + b),
                specs={"a": (s1, "float32"), "b": (s2, "float32")},
            )

    # Valid same-rank and bias/row broadcasts still succeed and pass float64 gradcheck.
    step = ag.value_and_grad(
        lambda x, b: ag.mean_all(x + b),
        specs={"x": ((4, 6), "float32"), "b": ((6,), "float32")},
    )
    rng = np.random.default_rng(1)
    rep = step.check_grad(
        {
            "x": rng.standard_normal((4, 6)).astype(np.float32),
            "b": rng.standard_normal((6,)).astype(np.float32),
        }
    )
    assert rep.passed, rep.explain()


def test_cross_entropy_refuses_probabilities_and_supports_alias():
    with pytest.raises(ValueError, match="raw unnormalized logits.*softmax"):
        ag.value_and_grad(
            lambda logits, targets: ag.cross_entropy(ag.softmax(logits), targets),
            specs={"logits": ((4, 8), "float32"), "targets": ((4,), "int32")},
            argnums=(0,),
        )

    with pytest.raises(ValueError, match="raw unnormalized logits.*sigmoid"):
        ag.value_and_grad(
            lambda logits, targets: ag.cross_entropy(ag.sigmoid(logits), targets),
            specs={"logits": ((4, 8), "float32"), "targets": ((4,), "int32")},
            argnums=(0,),
        )

    assert ag.cross_entropy_from_logits is ag.cross_entropy
    step = ag.value_and_grad(
        lambda logits, targets: ag.cross_entropy_from_logits(logits, targets),
        specs={"logits": ((4, 8), "float32"), "targets": ((4,), "int32")},
        argnums=(0,),
    )
    rng = np.random.default_rng(2)
    rep = step.check_grad(
        {
            "logits": rng.standard_normal((4, 8)).astype(np.float32),
            "targets": np.array([1, 3, 5, 2], dtype=np.int32),
        }
    )
    assert rep.passed, rep.explain()


def test_tensor_bool_guardrails_cpu_and_meta():
    assert bool(sleek.tensor([1.0])) is True
    assert bool(sleek.tensor([0.0])) is False

    with pytest.raises(RuntimeError, match="ambiguous"):
        bool(sleek.zeros(4))
    with pytest.raises(RuntimeError, match="ambiguous"):
        bool(sleek.empty(0))

    m = sleek.empty(1, device="meta")
    with pytest.raises(TypeError, match="meta"):
        bool(m)


def test_capture_refuses_compile_and_sync_transfers_cpu_simulation(monkeypatch):
    # Simulate active capture depth without requiring a live GPU.
    monkeypatch.setattr(_capture, "depth", 1)

    with pytest.raises(sleek.CaptureError, match="cannot compile"):
        sleek.compile("bf16_gemm")

    # A fake CUDA-flagged tensor must refuse cpu()/item()/tolist()/numpy(force=True) during capture.
    fake_cuda = sleek.empty(1, device="meta")
    fake_cuda.is_cuda = True
    with pytest.raises(TypeError, match="disallowed on CUDA tensors"):
        bool(fake_cuda)
    with pytest.raises(sleek.CaptureError, match="during CUDA graph capture"):
        fake_cuda.cpu()
    with pytest.raises(sleek.CaptureError, match="during CUDA graph capture"):
        fake_cuda.item()
    with pytest.raises(sleek.CaptureError, match="during CUDA graph capture"):
        fake_cuda.tolist()
    with pytest.raises(sleek.CaptureError, match="during CUDA graph capture"):
        fake_cuda.numpy(force=True)


def test_from_dlpack_requires_grad_auto_readonly_and_override():
    base = np.arange(8, dtype=np.float32)

    # Producer with requires_grad=True is automatically marked read-only.
    rg_prod = _FakeRequiresGradProducer(base.copy(), requires_grad=True)
    t_rg = sleek.from_dlpack(rg_prod)
    assert t_rg.is_readonly
    with pytest.raises(ValueError, match="read-only"):
        t_rg.zero_()
    with pytest.raises(ValueError, match="read-only"):
        t_rg.fill_(1.0)
    with pytest.raises(ValueError, match="read-only"):
        t_rg.copy_(sleek.zeros(8, dtype=sleek.float32))

    # Caller can explicitly opt into writable when the producer buffer itself is writable.
    t_opt = sleek.from_dlpack(rg_prod, readonly=False)
    assert not t_opt.is_readonly
    t_opt.zero_()
    assert float(t_opt.numpy().sum()) == 0.0

    # Producer with requires_grad=False stays writable by default, unless readonly=True is passed.
    no_rg = _FakeRequiresGradProducer(base.copy(), requires_grad=False)
    t_w = sleek.from_dlpack(no_rg)
    assert not t_w.is_readonly
    t_forced_ro = sleek.from_dlpack(no_rg, readonly=True)
    assert t_forced_ro.is_readonly

    # Producer-enforced READ_ONLY DLPack flag can NEVER be downgraded by readonly=False.
    ro_arr = base.copy()
    ro_arr.flags.writeable = False
    with pytest.raises(ValueError, match="cannot drop the read-only flag"):
        sleek.from_dlpack(ro_arr, readonly=False)


@pytest.mark.gpu
def test_gpu_bool_and_capture_dtoh_guardrails():
    t = sleek.zeros(1, device="cuda")
    with pytest.raises(TypeError, match="disallowed on CUDA tensors"):
        bool(t)

    g = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="CUDA graph capture"):
        with sleek.cuda.graph(g):
            _ = t.cpu()

    g2 = sleek.cuda.CUDAGraph()
    with pytest.raises(sleek.CaptureError, match="CUDA graph capture"):
        with sleek.cuda.graph(g2):
            _ = t.item()

    # Non-contiguous GPU reshape continues to raise NoKernelError instead of silently copying.
    mat = sleek.zeros(4, 6, device="cuda").T
    with pytest.raises(sleek.NoKernelError, match="reshape would copy"):
        mat.reshape(24)
