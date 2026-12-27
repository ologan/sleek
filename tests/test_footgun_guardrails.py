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


def test_cross_entropy_refuses_probabilities():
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

    step = ag.value_and_grad(
        lambda logits, targets: ag.cross_entropy(logits, targets),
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

import keyword  # noqa: E402
from pathlib import Path  # noqa: E402

from _helpers import has_cuda, to_bf16_cuda  # noqa: E402

from sleek.graph import ParameterizationError, ParameterizedGraph  # noqa: E402


def test_wrap_kernel_identifier_guard_logic():
    """Verify identifier validation in ``python/sleek/torch/_wrap.py`` rejects unsafe op/arg names."""
    src = (Path(__file__).resolve().parents[1] / "python" / "sleek" / "torch" / "_wrap.py").read_text(encoding="utf-8")
    assert "ns.isidentifier() and name_only.isidentifier()" in src
    assert "not n.isidentifier() or keyword.iskeyword(n)" in src
    # Sanity check the exact predicate on malicious strings
    for bad in ("a;import os", "foo bar", "class", "1abc", "a\nb"):
        assert not (bad.isidentifier() and not keyword.iskeyword(bad))


def test_r77_no_internal_dev_paths_in_public_python(monkeypatch, tmp_path: Path):
    pkg_root = Path(__file__).resolve().parent.parent / "python" / "sleek"
    forbidden = (
        "/data" + "/agent",
        "/home" + "/agent",
        "/home" + "/alecco",
        "eraseme",
    )
    leaks: list[str] = []
    for p in sorted(pkg_root.rglob("*.py")):
        rel = p.relative_to(pkg_root).as_posix()
        if rel.startswith("remote/_dev/") or "__pycache__" in rel:
            continue
        txt = p.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in txt:
                leaks.append(f"{rel} contains {needle!r}")
    assert not leaks, f"Public package hygiene leaks detected: {leaks}"

    from sleek.models.hf import _hub_cache_roots

    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    roots = _hub_cache_roots()
    assert tmp_path / "hf_home" / "hub" in roots
    assert tmp_path / "xdg" / "huggingface" / "hub" in roots
    assert all(("/data" + "/agent") not in str(r) for r in roots)


def test_r87_compile_time_footgun_diagnostics_cpu():
    # A. Large-vocab materialized logits diagnostic when optimize=False (cleared when optimize=True)
    def lm_loss(h, w, targets):
        return ag.cross_entropy(ag.linear(h, w), targets)

    specs = {
        "h": ((64, 64), "bfloat16"),
        "w": ((16384, 64), "bfloat16"),
        "targets": ((64,), "int32"),
    }
    step_unopt = ag.value_and_grad(lm_loss, specs=specs, argnums=(0, 1), optimize=False)
    assert len(step_unopt.warnings) == 1
    assert "optimize=False" in step_unopt.warnings[0] and "linear_cross_entropy" in step_unopt.warnings[0]
    assert "WARN" in sleek.explain(step_unopt)

    step_opt = ag.value_and_grad(lm_loss, specs=specs, argnums=(0, 1), optimize=True)
    assert step_opt.warnings == ()

    # B. Trainer.plan_memory BF16 masterless non-SR warning
    def simple_loss(x, w):
        y = ag.matmul(x, w)
        return ag.mean_all(y * y)

    pm_bad = ag.Trainer.plan_memory(
        simple_loss,
        param_specs={"w": ((64, 64), "bfloat16")},
        batch_specs={"x": ((16, 64), "bfloat16")},
        optimizer="adamw",
        master_weights=False,
    )
    assert any("weight stalling" in w for w in pm_bad["warnings"])

    pm_sr = ag.Trainer.plan_memory(
        simple_loss,
        param_specs={"w": ((64, 64), "bfloat16")},
        batch_specs={"x": ((16, 64), "bfloat16")},
        optimizer="adamw_sr",
    )
    assert pm_sr["warnings"] == []

    pm_custom = ag.Trainer.plan_memory(
        simple_loss,
        param_specs={"w": ((64, 64), "bfloat16")},
        batch_specs={"x": ((16, 64), "bfloat16")},
        optimizer_state_bytes_per_param=1.0625,
    )
    assert pm_custom["warnings"] == []


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r87_gpu_trainer_bf16_warning_and_parameterized_graph_aliasing_guards():
    # A. Live CUDA Trainer BF16 masterless non-SR diagnostic
    def simple_loss(x, w):
        y = ag.matmul(x, w)
        return ag.mean_all(y * y)

    w_bf16 = to_bf16_cuda(np.ones((64, 64), dtype=np.float32) * 0.1)
    tr_bad = ag.Trainer(
        simple_loss,
        params={"w": w_bf16},
        batch_specs={"x": ((16, 64), "bfloat16")},
        optimizer="adamw",
        master_weights=False,
        stochastic_rounding=False,
    )
    assert len(tr_bad.warnings) == 1
    assert "weight stalling" in tr_bad.warnings[0]
    assert "WARN" in sleek.explain(tr_bad)
    assert tr_bad.summary()["warnings"] == list(tr_bad.warnings)

    tr_good = ag.Trainer(
        simple_loss,
        params={"w": to_bf16_cuda(np.ones((64, 64), dtype=np.float32) * 0.1)},
        batch_specs={"x": ((16, 64), "bfloat16")},
        optimizer="adamw_sr",
    )
    assert tr_good.warnings == ()

    # B. ParameterizedGraph non-contiguous dynamic input & overlapping storage guards
    def copy_two(ctx, a, b):
        out = ctx.alloc(a.shape, sleek.float32, name="out")
        ctx.copy(out, a)
        return out

    pg = ParameterizedGraph(copy_two, dynamic_dims={0: (0,)}, chunking="none", name="r87_guard")
    x_full = sleek.zeros((32, 16), dtype=sleek.float32, device="cuda")
    y_disj = sleek.zeros((32, 16), dtype=sleek.float32, device="cuda")

    # 1. Non-contiguous dynamic input refused on first call
    x_T = x_full.transpose(0, 1)
    assert not x_T.is_contiguous()
    with pytest.raises(ParameterizationError, match="non-contiguous"):
        pg(x_T, y_disj)

    # 2. Overlapping storage between distinct inputs refused
    x_alias = x_full[:16]
    with pytest.raises(ParameterizationError, match="overlapping device storage"):
        pg(x_full, x_alias)

    # 3. Clean contiguous disjoint inputs trace cleanly, and a subsequent transposed call is caught!
    _ = pg(x_full, y_disj)
    sleek.cuda.synchronize()
    with pytest.raises(ParameterizationError, match="non-contiguous"):
        pg(x_full.transpose(0, 1), y_disj)

    # 4. Explicit opt-in allow_aliased_inputs=True permits intentional read-only aliasing
    pg_alias = ParameterizedGraph(
        copy_two, dynamic_dims={0: (0,)}, chunking="none", allow_aliased_inputs=True, name="r87_alias_ok"
    )
    out_ok = pg_alias(x_full, x_alias)
    sleek.cuda.synchronize()
    assert tuple(out_ok.shape) == (32, 16)


def test_no_future_annotations_with_dsl_kernel_decorator():
    """PEP 563 stringified annotations break ``@sleek.dsl.kernel`` closure Spec resolution."""
    import ast

    pkg_root = Path(sleek.__file__).resolve().parent
    conflicts: list[str] = []
    for p in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        has_fut = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in ast.walk(tree)
        )
        if not has_fut:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and any(
                (isinstance(d, ast.Name) and d.id == "kernel")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "kernel")
                for d in n.decorator_list
            ):
                conflicts.append(p.relative_to(pkg_root).as_posix())
                break
    assert not conflicts, f"Modules combining `from __future__ import annotations` with `@kernel`: {conflicts}"

    # Also verify `_gpu_kernels` constructs live `@kernel` programs cleanly across Python 3.11-3.14.
    from sleek.autograd import _gpu_kernels as gk

    class _DryCache:
        target = "sm_120a"

        def get_or_compile(self, _key, build_prog):
            return build_prog()

    prog = gk._make_add_rmsnorm_fwd(_DryCache(), "bfloat16", "bfloat16", "bfloat16", "bfloat16", 16, 128, 1e-5)
    assert prog.name.startswith("ag_add_rmsnorm_fwd_")
