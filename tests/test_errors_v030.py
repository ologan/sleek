# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for v0.3.0 structured ``SleekError`` hierarchy, fix hints, and WP3 stub removal."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import sleek
import sleek._errors as errs
import sleek._native as native

REPO = Path(__file__).resolve().parents[1]


def test_sleek_error_structured_fields_and_formatting() -> None:
    e = errs.SleekError("SLK-DEMO-001", "boom", hint="do X", docs="docs/foo.md")
    assert isinstance(e, RuntimeError)
    assert e.code == "SLK-DEMO-001"
    assert e.msg == "boom"
    assert e.hint == "do X"
    assert e.docs == "docs/foo.md"
    text = str(e)
    assert "[SLK-DEMO-001] boom" in text
    assert "Fix: do X" in text
    assert "Docs: docs/foo.md" in text

    # No duplicate Fix: prefix when hint text already lives inside msg.
    assert errs.format_error("SLK-X", "bad. Fix: already here", hint="dup") == "[SLK-X] bad. Fix: already here"


def test_subclasses_and_backward_compatibility() -> None:
    nk = errs.NoKernelError("missing op", hint="use sleek.ops.cast")
    assert isinstance(nk, errs.SleekError) and isinstance(nk, RuntimeError)
    assert nk.code == "SLK-NO-KERNEL" and "Fix: use sleek.ops.cast" in str(nk)

    lm = errs.LocalityMismatchError("wrong domain")
    assert isinstance(lm, errs.SleekError) and isinstance(lm, RuntimeError)
    assert lm.code == "SLK-LOCALITY-MISMATCH"

    ae = errs.ArgumentError("bad shape", hint="pass a positive int tuple")
    assert isinstance(ae, errs.SleekError) and isinstance(ae, ValueError)
    assert ae.code == "SLK-ARGUMENT" and "Fix: pass a positive int tuple" in str(ae)

    # Native driver/capture errors remain exact re-exports from _native.
    assert errs.CaptureError is native.CaptureError
    assert errs.CudaError is native.CudaError
    assert errs.OutOfMemoryError is native.OutOfMemoryError
    assert issubclass(sleek.NoKernelError, errs.SleekError)


def test_cpu_tensor_fix_hints() -> None:
    t = sleek.zeros(2, 3)
    with pytest.raises(TypeError, match="Fix:"):
        sleek.tensor(t)
    with pytest.raises(TypeError, match="Fix:"):
        sleek.from_numpy([1, 2, 3])


@pytest.mark.parametrize(
    ("mod_name", "rel_path"),
    [
        ("sleek.autograd._sr_ptx", "python/sleek/autograd/_sr_ptx.py"),
        ("sleek.autograd._optim_mt_ptx", "python/sleek/autograd/_optim_mt_ptx.py"),
        ("sleek.autograd._ptx", "python/sleek/autograd/_ptx"),
        ("sleek.dsl._device.fp8_ptx", "python/sleek/dsl/_device/fp8_ptx.py"),
    ],
)
def test_wp3_temporary_stubs_removed(mod_name: str, rel_path: str) -> None:
    target = REPO / rel_path
    if rel_path.endswith(".py"):
        assert not target.exists(), f"temporary stub still exists: {rel_path}"
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod_name)
    else:
        assert not (target / "__init__.py").exists(), f"temporary stub package still exists: {rel_path}"
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            pass
        else:
            # Ignore empty/pycache-only PEP 420 namespace directories left by older checkouts.
            assert getattr(mod, "__file__", None) is None, f"temporary stub package imported: {mod}"
            py_children = [p for d in mod.__path__ for p in Path(d).glob("*.py")]
            assert not py_children, f"temporary stub package contains Python files: {py_children}"
