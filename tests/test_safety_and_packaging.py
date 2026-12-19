# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pre-PyPI safety, packaging, and ergonomic export regression tests."""
from __future__ import annotations

import builtins
import keyword
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_sleek_dsl_lazy_exports_stay_pure_stdlib():
    """Importing ``sleek.dsl`` and resolving its lazy front-door classes loads zero third-party deps."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "import sleek.dsl as dsl\n"
        "from sleek.dsl import (\n"
        "    AttentionVariant, BlockMask, create_block_mask, causal_block_mask,\n"
        "    sliding_window_block_mask, prefix_lm_block_mask, document_block_mask,\n"
        "    strided_block_mask, emit_schedule_skeleton,\n"
        ")\n"
        "banned = ('numpy', 'torch', 'cutlass', 'modal')\n"
        "loaded = [m for m in banned if m in sys.modules]\n"
        "assert not loaded, f'Unexpected third-party imports on sleek.dsl import: {loaded}'\n"
        "assert AttentionVariant.__name__ == 'AttentionVariant'\n"
        "assert BlockMask.__name__ == 'BlockMask'\n"
        "assert callable(causal_block_mask) and callable(emit_schedule_skeleton)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'python'}:{repo_root / 'packages' / 'sleek-ptx' / 'src'}"
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_io_save_atomic_cleanup_on_failure(tmp_path: Path):
    """``sleek.io.save`` leaves no stray temporary files if tensor serialization fails mid-write."""
    import sleek.io as sio

    class _ExplodingTensor:
        def __init__(self) -> None:
            self.shape = (4,)
            self.dtype = SimpleNamespace(name="float32", itemsize=4)
            self.is_cuda = False

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return 4

        def numpy(self):
            raise RuntimeError("boom mid-save")

    dst = tmp_path / "weights.safetensors"
    with pytest.raises(RuntimeError, match="boom mid-save"):
        sio.save(dst, {"w": _ExplodingTensor()})
    assert not dst.exists()
    assert list(tmp_path.iterdir()) == [], f"leaked temp files: {list(tmp_path.iterdir())}"


def test_io_save_roundtrip_host_arrays(tmp_path: Path):
    """``sleek.io.save`` + ``sleek.io.read_header`` writes a valid 4096-aligned safetensors file."""
    import sleek.io as sio

    arr = np.arange(16, dtype=np.float32)

    class _HostTensor:
        def __init__(self, a: np.ndarray) -> None:
            self._a = a
            self.shape = a.shape
            self.dtype = SimpleNamespace(name="float32", itemsize=4)
            self.is_cuda = False

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return int(self._a.size)

        def numpy(self) -> np.ndarray:
            return self._a

    dst = tmp_path / "ok.safetensors"
    nbytes = sio.save(dst, {"w": _HostTensor(arr)}, metadata={"source": "test"})
    assert nbytes == dst.stat().st_size
    assert nbytes >= 4096 + arr.nbytes
    hdr, meta, data_start = sio.read_header(dst)
    assert "w" in hdr and hdr["w"]["shape"] == [16] and hdr["w"]["dtype"] == "F32"
    assert meta == {"source": "test"} and data_start == 4096
    assert [p.name for p in tmp_path.iterdir()] == ["ok.safetensors"]


def test_missing_optional_dep_error_messages(monkeypatch: pytest.MonkeyPatch):
    """Missing ``cutlass`` or ``modal`` produces actionable ``pip install`` extra hints."""
    from sleek.dsl._device import compile as dcomp
    from sleek.remote import modal_backend as mb

    real_import = builtins.__import__

    def _block(blocked: str):
        def _imp(name, *args, **kwargs):
            if name == blocked or name.startswith(f"{blocked}."):
                raise ImportError(f"simulated missing {blocked}")
            return real_import(name, *args, **kwargs)

        return _imp

    monkeypatch.setattr(builtins, "__import__", _block("cutlass"))
    with pytest.raises(ImportError, match=r"ologan-sleek\[compile\]"):
        dcomp._import_cutlass()

    monkeypatch.setattr(builtins, "__import__", _block("modal"))
    with pytest.raises(ImportError, match=r"ologan-sleek\[remote\]"):
        mb._import_modal()


def test_wrap_kernel_identifier_guard_logic():
    """Verify identifier validation in ``python/sleek/torch.py`` rejects unsafe op/arg names."""
    src = (Path(__file__).resolve().parents[1] / "python" / "sleek" / "torch.py").read_text(encoding="utf-8")
    assert "ns.isidentifier() and name_only.isidentifier()" in src
    assert "not n.isidentifier() or keyword.iskeyword(n)" in src
    # Sanity check the exact predicate on malicious strings
    for bad in ("a;import os", "foo bar", "class", "1abc", "a\nb"):
        assert not (bad.isidentifier() and not keyword.iskeyword(bad))
