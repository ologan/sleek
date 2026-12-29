# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU, torch-free tests for ``sleek.probe`` and ``sleek._cli.probe``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from sleek import probe as _probe
from sleek._cli import probe as _cli_probe


def test_compute_tensor_stats_cpu_all_counters_and_hist():
    arr = np.array(
        [0.0, -0.0, 1e-40, 1e-4, 1.0, 4.0, 448.0, 600.0, float("nan"), float("inf"), float("-inf")],
        dtype=np.float32,
    )
    st = _probe.compute_tensor_stats_cpu(arr, name="act", step=3, target_format="float8_e4m3fn")
    assert st.step == 3 and st.name == "act" and st.numel == 11
    assert st.amax == pytest.approx(600.0)
    assert st.nan_count == 1
    assert st.inf_count == 2
    assert st.zero_count == 2
    assert st.subnormal_count == 1
    assert st.sat_count == 2  # 448.0 and 600.0
    assert st.underflow_count == 2  # 1e-40 and 1e-4 (< 2^-6)
    assert len(st.exp_hist) == _probe.EXP_HIST_BINS
    assert sum(st.exp_hist) == 6  # 6 finite non-zero values
    assert st.has_alert is True

    # NVFP4 target format has max_finite=6.0, smallest_normal=1.0
    st_fp4 = _probe.compute_tensor_stats_cpu(
        np.array([0.5, 1.0, 6.0, 7.0], dtype=np.float32),
        name="w",
        target_format="nvfp4",
    )
    assert st_fp4.sat_count == 2 and st_fp4.underflow_count == 1 and st_fp4.nan_count == 0


def test_probe_ring_wrap_around_and_roundtrip_npz(tmp_path: Path, capsys):
    ring = _probe.ProbeRing(capacity=3, names=("h", "g"), target_format="float8_e4m3fn")
    for step in range(5):
        h = np.full(16, float(step + 1), dtype=np.float32)
        if step == 4:
            h[0] = float("nan")
        g = np.full(16, 0.25, dtype=np.float32)
        assert _probe.probe(h, "h", ring=ring, step=step) is h
        _probe.probe(g, "g", ring=ring, step=step)

    recs = ring.records()
    # Ring capacity 3 retains steps 2, 3, 4 only (2 tensors * 3 steps = 6 records)
    assert len(recs) == 6
    assert sorted({r.step for r in recs}) == [2, 3, 4]
    assert ring.total_steps_recorded == 5

    alerts = ring.records(only_alerts=True)
    assert len(alerts) == 1 and alerts[0].step == 4 and alerts[0].name == "h"

    out_path = ring.save_npz(tmp_path / "run.npz")
    loaded = _probe.load_npz(out_path)
    assert loaded.slot_names == ("h", "g")
    assert loaded.records() == recs

    rendered = _probe.show(out_path, top=10)
    assert "ProbeRing(cap=3" in rendered and " !" in rendered

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    _cli_probe.add_probe_subparser(sub)
    args = parser.parse_args(["probe", "show", str(out_path), "--alerts", "--json"])
    assert _cli_probe.cmd_probe(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["records"]) == 1 and payload["records"][0]["nan_count"] == 1


def test_probe_zero_raw_ptx():
    import ast

    root = Path(__file__).resolve().parents[1] / "python" / "sleek"
    for rel in ("probe.py", "_probe_cute.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert ".entry " not in src, rel
        assert ".version " not in src, rel
        assert "inline_ptx" not in src, rel
        assert "from sleek import testing" not in src, rel
    assert "import cutlass" not in (root / "probe.py").read_text(encoding="utf-8")
    # _probe_cute.py must NOT import `from __future__ import annotations` (breaks CuTe 4.9.0 FrontendNext).
    tree = ast.parse((root / "_probe_cute.py").read_text(encoding="utf-8"), filename="_probe_cute.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(a.name != "annotations" for a in node.names)


def test_probe_cold_miss_refused_during_capture(monkeypatch):
    from sleek import _capture, _errors

    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(_errors.CaptureError, match="not warmed"):
        _probe._get_probe_launcher("float32", "float8_e4m3fn", target="sm_120a")


@pytest.mark.compile
def test_probe_cute_aot_compiles_zero_spill():
    from sleek._aot import compile_cute_factory_aot

    art = compile_cute_factory_aot(
        "sleek._probe_cute",
        "make_probe_kernel",
        factory_kwargs={"dtype_name": "float32", "target_format": "float8_e4m3fn"},
        target="sm_120a",
        name="probe_float32_float8_e4m3fn",
    )
    assert type(art.stack_bytes) is int and art.stack_bytes == 0, art


def test_probe_unknown_format_and_out_of_order_step_and_capture_guard(monkeypatch):
    from sleek import _capture, _errors

    with pytest.raises(ValueError, match="unknown target_format"):
        _probe.compute_tensor_stats_cpu(np.ones(4, np.float32), target_format="bogus_fmt")
    with pytest.raises(ValueError, match="unknown target_format"):
        _probe.ProbeRing(capacity=4, target_format="bogus_fmt")
    with pytest.raises(ValueError, match="unknown target_format"):
        _probe._get_probe_launcher("float32", "bogus_fmt", target="sm_120a")

    # Out-of-order CPU record(..., step=0) reuses the existing step=0 row (no duplicates)
    ring = _probe.ProbeRing(capacity=4, names=("a", "b"))
    ring.record(np.ones(4, np.float32), "a", step=0)
    ring.record(np.ones(4, np.float32) * 2.0, "b", step=1)
    ring.record(np.ones(4, np.float32) * 3.0, "b", step=0)
    recs = ring.records()
    assert [(r.step, r.name) for r in recs] == [(0, "a"), (0, "b"), (1, "b")]

    # sync_from_device() refuses to synchronize during CUDA Graph capture
    ring._dev_counts = object()  # type: ignore[assignment]
    ring._dev_amax = object()  # type: ignore[assignment]
    ring._dev_hist = object()  # type: ignore[assignment]
    ring._dev_steps = object()  # type: ignore[assignment]
    ring._dev_numels = object()  # type: ignore[assignment]
    ring._dev_cursor = object()  # type: ignore[assignment]
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(_errors.CaptureError, match="sync_from_device"):
        ring.sync_from_device()


@pytest.mark.gpu
def test_probe_ring_cuda_matches_cpu_exact():
    import sleek

    arr = np.array(
        [0.0, -0.0, 1e-40, 1e-4, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 448.0, 600.0,
         -12.5, float("nan"), float("inf"), float("-inf")] * 19 + [1.5, 5000.0, 70000.0],
        dtype=np.float32,
    )
    ref_a = _probe.compute_tensor_stats_cpu(arr, name="act", step=0, target_format="float8_e4m3fn")
    arr_b = np.array([0.0, 0.5, 2.0, 3.0], dtype=np.float32)
    ref_b = _probe.compute_tensor_stats_cpu(arr_b, name="w", step=0, target_format="float8_e4m3fn")

    t_a = sleek.from_numpy(arr).to("cuda")
    t_b = sleek.from_numpy(arr_b).to("cuda")
    ring = _probe.ProbeRing(capacity=2, names=("act", "w"), target_format="float8_e4m3fn", device="cuda")

    # Step 0: record both tensors; advance cursor on the second
    ring.record(t_a, "act", advance_cursor=False)
    ring.record(t_b, "w", advance_cursor=True)
    # Step 1: record only "act" (advancing)
    ring.record(t_a, "act", advance_cursor=True)
    # Step 2: wraps onto row 0 -> MUST clear stale sibling slot "w" from step 0!
    ring.record(t_a, "act", advance_cursor=True)

    ring.sync_from_device()
    recs = {(r.step, r.name): r for r in ring.records()}
    assert (1, "act") in recs and (2, "act") in recs
    assert (2, "w") not in recs, f"stale sibling slot leaked on wraparound: {recs.keys()}"
    got = recs[(1, "act")]
    assert got.numel == ref_a.numel
    assert got.amax == pytest.approx(ref_a.amax)
    assert got.nan_count == ref_a.nan_count
    assert got.inf_count == ref_a.inf_count
    assert got.zero_count == ref_a.zero_count
    assert got.subnormal_count == ref_a.subnormal_count
    assert got.sat_count == ref_a.sat_count
    assert got.underflow_count == ref_a.underflow_count
    assert got.exp_hist == ref_a.exp_hist
    assert ref_b.amax == pytest.approx(3.0)


