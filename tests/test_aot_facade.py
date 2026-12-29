# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only tests for the L2 ``sleek.aot`` facade (stdlib-only import + SLEEK_AOT_RECORD warm)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from sleek import aot


def test_sleek_aot_import_is_stdlib_only():
    code = (
        "import sys\n"
        "import sleek.aot\n"
        "for bad in ('torch', 'cutlass', 'numpy', 'sleek.splitk', 'sleek.models', 'sleek.autograd'):\n"
        "    assert bad not in sys.modules, f'unexpected eager import: {bad}'\n"
        "print('ok')\n"
    )
    env = os.environ.copy()
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_aot_register_list_specs_and_unregister():
    nm = "_test_custom_family"
    try:
        aot.register(
            nm,
            specs_fn=lambda target: [{"name": "custom_k", "target": target}],
            precompile_fn=lambda target: {"warmed": target},
            description="Test custom family",
        )
        names = [e.name for e in aot.list_registered()]
        assert nm in names
        assert "splitk" in names
        assert "streamk" in names
        specs = aot.list_specs(names=[nm], target="sm_100f")
        assert specs == [{"name": "custom_k", "target": "sm_100f", "family": nm}]
        res = aot.warm(targets="sm_100f", names=[nm])
        assert res["count"] == 1
        assert res["results"][0]["status"] == "compiled"
    finally:
        assert aot.unregister(nm) is True


def test_aot_record_and_warm_from_record_dedup_and_guards(tmp_path, monkeypatch):
    rec_file = tmp_path / "run.aotlog"
    cached_so = tmp_path / "cached.so"
    cached_so.write_bytes(b"so")

    with aot.record(rec_file):
        assert os.environ[aot.AOT_RECORD_ENV] == str(rec_file)
        entries = [
            {"kind": "program", "name": "k_cached", "target": "sm_100f", "cache_key": "c1", "so_path": str(cached_so), "stack_bytes": 0},
            {"kind": "program", "name": "k_cached", "target": "sm_100f", "cache_key": "c1", "so_path": str(cached_so), "stack_bytes": 0},
            {"kind": "program", "name": "k_miss", "target": "sm_100f", "cache_key": "c2", "so_path": str(tmp_path / "miss.so"), "stack_bytes": 0},
        ]
        rec_file.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    assert aot.AOT_RECORD_ENV not in os.environ

    parsed = aot.read_records(rec_file)
    assert len(parsed) == 2

    compiled: list[tuple[str, str]] = []
    res = aot.warm(
        from_record=rec_file,
        compile_fn=lambda rec, tgt: compiled.append((rec["name"], tgt)) or "ok",
    )
    assert res["count"] == 2
    assert compiled == [("k_miss", "sm_100f")]

    # Offline mode fails loud when a recorded artifact is missing.
    monkeypatch.setenv(aot.AOT_OFFLINE_ENV, "1")
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        aot.warm(from_record=rec_file, compile_fn=lambda r, t: "never")
    monkeypatch.delenv(aot.AOT_OFFLINE_ENV)

    # Zero-spill guard rejects non-zero int, bool, AND missing/None stack_bytes.
    bad_rec = tmp_path / "bad.aotlog"
    bad_rec.write_text(json.dumps({"kind": "program", "name": "k_bad", "target": "sm_100f", "cache_key": "b1", "stack_bytes": True}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero-spill"):
        aot.warm(from_record=bad_rec)
    none_rec = tmp_path / "none.aotlog"
    none_rec.write_text(json.dumps({"kind": "program", "name": "k_none", "target": "sm_100f", "cache_key": "b2"}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero-spill"):
        aot.warm(from_record=none_rec)


def test_aot_status_and_prune_via_cache_dir(tmp_path):
    cache_dir = tmp_path / "aot_cache"
    cache_dir.mkdir()
    st = aot.status(cache_dir=cache_dir)
    assert st["count"] == 0
    assert st["cache_dir"] == str(cache_dir)
    assert "splitk" in st["registered_families"]
    pr = aot.prune(cache_dir=cache_dir, all_entries=True)
    assert pr["removed"] == 0


def test_aot_warm_refuses_silent_noop_and_empty_autograd_optim():
    with pytest.raises(ValueError, match="non-empty specs"):
        aot.warm(targets="sm_100f", names=["autograd_optim"])
    nm = "_test_empty_family"
    try:
        aot.register(nm, precompile_fn=lambda target: [], description="empty test")
        with pytest.raises(RuntimeError, match="zero artifacts"):
            aot.warm(targets="sm_100f", names=[nm])
    finally:
        aot.unregister(nm)
