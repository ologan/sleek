# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only tests for Sleek v0.3.0 remote jobs (C1–C5): zero live cloud spend."""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from sleek.remote import (
    BudgetExceededError,
    BudgetLedger,
    Checkpointer,
    LocalSubprocessAdapter,
    ModalAdapter,
    StageHandle,
    VastAIAdapter,
    VerdaAdapter,
    WatchdogTeardown,
    build_ptxas_stripped_path,
    estimate_job_cost_usd,
    make_backend,
    replay_bundle,
    run,
    verify_bundle_closure,
    verify_cross_target,
)


def _make_synthetic_bundle(
    tmp_path: Path,
    *,
    stack_bytes: int | bool = 0,
    lint_verdict: str = "pass",
    drop_member: str | None = None,
    ptx_text: str | None = None,
    unsafe_member: str | None = None,
) -> Path:
    archive_path = tmp_path / "synthetic.tar.gz"
    manifest = {"program": "demo_k", "stack_bytes": stack_bytes, "regs": 64}
    meta = {
        "schema": "sleek.remote.bundle.v2",
        "target": "sm_100f",
        "kernels": [
            {
                "name": "demo_k",
                "so_rel": "kernels/00/demo_k.so",
                "header_rel": "kernels/00/demo_k.h",
                "manifest_rel": "kernels/00/demo_k.manifest.json",
                "lint": {"lint": lint_verdict},
            }
        ],
    }
    members: dict[str, bytes] = {
        "bundle.json": json.dumps(meta).encode("utf-8"),
        "kernels/00/demo_k.so": b"not-an-elf-placeholder",
        "kernels/00/demo_k.h": b"/* header */\n",
        "kernels/00/demo_k.manifest.json": json.dumps(manifest).encode("utf-8"),
    }
    if ptx_text is not None:
        members["kernels/00/demo_k.ptx"] = ptx_text.encode("utf-8")
    if drop_member is not None:
        members.pop(drop_member, None)
    with tarfile.open(archive_path, "w:gz") as tf:
        for nm, data in members.items():
            ti = tarfile.TarInfo(nm)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        if unsafe_member is not None:
            ti = tarfile.TarInfo(unsafe_member)
            data = b"evil"
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return archive_path


_CLEAN_PTX = """\
.version 9.1
.target sm_100f
.address_size 64
.visible .entry demo_k(.param .u64 p0) {
    ret;
}
"""

_WARP_MMA_PTX = """\
.version 8.8
.target sm_120a
.address_size 64
.visible .entry demo_k(.param .u64 p0) {
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};
    ret;
}
"""

_TCGEN05_PTX = """\
.version 9.1
.target sm_100f
.address_size 64
.visible .entry demo_k(.param .u64 p0) {
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r4], 64;
    elect.sync _|%p1, -1;
    @%p1 tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, {%r2, %r3};
    @%p1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r5];
    bar.sync 0;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r0, 64;
    ret;
}
"""


def test_c1_ptxas_stripped_path(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ptxas = fake_bin / "ptxas"
    fake_ptxas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ptxas.chmod(0o755)
    helper = fake_bin / "mytool"
    helper.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    helper.chmod(0o755)

    clean_path, tmp_dir = build_ptxas_stripped_path(str(fake_bin))
    try:
        assert tmp_dir is not None
        assert shutil.which("ptxas", path=clean_path) is None
        assert shutil.which("mytool", path=clean_path) is not None
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_c1_replay_bundle_offline_isolated_and_guards(tmp_path, monkeypatch):
    # Create a shadow directory with fake ptxas to prove replay strips it.
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    ptxas = fake_bin / "ptxas"
    ptxas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ptxas.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "should_be_ignored"))

    good = _make_synthetic_bundle(tmp_path, stack_bytes=0, lint_verdict="pass", ptx_text=_CLEAN_PTX)
    closure = verify_bundle_closure(good)
    assert closure["ok"] is True

    ep = tmp_path / "ep.py"
    ep.write_text(
        "import json, os, shutil, sys\n"
        "assert sys.flags.isolated == 1\n"
        "assert os.environ['SLEEK_AOT_OFFLINE'] == '1'\n"
        "assert os.environ['SLEEK_PTX_OFFLINE'] == '1'\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "assert shutil.which('ptxas') is None\n"
        "assert 'PYTHONPATH' not in os.environ\n"
        "print(json.dumps({'ok': True}))\n",
        encoding="utf-8",
    )
    res = replay_bundle(good, entrypoint=ep)
    assert res.ok is True, res.errors
    assert res.ptxas_stripped is True
    assert res.closure_ok is True
    assert res.entrypoint_rc == 0

    # Strict non-bool zero-spill check rejects int > 0 AND bool.
    s1 = tmp_path / "s1"
    s1.mkdir()
    b_spill = _make_synthetic_bundle(s1, stack_bytes=16)
    assert replay_bundle(b_spill).ok is False

    s2 = tmp_path / "s2"
    s2.mkdir()
    b_bool = _make_synthetic_bundle(s2, stack_bytes=True)
    r_bool = replay_bundle(b_bool)
    assert r_bool.ok is False
    assert any("not bool" in e for e in r_bool.errors)

    s3 = tmp_path / "s3"
    s3.mkdir()
    b_lint = _make_synthetic_bundle(s3, lint_verdict="fail")
    assert replay_bundle(b_lint).ok is False

    s4 = tmp_path / "s4"
    s4.mkdir()
    b_miss = _make_synthetic_bundle(s4, drop_member="kernels/00/demo_k.so")
    assert verify_bundle_closure(b_miss)["ok"] is False
    assert replay_bundle(b_miss).ok is False

    s5 = tmp_path / "s5"
    s5.mkdir()
    b_slip = _make_synthetic_bundle(s5, unsafe_member="../escape.txt")
    assert verify_bundle_closure(b_slip)["ok"] is False
    assert replay_bundle(b_slip).ok is False


def test_c2_ledger_v2_flock_jsonl_caps_and_watchdog(tmp_path):
    ledger_md = tmp_path / "ledger.md"
    ledger = BudgetLedger(
        ledger_md,
        cap_usd=2.00,
        session_id="sess-a",
        session_cap_usd=1.00,
        lifetime_cap_usd=1.50,
        max_run_usd=0.80,
    )
    est_modal = estimate_job_cost_usd("B200", 10.0, backend="modal", include_startup=True)
    est_vast = estimate_job_cost_usd("B200", 10.0, backend="vastai", include_startup=True)
    est_verda = estimate_job_cost_usd("B200", 10.0, backend="verda", include_startup=True)
    assert est_modal["startup_overhead_s"] == 60.0
    assert est_vast["min_bill_s"] == 60.0
    assert est_verda["billing_step_s"] == 60.0
    assert est_modal["cost_usd"] > 0.0

    # Paid check requires explicit max_run_usd.
    with pytest.raises(ValueError):
        BudgetLedger(tmp_path / "l2.md", cap_usd=10.0).check_job("B200", 10.0, backend="modal", max_run_usd=None)

    # Per-run cap enforced.
    with pytest.raises(BudgetExceededError):
        ledger.check_job("B200", 600.0, backend="modal", max_run_usd=0.50)

    c1 = ledger.record("j1", "B200", "abc123456789", 300.0, "ok", backend="modal", session_id="sess-a")
    assert c1 == pytest.approx(0.63)
    assert ledger.jsonl_path.is_file()
    assert ledger.path.is_file()
    assert len(ledger.read_entries()) == 1

    # Session cap ($1.00) blocks another $0.45 run in sess-a, while sess-b can still run within lifetime cap ($1.50).
    with pytest.raises(BudgetExceededError):
        ledger.check("B200", 200.0, backend="modal", session_id="sess-a")
    ledger.check("B200", 200.0, backend="modal", session_id="sess-b")

    summary = ledger.summary()
    assert summary["by_backend"]["modal"]["runs"] == 1
    assert summary["by_session"]["sess-a"] == pytest.approx(0.63)

    # Legacy Markdown migration preserves prior spend on first v2 JSONL write.
    leg_md = tmp_path / "legacy.md"
    leg_md.write_text(
        BudgetLedger.HEADER
        + "| 2026-12-01 00:00:00 | old | B200 | `111111111111` | 100.00 | 0.0021 | $0.2100 | $0.2100 | ok |\n",
        encoding="utf-8",
    )
    leg = BudgetLedger(leg_md, cap_usd=1.00)
    assert leg.spent_usd() == pytest.approx(0.21)
    leg.record("new", "B200", "222222222222", 100.0, "ok", backend="modal")
    assert leg.spent_usd() == pytest.approx(0.42)
    assert len(leg.read_entries()) == 2

    # Watchdog teardown executes LIFO once and isolates callback errors.
    order: list[str] = []
    with pytest.raises(RuntimeError, match="boom"):
        with WatchdogTeardown() as wd:
            wd.register(lambda: order.append("first"), label="first")
            wd.register(lambda: (_ for _ in ()).throw(ValueError("bad cleanup")), label="bad")
            wd.register(lambda: order.append("last"), label="last")
            raise RuntimeError("boom")
    assert order == ["last", "first"]
    assert len(wd.errors) == 1


class _MockTransport:
    def __init__(self, *, fail_exec: bool = False):
        self.fail_exec = fail_exec
        self.staged: list[Path] = []
        self.exec_env: dict[str, str] = {}
        self.torn_down: list[str] = []

    def stage(self, local_dir: Path, *, gpu: str, remote_dir: str, env: dict[str, str], dry_run: bool):
        self.staged.append(local_dir)
        return {"instance_id": f"mock-{gpu.lower()}-1", "remote_dir": remote_dir}

    def execute(self, command: list[str], *, handle: StageHandle, env: dict[str, str], timeout_s: float):
        self.exec_env = dict(env)
        if self.fail_exec:
            raise RuntimeError("remote crash")
        return {"returncode": 0, "stdout": "remote ok", "stderr": "", "wall_s": 5.0}

    def pull(self, remote_paths: list[str], local_dir: Path, *, handle: StageHandle):
        out = []
        for rp in remote_paths:
            p = local_dir / Path(rp).name
            p.write_text("artifact", encoding="utf-8")
            out.append(p)
        return out

    def teardown(self, handle: StageHandle):
        self.torn_down.append(handle.instance_id)


def test_c3_remote_job_runner_across_backends(tmp_path):
    # Mandatory max_usd for paid backends.
    script = tmp_path / "train.py"
    so_dummy = tmp_path / "k0.so"
    so_dummy.write_bytes(b"so")
    script.write_text(
        "import json, os\n"
        "rec = os.environ.get('SLEEK_AOT_RECORD')\n"
        "if rec:\n"
        "    with open(rec, 'a', encoding='utf-8') as f:\n"
        f"        f.write(json.dumps({{'kind':'program','name':'k0','target':'sm_100f','cache_key':'ck0','so_path':{str(so_dummy)!r},'regs':64,'stack_bytes':0}}) + '\\n')\n"
        "print('dry ok')\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="max_usd"):
        run(script, gpu="B200", backend="modal", max_usd=None)
    with pytest.raises(ValueError, match="max_usd"):
        run(script, gpu="B200", backend="modal", max_usd=True)  # type: ignore[arg-type]

    for b_cls, b_name in ((ModalAdapter, "modal"), (VastAIAdapter, "vastai"), (VerdaAdapter, "verda")):
        tr = _MockTransport()
        adapter = b_cls(gpu="B200", transport=tr)
        ledger = BudgetLedger(tmp_path / f"{b_name}.md", cap_usd=10.0)
        res = run(
            script,
            gpu="B200",
            backend=b_name,
            max_usd=5.0,
            timeout_s=60.0,
            ledger=ledger,
            backend_adapter=adapter,
            result_paths=["metrics.json"],
            pull_dir=tmp_path / f"pull_{b_name}",
        )
        assert res.status == "ok", res
        assert res.closure_count == 1
        assert res.teardown_called is True
        assert tr.exec_env["SLEEK_AOT_OFFLINE"] == "1"
        assert tr.exec_env["SLEEK_PTX_OFFLINE"] == "1"
        assert tr.exec_env["SLEEK_PTXAS_GUARD"] == "1"
        assert "PATH" not in tr.exec_env
        assert tr.exec_env["SLEEK_OFFLINE_INDEX"].startswith("/tmp/sleek_job_")
        assert len(res.pulled_files) == 1
        assert len(tr.torn_down) == 1
        assert ledger.spent_usd() > 0.0

    # Teardown guaranteed on remote failure.
    tr_fail = _MockTransport(fail_exec=True)
    fail_adapter = ModalAdapter(gpu="B200", transport=tr_fail)
    fail_res = run(
        script,
        gpu="B200",
        backend="modal",
        max_usd=5.0,
        timeout_s=60.0,
        ledger=BudgetLedger(tmp_path / "fail.md", cap_usd=10.0),
        backend_adapter=fail_adapter,
    )
    assert fail_res.status == "error"
    assert fail_res.teardown_called is True
    assert len(tr_fail.torn_down) == 1

    # Factory parsing + local adapter check.
    assert make_backend("local").name == "local"
    assert isinstance(make_backend("vast:B200"), VastAIAdapter)
    assert isinstance(make_backend("verda:H200"), VerdaAdapter)
    assert isinstance(make_backend("local"), LocalSubprocessAdapter)


def test_c4_checkpointer_atomic_signal_and_resume(tmp_path):
    synced: list[tuple[Path, dict]] = []
    ckpt = Checkpointer(tmp_path / "ckpts", "run_42", sync_hook=lambda d, m: synced.append((d, m)), every_steps=5)
    assert ckpt.resume() is None
    assert ckpt.is_completed() is False

    # Save NumPy state + verify atomic reload & sync hook.
    rec1 = ckpt.save(5, {"w": np.arange(6, dtype=np.float32)}, metadata={"loss": 1.25})
    assert rec1.state_format == "npz"
    assert len(synced) == 1
    assert ckpt.should_save(5) is True
    assert ckpt.should_save(4) is False

    resumed = ckpt.resume()
    assert resumed is not None and resumed.step == 5
    loaded = ckpt.load_state(resumed)
    assert loaded is not None and np.array_equal(loaded["w"], np.arange(6, dtype=np.float32))

    # Signal handler sets flag cleanly with zero I/O.
    with ckpt:
        os.kill(os.getpid(), signal.SIGTERM)
        assert ckpt.preemption_requested is True
        assert ckpt.preemption_signal == signal.SIGTERM
        rec2 = ckpt.flush_if_preempted(6, {"step_val": 6})
        assert rec2 is not None and rec2.metadata["preempted"] is True

    # Completed flag enables idempotent skip.
    ckpt.save(10, {"done": True}, completed=True)
    assert ckpt.is_completed() is True

    # Corruption detected via SHA-256 check.
    rec_latest = ckpt.resume()
    assert rec_latest is not None and rec_latest.state_file is not None
    rec_latest.state_file.write_text('{"corrupt": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        ckpt.resume(verify_sha256=True)


@dataclass
class _FakeArt:
    name: str
    target: str
    so_path: Path
    ptx_text: str
    stack_bytes: int | bool = 0
    regs: int = 64
    plan_hash: str = "ph"
    ptx_norm: str = ""


def test_c5_verify_cross_target_and_verdict_cache(tmp_path):
    calls = {"n": 0}
    so_120 = tmp_path / "k_120.so"
    so_100 = tmp_path / "k_100.so"
    so_120.write_bytes(b"120")
    so_100.write_bytes(b"100")

    def _compile(_prog, tgt: str):
        calls["n"] += 1
        if tgt == "sm_120a":
            return _FakeArt("demo_k", tgt, so_120, _WARP_MMA_PTX, ptx_norm="norm120")
        return _FakeArt("demo_k", tgt, so_100, _TCGEN05_PTX, ptx_norm="norm100")

    vcache_dir = tmp_path / "vcache"
    r1 = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        verdict_cache_dir=vcache_dir,
        compile_fn=_compile,
        local_desk_check=lambda la, ra: True,
    )
    assert r1.ok is True
    assert r1.cache_hit is False
    assert "tcgen05" in r1.port_diff["added_features"]
    assert r1.desk_check_ok is True

    # Second run skips via VerdictCache.
    r2 = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        verdict_cache_dir=vcache_dir,
        compile_fn=_compile,
        local_desk_check=lambda la, ra: True,
    )
    assert r2.ok is True
    assert r2.cache_hit is True
    assert r2.cache_key == r1.cache_key

    # Spill on remote target fails loud.
    r_spill = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        use_verdict_cache=False,
        compile_fn=lambda _p, t: _FakeArt("demo_k", t, so_100, _TCGEN05_PTX, stack_bytes=8 if t == "sm_100f" else 0),
    )
    assert r_spill.ok is False
    assert any("stack spill" in e for e in r_spill.errors)

    # Missing/non-int stack_bytes fails loud under strict guard.
    r_none = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        use_verdict_cache=False,
        compile_fn=lambda _p, t: _FakeArt("demo_k", t, so_100, _TCGEN05_PTX, stack_bytes=None if t == "sm_100f" else 0),  # type: ignore[arg-type]
    )
    assert r_none.ok is False
    assert any("strict non-bool int" in e for e in r_none.errors)

    # Changing local .so bytes invalidates VerdictCache key.
    so_120.write_bytes(b"120-modified")
    r3 = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        verdict_cache_dir=vcache_dir,
        compile_fn=_compile,
        local_desk_check=lambda la, ra: True,
    )
    assert r3.cache_key != r1.cache_key
    assert r3.cache_hit is False


def test_adv_v1_regressions_remote_security_and_nan(tmp_path, monkeypatch):
    # 1. NaN/Inf/negative caps and truncated JSONL fail loud in BudgetLedger.
    with pytest.raises(ValueError):
        BudgetLedger(tmp_path / "nan.md", cap_usd=float("nan"))
    with pytest.raises(ValueError):
        estimate_job_cost_usd("B200", float("nan"), backend="modal")
    led = BudgetLedger(tmp_path / "trunc.md", cap_usd=5.0)
    led.record("j1", "B200", "aaa111222333", 100.0, "ok", backend="modal")
    txt = led.jsonl_path.read_text(encoding="utf-8")
    led.jsonl_path.write_text(txt[:-6], encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupt or truncated"):
        led.spent_usd()

    # 2. Path traversal blocked in Checkpointer.resume(), bundle._is_safe_rel_path(), and job staging.
    ckpt = Checkpointer(tmp_path / "ck", "r1")
    ckpt.run_dir.mkdir(parents=True)
    ckpt.latest_path.write_text(json.dumps({"run_id": "r1", "step": 1, "step_dir": "../..", "state_file": "evil"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe checkpoint"):
        ckpt.resume()

    assert verify_bundle_closure(_make_synthetic_bundle(tmp_path, unsafe_member="C:/Windows/evil"))["ok"] is False
    nul_d = tmp_path / "nul"
    nul_d.mkdir()
    assert verify_bundle_closure(_make_synthetic_bundle(nul_d, unsafe_member="a/\x00b"))["ok"] is False

    # 3. replay_bundle isolates HOME/SLEEK_HOME/LD_* and blocks env_extra overrides + nvcc/ptxas-* binaries.
    fb = tmp_path / "compbin"
    fb.mkdir()
    for nm in ("ptxas", "ptxas-13.5", "nvcc", "oktool"):
        p = fb / nm
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    clean_p, tdir = build_ptxas_stripped_path(str(fb))
    try:
        assert shutil.which("ptxas", path=clean_p) is None
        assert shutil.which("ptxas-13.5", path=clean_p) is None
        assert shutil.which("nvcc", path=clean_p) is None
        assert shutil.which("oktool", path=clean_p) is not None
    finally:
        if tdir is not None:
            shutil.rmtree(tdir, ignore_errors=True)

    monkeypatch.setenv("SLEEK_HOME", "/should/not/leak")
    ep = tmp_path / "ep_iso.py"
    ep.write_text(
        "import os\n"
        "assert os.environ['SLEEK_HOME'].startswith(os.environ['SLEEK_REPLAY_DIR'])\n"
        "assert os.environ['SLEEK_PTXAS_GUARD'] == '1'\n",
        encoding="utf-8",
    )
    iso_d = tmp_path / "iso_b"
    iso_d.mkdir()
    iso_res = replay_bundle(
        _make_synthetic_bundle(iso_d, stack_bytes=0),
        entrypoint=ep,
        env_extra={"SLEEK_PTXAS_GUARD": "0", "SLEEK_HOME": "/evil"},
    )
    assert iso_res.ok is True, iso_res.errors

    # 4. Paid remote job uses remote-relative paths, rejects callables, returns recorded error cost, and blocks traversal.
    with pytest.raises(ValueError, match="callables"):
        run(lambda: None, gpu="B200", backend="modal", max_usd=5.0)
    so_d = tmp_path / "k.so"
    so_d.write_bytes(b"so")
    trav_script = tmp_path / "trav.py"
    trav_script.write_text(
        f"import json, os\nopen(os.environ['SLEEK_AOT_RECORD'],'w').write(json.dumps({{'kind':'program','name':'k','target':'../../escaped','cache_key':'c','so_path':{str(so_d)!r},'stack_bytes':0}})+'\\n')\n",
        encoding="utf-8",
    )
    r_trav = run(trav_script, gpu="B200", backend="modal", max_usd=5.0, backend_adapter=ModalAdapter(gpu="B200", transport=_MockTransport()), ledger=BudgetLedger(tmp_path / "t.md", cap_usd=10.0))
    assert r_trav.status == "error"
    assert "Unsafe staging" in r_trav.error

    good_script = tmp_path / "good.py"
    good_script.write_text("print('ok')\n", encoding="utf-8")
    tr_ok = _MockTransport()
    r_ok = run(good_script, gpu="B200", backend="modal", max_usd=5.0, timeout_s=60.0, backend_adapter=ModalAdapter(gpu="B200", transport=tr_ok), ledger=BudgetLedger(tmp_path / "ok.md", cap_usd=10.0))
    assert r_ok.status == "ok"
    assert tr_ok.exec_env["SLEEK_OFFLINE_INDEX"].startswith("/tmp/sleek_job_")
    assert "PATH" not in tr_ok.exec_env

    tr_err = _MockTransport(fail_exec=True)
    l_err = BudgetLedger(tmp_path / "err.md", cap_usd=10.0)
    r_err = run(good_script, gpu="B200", backend="modal", max_usd=5.0, timeout_s=60.0, backend_adapter=ModalAdapter(gpu="B200", transport=tr_err), ledger=l_err)
    assert r_err.status == "error"
    assert r_err.actual_cost_usd == pytest.approx(l_err.spent_usd())

    # 5. VastAIAdapter validates bid_usd_per_hr.
    with pytest.raises(ValueError, match="bid_usd_per_hr"):
        VastAIAdapter(gpu="B200", bid_usd_per_hr=float("nan"))


def test_adv_v2_regressions_budget_nan_jsonl_callable_and_strict_guards(tmp_path):
    from sleek.remote.forecast import KernelForecastStats, forecast_run
    from sleek.remote.preflight import preflight_artifact

    # 1. NaN/Infinity JSONL row in BudgetLedger fails loud (never bypasses cap_usd).
    for bad_json in ('{"cost_usd": NaN}\n', '{"cost_usd": Infinity}\n', '{"cost_usd": -0.5}\n', '{"cost_usd": true}\n'):
        lp = tmp_path / f"nan_{abs(hash(bad_json))}.md"
        led = BudgetLedger(lp, cap_usd=0.10)
        led.jsonl_path.write_text(bad_json, encoding="utf-8")
        with pytest.raises(RuntimeError):
            led.check("B200", 100.0)

    # remaining_usd() respects self.session_cap_usd even when session_id=None.
    s_led = BudgetLedger(tmp_path / "sess_rem.md", cap_usd=10.0, session_id="s1", session_cap_usd=1.00)
    s_led.record("j1", "B200", "abc123456789", 100.0, "ok", backend="modal", session_id="s1")
    assert s_led.remaining_usd() == pytest.approx(0.79)

    # 2. Local non-dry-run callable actually executes and surfaces exceptions.
    ran_flag = {"called": False}

    def _local_ok():
        ran_flag["called"] = True
        return "done-local"

    r_loc = run(_local_ok, gpu="local", backend="local", dry_run_first=False, dry_run_only=False)
    assert r_loc.status == "ok"
    assert ran_flag["called"] is True
    assert "done-local" in r_loc.stdout

    def _local_boom():
        raise ValueError("callable exploded")

    r_boom = run(_local_boom, gpu="local", backend="local", dry_run_first=False, dry_run_only=False)
    assert r_boom.status == "failed"
    assert r_boom.returncode == 1
    assert "callable exploded" in r_boom.stderr

    # 3. preflight_artifact strict stack_bytes rejects None; replay_bundle rejects non-'pass' fence_lint.
    class _DummyArt:
        name = "k"
        target = "sm_100f"
        so_path = str(tmp_path / "missing.so")
        lint = {"lint": "pass"}
        ptx_norm = ""
        ptx_bag = ""
        regs = 32
        stack_bytes = None
        max_glibc = ""

    pf = preflight_artifact(_DummyArt(), raise_on_fail=False)
    assert pf.ok is False
    assert any("stack_bytes" in e for e in pf.errors)

    bdir = tmp_path / "b_vac"
    bdir.mkdir()
    assert replay_bundle(_make_synthetic_bundle(bdir, lint_verdict="vacuous")).ok is False

    # 4. forecast_run does not exempt stack_bytes=None or 'unknown' lint.
    frep = forecast_run(
        target_device="B200",
        kernels=[KernelForecastStats(name="u", stack_bytes=None, fence_lint="unknown", pdl_lint="unknown")],
    )
    assert "INVALID_STACK_BYTES:u" in frep.regression_flags
    assert "FENCE_LINT_FAIL:u" in frep.regression_flags
    assert "PDL_LINT_FAIL:u" in frep.regression_flags

    # 5. verify_cross_target rejects bool max_stack_bytes and invalidates cache when remote_so changes.
    s120 = tmp_path / "v_120.so"
    s100 = tmp_path / "v_100.so"
    s120.write_bytes(b"a")
    s100.write_bytes(b"b")
    with pytest.raises(ValueError, match="max_stack_bytes"):
        verify_cross_target(
            "demo_k",
            local_target="sm_120a",
            remote_target="sm_100f",
            max_stack_bytes=True,  # type: ignore[arg-type]
            compile_fn=lambda _p, t: _FakeArt("demo_k", t, s120 if t == "sm_120a" else s100, _WARP_MMA_PTX if t == "sm_120a" else _TCGEN05_PTX),
        )
    vc = tmp_path / "vc2"
    vr1 = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        verdict_cache_dir=vc,
        compile_fn=lambda _p, t: _FakeArt("demo_k", t, s120 if t == "sm_120a" else s100, _WARP_MMA_PTX if t == "sm_120a" else _TCGEN05_PTX, ptx_norm="n1"),
    )
    s100.write_bytes(b"b-changed")
    vr2 = verify_cross_target(
        "demo_k",
        local_target="sm_120a",
        remote_target="sm_100f",
        verdict_cache_dir=vc,
        compile_fn=lambda _p, t: _FakeArt("demo_k", t, s120 if t == "sm_120a" else s100, _WARP_MMA_PTX if t == "sm_120a" else _TCGEN05_PTX, ptx_norm="n1"),
    )
    assert vr2.cache_key != vr1.cache_key
    assert vr2.cache_hit is False


def test_local_callable_scoped_env_restoration_and_watchdog_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Local in-process callables run with scoped ``remote_env``, restore ``os.environ`` on return/exception, and wire WatchdogTeardown."""
    import threading
    import time

    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    fake_ptxas = fake_bin / "ptxas"
    fake_ptxas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ptxas.chmod(0o755)
    orig_path = f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    monkeypatch.setenv("PATH", orig_path)
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "0")
    monkeypatch.delenv("SLEEK_PTX_OFFLINE", raising=False)
    monkeypatch.delenv("SLEEK_PTXAS_GUARD", raising=False)
    monkeypatch.delenv("SLEEK_OFFLINE_INDEX", raising=False)
    monkeypatch.delenv("SLEEK_TEST_SCOPED_CUSTOM", raising=False)

    # 1. Normal return: remote_env applied inside callable, restored afterward, teardown called once.
    observed_ok: dict[str, str | None] = {}
    tr_ok = _MockTransport()
    adapter_ok = LocalSubprocessAdapter(gpu="local", transport=tr_ok)

    def _ok_callable():
        observed_ok["aot_offline"] = os.environ.get("SLEEK_AOT_OFFLINE")
        observed_ok["ptx_offline"] = os.environ.get("SLEEK_PTX_OFFLINE")
        observed_ok["ptxas_guard"] = os.environ.get("SLEEK_PTXAS_GUARD")
        observed_ok["offline_index"] = os.environ.get("SLEEK_OFFLINE_INDEX")
        observed_ok["custom"] = os.environ.get("SLEEK_TEST_SCOPED_CUSTOM")
        observed_ok["ptxas_which"] = shutil.which("ptxas")
        return "env-ok"

    res_ok = run(
        _ok_callable,
        gpu="local",
        backend="local",
        dry_run_first=False,
        dry_run_only=False,
        env={"SLEEK_TEST_SCOPED_CUSTOM": "42"},
        backend_adapter=adapter_ok,
        ledger=BudgetLedger(tmp_path / "l_ok.md", cap_usd=5.0),
    )
    assert res_ok.status == "ok" and "env-ok" in res_ok.stdout
    assert res_ok.teardown_called is True
    assert len(tr_ok.torn_down) == 1
    assert observed_ok["aot_offline"] == "1"
    assert observed_ok["ptx_offline"] == "1"
    assert observed_ok["ptxas_guard"] == "1"
    assert observed_ok["offline_index"] and observed_ok["offline_index"].endswith("offline_index.json")
    assert observed_ok["custom"] == "42"
    assert observed_ok["ptxas_which"] is None
    # Prior os.environ state fully restored.
    assert os.environ.get("PATH") == orig_path
    assert os.environ.get("SLEEK_AOT_OFFLINE") == "0"
    assert "SLEEK_PTX_OFFLINE" not in os.environ
    assert "SLEEK_PTXAS_GUARD" not in os.environ
    assert "SLEEK_OFFLINE_INDEX" not in os.environ
    assert "SLEEK_TEST_SCOPED_CUSTOM" not in os.environ

    # 2. Exception path: remote_env applied, watchdog triggers teardown once, os.environ restored.
    observed_err: dict[str, str | None] = {}
    tr_err = _MockTransport()
    adapter_err = LocalSubprocessAdapter(gpu="local", transport=tr_err)

    def _err_callable():
        observed_err["aot_offline"] = os.environ.get("SLEEK_AOT_OFFLINE")
        observed_err["ptxas_guard"] = os.environ.get("SLEEK_PTXAS_GUARD")
        observed_err["custom"] = os.environ.get("SLEEK_TEST_SCOPED_CUSTOM")
        raise RuntimeError("scoped-boom")

    res_err = run(
        _err_callable,
        gpu="local",
        backend="local",
        dry_run_first=False,
        dry_run_only=False,
        env={"SLEEK_TEST_SCOPED_CUSTOM": "99"},
        backend_adapter=adapter_err,
        ledger=BudgetLedger(tmp_path / "l_err.md", cap_usd=5.0),
    )
    assert res_err.status == "failed" and res_err.returncode == 1
    assert "scoped-boom" in res_err.stderr
    assert res_err.teardown_called is True
    assert len(tr_err.torn_down) == 1
    assert observed_err == {"aot_offline": "1", "ptxas_guard": "1", "custom": "99"}
    assert os.environ.get("PATH") == orig_path
    assert os.environ.get("SLEEK_AOT_OFFLINE") == "0"
    assert "SLEEK_PTXAS_GUARD" not in os.environ
    assert "SLEEK_TEST_SCOPED_CUSTOM" not in os.environ

    # 3. Watchdog timeout path: teardown fires asynchronously on timeout and remains idempotent (called once).
    wd_fired = threading.Event()

    class _WatchdogTransport(_MockTransport):
        def teardown(self, handle: StageHandle):
            super().teardown(handle)
            wd_fired.set()

    tr_wd = _WatchdogTransport()
    adapter_wd = LocalSubprocessAdapter(gpu="local", transport=tr_wd)
    fired_mid_run = {"value": False}

    def _slow_callable():
        fired_mid_run["value"] = wd_fired.wait(timeout=1.0)
        return "slow-done"

    res_wd = run(
        _slow_callable,
        gpu="local",
        backend="local",
        timeout_s=0.05,
        dry_run_first=False,
        dry_run_only=False,
        backend_adapter=adapter_wd,
        ledger=BudgetLedger(tmp_path / "l_wd.md", cap_usd=5.0),
    )
    time.sleep(0.01)
    assert fired_mid_run["value"] is True
    assert res_wd.teardown_called is True
    assert len(tr_wd.torn_down) == 1
    assert os.environ.get("SLEEK_AOT_OFFLINE") == "0"
    assert "SLEEK_PTXAS_GUARD" not in os.environ
