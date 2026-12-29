# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Sleek v0.3.0 Wave 2b: 2-level CAS, remote tiers, CLI, sleekd daemon, warm records, and sm_100f routing."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# P1-5: Two-Level CAS, Level-2 Key Invariant, GC, Closure Export/Import, Tiers
# ---------------------------------------------------------------------------


def test_cas_level2_key_distinguishes_all_sass_options() -> None:
    from sleek._cas import level2_key, ptx_norm_sha256

    p1 = ".version 9.0\n.target sm_100f\n// banner v1\n.entry k() { ret; }\n"
    p2 = ".version 9.0\n.target sm_100f\n// banner v2\n.entry k() { ret; }\n"
    s1, s2 = ptx_norm_sha256(p1), ptx_norm_sha256(p2)
    assert s1 == s2  # comments ignored

    base = level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O3",), max_regs=None, fmad=True, target="sm_100f", ptxas_ver="13.5/13.5.79"
    )
    assert base != level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O3",), max_regs=None, fmad=False, target="sm_100f", ptxas_ver="13.5/13.5.79"
    )
    assert base != level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O3",), max_regs=64, fmad=True, target="sm_100f", ptxas_ver="13.5/13.5.79"
    )
    assert base != level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O2",), max_regs=None, fmad=True, target="sm_100f", ptxas_ver="13.5/13.5.79"
    )
    assert base != level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O3",), max_regs=None, fmad=True, target="sm_103a", ptxas_ver="13.5/13.5.79"
    )
    assert base != level2_key(
        ptx_norm_sha=s1, ptxas_flags=("-O3",), max_regs=None, fmad=True, target="sm_100f", ptxas_ver="13.6/13.6.0"
    )


def test_cas_early_cutoff_strict_stack_gc_and_closure_roundtrip(tmp_path: Path) -> None:
    from sleek._cas import CasStore, level2_key, ptx_norm_sha256

    cs = CasStore(tmp_path / "cas")
    ptx = ".version 9.0\n.target sm_100f\n.entry k() { ret; }\n"
    p_sha = ptx_norm_sha256(ptx)
    k2 = level2_key(ptx_norm_sha=p_sha, target="sm_100f", ptxas_ver="13.5/13.5.79", max_regs=48, fmad=True)

    # Strict non-bool int enforcement for stack_bytes (I6).
    for bad in (None, False, True, "0"):
        with pytest.raises(ValueError, match="stack_bytes"):
            cs.put_l2(
                k2,
                blob_bytes={"so": b"\x7fELF"},
                target="sm_100f",
                ptx_norm_sha=p_sha,
                regs=32,
                stack_bytes=bad,  # type: ignore[arg-type]
            )

    cs.put_l2(
        k2,
        blob_bytes={"so": b"\x7fELF-so", "h": b"// hdr\n", "manifest": b"{}", "ptx": ptx.encode("utf-8")},
        target="sm_100f",
        ptx_norm_sha=p_sha,
        regs=32,
        stack_bytes=0,
        max_regs=48,
        fmad=True,
        ptxas_ver="13.5/13.5.79",
    )
    cs.put_l1("lk_alpha", ptx_norm_sha=p_sha, l2_key=k2, target="sm_100f", kind="cute_factory", name="alpha")

    # Early cutoff materializes all blobs cleanly without re-running ptxas/link.
    dest = {
        "so": tmp_path / "out" / "a.so",
        "h": tmp_path / "out" / "a.h",
        "manifest": tmp_path / "out" / "a.manifest.json",
        "ptx": tmp_path / "out" / "a.ptx",
    }
    doc = cs.materialize_l2(k2, dest)
    assert doc is not None and doc["stack_bytes"] == 0 and doc["regs"] == 32
    assert dest["so"].read_bytes() == b"\x7fELF-so"

    # Closure export + import into a fresh store.
    arc = tmp_path / "closure.tar.gz"
    exp = cs.export_closure(arc, l1_keys=["lk_alpha"])
    assert exp["l1_entries"] == 1 and exp["l2_entries"] == 1 and exp["blobs"] == 4
    cs2 = CasStore(tmp_path / "cas2")
    imp = cs2.import_closure(arc)
    assert imp["l1_entries"] == 1 and imp["l2_entries"] == 1 and imp["blobs"] == 4
    assert cs2.get_l2(k2) is not None

    # Generation + LRU GC drops older generation and sweeps orphaned blobs.
    cs.bump_generation()
    cs.bump_generation()
    k2_new = level2_key(ptx_norm_sha=p_sha, target="sm_100f", ptxas_ver="13.5/13.5.79", max_regs=64, fmad=True)
    cs.put_l2(
        k2_new,
        blob_bytes={"so": b"\x7fELF-new"},
        target="sm_100f",
        ptx_norm_sha=p_sha,
        regs=64,
        stack_bytes=0,
    )
    gc_rep = cs.gc(keep_generations=1)
    assert gc_rep["removed_l2"] == 1 and gc_rep["remaining_l2"] == 1
    assert cs.get_l2(k2) is None and cs.get_l2(k2_new) is not None

    # Spill guard rejects non-zero stack unless allow_spill=True.
    k2_spill = level2_key(ptx_norm_sha=p_sha, target="sm_100f", ptxas_ver="13.5/13.5.79", max_regs=24, fmad=True)
    cs.put_l2(
        k2_spill,
        blob_bytes={"so": b"\x7fELF-sp"},
        target="sm_100f",
        ptx_norm_sha=p_sha,
        regs=24,
        stack_bytes=16,
    )
    with pytest.raises(RuntimeError, match="spilled"):
        cs.materialize_l2(k2_spill, {"so": tmp_path / "sp.so"})


def test_cas_remote_tiers_local_modal_and_http_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from sleek._cas import (
        CasStore,
        ModalVolumeTier,
        level2_key,
        ptx_norm_sha256,
        pull_from_tier,
        push_to_tier,
        tier_from_uri,
    )
    from sleek._cli import cache as cache_cli

    src = CasStore(tmp_path / "src")
    p_sha = ptx_norm_sha256(".version 9.0\n.target sm_100f\n.entry t() { ret; }\n")
    k2 = level2_key(ptx_norm_sha=p_sha, target="sm_100f", ptxas_ver="13.5/13.5.79")
    src.put_l2(k2, blob_bytes={"so": b"\x7fELF-tier"}, target="sm_100f", ptx_norm_sha=p_sha, regs=16, stack_bytes=0)
    src.put_l1("lk1", ptx_norm_sha=p_sha, l2_key=k2, target="sm_100f", name="t")

    # 1. File tier round-trip (also exercises ModalVolumeTier mounted path).
    remote_dir = tmp_path / "vol"
    remote_dir.mkdir()
    modal_tier = ModalVolumeTier("sleek-test-vol", mount_path=remote_dir, prefix="cas")
    push_rep = push_to_tier(src, modal_tier)
    assert push_rep["blobs_uploaded"] == 1 and push_rep["l2_pushed"] == 1
    dst = CasStore(tmp_path / "dst")
    pull_rep = pull_from_tier(dst, modal_tier)
    assert pull_rep["blobs_pulled"] == 1 and pull_rep["missing"] == []
    assert dst.get_l2(k2) is not None

    # 2. HTTP tier round-trip using stdlib http.server (zero boto3).
    store_mem: dict[str, bytes] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def do_HEAD(self) -> None:
            self.send_response(200 if self.path.lstrip("/") in store_mem else 404)
            self.end_headers()

        def do_PUT(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            store_mem[self.path.lstrip("/")] = self.rfile.read(ln)
            self.send_response(201)
            self.end_headers()

        def do_GET(self) -> None:
            raw = store_mem.get(self.path.lstrip("/"))
            if raw is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        htier = tier_from_uri(f"http://127.0.0.1:{port}")
        p_http = push_to_tier(src, htier)
        assert p_http["blobs_uploaded"] == 1
        dst_h = CasStore(tmp_path / "dst_http")
        r_http = pull_from_tier(dst_h, htier, l1_keys=["lk1"])
        assert r_http["blobs_pulled"] == 1 and dst_h.get_l2(k2) is not None
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. CLI status/gc/export/import smoke.
    assert cache_cli.main(["status", "--root", str(src.root), "--no-legacy", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["l2_entries"] == 1
    arc = tmp_path / "cli_closure.tar.gz"
    assert cache_cli.main(["export", str(arc), "--closure", "--root", str(src.root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["blobs"] == 1
    assert cache_cli.main(["gc", "--root", str(src.root), "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True


# ---------------------------------------------------------------------------
# P1-6: sleekd Unix-Socket Compile Daemon (Offline Guard, Budget, Longest-First)
# ---------------------------------------------------------------------------


def test_compile_daemon_offline_guard_longest_first_and_rebuild_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek._compile_daemon import (
        CompileDaemon,
        DaemonConfig,
        is_running,
        rebuild_stale,
        shutdown_daemon,
        status,
        submit_batch,
    )

    sock = tmp_path / "sleekd.sock"
    seen_order: list[str] = []
    stale_flag = {"k_a": False, "k_b": True}

    def _fake_compile(spec: Any) -> dict[str, Any]:
        nm = str(spec["name"])
        seen_order.append(nm)
        dur = 0.05 if nm == "slow_k" else 0.01
        time.sleep(dur)
        return {"ok": True, "name": nm, "cached": False, "compile_s": dur}

    cfg = DaemonConfig(socket_path=sock, max_workers=1, cas_root=tmp_path / "cas")
    daemon = CompileDaemon(cfg, compile_fn=_fake_compile, stale_fn=lambda sp: stale_flag.get(str(sp["name"]), False))

    # Offline mode strictly refuses daemon start.
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        daemon.start()
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        submit_batch([{"name": "fast_k"}], socket_path=sock)
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

    daemon.start()
    try:
        assert is_running(sock)
        # First pass populates build time EMAs (fast_k=0.01, slow_k=0.05).
        r1 = submit_batch(
            [
                {"mod_name": "m", "qualname": "fast", "target": "sm_100f", "name": "fast_k"},
                {"mod_name": "m", "qualname": "slow", "target": "sm_100f", "name": "slow_k"},
            ],
            socket_path=sock,
        )
        assert r1["ok"] is True

        # Second pass schedules longest-first (slow_k before fast_k).
        seen_order.clear()
        r2 = submit_batch(
            [
                {"mod_name": "m", "qualname": "fast", "target": "sm_100f", "name": "fast_k"},
                {"mod_name": "m", "qualname": "slow", "target": "sm_100f", "name": "slow_k"},
            ],
            socket_path=sock,
        )
        assert r2["ok"] is True
        assert seen_order == ["slow_k", "fast_k"]

        # Offline client still refuses submit_batch even while daemon is running.
        monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            submit_batch([{"name": "fast_k"}], socket_path=sock)
        monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

        # rebuild_stale rebuilds only invalidated recently-used specs.
        daemon.handle_request({"cmd": "record_recent", "spec": {"mod_name": "m", "qualname": "a", "target": "sm_100f", "name": "k_a"}})
        daemon.handle_request({"cmd": "record_recent", "spec": {"mod_name": "m", "qualname": "b", "target": "sm_100f", "name": "k_b"}})
        reb = rebuild_stale(socket_path=sock)
        assert reb["ok"] is True and reb["rebuilt"] == 1 and reb["results"][0]["name"] == "k_b"

        st = status(socket_path=sock)
        assert st["ok"] is True and st["max_workers"] == 1
        assert shutdown_daemon(socket_path=sock)["stopping"] is True
    finally:
        daemon.stop()
    assert not sock.exists()


# ---------------------------------------------------------------------------
# P1-7 & P1-8: Usage-Driven Warm Lists, Autograd Suite & Portable Target Routing
# ---------------------------------------------------------------------------


def test_warm_aot_cache_autograd_from_record_and_portable_routing(tmp_path: Path) -> None:
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import warm_aot_cache as W

    from sleek._aot import resolve_portable_target

    assert "autograd" in W.ALL_SUITES
    ag_specs = W.collect_aot_specs(suites=("autograd",), targets=("sm_100f",))
    assert len(ag_specs) >= 4
    assert all(s["target"] == "sm_100f" for s in ag_specs)

    rec = tmp_path / "aot_rec.jsonl"
    rec.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "schema": "sleek.aot.record.v1",
                        "kind": "cute_factory",
                        "name": "demo_k",
                        "mod_name": "sleek.autograd._cute_norms",
                        "qualname": "make_norm_dw_reduce",
                        "factory_kwargs_json": '{"dt_out":"float32","pdl":true}',
                        "arg_specs_json": "null",
                        "target": "sm_100f",
                        "max_regs": None,
                        "nofma": False,
                        "frontend_next": True,
                    }
                ),
                json.dumps(
                    {
                        "schema": "sleek.aot.record.v1",
                        "kind": "cute_factory",
                        "name": "demo_k",
                        "mod_name": "sleek.autograd._cute_norms",
                        "qualname": "make_norm_dw_reduce",
                        "factory_kwargs_json": '{"dt_out":"float32","pdl":true}',
                        "arg_specs_json": "null",
                        "target": "sm_100f",
                        "max_regs": None,
                        "nofma": False,
                        "frontend_next": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = W.load_specs_from_record(rec, targets=("sm_100f",))
    assert len(loaded) == 1 and loaded[0]["name"] == "demo_k"

    # P1-8: portable datacenter PTX deduplicates sm_100a/sm_103f -> sm_100f; block-scaled sm_103f -> sm_103a preserved.
    plain_ptx = ".version 9.0\n.target sm_100f\n.visible .entry k() { tcgen05.mma.cta_group::1.kind::f16; ret; }\n"
    blk_ptx = (
        ".version 9.0\n.target sm_103f\n.visible .entry k() "
        "{ tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::2X; ret; }\n"
    )
    assert resolve_portable_target(plain_ptx, requested_target="sm_100a") == "sm_100f"
    assert resolve_portable_target(blk_ptx, requested_target="sm_103f", block_scaled=True) == "sm_103a"

    dedup = W.deduplicate_portable_specs(
        [
            {"mod_name": "m", "qualname": "q", "target": "sm_100f", "ptx_text": plain_ptx},
            {"mod_name": "m", "qualname": "q", "target": "sm_100a", "ptx_text": plain_ptx},
            {"mod_name": "m", "qualname": "qb", "target": "sm_103f", "block_scaled": True, "ptx_text": blk_ptx},
        ]
    )
    assert len(dedup) == 2
    assert {s["target"] for s in dedup} == {"sm_100f", "sm_103a"}


def test_cas_security_key_soundness_nan_and_pull_validation(tmp_path):
    """CasStore blocks traversal, preserves flag order, rejects bool max_regs & NaN timings; pull validates remote keys/blobs."""
    import io
    import math
    import tarfile

    from sleek._cas import CasStore, extract_ptxas_flags_profile, level2_key, record_build_time
    from sleek._cas._store import CAS_L1_SCHEMA, CAS_L2_SCHEMA
    from sleek._cas._tiers import pull_from_tier

    store = CasStore(tmp_path / "cas")
    for bad in ("..", "../evil", "/abs/path", "a/b", "a\\b", "x\x00y", ""):
        with pytest.raises(ValueError, match="unsafe"):
            store.l1_path(bad)
        with pytest.raises(ValueError, match="unsafe"):
            store.l2_path(bad)

    # Flag-value pairing order preserved (never scrambled by sorted(set(...))).
    f1, mr1, _ = extract_ptxas_flags_profile(["-Xptxas", "A", "-D", "B"])
    f2, mr2, _ = extract_ptxas_flags_profile(["-Xptxas", "B", "-D", "A"])
    assert f1 != f2 and mr1 is None and mr2 is None
    assert level2_key(ptx_norm_sha="abc", ptxas_flags=f1, target="sm_120a", ptxas_ver="13.5") != level2_key(
        ptx_norm_sha="abc", ptxas_flags=f2, target="sm_120a", ptxas_ver="13.5"
    )
    with pytest.raises(ValueError, match="strict non-bool int"):
        extract_ptxas_flags_profile([], max_regs=True)
    with pytest.raises(ValueError, match="strict non-bool int"):
        level2_key(ptx_norm_sha="abc", max_regs=False, target="sm_120a", ptxas_ver="13.5")

    # record_build_time rejects NaN / Inf / negative / bool.
    for bad_t in (float("nan"), float("inf"), float("-inf"), -0.5, True, False):
        with pytest.raises(ValueError, match="finite non-bool non-negative"):
            record_build_time("k_bad", bad_t, tmp_path / "cas")

    # pull_from_tier rejects malicious remote doc["l2_key"] and skips partial writes when blob missing.
    class _FakeTier:
        name = "fake"

        def __init__(self, files):
            self._files = files

        def get(self, key):
            return self._files.get(key)

        def list_keys(self, prefix=""):
            return [k for k in self._files if k.startswith(prefix)]

    evil_l1 = json.dumps({"schema": CAS_L1_SCHEMA, "logical_key": "ok_l1", "l2_key": "../../escaped"}).encode()
    with pytest.raises(ValueError, match="unsafe"):
        pull_from_tier(store, _FakeTier({"l1/ok/ok_l1.json": evil_l1}), l1_keys=["ok_l1"])

    missing_sha = "a" * 64
    good_l2_key = "validl2key123456"
    l2_doc = json.dumps(
        {"schema": CAS_L2_SCHEMA, "l2_key": good_l2_key, "stack_bytes": 0, "blobs": {"cubin": missing_sha}}
    ).encode()
    res = pull_from_tier(store, _FakeTier({"l2/va/validl2key123456.json": l2_doc}), l2_keys=[good_l2_key])
    assert res["l2_pulled"] == 0
    assert not store.l2_path(good_l2_key).exists()

    # import_closure rejects bad blob path / invalid L2 stack_bytes=bool.
    bad_arc = tmp_path / "bad_closure.tar.gz"
    with tarfile.open(bad_arc, "w:gz") as tf:
        payload = json.dumps(
            {"schema": CAS_L2_SCHEMA, "l2_key": "deadbeef1234", "stack_bytes": False, "blobs": {}}
        ).encode()
        ti = tarfile.TarInfo("l2/de/deadbeef1234.json")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(ValueError, match="strict non-bool int"):
        store.import_closure(bad_arc)

    assert math.isfinite(1.0)


def test_daemon_hardening_offline_on_recent_key_last_sig_and_eof(tmp_path, monkeypatch):
    """sleekd handles SLEEK_AOT_OFFLINE=on, distinct _spec_recent_key fields, strips _last_sig, and handles empty EOF."""
    import socket

    from sleek._compile_daemon import _server

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "on")
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        _server.daemon_offline_guard("test")
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

    base = {"mod_name": "m", "qualname": "q", "target": "sm_120a", "name": "k"}
    assert _server._spec_recent_key(base) != _server._spec_recent_key({**base, "frontend_next": False})
    assert _server._spec_recent_key(base) != _server._spec_recent_key({**base, "cache_dir": str(tmp_path / "c2")})
    assert _server._spec_recent_key(base) != _server._spec_recent_key({**base, "arg_specs": ["x"]})

    # _default_compiler strips _last_sig before forwarding to compile_cute_factory_aot.
    seen_kw = {}
    import sleek._aot as _aot_mod

    monkeypatch.setattr(
        _aot_mod,
        "compile_cute_factory_aot",
        lambda m, q, **kw: (
            seen_kw.update(kw)
            or type("A", (), {"name": "k", "target": "sm_120a", "cache_key": "ck", "cached": True, "stack_bytes": 0, "regs": 8, "so_path": tmp_path / "k.so"})()
        ),
    )
    _server._default_compiler({**base, "_last_sig": "dead:beef"})
    assert "_last_sig" not in seen_kw

    # send_request raises clean RuntimeError on empty EOF (no IndexError).
    sock_path = tmp_path / "eof.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def _accept_and_close():
        conn, _ = srv.accept()
        conn.recv(4096)
        conn.shutdown(socket.SHUT_WR)
        conn.close()
        srv.close()

    import threading

    t = threading.Thread(target=_accept_and_close, daemon=True)
    t.start()
    with pytest.raises(RuntimeError, match="closed connection without response"):
        _server.send_request({"cmd": "ping"}, socket_path=sock_path, timeout_s=2.0, allow_offline=True)
    t.join(timeout=2.0)


def test_pass_v2_gc_lock_atomicity_key_match_gc_validation_and_resp_limit(tmp_path, monkeypatch):
    """Pass v2: put_l2/pull_from_tier hold _gc_lock across blob+JSON writes; key match, gc args, closure & resp caps."""
    import contextlib
    import hashlib
    import io
    import socket
    import tarfile
    import threading

    from sleek._cas import CasStore
    from sleek._cas._store import CAS_L1_SCHEMA, CAS_L2_SCHEMA, CAS_MANIFEST_SCHEMA
    from sleek._cas._tiers import pull_from_tier
    from sleek._compile_daemon import _server

    store = CasStore(tmp_path / "cas_v2")
    lock_depth = [0]
    writes_outside_lock = []

    orig_gc_lock = store._gc_lock

    @contextlib.contextmanager
    def _spy_gc_lock():
        with orig_gc_lock():
            lock_depth[0] += 1
            try:
                yield
            finally:
                lock_depth[0] -= 1

    monkeypatch.setattr(store, "_gc_lock", _spy_gc_lock)
    orig_write = store._put_blob_unlocked

    def _spy_put_blob(data):
        if lock_depth[0] == 0:
            writes_outside_lock.append(len(data))
        return orig_write(data)

    monkeypatch.setattr(store, "_put_blob_unlocked", _spy_put_blob)
    store.put_l2(
        "l2locked12345678",
        blob_bytes={"cubin": b"HELLO_CUBIN"},
        target="sm_120a",
        ptx_norm_sha="abc",
        regs=8,
        stack_bytes=0,
    )
    assert writes_outside_lock == []

    # gc() rejects negative / NaN / bool bounds.
    with pytest.raises(ValueError, match=">= 0"):
        store.gc(max_bytes=-1)
    with pytest.raises(ValueError, match="finite non-bool non-negative"):
        store.gc(max_age_days=-0.1)
    with pytest.raises(ValueError, match=">= 0"):
        store.gc(keep_generations=-1)
    with pytest.raises(ValueError, match="strict non-bool int"):
        store.gc(max_bytes=True)

    # pull_from_tier rejects mismatched logical_key / l2_key and writes atomically under _gc_lock().
    class _Tier:
        name = "fake"

        def __init__(self, files):
            self._files = files

        def get(self, key):
            return self._files.get(key)

        def list_keys(self, prefix=""):
            return [k for k in self._files if k.startswith(prefix)]

    bad_l1 = json.dumps({"schema": CAS_L1_SCHEMA, "logical_key": "other", "l2_key": "k2"}).encode()
    with pytest.raises(RuntimeError, match="logical_key mismatch"):
        pull_from_tier(store, _Tier({"l1/lk/lk1.json": bad_l1}), l1_keys=["lk1"])

    bad_l2 = json.dumps({"schema": CAS_L2_SCHEMA, "l2_key": "other", "stack_bytes": 0, "blobs": {}}).encode()
    with pytest.raises(RuntimeError, match="l2_key mismatch"):
        pull_from_tier(store, _Tier({"l2/k2/k2ok.json": bad_l2}), l2_keys=["k2ok"])

    payload = b"PULLED_BLOB"
    sha = hashlib.sha256(payload).hexdigest()
    good_l2 = json.dumps(
        {"schema": CAS_L2_SCHEMA, "l2_key": "k2good", "stack_bytes": 0, "blobs": {"cubin": sha}}
    ).encode()
    good_l1 = json.dumps({"schema": CAS_L1_SCHEMA, "logical_key": "lk1good", "l2_key": "k2good"}).encode()
    res = pull_from_tier(
        store,
        _Tier({f"blobs/{sha[:2]}/{sha}": payload, "l2/k2/k2good.json": good_l2, "l1/lk/lk1good.json": good_l1}),
        l1_keys=["lk1good"],
    )
    assert res["blobs_pulled"] == 1 and res["l2_pulled"] == 1 and res["l1_pulled"] == 1

    # import_closure rejects prefix mismatch and missing manifest l2_keys.
    bad_arc = tmp_path / "bad_pfx.tar.gz"
    with tarfile.open(bad_arc, "w:gz") as tf:
        raw = json.dumps({"schema": CAS_L2_SCHEMA, "l2_key": "abcdef", "stack_bytes": 0, "blobs": {}}).encode()
        ti = tarfile.TarInfo("l2/zz/abcdef.json")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    with pytest.raises(ValueError, match="prefix mismatch"):
        store.import_closure(bad_arc)

    miss_arc = tmp_path / "miss_man.tar.gz"
    with tarfile.open(miss_arc, "w:gz") as tf:
        man = json.dumps(
            {"schema": CAS_MANIFEST_SCHEMA, "l1_keys": [], "l2_keys": ["missing_l2"], "blobs": []}
        ).encode()
        ti = tarfile.TarInfo("cas_manifest.json")
        ti.size = len(man)
        tf.addfile(ti, io.BytesIO(man))
    with pytest.raises(RuntimeError, match="missing manifest l2_keys"):
        store.import_closure(miss_arc)

    # send_request enforces max response bytes.
    sock_path = tmp_path / "big.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def _send_huge():
        conn, _ = srv.accept()
        conn.recv(4096)
        with contextlib.suppress(OSError):
            chunk = b"x" * (1024 * 1024)
            for _ in range(18):
                conn.sendall(chunk)
        conn.close()
        srv.close()

    t = threading.Thread(target=_send_huge, daemon=True)
    t.start()
    with pytest.raises(RuntimeError, match="response exceeds"):
        _server.send_request({"cmd": "ping"}, socket_path=sock_path, timeout_s=5.0, allow_offline=True)
    t.join(timeout=2.0)


def test_materialize_l2_holds_gc_lock_and_prevents_concurrent_gc_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """materialize_l2 holds _gc_lock across lookup + link/copy without deadlocking or racing gc()."""
    import contextlib

    from sleek._cas import CasStore, _store

    store = CasStore(tmp_path / "cas_toctou")
    payload = b"\x7fELF-concurrent-materialization-payload"
    k2 = "matl2racekey1234"
    store.put_l2(
        k2,
        blob_bytes={"so": payload, "manifest": b'{"ok":true}'},
        target="sm_100f",
        ptx_norm_sha="deadbeef",
        regs=32,
        stack_bytes=0,
    )

    # 1. Deterministic lock-hold proof: gc() blocks until materialize_l2 finishes _hardlink_or_copy().
    lock_depth = [0]
    seen_depths: list[int] = []
    orig_gc_lock = store._gc_lock
    orig_link = _store._hardlink_or_copy
    in_link = threading.Event()
    gc_started = threading.Event()
    gc_done = threading.Event()
    gc_errors: list[BaseException] = []
    gc_blocked_during_link = [False]

    @contextlib.contextmanager
    def _spy_gc_lock():
        with orig_gc_lock():
            lock_depth[0] += 1
            try:
                yield
            finally:
                lock_depth[0] -= 1

    def _gc_worker() -> None:
        try:
            in_link.wait(timeout=5.0)
            gc_started.set()
            store.gc(max_bytes=0)
        except BaseException as exc:  # pragma: no cover - asserted empty below
            gc_errors.append(exc)
        finally:
            gc_done.set()

    def _wrapped_link(src: Path, dst: Path) -> None:
        seen_depths.append(lock_depth[0])
        if not in_link.is_set():
            in_link.set()
            assert gc_started.wait(timeout=5.0)
            time.sleep(0.05)
            # gc() MUST still be blocked waiting on _gc_lock()!
            gc_blocked_during_link[0] = not gc_done.is_set()
        orig_link(src, dst)

    monkeypatch.setattr(store, "_gc_lock", _spy_gc_lock)
    monkeypatch.setattr(_store, "_hardlink_or_copy", _wrapped_link)

    gc_thread = threading.Thread(target=_gc_worker, daemon=True)
    gc_thread.start()
    dst_so = tmp_path / "out_det" / "k.so"
    dst_man = tmp_path / "out_det" / "k.manifest.json"
    doc = store.materialize_l2(k2, {"so": dst_so, "manifest": dst_man}, verify=True)
    gc_thread.join(timeout=5.0)

    assert not gc_errors, gc_errors
    assert gc_done.is_set()
    assert gc_blocked_during_link[0] is True
    assert seen_depths == [1, 1]
    assert doc is not None and dst_so.read_bytes() == payload and dst_man.read_bytes() == b'{"ok":true}'
    # After materialize_l2 released _gc_lock(), gc(max_bytes=0) completed and swept the entry.
    assert store.get_l2(k2, touch=False) is None

    # 2. Multi-threaded concurrency stress: materialize_l2 vs gc(max_bytes=0) never raises FileNotFoundError.
    monkeypatch.setattr(store, "_gc_lock", orig_gc_lock)
    monkeypatch.setattr(_store, "_hardlink_or_copy", orig_link)
    stress_errors: list[BaseException] = []
    hits = [0]
    misses = [0]

    for i in range(25):
        key_i = f"stresskey{i:04d}abcd"
        blob_i = f"BLOB_PAYLOAD_{i}".encode()
        store.put_l2(
            key_i,
            blob_bytes={"so": blob_i},
            target="sm_100f",
            ptx_norm_sha=f"sha_{i}",
            regs=16,
            stack_bytes=0,
        )
        barrier = threading.Barrier(2)
        dst_i = tmp_path / "stress_out" / f"k_{i}.so"

        def _mat(k: str = key_i, dst: Path = dst_i, expected: bytes = blob_i, b: threading.Barrier = barrier) -> None:
            try:
                b.wait(timeout=5.0)
                res = store.materialize_l2(k, {"so": dst}, verify=True)
                if res is not None:
                    assert dst.read_bytes() == expected
                    hits[0] += 1
                else:
                    misses[0] += 1
            except BaseException as exc:
                stress_errors.append(exc)

        def _sweep(b: threading.Barrier = barrier) -> None:
            try:
                b.wait(timeout=5.0)
                store.gc(max_bytes=0)
            except BaseException as exc:
                stress_errors.append(exc)

        t1 = threading.Thread(target=_mat, daemon=True)
        t2 = threading.Thread(target=_sweep, daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

    assert not stress_errors, stress_errors
    assert hits[0] + misses[0] == 25
