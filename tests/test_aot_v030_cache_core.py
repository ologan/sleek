# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit & integration tests for Sleek v0.3.0 Wave-1 cache-core upgrades (P0-1..P0-4 + SLEEK_AOT_RECORD)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# P0-1: Toolchain Signature Memoization & Pre-4.9 Fallback Removal
# ---------------------------------------------------------------------------


def test_p01_toolchain_version_memoization_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek import _aot, ptx
    from sleek.dsl._device import compile as dcomp

    _aot.clear_toolchain_cache()
    calls: list[list[str]] = []

    fake_bin = tmp_path / "ptxas"
    fake_bin.write_text("#!/bin/sh\necho fake\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    ver_reply = ["Cuda compilation tools, release 13.5, V13.5.79\n"]

    def _fake_check_output(cmd: list[str], **_kw: Any) -> str:
        calls.append(list(cmd))
        return ver_reply[0]

    monkeypatch.setattr(ptx.subprocess, "check_output", _fake_check_output)
    monkeypatch.setattr(ptx, "find_ptxas", lambda: str(fake_bin))

    # First query invokes ptxas --version once; repeated calls across ptx/_aot/compile reuse memo.
    v1 = ptx.parse_ptxas_version()
    assert v1["found"] is True and v1["short"] == "13.5/13.5.79"
    assert len(calls) == 1

    # Mutating returned dict cannot poison the cache.
    v1["short"] = "POISONED"
    v2 = ptx.parse_ptxas_version()
    assert v2["short"] == "13.5/13.5.79"
    assert len(calls) == 1

    tc1 = _aot._toolchain_info_no_import()
    tc2 = _aot._toolchain_sig_no_import()
    pv2 = _aot._ptxas_ver_str()
    d_tc = dcomp.toolchain_signature()
    assert tc1[2] == tc2 == d_tc
    assert "13.5.79" in pv2
    assert len(calls) == 1

    # Replacing ptxas binary (different size + mtime) invalidates automatically without manual clear.
    ver_reply[0] = "Cuda compilation tools, release 13.6, V13.6.10\n"
    fake_bin.write_text("#!/bin/sh\necho fake-updated-binary\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    os.utime(fake_bin, (time.time() + 10.0, time.time() + 10.0))

    tc3 = _aot._toolchain_sig_no_import()
    d_tc3 = dcomp.toolchain_signature()
    assert "13.6/13.6.10" in tc3
    assert d_tc3 == tc3
    assert len(calls) == 2

    # SLEEK_PTXAS_ACF changes toolchain_sig immediately.
    acf = tmp_path / "ctrl.acf"
    acf.write_bytes(b"acf-v1")
    monkeypatch.setenv("SLEEK_PTXAS_ACF", str(acf))
    tc_acf1 = _aot._toolchain_sig_no_import()
    assert "|acf=" in tc_acf1 and dcomp.toolchain_signature() == tc_acf1
    assert len(calls) == 2  # ACF change must not re-run ptxas --version

    # Explicit clear forces re-query.
    _aot.clear_toolchain_cache()
    _ = ptx.parse_ptxas_version()
    assert len(calls) == 3


def test_p01_sanitize_cute_callable_no_pre49_fallback() -> None:
    from sleek.dsl._device.compile import sanitize_cute_callable

    seen: list[tuple[str, dict[str, Any]]] = []

    def _fn() -> None:
        pass

    def _set_pref(prefix: str, **kw: Any) -> None:
        seen.append((prefix, dict(kw)))

    _fn.set_name_prefix = _set_pref  # type: ignore[attr-defined]
    sanitize_cute_callable(_fn, prefix="my_cutlass_kern")
    assert seen == [("my_slk_kern", {"remove_cutlass_symbol": True})]

    # Pre-4.9 signature lacking remove_cutlass_symbol MUST fail loud (no silent TypeError fallback).
    def _old_fn() -> None:
        pass

    _old_fn.set_name_prefix = lambda _prefix: None  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        sanitize_cute_callable(_old_fn, prefix="my_kern")


# ---------------------------------------------------------------------------
# P0-2: Opt-in SASS Disassembly & Strict Non-Bool Int Spill Check (I6)
# ---------------------------------------------------------------------------


def test_p02_inspect_so_resources_opt_in_sass_and_strict_ints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sleek_ptx.sass_stats as ss
    from sleek import _aot

    seen_flags: list[bool] = []
    rep_box: dict[str, Any] = {
        "max_reg": 40,
        "max_stack": 0,
        "device_elfs": 1,
        "total_instructions": 0,
        "tracked": {"UTCHMMA": 0},
    }

    def _fake_inspect(_path: Path, *, with_sass: bool = True, with_symbols: bool = False) -> dict[str, Any]:
        seen_flags.append(bool(with_sass))
        out = dict(rep_box)
        if with_sass:
            out["total_instructions"] = 123
            out["tracked"] = {"UTCHMMA": 7}
        return out

    monkeypatch.setattr(ss, "inspect_object", _fake_inspect)
    monkeypatch.delenv("SLEEK_AOT_SASS", raising=False)

    dummy_so = tmp_path / "k.so"
    dummy_so.write_bytes(b"\x7fELF")

    # Default: with_sass=False, strict regs/stack populated, sass_available=False.
    assert _aot._inspect_so_resources(dummy_so) == (40, 0, None, 0, 1, False)
    assert seen_flags[-1] is False

    # Opt-in via env.
    monkeypatch.setenv("SLEEK_AOT_SASS", "1")
    assert _aot._inspect_so_resources(dummy_so) == (40, 0, {"UTCHMMA": 7}, 123, 1, True)
    assert seen_flags[-1] is True

    # Explicit override.
    assert _aot._inspect_so_resources(dummy_so, with_sass=False) == (40, 0, None, 0, 1, False)
    assert seen_flags[-1] is False

    # Non-int / bool max_stack or max_reg MUST fail loud (never coerce None/False to 0).
    for bad_val in (None, False, True, "0"):
        rep_box["max_stack"] = bad_val
        with pytest.raises(RuntimeError, match="max_stack"):
            _aot._inspect_so_resources(dummy_so, with_sass=False)
    rep_box["max_stack"] = 0
    rep_box["max_reg"] = True
    with pytest.raises(RuntimeError, match="max_reg"):
        _aot._inspect_so_resources(dummy_so, with_sass=False)


def test_p02_cute_factory_default_no_sass_lazy_enrich_and_spill_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek import _aot, _capture, ptx

    fac_file = tmp_path / "fac_sass.py"
    fac_file.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    cache_dir = tmp_path / "aot"
    monkeypatch.delenv("SLEEK_AOT_SASS", raising=False)
    monkeypatch.setattr(_capture, "depth", 0)
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )

    worker_calls = 0
    inspect_calls: list[bool] = []
    stack_val = [0]

    def _fake_worker(
        _mod: str,
        _qual: str,
        *,
        out_dir: Path,
        export_name: str,
        **_kw: Any,
    ) -> dict[str, Any]:
        nonlocal worker_calls
        worker_calls += 1
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        (out_dir / f"{export_name}.ptx").mkdir(parents=True, exist_ok=True)
        (out_dir / f"{export_name}.ptx" / "k.ptx").write_text(".version 9.0\n.target sm_120a\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n1", "bag": "b1"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.0"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    def _fake_run(cmd: list[str], *a: Any, **kw: Any) -> subprocess.CompletedProcess[bytes]:
        if cmd and cmd[0].endswith(("cc", "gcc", "clang")) and "-shared" in cmd:
            so_out = Path(cmd[cmd.index("-o") + 1])
            so_out.write_bytes(b"\x7fELF")
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        raise AssertionError(f"unexpected subprocess: {cmd}")

    def _fake_inspect(_so: Path, *, with_sass: bool | None = None):
        eff = _aot._resolve_with_sass(with_sass)
        inspect_calls.append(eff)
        if eff:
            return 32, stack_val[0], {"UTCHMMA": 5}, 99, 1, True
        return 32, stack_val[0], None, 0, 1, False

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(_aot.subprocess, "run", _fake_run)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(_aot, "_inspect_so_resources", _fake_inspect)

    # Default compile skips SASS while checking stack_bytes == 0.
    art1 = _aot.compile_cute_factory_aot(
        "fac_sass", "make_k", target="sm_120a", name="k_nosass", cache_dir=cache_dir, mod_file=fac_file
    )
    assert worker_calls == 1
    assert inspect_calls == [False]
    assert art1.sass_available is False and art1.insn_counts is None
    assert art1.regs == 32 and art1.stack_bytes == 0

    # Requesting with_sass=True on cache hit enriches lazily WITHOUT recompiling.
    art2 = _aot.compile_cute_factory_aot(
        "fac_sass",
        "make_k",
        target="sm_120a",
        name="k_nosass",
        cache_dir=cache_dir,
        mod_file=fac_file,
        with_sass=True,
    )
    assert worker_calls == 1
    assert inspect_calls == [False, True]
    assert art2.cached is True and art2.sass_available is True and art2.insn_counts == {"UTCHMMA": 5}

    # Spill detection still fails loud when with_sass=False.
    stack_val[0] = 16
    with pytest.raises(RuntimeError, match="stack spill detected"):
        _aot.compile_cute_factory_aot(
            "fac_sass", "make_k", target="sm_120a", name="k_spills", cache_dir=cache_dir, mod_file=fac_file
        )


# ---------------------------------------------------------------------------
# P0-3: Normalized AST & Sound Per-Symbol Transitive Helper Closure
# ---------------------------------------------------------------------------


def test_p03_normalized_ast_ignores_comments_whitespace_and_docstrings() -> None:
    from sleek import _aot

    src_a = b'"""Module doc A."""\ndef f(x):\n    """Doc A."""\n    # comment a\n    return x + 1\n'
    src_b = b'"""Module doc B changed."""\n\n\ndef f(x):\n    """Doc B totally different."""\n    # another comment\n    return x + 1  # trailing\n'
    src_c = b'def f(x):\n    return x + 2\n'
    assert _aot._normalized_source_sha256(src_a) == _aot._normalized_source_sha256(src_b)
    assert _aot._normalized_source_sha256(src_a) != _aot._normalized_source_sha256(src_c)

    # Modules referencing __doc__ keep docstrings in their normalized digest.
    doc_a = b'"""v1"""\ndef f():\n    return __doc__\n'
    doc_b = b'"""v2"""\ndef f():\n    return __doc__\n'
    assert _aot._normalized_source_sha256(doc_a) != _aot._normalized_source_sha256(doc_b)

    # Unparseable source falls back cleanly to raw SHA-256.
    bad_a = b"def broken(:\n    # a\n"
    bad_b = b"def broken(:\n    # b\n"
    assert _aot._normalized_source_sha256(bad_a) != _aot._normalized_source_sha256(bad_b)


def test_p03_symbol_closure_shared_helper_and_dynamic_fallbacks(tmp_path: Path) -> None:
    from sleek import _aot

    pkg = tmp_path / "sleek"
    shared_dir = pkg / "dsl" / "_core" / "emit"
    shared_dir.mkdir(parents=True)
    shared = shared_dir / "_ptx_intrinsics.py"
    consumer = pkg / "my_fac.py"

    base_shared = (
        "CONST_USED = 7\n"
        "CONST_UNUSED = 99\n"
        "def _inner_helper(v):\n"
        "    return v + CONST_USED\n"
        "def used_fn(x):\n"
        "    return _inner_helper(x)\n"
        "def unused_fn(y):\n"
        "    return y + CONST_UNUSED\n"
    )
    shared.write_text(base_shared, encoding="utf-8")
    consumer.write_text(
        "from sleek.dsl._core.emit._ptx_intrinsics import used_fn\n"
        "def make():\n"
        "    return used_fn(1)\n",
        encoding="utf-8",
    )

    _, h0 = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert len(h0) == 64

    # 1. Comment + docstring + unrelated symbol edits leave digest UNCHANGED.
    shared.write_text(
        '"""added doc"""\n' + base_shared.replace("CONST_UNUSED = 99", "CONST_UNUSED = 12345  # edited").replace(
            "return y + CONST_UNUSED", "return y * CONST_UNUSED"
        ),
        encoding="utf-8",
    )
    _, h_unrelated = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert h_unrelated == h0

    # 2. Editing transitive intra-file helper invalidates.
    shared.write_text(base_shared.replace("v + CONST_USED", "v + CONST_USED + 1"), encoding="utf-8")
    _, h_helper = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert h_helper != h0

    # 3. Editing referenced module-level constant invalidates.
    shared.write_text(base_shared.replace("CONST_USED = 7", "CONST_USED = 8"), encoding="utf-8")
    _, h_const = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert h_const != h0

    # 4. Escaping module alias falls back to whole-module hashing (unused_fn edit MUST invalidate).
    shared.write_text(base_shared, encoding="utf-8")
    esc_consumer = pkg / "esc_fac.py"
    esc_consumer.write_text(
        "from sleek.dsl._core.emit import _ptx_intrinsics as pi\n"
        "def make():\n"
        "    return getattr(pi, 'used_fn')(1)\n",
        encoding="utf-8",
    )
    _, h_esc0 = _aot._resolve_ast_deps(esc_consumer, pkg_root=pkg)
    shared.write_text(base_shared.replace("CONST_UNUSED = 99", "CONST_UNUSED = 777"), encoding="utf-8")
    _, h_esc1 = _aot._resolve_ast_deps(esc_consumer, pkg_root=pkg)
    assert h_esc1 != h_esc0

    # 5. Dynamic global construct (`globals()`) inside shared module falls back to whole-module hashing.
    dyn_shared = base_shared + "def _dyn():\n    return globals()\n"
    shared.write_text(dyn_shared, encoding="utf-8")
    _, h_dyn0 = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    shared.write_text(dyn_shared.replace("CONST_UNUSED = 99", "CONST_UNUSED = 888"), encoding="utf-8")
    _, h_dyn1 = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert h_dyn1 != h_dyn0

    # 6. Consumer `import *` falls back to whole-module hashing.
    star_consumer = pkg / "star_fac.py"
    star_consumer.write_text(
        "from sleek.dsl._core.emit._ptx_intrinsics import *\n"
        "def make():\n"
        "    return used_fn(1)\n",
        encoding="utf-8",
    )
    shared.write_text(base_shared, encoding="utf-8")
    _, h_st0 = _aot._resolve_ast_deps(star_consumer, pkg_root=pkg)
    shared.write_text(base_shared.replace("CONST_UNUSED = 99", "CONST_UNUSED = 555"), encoding="utf-8")
    _, h_st1 = _aot._resolve_ast_deps(star_consumer, pkg_root=pkg)
    assert h_st1 != h_st0


# ---------------------------------------------------------------------------
# P0-4: Exact Pinned Offline Index (No Glob, No Mtime Fallback!)
# ---------------------------------------------------------------------------


def test_p04_offline_index_hits_across_toolchain_and_rejects_stale_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek import _aot, _capture, ptx

    fac_file = tmp_path / "fac_off.py"
    fac_file.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    cache_dir = tmp_path / "aot"
    monkeypatch.setattr(_capture, "depth", 0)
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )

    def _fake_worker(
        _mod: str,
        _qual: str,
        *,
        out_dir: Path,
        export_name: str,
        **_kw: Any,
    ) -> dict[str, Any]:
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n1", "bag": "b1"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.0"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    def _fake_run(cmd: list[str], *a: Any, **kw: Any) -> subprocess.CompletedProcess[bytes]:
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(_aot.subprocess, "run", _fake_run)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p: (24, 0, None, 0, 1, False))

    # Build once -> populates exact dir AND offline_index.json.
    art = _aot.compile_cute_factory_aot(
        "fac_off", "make_k", target="sm_120a", name="k_idx", cache_dir=cache_dir, mod_file=fac_file
    )
    idx_p = _aot.offline_index_path(cache_dir, "sm_120a")
    assert idx_p.is_file()

    # Simulate a bare/different-toolchain host where exact ckey differs:
    # offline_index.json serves the pinned entry in O(1) as long as mod_sha256/deps_sha256 match!
    monkeypatch.setattr(_aot, "_toolchain_info_no_import", lambda: ("9.9.9", "other", "cutlass=9.9.9", ""))
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    art_hit = _aot.compile_cute_factory_aot(
        "fac_off", "make_k", target="sm_120a", name="k_idx", cache_dir=cache_dir, mod_file=fac_file
    )
    assert art_hit.cached is True and art_hit.cache_key == art.cache_key

    # Modify source code -> pinned offline_index entry MUST FAIL LOUD (refusing stale kernel).
    fac_file.write_text("def make_k():\n    return 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to load stale kernel"):
        _aot.compile_cute_factory_aot(
            "fac_off", "make_k", target="sm_120a", name="k_idx", cache_dir=cache_dir, mod_file=fac_file
        )

    # Unindexed entry with a newer mtime directory on disk MUST NEVER be loaded via glob/mtime fallback.
    rogue = cache_dir / "sm_120a" / "k_rogue_deadbeef1234"
    rogue.mkdir(parents=True)
    (rogue / "k_rogue.so").write_bytes(b"\x7fELF")
    (rogue / "k_rogue.h").write_text("// hdr\n", encoding="utf-8")
    (rogue / "k_rogue.manifest.json").write_text("{}", encoding="utf-8")
    (rogue / "aot_meta.json").write_text(
        json.dumps(
            {
                "kind": "cute_factory",
                "name": "k_rogue",
                "mod_name": "fac_off",
                "qualname": "make_k",
                "factory_kwargs_json": "{}",
                "arg_specs_json": "null",
                "min_blocks_per_mp": None,
                "nofma": False,
                "frontend_next": True,
                "max_regs": None,
                "stack_bytes": 0,
                "cache_key": "deadbeef1234",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        _aot.compile_cute_factory_aot(
            "fac_off", "make_k", target="sm_120a", name="k_rogue", cache_dir=cache_dir, mod_file=fac_file
        )


# ---------------------------------------------------------------------------
# SLEEK_AOT_RECORD: Append-Safe JSONL Hook
# ---------------------------------------------------------------------------


def test_aot_record_hook_fresh_hit_and_concurrent_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek import _aot, _capture, ptx

    rec_file = tmp_path / "records" / "aot.jsonl"
    monkeypatch.setenv("SLEEK_AOT_RECORD", str(rec_file))
    monkeypatch.setattr(_capture, "depth", 0)

    fac_file = tmp_path / "fac_rec.py"
    fac_file.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )

    def _fake_worker(_m: str, _q: str, *, out_dir: Path, export_name: str, **_kw: Any) -> dict[str, Any]:
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n", "bag": "b"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.0"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(
        _aot.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF"),
            subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""),
        )[1],
    )
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p: (16, 0, None, 0, 1, False))

    cache_dir = tmp_path / "aot"
    a1 = _aot.compile_cute_factory_aot(
        "fac_rec", "make_k", target="sm_120a", name="k_rec", cache_dir=cache_dir, mod_file=fac_file
    )
    a2 = _aot.compile_cute_factory_aot(
        "fac_rec", "make_k", target="sm_120a", name="k_rec", cache_dir=cache_dir, mod_file=fac_file
    )
    assert a1.cached is False and a2.cached is True

    # Concurrent multi-thread append stress.
    def _append_batch(tid: int) -> None:
        for i in range(25):
            _aot._record_aot_event({"kind": "stress", "tid": tid, "i": i})

    threads = [threading.Thread(target=_append_batch, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = [json.loads(ln) for ln in rec_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2 + 4 * 25
    assert lines[0]["schema"] == "sleek.aot.record.v1" and lines[0]["cached"] is False
    assert lines[1]["cached"] is True and lines[1]["cache_key"] == a1.cache_key


def test_p03_mixed_target_chained_assign_lands_in_always_syms(tmp_path: Path) -> None:
    from sleek import _aot

    pkg = tmp_path / "sleek"
    shared_dir = pkg / "dsl" / "_core"
    shared_dir.mkdir(parents=True)
    shared = shared_dir / "base.py"
    consumer = pkg / "fac.py"
    shared.write_text(
        "TARGETS = {}\n"
        'TARGETS["k"] = ALIAS_VAL = 1\n'
        "def used_fn():\n"
        "    return TARGETS\n",
        encoding="utf-8",
    )
    consumer.write_text(
        "from sleek.dsl._core.base import used_fn\n"
        "def make():\n"
        "    return used_fn()\n",
        encoding="utf-8",
    )
    _, h0 = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    shared.write_text(
        "TARGETS = {}\n"
        'TARGETS["k"] = ALIAS_VAL = 2\n'
        "def used_fn():\n"
        "    return TARGETS\n",
        encoding="utf-8",
    )
    _, h1 = _aot._resolve_ast_deps(consumer, pkg_root=pkg)
    assert h1 != h0


def test_w3_poisoned_meta_heals_on_hit_and_refuses_poisoned_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sleek import _aot, _capture, ptx

    fac_file = tmp_path / "fac_heal.py"
    fac_file.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    cache_dir = tmp_path / "aot"
    monkeypatch.setattr(_capture, "depth", 0)
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )

    def _fake_worker(_m: str, _q: str, *, out_dir: Path, export_name: str, **_kw: Any) -> dict[str, Any]:
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n", "bag": "b"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.0"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(
        _aot.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF"),
            subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""),
        )[1],
    )
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")

    # 1. Poisoned publish (device_elfs=0 / stack_bytes=None) retries once and fails loud.
    calls = [0]

    def _always_poisoned(_p: Path):
        calls[0] += 1
        return None, None, None, 0, 0, False

    monkeypatch.setattr(_aot, "_inspect_so_resources", _always_poisoned)
    with pytest.raises(RuntimeError, match="refused to persist poisoned AOT metadata"):
        _aot.compile_cute_factory_aot(
            "fac_heal", "make_k", target="sm_120a", name="k_poison", cache_dir=cache_dir, mod_file=fac_file
        )
    assert calls[0] == 2

    # 2. Transient poisoned attempt heals on retry during publish.
    calls[0] = 0

    def _heal_on_second(_p: Path):
        calls[0] += 1
        if calls[0] == 1:
            return None, None, None, 0, 0, False
        return 15, 0, None, 0, 1, False

    monkeypatch.setattr(_aot, "_inspect_so_resources", _heal_on_second)
    art = _aot.compile_cute_factory_aot(
        "fac_heal", "make_k", target="sm_120a", name="k_poison", cache_dir=cache_dir, mod_file=fac_file
    )
    assert calls[0] == 2 and art.regs == 15 and art.stack_bytes == 0 and art.device_elfs == 1

    # 3. Pre-existing poisoned aot_meta.json heals atomically on cache hit.
    mf = art.so_path.parent / "aot_meta.json"
    meta = json.loads(mf.read_text(encoding="utf-8"))
    meta.update({"regs": None, "stack_bytes": None, "device_elfs": 0})
    mf.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p: (15, 0, None, 0, 1, False))
    art2 = _aot.compile_cute_factory_aot(
        "fac_heal", "make_k", target="sm_120a", name="k_poison", cache_dir=cache_dir, mod_file=fac_file
    )
    assert art2.cached is True and art2.regs == 15 and art2.stack_bytes == 0 and art2.device_elfs == 1
    healed = json.loads(mf.read_text(encoding="utf-8"))
    assert healed["stack_bytes"] == 0 and healed["device_elfs"] == 1 and healed["regs"] == 15


def test_cuobjdump_absent_checks_device_elfs_and_preserves_none_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Toolkit-free hosts (no ``cuobjdump``) still verify embedded device ELFs and keep ``stack_bytes=None``."""
    import struct

    from sleek import _aot, _capture, ptx
    from sleek_ptx import sass_stats as _ss

    def _fake_cuda_device_elf() -> bytes:
        # Minimal valid 64-bit little-endian ELF image (64 B header + 1 null 64 B section header, e_machine=190).
        hdr = bytearray(128)
        hdr[0:4] = b"\x7fELF"
        hdr[4] = 2  # ELFCLASS64
        hdr[5] = 1  # ELFDATA2LSB
        hdr[6] = 1  # EV_CURRENT
        struct.pack_into("<HHIQQQIHHHHHH", hdr, 16, 2, 190, 1, 0, 0, 64, 0, 64, 0, 0, 64, 1, 0)
        return bytes(hdr)

    fac_file = tmp_path / "fac_nocuobj.py"
    fac_file.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(_capture, "depth", 0)
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )

    def _fake_worker(_m: str, _q: str, *, out_dir: Path, export_name: str, **_kw: Any) -> dict[str, Any]:
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n", "bag": "b"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.1"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")

    real_which = _aot.shutil.which
    monkeypatch.setattr(
        _aot.shutil, "which", lambda name, *a, **kw: None if name == "cuobjdump" else real_which(name, *a, **kw)
    )
    monkeypatch.setattr(
        _ss.shutil, "which", lambda name, *a, **kw: None if name == "cuobjdump" else real_which(name, *a, **kw)
    )

    # (a) cuobjdump unavailable + valid embedded CUDA device ELF -> succeeds with stack_bytes=None, device_elfs=1.
    valid_so_bytes = b"\x7fELF" + b"\x00" * 60 + _fake_cuda_device_elf()
    monkeypatch.setattr(
        _aot.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(valid_so_bytes),
            subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""),
        )[1],
    )
    art = _aot.compile_cute_factory_aot(
        "fac_nocuobj", "make_k", target="sm_120a", name="k_ok", cache_dir=tmp_path / "aot_ok", mod_file=fac_file
    )
    assert art.device_elfs == 1
    assert art.stack_bytes is None
    assert art.regs is None
    meta = json.loads((art.so_path.parent / "aot_meta.json").read_text(encoding="utf-8"))
    assert meta["device_elfs"] == 1 and meta["stack_bytes"] is None

    # (a2) Once cuobjdump becomes available later, cache hit heals stack_bytes/regs automatically.
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p: (24, 0, None, 0, 1, False))
    art_healed = _aot.compile_cute_factory_aot(
        "fac_nocuobj", "make_k", target="sm_120a", name="k_ok", cache_dir=tmp_path / "aot_ok", mod_file=fac_file
    )
    sb_healed = art_healed.stack_bytes
    assert art_healed.cached is True and art_healed.regs == 24 and art_healed.device_elfs == 1
    assert not isinstance(sb_healed, bool) and sb_healed == 0
    monkeypatch.undo()
    # Re-apply mocks for (b) and (c)
    monkeypatch.setattr(_capture, "depth", 0)
    monkeypatch.setattr(
        ptx,
        "parse_ptxas_version",
        lambda *_a, **_kw: {
            "found": True,
            "path": str(fac_file),
            "release": "13.5",
            "build": "13.5.79",
            "tuple": (13, 5),
            "display": "13.5 (V13.5.79)",
            "short": "13.5/13.5.79",
            "raw": "release 13.5, V13.5.79",
        },
    )
    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(
        _aot.shutil, "which", lambda name, *a, **kw: None if name == "cuobjdump" else real_which(name, *a, **kw)
    )
    monkeypatch.setattr(
        _ss.shutil, "which", lambda name, *a, **kw: None if name == "cuobjdump" else real_which(name, *a, **kw)
    )

    # (b) cuobjdump unavailable + corrupt/empty .so (0 device ELFs) -> STILL refuses with RuntimeError.
    monkeypatch.setattr(
        _aot.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF\x00\x00\x00\x00"),
            subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""),
        )[1],
    )
    with pytest.raises(RuntimeError, match="refused to persist poisoned AOT metadata"):
        _aot.compile_cute_factory_aot(
            "fac_nocuobj",
            "make_k",
            target="sm_120a",
            name="k_corrupt",
            cache_dir=tmp_path / "aot_corrupt",
            mod_file=fac_file,
        )

    # (c) cuobjdump AVAILABLE + stack_bytes=None even when device_elfs=1 -> STILL refuses (strict I6).
    monkeypatch.setattr(_aot, "_has_cuobjdump", lambda: True)
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p: (None, None, None, 0, 1, False))
    with pytest.raises(RuntimeError, match="refused to persist poisoned AOT metadata"):
        _aot.compile_cute_factory_aot(
            "fac_nocuobj",
            "make_k",
            target="sm_120a",
            name="k_present_poison",
            cache_dir=tmp_path / "aot_present_poison",
            mod_file=fac_file,
        )


def test_offline_index_traversal_rejected_and_target_checked(tmp_path, monkeypatch):
    """Offline index entry_dir rejects path traversal and refuses meta['target'] mismatch."""
    from sleek import _aot

    with pytest.raises(ValueError, match="unsafe"):
        _aot._safe_entry_dir(tmp_path / "sm_120a", "../../evil", "offline_index.entry_dir")
    with pytest.raises(ValueError, match="unsafe"):
        _aot._safe_entry_dir(tmp_path / "sm_120a", "/etc/passwd", "offline_index.entry_dir")
    with pytest.raises(ValueError, match="unsafe"):
        _aot._safe_entry_dir(tmp_path / "sm_120a", "a\\b", "offline_index.entry_dir")

    fac = tmp_path / "fac_trav.py"
    fac.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    mod_sha = _aot._normalized_source_sha256(fac.read_bytes(), filename=str(fac))
    lkey = _aot._factory_logical_key(
        name="k_trav",
        mod_name="fac_trav",
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        min_blocks_per_mp=None,
        nofma=False,
        frontend_next=True,
    )
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    monkeypatch.setattr(_aot, "_toolchain_info_no_import", lambda: ("4.9.0", "13.5", "tc", ""))
    _aot.pin_offline_index(
        tmp_path,
        "sm_120a",
        {lkey: {"entry_dir": "../../escape", "cache_key": "deadbeef", "mod_sha256": mod_sha, "deps_sha256": ""}},
    )
    with pytest.raises(ValueError, match="unsafe"):
        _aot.compile_cute_factory_aot(
            "fac_trav", "make_k", target="sm_120a", name="k_trav", cache_dir=tmp_path, mod_file=fac
        )

    # Target mismatch in aot_meta.json fails closed under offline mode.
    edir = tmp_path / "sm_120a" / "k_trav_deadbeef"
    edir.mkdir(parents=True)
    for fn in ("k_trav.so", "k_trav.h", "k_trav.manifest.json"):
        (edir / fn).write_text("x", encoding="utf-8")
    (edir / "aot_meta.json").write_text(
        json.dumps(
            {
                "kind": "cute_factory",
                "target": "sm_100f",
                "cache_key": "deadbeef",
                "mod_name": "fac_trav",
                "qualname": "make_k",
                "factory_kwargs_json": "{}",
                "arg_specs_json": "null",
                "min_blocks_per_mp": None,
                "nofma": False,
                "frontend_next": True,
                "stack_bytes": 0,
                "device_elfs": 1,
            }
        ),
        encoding="utf-8",
    )
    _aot.pin_offline_index(
        tmp_path,
        "sm_120a",
        {lkey: {"entry_dir": "k_trav_deadbeef", "cache_key": "deadbeef", "mod_sha256": mod_sha, "deps_sha256": ""}},
    )
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        _aot.compile_cute_factory_aot(
            "fac_trav", "make_k", target="sm_120a", name="k_trav", cache_dir=tmp_path, mod_file=fac
        )


def test_ast_dep_soundness_init_symbol_alias_dynamic_and_heal_lock(tmp_path, monkeypatch):
    """AST deps track package __init__.py symbol imports, aliased import_module, sys.modules[...], and lock healing."""
    from sleek import _aot

    pkg_root = tmp_path / "sleek"
    sub = pkg_root / "sub"
    sub.mkdir(parents=True)
    init_py = sub / "__init__.py"
    init_py.write_text("SCALE = 2\n", encoding="utf-8")
    user_py = pkg_root / "user.py"
    user_py.write_text("from sleek.sub import SCALE\nx = SCALE\n", encoding="utf-8")

    deps, sha1 = _aot._resolve_ast_deps(user_py, pkg_root=pkg_root)
    assert init_py.resolve() in deps and len(sha1) == 64
    init_py.write_text("SCALE = 3\n", encoding="utf-8")
    _deps2, sha2 = _aot._resolve_ast_deps(user_py, pkg_root=pkg_root)
    assert sha2 != sha1

    # Aliased import_module and sys.modules[...] subscript set is_dynamic_full=True.
    alias_py = pkg_root / "alias_dyn.py"
    alias_py.write_text("from importlib import import_module as im\nm = im('os')\n", encoding="utf-8")
    assert _aot._parse_ast_dep_entry(alias_py.read_bytes(), alias_py, pkg_root).is_dynamic_full is True

    sub_py = pkg_root / "sysmod_dyn.py"
    sub_py.write_text("import sys\nm = sys.modules['os']\n", encoding="utf-8")
    assert _aot._parse_ast_dep_entry(sub_py.read_bytes(), sub_py, pkg_root).is_dynamic_full is True

    # _heal_meta_resources acquires _aot_entry_lock(mf_path.parent).
    locks = []
    from contextlib import contextmanager

    @contextmanager
    def _spy_lock(p):
        locks.append(Path(p))
        yield

    sf = tmp_path / "k.so"
    sf.write_bytes(b"\x7fELF")
    mf = tmp_path / "aot_meta.json"
    mf.write_text(json.dumps({"regs": None, "stack_bytes": None, "device_elfs": 0}), encoding="utf-8")
    monkeypatch.setattr(_aot, "_aot_entry_lock", _spy_lock)
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p, **_kw: (12, 0, None, 0, 1, False))
    healed = _aot._heal_meta_resources({"regs": None, "stack_bytes": None, "device_elfs": 0}, sf, mf)
    assert locks == [mf.parent] and healed["stack_bytes"] == 0 and healed["device_elfs"] == 1


def test_heal_meta_resources_no_self_deadlock_and_aliased_sys_modules(tmp_path, monkeypatch):
    """Pass v2: poisoned cache hit inside _aot_entry_lock never self-deadlocks; aliased sys.modules is dynamic."""
    import threading

    from sleek import _aot

    # Aliased sys.modules subscript detected as is_dynamic_full=True.
    pkg_root = tmp_path / "sleek"
    pkg_root.mkdir()
    aliased = pkg_root / "aliased_mods.py"
    aliased.write_text("import sys\nm = sys.modules\nx = m['os']\n", encoding="utf-8")
    assert _aot._parse_ast_dep_entry(aliased.read_bytes(), aliased, pkg_root).is_dynamic_full is True

    chained = pkg_root / "chained_mods.py"
    chained.write_text("import sys\na = sys.modules\nb = a\ny = b['os']\n", encoding="utf-8")
    assert _aot._parse_ast_dep_entry(chained.read_bytes(), chained, pkg_root).is_dynamic_full is True

    # Full compile_cute_factory_aot poisoned cache hit under real non-reentrant _aot_entry_lock must finish fast.
    cache_dir = tmp_path / "cache"
    fac = tmp_path / "fac_dl.py"
    fac.write_text("def make_k():\n    return 1\n", encoding="utf-8")
    monkeypatch.setattr(_aot, "_toolchain_info_no_import", lambda: ("4.9.0", "13.5", "tc", ""))
    monkeypatch.setattr(_aot, "check_glibc_max", lambda _p, max_ver=(2, 39): "GLIBC_2.39")

    def _fake_worker(_m: str, _q: str, *, out_dir: Path, export_name: str, **_kw: Any) -> dict[str, Any]:
        (out_dir / f"{export_name}.o").write_bytes(b"OBJ")
        (out_dir / f"{export_name}.h").write_text("// hdr\n", encoding="utf-8")
        man = {
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h"},
            "ptx": {"norm": "n", "bag": "b"},
            "lint": {"kernel": "pass"},
            "toolchain": {"cutlass_dsl": "4.9.0"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(
        _aot.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF"),
            subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""),
        )[1],
    )
    monkeypatch.setattr(_aot, "_inspect_so_resources", lambda _p, **_kw: (14, 0, None, 0, 1, False))
    art = _aot.compile_cute_factory_aot(
        "fac_dl", "make_k", target="sm_120a", name="k_dl", cache_dir=cache_dir, mod_file=fac
    )
    mf = art.so_path.parent / "aot_meta.json"
    meta = json.loads(mf.read_text(encoding="utf-8"))
    meta.update({"regs": None, "stack_bytes": None, "device_elfs": 0})
    mf.write_text(json.dumps(meta), encoding="utf-8")

    done = threading.Event()
    out: list[Any] = []
    err: list[BaseException] = []

    def _run():
        try:
            out.append(
                _aot.compile_cute_factory_aot(
                    "fac_dl", "make_k", target="sm_120a", name="k_dl", cache_dir=cache_dir, mod_file=fac
                )
            )
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert done.wait(5.0), "compile_cute_factory_aot self-deadlocked healing poisoned aot_meta.json"
    assert not err and out and out[0].cached is True and out[0].stack_bytes == 0 and out[0].device_elfs == 1
