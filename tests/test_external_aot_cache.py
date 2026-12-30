# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only verification suite for ExternalKernel disk cache + offline_index.json + SLEEK_AOT_OFFLINE=1."""

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest


def _make_ext_add1_kernel():
    """Minimal zero-spill @cute.jit host factory for ExternalKernel.from_cute tests."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    @cute.kernel
    def _add1_k(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        if idx < n:
            y[idx] = x[idx] + cutlass.Float32(1.0)

    @cute.jit
    def _launch(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32, stream: cuda_driver.CUstream):
        blocks = (n + cutlass.Int32(127)) // cutlass.Int32(128)
        _add1_k(x, y, n).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    return _launch


def _build_ext_add1(name: str = "ext_aot_cache_add1", target: str = "sm_120a"):
    from sleek.dsl.external import ExternalKernel

    return ExternalKernel.from_cute(
        name,
        _make_ext_add1_kernel,
        args=[
            ("x", "f32", ("N",), "in"),
            ("y", "f32", ("N",), "out"),
            ("n", "i32", (), "scalar"),
        ],
        target=target,
        default_dims={"N": 128},
        default_scalars={"n": 128},
    )


def _write_fake_external_build(
    stage: Path,
    name: str,
    target: str,
    *,
    so_bytes: bytes = b"\x7fELF-FAKE-SO",
) -> dict:
    stage.mkdir(parents=True, exist_ok=True)
    ptx_p = stage / f"{name}.ptx"
    ptx_p.write_text(
        f".version 8.8\n.target {target}\n.address_size 64\n"
        f".visible .entry {name}_entry() {{ ret; }}\n",
        encoding="utf-8",
    )
    so_p = stage / f"{name}.so"
    so_p.write_bytes(so_bytes)
    hdr_p = stage / f"{name}.h"
    hdr_p.write_text(
        f"static inline int32_t cute_dsl_{name}_wrapper(void *meta, void *stream) {{ return 0; }}\n",
        encoding="utf-8",
    )
    man_p = stage / f"{name}.manifest.json"
    man_p.write_text(
        json.dumps({"manifest_schema": 8, "kind": "external", "program": name, "target": target}),
        encoding="utf-8",
    )
    return {"ptx": ptx_p, "so": so_p, "hdr": hdr_p, "manifest": man_p}


@pytest.mark.compile
def test_external_from_cute_online_cache_hit_and_offline_subprocess(tmp_path, monkeypatch):
    """Real ExternalKernel.from_cute compiles once, hits cache with zero builds, and works offline with cutlass & ptxas blocked."""
    import sleek
    from sleek import _aot
    from sleek.dsl._core import paths as dsl_paths
    from sleek.dsl.external import ExternalKernel

    ext = _build_ext_add1(target="sm_120a")

    # Ensure source_hash() is NEVER called during _compile_external_aot
    def _forbid_source_hash():
        raise AssertionError("source_hash() must NEVER be called by _compile_external_aot (I8)")

    monkeypatch.setattr(dsl_paths, "source_hash", _forbid_source_hash)

    ck1 = sleek.compile(ext, target="sm_120a", allow_spill=False, cache_dir=tmp_path)
    art1 = ck1.artifact
    assert art1.cached is False
    assert art1.target == "sm_120a"
    assert art1.source_hash == ""
    assert art1.so_path.is_file()
    assert art1.header_path.is_file()
    assert art1.manifest_path.is_file()
    assert art1.ptx_path is not None and art1.ptx_path.is_file()
    assert isinstance(art1.stack_bytes, int) and not isinstance(art1.stack_bytes, bool) and art1.stack_bytes == 0

    meta_path = art1.so_path.parent / "aot_meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["kind"] == "external"
    assert meta["name"] == ext.name
    assert meta["target"] == "sm_120a"
    assert meta["allow_spill"] is False
    assert meta["stack_bytes"] == 0
    assert meta["source_hash"] == ""
    assert meta["spec_hash"]
    assert meta["logical_key"]

    idx_path = _aot.offline_index_path(tmp_path, "sm_120a")
    assert idx_path.is_file()
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    assert idx_doc["schema"] == "sleek.aot.offline_index.v1"
    entry = idx_doc["entries"][meta["logical_key"]]
    assert entry["kind"] == "external"
    assert entry["name"] == ext.name
    assert entry["spec_hash"] == meta["spec_hash"]
    assert entry["cache_key"] == art1.cache_key
    assert entry["entry_dir"] == art1.so_path.parent.name
    assert entry["allow_spill"] is False
    assert entry["stack_bytes"] == 0

    # Second online call hits cache with ZERO ExternalKernel.build and ZERO subprocess spawn
    def _forbid_build(self, out_dir):
        raise AssertionError("ExternalKernel.build must NOT run on cache hit")

    def _forbid_run(*args, **kwargs):
        raise AssertionError(f"subprocess.run must NOT run on cache hit: {args!r}")

    with monkeypatch.context() as mp:
        mp.setattr(ExternalKernel, "build", _forbid_build)
        mp.setattr(subprocess, "run", _forbid_run)

        t0 = time.perf_counter()
        ck2 = sleek.compile(ext, target="sm_120a", allow_spill=False, cache_dir=tmp_path)
        dt_ms = (time.perf_counter() - t0) * 1000.0
    art2 = ck2.artifact
    assert art2.cached is True
    assert art2.cache_key == art1.cache_key
    assert art2.so_path == art1.so_path
    assert isinstance(art2.stack_bytes, int) and not isinstance(art2.stack_bytes, bool) and art2.stack_bytes == 0
    assert dt_ms < 50.0, f"online external cache hit took {dt_ms:.2f} ms (limit 50 ms)"

    # Fresh subprocess with SLEEK_AOT_OFFLINE=1 (and SLEEK_PRECOMPILED_ONLY=1):
    # block ALL cutlass imports AND forbid ptxas/subprocess execution!
    tests_dir = str(Path(__file__).resolve().parent)
    for offline_env in ("SLEEK_AOT_OFFLINE", "SLEEK_PRECOMPILED_ONLY"):
        code = textwrap.dedent(f"""
            import subprocess, sys
            import test_external_aot_cache as m

            class _BlockCutlass:
                def find_spec(self, fullname, path, target=None):
                    if fullname == "cutlass" or fullname.startswith("cutlass."):
                        raise ImportError(f"blocked cutlass import in offline mode: {{fullname}}")
                    return None

            sys.meta_path.insert(0, _BlockCutlass())

            def _forbid_subproc(*args, **kwargs):
                raise AssertionError(f"subprocess spawned in offline mode: {{args!r}}")

            subprocess.run = _forbid_subproc
            subprocess.Popen = _forbid_subproc

            from sleek import _aot
            from sleek.dsl._core import paths as dsl_paths
            import sleek

            dsl_paths.source_hash = lambda: (_ for _ in ()).throw(AssertionError("source_hash called!"))
            _aot._toolchain_info_no_import = lambda: (_ for _ in ()).throw(
                AssertionError("ptxas/cutlass toolchain probe called in offline mode!")
            )

            ext = m._build_ext_add1(target="sm_120a")
            ck = sleek.compile(ext, target="sm_120a", allow_spill=False, cache_dir={str(tmp_path)!r})
            art = ck.artifact
            assert art.cached is True
            assert art.cache_key == {art1.cache_key!r}
            assert art.so_path.is_file()
            assert art.ptx_path is not None and art.ptx_path.is_file()
            assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0
            assert "cutlass" not in sys.modules

            # Missing target under offline mode fails loudly with zero cutlass import
            try:
                sleek.compile(ext, target="sm_100f", allow_spill=False, cache_dir={str(tmp_path)!r})
                raise AssertionError("expected RuntimeError on offline miss")
            except RuntimeError as exc:
                msg = str(exc)
                assert {offline_env + "=1"!r} in msg, msg
                assert ext.name in msg, msg
                assert "sm_100f" in msg, msg
                assert {str(tmp_path)!r} in msg, msg
            assert "cutlass" not in sys.modules

            # fresh=True under offline mode fails loudly
            try:
                _aot._compile_external_aot(ext, target="sm_120a", cache_dir={str(tmp_path)!r}, fresh=True)
                raise AssertionError("expected RuntimeError on offline fresh=True")
            except RuntimeError as exc:
                assert {offline_env + "=1"!r} in str(exc)
            print("OFFLINE_EXT_OK")
        """)
        env = dict(os.environ)
        env[offline_env] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["SLEEK_DSL_BLOCK"] = "torch"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([p for p in (existing_pp, tests_dir) if p])
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"{offline_env} subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "OFFLINE_EXT_OK" in proc.stdout


def test_external_aot_spec_hash_and_fallbacks(tmp_path):
    """Spec hash ignores comments/whitespace, distinguishes args/extents/source/allow_spill, and handles local/exec builders."""
    from sleek import _aot
    from sleek.dsl.external import ExternalKernel, extent

    mod_file = tmp_path / "ext_builder_mod.py"
    mod_file.write_text(
        "def builder(out_dir, target):\n"
        "    # comment v1\n"
        "    return {}\n",
        encoding="utf-8",
    )

    def _load_builder(path: Path, tag: str):
        ns: dict = {}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
        fn = ns["builder"]
        fn.__module__ = f"_test_ext_mod_{tag}"
        return fn

    fn_v1 = _load_builder(mod_file, "v1")
    ext_v1 = ExternalKernel.from_cute(
        "spec_probe",
        fn_v1,
        args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
    )
    h_v1 = _aot._external_spec_hash(ext_v1, target="sm_120a", allow_spill=False)

    # Comment / whitespace edit only -> identical spec_hash
    mod_file.write_text(
        "\n\ndef builder(out_dir, target):\n"
        "    # completely different comment v2\n"
        "    return {}\n\n",
        encoding="utf-8",
    )
    fn_v1_ws = _load_builder(mod_file, "v1")
    ext_v1_ws = ExternalKernel.from_cute(
        "spec_probe",
        fn_v1_ws,
        args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
    )
    assert _aot._external_spec_hash(ext_v1_ws, target="sm_120a", allow_spill=False) == h_v1

    # allow_spill, target, args, extents, default_scalars, compile_options, and code edits all change spec_hash
    assert _aot._external_spec_hash(ext_v1, target="sm_120a", allow_spill=True) != h_v1
    assert _aot._external_spec_hash(ext_v1, target="sm_100f", allow_spill=False) != h_v1

    ext_diff_arg = ExternalKernel.from_cute(
        "spec_probe",
        fn_v1,
        args=[("x", "bf16", ("N",), "in"), ("y", "f32", ("N",), "out")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
    )
    assert _aot._external_spec_hash(ext_diff_arg, target="sm_120a", allow_spill=False) != h_v1

    ext_diff_extent = ExternalKernel.from_cute(
        "spec_probe",
        fn_v1,
        args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out")],
        extents=[extent("N", ("multiple", 128), "aligned to 128 elements")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
    )
    assert _aot._external_spec_hash(ext_diff_extent, target="sm_120a", allow_spill=False) != h_v1

    ext_diff_opts = ExternalKernel.from_cute(
        "spec_probe",
        fn_v1,
        args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
        compile_options="--opt-level 3",
    )
    assert _aot._external_spec_hash(ext_diff_opts, target="sm_120a", allow_spill=False) != h_v1

    mod_file.write_text(
        "def builder(out_dir, target):\n"
        "    return {'changed': 1}\n",
        encoding="utf-8",
    )
    fn_v2 = _load_builder(mod_file, "v1")
    ext_v2 = ExternalKernel.from_cute(
        "spec_probe",
        fn_v2,
        args=[("x", "f32", ("N",), "in"), ("y", "f32", ("N",), "out")],
        target="sm_120a",
        default_dims={"N": 64},
        default_scalars={"k": 1},
    )
    assert _aot._external_spec_hash(ext_v2, target="sm_120a", allow_spill=False) != h_v1

    # Pure exec() dynamic closure without file backing falls back cleanly to code-object hash
    def _make_dyn(scale: int):
        ns: dict = {}
        exec(
            "def _make(s):\n"
            "    def _b(out_dir, target):\n"
            "        return {'s': s}\n"
            "    return _b\n",
            ns,
        )
        return ns["_make"](scale)

    d1a = ExternalKernel("dyn", _make_dyn(1), target="sm_120a")
    d1b = ExternalKernel("dyn", _make_dyn(1), target="sm_120a")
    d2 = ExternalKernel("dyn", _make_dyn(2), target="sm_120a")
    hd1a = _aot._external_spec_hash(d1a, target="sm_120a", allow_spill=False)
    assert _aot._external_spec_hash(d1b, target="sm_120a", allow_spill=False) == hd1a
    assert _aot._external_spec_hash(d2, target="sm_120a", allow_spill=False) != hd1a


def test_external_aot_spill_tamper_missing_so_and_capture_guards(tmp_path, monkeypatch):
    """Spill enforcement, tampered metadata, missing .so, CaptureError, and unsafe ext.name all fail loud."""
    from sleek import _aot, _capture
    from sleek._errors import CaptureError
    from sleek.dsl import _core
    from sleek.dsl.external import ExternalKernel

    call_log = tmp_path / "compile_calls.log"

    def _call_count() -> int:
        return len(call_log.read_text(encoding="utf-8").splitlines()) if call_log.is_file() else 0

    def _fake_compile_fn(out_dir: Path, target: str) -> dict:
        with call_log.open("a", encoding="utf-8") as fh:
            fh.write(f"{target}\n")
        return _write_fake_external_build(out_dir, "fake_ext", target)

    # Stub only external binary probes so this runs instantaneously without nvcc/cutlass
    import sleek.dsl._device.compile as _dc

    monkeypatch.setattr(_dc, "active_cutlass_arch", lambda: None)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda so_path, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(_aot, "_has_cuobjdump", lambda: True)
    reported_stack = {"val": 0}
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (
            32,
            reported_stack["val"],
            None,
            0,
            1,
            False,
        ),
    )
    monkeypatch.setattr(_core.paths, "source_hash", lambda: (_ for _ in ()).throw(AssertionError("source_hash")))

    ext = ExternalKernel("fake_ext", _fake_compile_fn, target="sm_120a")

    # 1. Spilling build refused when allow_spill=False (not published to cache)
    reported_stack["val"] = 16
    with pytest.raises(RuntimeError, match="stack spill"):
        _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
    assert _call_count() == 1
    assert not _aot.offline_index_path(tmp_path, "sm_120a").exists()

    # 2. Spilling build allowed & cached when allow_spill=True
    art_spill = _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=True)
    assert art_spill.cached is False
    assert art_spill.stack_bytes == 16
    assert _call_count() == 2
    art_spill_hit = _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=True)
    assert art_spill_hit.cached is True
    assert _call_count() == 2

    # 3. Clean 0 B build compiles and hits cache (online + offline)
    reported_stack["val"] = 0
    art_ok = _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
    assert art_ok.cached is False
    assert isinstance(art_ok.stack_bytes, int) and not isinstance(art_ok.stack_bytes, bool) and art_ok.stack_bytes == 0
    assert _call_count() == 3

    # 4. Unsafe name fails loud before writing anything
    bad_ext = ExternalKernel("../escape", _fake_compile_fn, target="sm_120a")
    with pytest.raises(ValueError, match="unsafe"):
        _aot._compile_external_aot(bad_ext, target="sm_120a", cache_dir=tmp_path)

    # 5. Tampered stack_bytes (8, None, False) fails loud on BOTH online and offline cache hit
    meta_p = art_ok.so_path.parent / "aot_meta.json"
    orig_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    for bad_sb in (8, None, False):
        bad_meta = dict(orig_meta, stack_bytes=bad_sb)
        meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
        with pytest.raises(RuntimeError, match="0 B-spill"):
            _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
        monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
        try:
            with pytest.raises(RuntimeError, match="0 B-spill"):
                _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
        finally:
            monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
    meta_p.write_text(json.dumps(orig_meta), encoding="utf-8")

    # 6. Cache hit works inside CUDA Graph capture; cache miss raises CaptureError
    _capture.depth += 1
    try:
        hit_cap = _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
        assert hit_cap.cached is True
        with pytest.raises(CaptureError):
            _aot._compile_external_aot(ext, target="sm_100f", cache_dir=tmp_path, allow_spill=False)
    finally:
        _capture.depth -= 1

    # 7. Missing .so under SLEEK_AOT_OFFLINE=1 fails loudly
    art_ok.so_path.unlink()
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        _aot._compile_external_aot(ext, target="sm_120a", cache_dir=tmp_path, allow_spill=False)
    assert _call_count() == 3


def test_external_aot_audit_regressions(tmp_path, monkeypatch):
    """Regression coverage for AdvP1-ExtAotCache-v1: CRITICAL-1/2, HIGH-1..3, MEDIUM-1..4, MINOR-5/6."""
    import dataclasses
    import enum
    import functools
    import types

    import sleek
    from sleek import _aot, _capture, _compile
    from sleek.dsl.external import ExternalKernel

    # CRITICAL-1: sleek.compile(..., allow_spill=True) forwards allow_spill through compile_program_aot online & offline
    spill_dir = tmp_path / "spill_fwd"
    reported_stack = {"val": 16}

    def _spilling_build(out_dir: Path, target: str) -> dict:
        return _write_fake_external_build(out_dir, "sp_ext", target)

    import sleek.dsl._device.compile as _dc

    monkeypatch.setattr(_dc, "active_cutlass_arch", lambda: None)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda so_path, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (48, reported_stack["val"], None, 0, 1, False),
    )
    ext_sp = ExternalKernel("sp_ext", _spilling_build, target="sm_120a")
    ck_sp1 = sleek.compile(ext_sp, target="sm_120a", allow_spill=True, cache_dir=spill_dir)
    assert ck_sp1.artifact.cached is False
    assert ck_sp1.artifact.stack_bytes == 16
    with monkeypatch.context() as mp:
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        ck_sp2 = sleek.compile(ext_sp, target="sm_120a", allow_spill=True, cache_dir=spill_dir)
    assert ck_sp2.artifact.cached is True
    assert ck_sp2.artifact.cache_key == ck_sp1.artifact.cache_key
    assert ck_sp2.artifact.stack_bytes == 16
    # allow_spill=False misses under SLEEK_AOT_OFFLINE=1 (distinct key, never reuses allow_spill=True entry)
    with monkeypatch.context() as mp:
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            sleek.compile(ext_sp, target="sm_120a", allow_spill=False, cache_dir=spill_dir)

    # CRITICAL-2: standalone ExternalKernel.from_cute file prunes sleek.dsl.external -> 0 deps, fast cold hash
    sa_file = tmp_path / "standalone_ext.py"
    sa_file.write_text(
        "from sleek.dsl.external import ExternalKernel\n"
        "def _host():\n"
        "    return None\n"
        "ext = ExternalKernel.from_cute('sa_ext', _host, args=[('x', 'f32', ('N',), 'in')], target='sm_120a')\n",
        encoding="utf-8",
    )
    with _aot._AST_DEP_STAT_LOCK:
        _aot._AST_DEP_STAT_CACHE.clear()
        _aot._NORM_SOURCE_SHA_CACHE.clear()
    ns_sa: dict = {}
    exec(compile(sa_file.read_text(encoding="utf-8"), str(sa_file), "exec"), ns_sa)
    deps_sa, dsha_sa = _aot._resolve_ast_deps(sa_file)
    assert deps_sa == () and dsha_sa == "", f"unexpected leaked deps: {deps_sa}"
    t0 = time.perf_counter()
    _aot._external_spec_hash(ns_sa["ext"], target="sm_120a", allow_spill=False)
    dt_cold_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_cold_ms < 500.0, f"cold _external_spec_hash took {dt_cold_ms:.1f} ms"
    # Device helper deps (sleek.dsl._device.arch_ops -> _ptx_intrinsics.py) remain tracked
    dev_file = tmp_path / "dev_ext.py"
    dev_file.write_text("from sleek.dsl._device import arch_ops\ndef f(): return arch_ops\n", encoding="utf-8")
    dev_deps, dev_dsha = _aot._resolve_ast_deps(dev_file)
    dev_rels = {d.name for d in dev_deps}
    assert "arch_ops.py" in dev_rels and "_ptx_intrinsics.py" in dev_rels and len(dev_dsha) == 64

    # HIGH-1: _safe_spec_value & _external_callable_source_sig collision guards
    class _ModeA(enum.Enum):
        X = 1

    class _ModeB(enum.Enum):
        X = 1

    @dataclasses.dataclass
    class _Cfg:
        n: int

    class _Slotted:
        __slots__ = ("v",)

        def __init__(self, v: int) -> None:
            self.v = v

    class _A:
        pass

    class _B:
        pass

    assert _aot._safe_spec_value(_A) != _aot._safe_spec_value(_B)
    assert _aot._safe_spec_value(_ModeA.X) != _aot._safe_spec_value(_ModeB.X)
    assert _aot._safe_spec_value(_Cfg(1)) != _aot._safe_spec_value(_Cfg(2))
    assert _aot._safe_spec_value(types.SimpleNamespace(a=1)) != _aot._safe_spec_value(types.SimpleNamespace(a=2))
    assert _aot._safe_spec_value(_Slotted(1)) != _aot._safe_spec_value(_Slotted(2))

    def _base(x=1, *, y=2):
        return (x, y)

    assert _aot._external_callable_source_sig(functools.partial(_base, 1)) != _aot._external_callable_source_sig(
        functools.partial(_base, 2)
    )
    assert _aot._external_callable_source_sig(functools.partial(_base, y=1)) != _aot._external_callable_source_sig(
        functools.partial(_base, y=2)
    )

    class _Bound:
        def __init__(self, s: int) -> None:
            self.s = s

        def build(self, out_dir, target):
            return self.s

        def __call__(self, out_dir, target):
            return self.s

    assert _aot._external_callable_source_sig(_Bound(1).build) != _aot._external_callable_source_sig(_Bound(2).build)
    assert _aot._external_callable_source_sig(_Bound(1)) != _aot._external_callable_source_sig(_Bound(2))

    def _make_def(d: int, kw: int):
        def _f(a=d, *, b=kw):
            return a + b

        return _f

    assert _aot._external_callable_source_sig(_make_def(1, 10)) != _aot._external_callable_source_sig(_make_def(2, 10))
    assert _aot._external_callable_source_sig(_make_def(1, 10)) != _aot._external_callable_source_sig(_make_def(1, 20))

    # Spoofed __module__ pointing at real module with synthetic <string> co_filename falls back to code hash
    ns_sp1: dict = {}
    ns_sp2: dict = {}
    exec(compile("def _b(): return frozenset({1, 2})\n", "<string>", "exec"), ns_sp1)
    exec(compile("def _b(): return frozenset({1, 3})\n", "<string>", "exec"), ns_sp2)
    ns_sp1["_b"].__module__ = "sleek._aot"
    ns_sp2["_b"].__module__ = "sleek._aot"
    assert _aot._resolve_callable_file_bytes(ns_sp1["_b"]) is None
    assert _aot._external_callable_source_sig(ns_sp1["_b"]) != _aot._external_callable_source_sig(ns_sp2["_b"])

    # Branched local defs and same-line lambdas in a real file stay distinct
    br_file = tmp_path / "branched_ext.py"
    br_file.write_text(
        "def pick(mode):\n"
        "    if mode:\n"
        "        def _host(): return 111\n"
        "    else:\n"
        "        def _host(): return 222\n"
        "    return _host\n"
        "l1, l2 = (lambda: 1), (lambda: 2)\n",
        encoding="utf-8",
    )
    ns_br: dict = {}
    exec(compile(br_file.read_text(encoding="utf-8"), str(br_file), "exec"), ns_br)
    assert _aot._external_callable_source_sig(ns_br["pick"](True)) != _aot._external_callable_source_sig(
        ns_br["pick"](False)
    )
    assert _aot._external_callable_source_sig(ns_br["l1"]) != _aot._external_callable_source_sig(ns_br["l2"])

    # MEDIUM-4: __main__ and _sleek_user_* module names omitted when file-backed
    ns_m1: dict = {}
    ns_m2: dict = {}
    exec(compile(sa_file.read_text(encoding="utf-8"), str(sa_file), "exec"), ns_m1)
    exec(compile(sa_file.read_text(encoding="utf-8"), str(sa_file), "exec"), ns_m2)
    ns_m1["_host"].__module__ = "__main__"
    ns_m2["_host"].__module__ = "_sleek_user_deadbeef1234"
    sig_m1 = _aot._external_callable_source_sig(ns_m1["_host"])
    sig_m2 = _aot._external_callable_source_sig(ns_m2["_host"])
    assert "module" not in sig_m1 and "module" not in sig_m2
    assert sig_m1 == sig_m2

    # HIGH-2: online & offline path traversal on target and name fail loud before lookup/toolchain probe
    tr_dir = tmp_path / "trav"
    ext_bad_name = ExternalKernel("../escape", _spilling_build, target="sm_120a")
    for offline_on in (False, True):
        with monkeypatch.context() as mp:
            if offline_on:
                mp.setenv("SLEEK_AOT_OFFLINE", "1")
            with pytest.raises(ValueError, match="unsafe"):
                _aot._compile_external_aot(ext_bad_name, target="sm_120a", cache_dir=tr_dir)
            with pytest.raises(ValueError, match="unsafe"):
                _aot._compile_external_aot(ext_sp, target="../../evil", cache_dir=tr_dir)

    # HIGH-3: missing cuobjdump (stack_bytes=None) refuses to publish when allow_spill=False
    unv_dir = tmp_path / "unverified"
    monkeypatch.setattr(_aot, "_has_cuobjdump", lambda: False)
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (32, None, None, 0, 1, False),
    )
    with pytest.raises(RuntimeError, match="unverified stack"):
        _aot._compile_external_aot(ext_sp, target="sm_120a", cache_dir=unv_dir, allow_spill=False)
    assert not _aot.offline_index_path(unv_dir, "sm_120a").exists()

    # MEDIUM-1 & MEDIUM-2: ExternalBuild.ptx_path (singular) persisted; _heal_meta_resources skipped offline/capture
    ok_dir = tmp_path / "ok_ext"
    monkeypatch.setattr(_aot, "_has_cuobjdump", lambda: True)
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (32, 0, None, 0, 1, False),
    )

    def _singular_ptx_build(out_dir: Path, target: str) -> dict:
        alt = out_dir / "alt"
        res = _write_fake_external_build(alt, "ptx_sing", target)
        # Move manifest to stage root (matching ExternalKernel expectation) while keeping ptx at alt/ptx_sing.ptx
        man_root = out_dir / "ptx_sing.manifest.json"
        man_root.write_text(res["manifest"].read_text(encoding="utf-8"), encoding="utf-8")
        return {"ptx": res["ptx"], "so": res["so"], "hdr": res["hdr"], "manifest": man_root}

    ext_ptx = ExternalKernel("ptx_sing", _singular_ptx_build, target="sm_120a")
    art_ptx = _aot._compile_external_aot(ext_ptx, target="sm_120a", cache_dir=ok_dir, allow_spill=False)
    assert art_ptx.ptx_path is not None and art_ptx.ptx_path.is_file()

    def _forbid_heal(*args, **kwargs):
        raise AssertionError("_heal_meta_resources must NOT run offline or inside CUDA Graph capture")

    with monkeypatch.context() as mp:
        mp.setattr(_aot, "_heal_meta_resources", _forbid_heal)
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        art_off = _aot._compile_external_aot(
            ext_ptx, target="sm_120a", cache_dir=ok_dir, allow_spill=False, with_sass=True
        )
        assert art_off.cached is True
        mp.delenv("SLEEK_AOT_OFFLINE", raising=False)
        _capture.depth += 1
        try:
            art_cap = _aot._compile_external_aot(
                ext_ptx, target="sm_120a", cache_dir=ok_dir, allow_spill=False, with_sass=True
            )
            assert art_cap.cached is True
        finally:
            _capture.depth -= 1

    # MINOR-5: string "false" in aot_meta.json["allow_spill"] must NOT match allow_spill=False
    meta_p = art_ptx.so_path.parent / "aot_meta.json"
    orig_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_p.write_text(json.dumps(dict(orig_meta, allow_spill="false")), encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            _aot._compile_external_aot(ext_ptx, target="sm_120a", cache_dir=ok_dir, allow_spill=False)
    meta_p.write_text(json.dumps(orig_meta), encoding="utf-8")

    # MEDIUM-3: fence_lint == "fail" and pdl_lint == "fail" rejected before publishing
    lint_dir = tmp_path / "lint_fail"
    from sleek.dsl import external as _ext_mod

    orig_inspect = _ext_mod.inspect_ptx
    for field_name in ("lint", "pdl_lint"):
        def _fail_inspect(*args, _fn=field_name, **kwargs):
            info = orig_inspect(*args, **kwargs)
            info[_fn] = "fail"
            return info

        with monkeypatch.context() as mp:
            mp.setattr(_ext_mod, "inspect_ptx", _fail_inspect)
            with pytest.raises(RuntimeError, match=f"{field_name} FAILED"):
                _aot._compile_external_aot(ext_ptx, target="sm_120a", cache_dir=lint_dir, allow_spill=False)
    assert not _aot.offline_index_path(lint_dir, "sm_120a").exists()

    # MINOR-6: _preflight_report_from_artifact rejects bool stack_bytes/regs by delegating to inspect_artifact
    called_fallback = []
    monkeypatch.setattr(
        sleek.dsl.inspect,
        "inspect_artifact",
        lambda art, **kw: called_fallback.append(kw) or "FALLBACK",
    )
    for bad_art in (
        types.SimpleNamespace(so_path=art_ptx.so_path, regs=32, stack_bytes=False, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
        types.SimpleNamespace(so_path=art_ptx.so_path, regs=True, stack_bytes=0, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
    ):
        assert _compile._preflight_report_from_artifact(bad_art, max_stack_bytes=0) == "FALLBACK"
    assert len(called_fallback) == 2


def test_external_aot_v2_audit_regressions(tmp_path, monkeypatch):
    """Regression coverage for AdvP1-ExtAotCache-v2: HIGH-1..3 and medium/minor cleanups."""
    import functools
    import linecache
    import types

    from sleek import _aot, _compile
    from sleek.dsl.external import ExternalKernel, contract, precondition
    from sleek.remote import aot_cache as _rcache, executor as _rexec, verify as _rverify

    # HIGH-1: remote build_program_bundle / Executor.run / verify_cross_target forward allow_spill online & offline
    rem_dir = tmp_path / "rem_spill"

    def _sp_build(out_dir: Path, target: str) -> dict:
        return _write_fake_external_build(out_dir, "rem_sp_ext", target)

    import sleek.dsl._device.compile as _dc

    monkeypatch.setattr(_dc, "active_cutlass_arch", lambda: None)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda so_path, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (40, 24, None, 0, 1, False),
    )
    ext_rem = ExternalKernel("rem_sp_ext", _sp_build, target="sm_120a")
    art_b1, _bun1 = _rcache.build_program_bundle(
        ext_rem, target="sm_120a", input_mode="minimal", allow_spill=True, cache_dir=rem_dir
    )
    assert art_b1.cached is False and art_b1.stack_bytes == 24
    with monkeypatch.context() as mp:
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        art_b2, _bun2 = _rcache.build_program_bundle(
            ext_rem, target="sm_120a", input_mode="minimal", allow_spill=True, cache_dir=rem_dir
        )
        assert art_b2.cached is True and art_b2.cache_key == art_b1.cache_key
        ex = _rexec.Executor(backend="local", target="sm_120a", cache_dir=rem_dir, allow_spill=True)
        res = ex.run(ext_rem, input_mode="minimal", dry_run=True)
        assert res["dry_run"] is True and res["artifact"]["cached"] is True
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            _rcache.build_program_bundle(
                ext_rem, target="sm_120a", input_mode="minimal", allow_spill=False, cache_dir=rem_dir
            )

    seen_allow: list[bool] = []
    orig_cpa = _rcache.compile_program_aot

    def _spy_cpa(*args, **kwargs):
        seen_allow.append(bool(kwargs.get("allow_spill", False)))
        return orig_cpa(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(_rcache, "compile_program_aot", _spy_cpa)
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        with pytest.raises(RuntimeError):
            _rverify.verify_cross_target(
                ext_rem, local_target="sm_120a", remote_target="sm_100f", cache_dir=rem_dir, allow_spill=True
            )
    assert seen_allow == [True, True]

    # HIGH-2: python vs python -OO invariance, docstring edit invariance, and same-line operator lambdas
    doc_file = tmp_path / "doc_inv_ext.py"
    doc_file.write_text(
        "from sleek.dsl.external import ExternalKernel\n"
        "def _host():\n"
        '    """Docstring v1."""\n'
        "    return 7\n"
        "ext = ExternalKernel.from_cute('doc_inv', _host, args=[('x', 'f32', ('N',), 'in')], target='sm_120a')\n",
        encoding="utf-8",
    )
    ns_d1: dict = {}
    exec(compile(doc_file.read_text(encoding="utf-8"), str(doc_file), "exec"), ns_d1)
    h_doc1 = _aot._external_spec_hash(ns_d1["ext"], target="sm_120a", allow_spill=False)
    doc_sig = _aot._external_callable_source_sig(ns_d1["_host"])
    assert "code_struct_sha256" not in doc_sig

    # Subprocess comparison: python vs python -OO
    probe_code = (
        "import importlib.util\n"
        "from sleek import _aot\n"
        f"sp = importlib.util.spec_from_file_location('_doc_inv_mod', {str(doc_file)!r})\n"
        "m = importlib.util.module_from_spec(sp)\n"
        "sp.loader.exec_module(m)\n"
        "print(_aot._external_spec_hash(m.ext, target='sm_120a', allow_spill=False))\n"
    )
    env_sub = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "SLEEK_DSL_BLOCK": "torch"}
    out_norm = subprocess.run([sys.executable, "-c", probe_code], env=env_sub, capture_output=True, text=True, check=True)
    out_oo = subprocess.run([sys.executable, "-OO", "-c", probe_code], env=env_sub, capture_output=True, text=True, check=True)
    assert out_norm.stdout.strip() == out_oo.stdout.strip()

    # Docstring edit leaves spec_hash identical
    doc_file.write_text(
        "from sleek.dsl.external import ExternalKernel\n"
        "def _host():\n"
        '    """Completely rewritten docstring v2 with extra lines."""\n'
        "    return 7\n"
        "ext = ExternalKernel.from_cute('doc_inv', _host, args=[('x', 'f32', ('N',), 'in')], target='sm_120a')\n",
        encoding="utf-8",
    )
    ns_d2: dict = {}
    exec(compile(doc_file.read_text(encoding="utf-8"), str(doc_file), "exec"), ns_d2)
    assert _aot._external_spec_hash(ns_d2["ext"], target="sm_120a", allow_spill=False) == h_doc1

    # Same-line operator-only lambdas in a real file stay distinct
    op_file = tmp_path / "op_lam.py"
    op_file.write_text("l1, l2 = (lambda x: x + 1), (lambda x: x - 1)\n", encoding="utf-8")
    ns_op: dict = {}
    exec(compile(op_file.read_text(encoding="utf-8"), str(op_file), "exec"), ns_op)
    assert _aot._external_callable_source_sig(ns_op["l1"]) != _aot._external_callable_source_sig(ns_op["l2"])

    # HIGH-3: multiline triple-quoted precondition lambda never crashes with tokenize.TokenError
    ml_file = tmp_path / "ml_precond.py"
    ml_file.write_text(
        "from sleek.dsl.external import ExternalKernel, contract, precondition\n"
        "def _host(out_dir, target): return {}\n"
        "decl = contract(\n"
        "    'ml_k',\n"
        "    preconditions=[\n"
        "        precondition(\n"
        "            'aligned',\n"
        '            """multi\nline\ndescription""",\n'
        "            host=lambda env: True,\n"
        "        )\n"
        "    ],\n"
        ")\n"
        "ext = ExternalKernel('ml_k', _host, target='sm_120a', contract=decl)\n",
        encoding="utf-8",
    )
    ns_ml: dict = {}
    exec(compile(ml_file.read_text(encoding="utf-8"), str(ml_file), "exec"), ns_ml)
    ml_hash = _aot._external_spec_hash(ns_ml["ext"], target="sm_120a", allow_spill=False)
    assert len(ml_hash) == 64

    # Check direct contract precondition lambda with multiline string also never fails
    decl_local = contract(
        "ml_local",
        preconditions=[precondition("ok", """two\nword min""", host=lambda env: True)],
    )
    assert len(_aot._external_spec_hash(ExternalKernel("ml_local", _sp_build, target="sm_120a", contract=decl_local), target="sm_120a", allow_spill=False)) == 64

    # MEDIUM/MINOR: update_wrapper stateful wrapper, offline_index_path traversal, linecache lambdas, float regs/stack, mangled __slots__
    def _inner():
        return 1

    class _StatefulWrap:
        def __init__(self, scale: int) -> None:
            self.scale = scale
            functools.update_wrapper(self, _inner)

        def __call__(self):
            return self.scale

    assert _aot._external_callable_source_sig(_StatefulWrap(1)) != _aot._external_callable_source_sig(_StatefulWrap(2))

    with pytest.raises(ValueError, match="unsafe"):
        _aot.offline_index_path(tmp_path, "../../evil")
    with pytest.raises(ValueError, match="unsafe"):
        _aot.pin_offline_index(tmp_path, "../../evil", {})

    virt_name = "<virt_lam_test>"
    virt_src = "l1, l2 = (lambda x: x + 1), (lambda x: x - 1)\n"
    linecache.cache[virt_name] = (len(virt_src), None, [virt_src], virt_name)
    try:
        ns_v: dict = {}
        exec(compile(virt_src, virt_name, "exec"), ns_v)
        assert _aot._external_callable_source_sig(ns_v["l1"]) != _aot._external_callable_source_sig(ns_v["l2"])
    finally:
        linecache.cache.pop(virt_name, None)

    class _PrivSlot:
        __slots__ = ("__secret",)

        def __init__(self, s: int) -> None:
            self.__secret = s

    assert _aot._safe_spec_value(_PrivSlot(1)) != _aot._safe_spec_value(_PrivSlot(2))

    import sleek.dsl.inspect as _insp_mod

    fb_calls = []
    monkeypatch.setattr(_insp_mod, "inspect_artifact", lambda art, **kw: fb_calls.append(kw) or "FB")
    for bad_art in (
        types.SimpleNamespace(so_path=art_b1.so_path, regs=32.5, stack_bytes=0, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
        types.SimpleNamespace(so_path=art_b1.so_path, regs=32, stack_bytes=0.0, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
        types.SimpleNamespace(so_path=art_b1.so_path, regs=-1, stack_bytes=0, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
        types.SimpleNamespace(so_path=art_b1.so_path, regs=32, stack_bytes=-4, max_glibc="GLIBC_2.39", lint={}, sass_available=False),
    ):
        assert _compile._preflight_report_from_artifact(bad_art, max_stack_bytes=0) == "FB"
    assert len(fb_calls) == 4


def test_external_aot_v3_audit_regressions(tmp_path, monkeypatch):
    """Regression coverage for AdvP1-ExtAotCache-v3: HIGH-1..3 and minor cleanups."""
    import functools
    import inspect
    import tokenize

    from sleek import _aot
    from sleek.dsl.external import ExternalKernel
    from sleek.remote import executor as _rexec

    # HIGH-1: Session._compile_entry & Executor.compare honor session/compare allow_spill over executor default
    sess_dir = tmp_path / "sess_spill"

    def _sp_build(out_dir: Path, target: str) -> dict:
        return _write_fake_external_build(out_dir, "sess_sp_ext", target)

    import sleek.dsl._device.compile as _dc

    monkeypatch.setattr(_dc, "active_cutlass_arch", lambda: None)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda so_path, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(
        _aot,
        "_inspect_so_resources_for_publish",
        lambda so_path, with_sass=False, raise_on_invalid=True: (40, 24, None, 0, 1, False),
    )
    ext_s = ExternalKernel("sess_sp_ext", _sp_build, target="sm_120a")
    ex_strict = _rexec.Executor(backend="local", target="sm_120a", cache_dir=sess_dir, allow_spill=False)
    sess = ex_strict.session(input_mode="minimal", allow_spill=True, dry_run=True)
    art_sess1 = sess.add(ext_s, label="k1", eager_compile=True)
    assert art_sess1 is not None and art_sess1.cached is False and art_sess1.stack_bytes == 24
    with monkeypatch.context() as mp:
        mp.setenv("SLEEK_AOT_OFFLINE", "1")
        sess_off = ex_strict.session(input_mode="minimal", allow_spill=True, dry_run=True)
        art_sess2 = sess_off.add(ext_s, label="k1", eager_compile=True)
        assert art_sess2 is not None and art_sess2.cached is True and art_sess2.cache_key == art_sess1.cache_key
        cmp_res = ex_strict.compare(
            ext_s, ext_s, input_mode="minimal", allow_spill=True, dry_run=True
        )
        assert cmp_res["dry_run"] is True

    # HIGH-2: same-line, multiline, nested lambdas AND decorated def fallback use ast_sha256 (never code_sha256)
    lam_file = tmp_path / "lam_ast_suite.py"
    lam_file.write_text(
        "def _dec(fn):\n"
        "    return fn\n"
        "l1, l2 = (lambda x: x + 1), (lambda x: x - 1)\n"
        "ml1, ml2 = (lambda x: (\n"
        "    x + 10\n"
        ")), (lambda x: (\n"
        "    x - 10\n"
        "))\n"
        "outer = lambda x: (lambda y: x + y)(1)\n"
        "inner_pair = (lambda x: (lambda y: x + y), lambda x: (lambda y: x - y))\n"
        "@_dec\n"
        "def decorated_fn(x):\n"
        '    """doc v1"""\n'
        "    return x * 2\n",
        encoding="utf-8",
    )
    ns_lam: dict = {}
    exec(compile(lam_file.read_text(encoding="utf-8"), str(lam_file), "exec"), ns_lam)
    for a, b in (
        (ns_lam["l1"], ns_lam["l2"]),
        (ns_lam["ml1"], ns_lam["ml2"]),
        (ns_lam["inner_pair"][0], ns_lam["inner_pair"][1]),
    ):
        sa = _aot._external_callable_source_sig(a)
        sb = _aot._external_callable_source_sig(b)
        assert "ast_sha256" in sa and "code_sha256" not in sa, sa
        assert "ast_sha256" in sb and "code_sha256" not in sb, sb
        assert sa["ast_sha256"] != sb["ast_sha256"]
    so = _aot._external_callable_source_sig(ns_lam["outer"])
    assert "ast_sha256" in so and "code_sha256" not in so, so

    with monkeypatch.context() as mp:
        mp.setattr(inspect, "getsource", lambda obj: (_ for _ in ()).throw(tokenize.TokenError("EOF", (1, 0))))
        sd1 = _aot._external_callable_source_sig(ns_lam["decorated_fn"])
    assert "ast_sha256" in sd1 and "code_sha256" not in sd1, sd1

    # HIGH-3: docstring & comment edits leave ast.unparse-based hash identical
    lam_file.write_text(
        "def _dec(fn):\n"
        "    return fn\n"
        "l1, l2 = (lambda x: x + 1), (lambda x: x - 1)  # trailing comment\n"
        "ml1, ml2 = (lambda x: (\n"
        "    x + 10  # comment\n"
        ")), (lambda x: (\n"
        "    x - 10\n"
        "))\n"
        "outer = lambda x: (lambda y: x + y)(1)\n"
        "inner_pair = (lambda x: (lambda y: x + y), lambda x: (lambda y: x - y))\n"
        "@_dec\n"
        "def decorated_fn(x):\n"
        '    """completely different doc v2"""\n'
        "    return x * 2\n",
        encoding="utf-8",
    )
    ns_lam2: dict = {}
    exec(compile(lam_file.read_text(encoding="utf-8"), str(lam_file), "exec"), ns_lam2)
    with monkeypatch.context() as mp:
        mp.setattr(inspect, "getsource", lambda obj: (_ for _ in ()).throw(tokenize.TokenError("EOF", (1, 0))))
        sd2 = _aot._external_callable_source_sig(ns_lam2["decorated_fn"])
    assert sd1["ast_sha256"] == sd2["ast_sha256"]
    assert sd1["mod_sha256"] == sd2["mod_sha256"]

    # Minor: functools.update_wrapper instance skips __doc__ in _instance_state_sig (-OO invariant)
    def _w1():
        """Doc A."""
        return 1

    class _Wrap:
        def __init__(self, fn, doc: str) -> None:
            self.scale = 3
            functools.update_wrapper(self, fn)
            self.__doc__ = doc

        def __call__(self):
            return self.scale

    w_a = _Wrap(_w1, "Doc A.")
    w_b = _Wrap(_w1, "Doc B.")
    sa = _aot._external_callable_source_sig(w_a)
    sb = _aot._external_callable_source_sig(w_b)
    assert "state" in sa and "__doc__" not in sa["state"] and "__doc__" not in sb["state"]
    assert sa["state"] == sb["state"]



