# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Wave 3 tests for T1-5 (persisting L2 cleanup), T2-1 (fail-closed CUDAGraph.pdl_audit), and T2-4 (sleek lint rules)."""
from __future__ import annotations

import threading
import types
from pathlib import Path

import numpy as np
import pytest

import sleek
import sleek.cuda as scuda
from sleek import _capture, _native
from sleek._aot import CuteAotLauncher, ScalarAotLauncher
from sleek._errors import CaptureError
from sleek._hosted_launch import Kernel as HostedKernel, Launch
from sleek.graph.parameterized import ParameterizedGraph
from sleek.lint import LintConfig, check_source, get_rule, run_lint
from sleek.ptx import NativeKernel

_PTX_PDL_ADD = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry w3_pdl_add(
    .param .u64 p_buf,
    .param .f32 p_val,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<3>;
    .reg .f32 %f<3>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mad.lo.u32 %r0, %r1, %r2, %r0;
    ld.param.u32 %r3, [p_n];
    ld.param.u64 %rd0, [p_buf];
    ld.param.f32 %f1, [p_val];
    griddepcontrol.wait;
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra DONE;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f0, [%rd2];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd2], %f2;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}
"""

_PTX_NON_PDL_ADD = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry w3_non_pdl_add(
    .param .u64 p_buf,
    .param .f32 p_val,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<3>;
    .reg .f32 %f<3>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mad.lo.u32 %r0, %r1, %r2, %r0;
    ld.param.u32 %r3, [p_n];
    ld.param.u64 %rd0, [p_buf];
    ld.param.f32 %f1, [p_val];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra DONE;
    mul.wide.u32 %rd1, %r0, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f0, [%rd2];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd2], %f2;
DONE:
    ret;
}
"""


# ---------------------------------------------------------------------------
# 1. T1-5: sleek.cuda persisting L2 cleanup (CPU unit tests)
# ---------------------------------------------------------------------------


def test_reset_persisting_l2_cache_size_surface_and_guards(monkeypatch: pytest.MonkeyPatch):
    assert "reset_persisting_l2_cache_size" in scuda.__all__
    assert hasattr(scuda, "reset_persisting_l2_cache_size")

    # Guard: raises CaptureError during CUDA Graph capture
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="reset_persisting_l2_cache_size"):
        scuda.reset_persisting_l2_cache_size()
    monkeypatch.setattr(_capture, "depth", 0)

    calls: list[tuple] = []
    monkeypatch.setattr(scuda, "synchronize", lambda device=None: calls.append(("sync",)))
    monkeypatch.setattr(scuda, "set_persisting_l2_cache_size", lambda nb: calls.append(("set_limit", nb)) or 0)

    # Safe no-op returning 0 when CUDA is not initialized
    monkeypatch.setattr(scuda, "is_initialized", lambda: False)
    assert scuda.reset_persisting_l2_cache_size() == 0
    assert calls == []

    # Safe no-op returning 0 when persisting_l2_cache_max_size == 0
    monkeypatch.setattr(scuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        scuda,
        "get_device_properties",
        lambda device=None: types.SimpleNamespace(persisting_l2_cache_max_size=0),
    )
    assert scuda.reset_persisting_l2_cache_size() == 0
    assert calls == []

    # Active device: sync=True synchronizes, sets limit to 0, returns previous limit
    cur_limit = [16 << 20]
    monkeypatch.setattr(
        scuda,
        "get_device_properties",
        lambda device=None: types.SimpleNamespace(persisting_l2_cache_max_size=48 << 20),
    )
    monkeypatch.setattr(scuda, "get_persisting_l2_cache_size", lambda: cur_limit[0])

    def _fake_set(nb: int) -> int:
        calls.append(("set_limit", nb))
        cur_limit[0] = nb
        return nb

    monkeypatch.setattr(scuda, "set_persisting_l2_cache_size", _fake_set)
    prev = scuda.reset_persisting_l2_cache_size(sync=True)
    assert prev == (16 << 20)
    assert cur_limit[0] == 0
    assert calls == [("sync",), ("set_limit", 0)]

    # sync=False skips synchronize()
    calls.clear()
    cur_limit[0] = 8 << 20
    prev2 = scuda.reset_persisting_l2_cache_size(sync=False)
    assert prev2 == (8 << 20)
    assert cur_limit[0] == 0
    assert calls == [("set_limit", 0)]


def test_l2_persist_window_restore_limit_behavior(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []
    cur_limit = [4 << 20]
    fake_prop = types.SimpleNamespace(
        persisting_l2_cache_max_size=48 << 20,
        access_policy_max_window_size=64 << 20,
    )
    monkeypatch.setattr(scuda, "get_device_properties", lambda device=None: fake_prop)
    monkeypatch.setattr(scuda, "get_persisting_l2_cache_size", lambda: cur_limit[0])

    def _fake_set_limit(nb: int) -> int:
        calls.append(("set_limit", nb))
        cur_limit[0] = nb
        return nb

    monkeypatch.setattr(scuda, "set_persisting_l2_cache_size", _fake_set_limit)
    monkeypatch.setattr(
        _native,
        "set_l2_persist_window",
        lambda ptr, nb, ratio, stream, miss: calls.append(("set_win", ptr, nb)),
    )
    monkeypatch.setattr(
        _native,
        "reset_l2_persist_window",
        lambda stream: calls.append(("reset_win",)),
    )

    # 1. restore_limit=True restores previous limit in finally after resetting stream window
    with scuda.l2_persist_window(0x1000, 16 << 20, auto_limit=True, restore_limit=True):
        assert cur_limit[0] == (16 << 20)
    assert cur_limit[0] == (4 << 20)
    assert calls == [
        ("set_limit", 16 << 20),
        ("set_win", 0x1000, 16 << 20),
        ("reset_win",),
        ("set_limit", 4 << 20),
    ]

    # 2. restore_limit=True still restores when body raises
    calls.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with scuda.l2_persist_window(0x2000, 16 << 20, auto_limit=True, restore_limit=True):
            raise RuntimeError("boom")
    assert cur_limit[0] == (4 << 20)
    assert calls[-2:] == [("reset_win",), ("set_limit", 4 << 20)]

    # 3. auto_limit=False -> prev_limit stays None, never restores
    calls.clear()
    with scuda.l2_persist_window(0x3000, 16 << 20, auto_limit=False, restore_limit=True):
        pass
    assert calls == [("set_win", 0x3000, 16 << 20), ("reset_win",)]

    # 4. cur_limit already >= want_limit -> prev_limit stays None, never touches context limit
    calls.clear()
    cur_limit[0] = 32 << 20
    with scuda.l2_persist_window(0x4000, 16 << 20, auto_limit=True, restore_limit=True):
        pass
    assert calls == [("set_win", 0x4000, 16 << 20), ("reset_win",)]

    # 5. If capture becomes active before exit, finally does NOT call cuCtxSetLimit mid-capture
    calls.clear()
    cur_limit[0] = 0
    with scuda.l2_persist_window(0x5000, 16 << 20, auto_limit=True, restore_limit=True):
        monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "depth", 0)
    assert calls == [
        ("set_limit", 16 << 20),
        ("set_win", 0x5000, 16 << 20),
        ("reset_win",),
    ]


# ---------------------------------------------------------------------------
# 2. T2-1: Capture audit stack, launcher hooks, and CUDAGraph.pdl_audit (CPU)
# ---------------------------------------------------------------------------


def test_capture_audit_stack_nesting_and_thread_isolation():
    # Outside audit scope: no-op
    _capture.record_kernel_launch("outside_k", pdl_safe=False, reason="ignored")

    _capture.begin_capture_audit()
    try:
        _capture.record_kernel_launch("outer_1", pdl_safe=True)

        # Nested capture scope on same thread
        _capture.begin_capture_audit()
        try:
            _capture.record_kernel_launch("inner_1", pdl_safe=False, reason="pdl=False")
            inner_log = _capture.end_capture_audit()
        except Exception:
            _capture.end_capture_audit()
            raise
        assert inner_log == (("inner_1", False, "pdl=False"),)

        # Concurrent thread without an active audit scope must not pollute outer log
        t = threading.Thread(target=lambda: _capture.record_kernel_launch("other_thread", pdl_safe=False, reason="bad"))
        t.start()
        t.join()

        _capture.record_kernel_launch("outer_2", pdl_safe=True)
        outer_log = _capture.end_capture_audit()
    except Exception:
        _capture.end_capture_audit()
        raise
    assert outer_log == (("outer_1", True, ""), ("outer_2", True, ""))
    assert _capture.end_capture_audit() == ()


def test_cudagraph_pdl_audit_and_upgrade_verify_modes(monkeypatch: pytest.MonkeyPatch):
    class _FakeNativeGraph:
        def __init__(self, kernel_count: int, upgrade_ret: int = 2):
            self.kernel_count = kernel_count
            self.upgrade_ret = upgrade_ret
            self.upgrade_calls = 0

        def node_summary(self):
            return {"kernel": self.kernel_count, "memcpy": 1}

        def upgrade_pdl_edges(self):
            self.upgrade_calls += 1
            return self.upgrade_ret

    def _make_graph(launches, kernel_count: int, upgrade_ret: int = 2):
        g = scuda.CUDAGraph.__new__(scuda.CUDAGraph)
        g._g = _FakeNativeGraph(kernel_count, upgrade_ret)
        g._stream = None
        g._regions = []
        g._capture_gen = 0
        g._pdl_launches = launches
        return g

    # 1. Missing capture audit log -> fail closed
    g_untracked = _make_graph(None, kernel_count=2)
    ok, reasons = g_untracked.pdl_audit()
    assert not ok and any("no capture audit log" in r for r in reasons)
    assert g_untracked.upgrade_pdl_edges(verify="auto") == 0
    assert g_untracked._g.upgrade_calls == 0
    with pytest.raises(RuntimeError, match="no capture audit log"):
        g_untracked.upgrade_pdl_edges(verify="strict")
    assert g_untracked._g.upgrade_calls == 0
    # Legacy verify="none" preserves backward compat
    assert g_untracked.upgrade_pdl_edges() == 2  # sleek: ignore[SLK-PY-015] -- intentional legacy verify='none' test
    assert g_untracked._g.upgrade_calls == 1

    # 2. Pure PDL graph with matching kernel count -> passes all modes
    g_ok = _make_graph((("k1", True, ""), ("k2", True, "")), kernel_count=2, upgrade_ret=1)
    assert g_ok.pdl_audit() == (True, [])
    assert g_ok.upgrade_pdl_edges(verify="auto") == 1
    assert g_ok.upgrade_pdl_edges(verify="strict") == 1
    assert g_ok._g.upgrade_calls == 2

    # 3. Mixed graph (one non-PDL launch) -> fails closed, names offending kernel
    g_mix = _make_graph(
        (("k_good", True, ""), ("splitk_bf16_m16", False, "pdl_lint=inactive")),
        kernel_count=2,
    )
    ok_m, reasons_m = g_mix.pdl_audit()
    assert not ok_m and reasons_m == ["splitk_bf16_m16: pdl_lint=inactive"]
    assert g_mix.upgrade_pdl_edges(verify="auto") == 0
    assert g_mix._g.upgrade_calls == 0
    with pytest.raises(RuntimeError, match="splitk_bf16_m16: pdl_lint=inactive"):
        g_mix.upgrade_pdl_edges(verify="strict")
    assert g_mix._g.upgrade_calls == 0

    # 4. Untracked kernel count mismatch (e.g., external PyTorch/Triton/cuBLAS launch) -> fails closed
    g_mismatch = _make_graph((("k_good", True, ""),), kernel_count=3)
    ok_mm, reasons_mm = g_mismatch.pdl_audit()
    assert not ok_mm and any("3 kernel node(s)" in r and "1 tracked launch(es)" in r for r in reasons_mm)
    assert g_mismatch.upgrade_pdl_edges(verify="auto") == 0
    with pytest.raises(RuntimeError, match="kernel node count mismatch"):
        g_mismatch.upgrade_pdl_edges(verify="strict")

    # 5. Invalid verify mode -> ValueError
    with pytest.raises(ValueError, match="verify must be"):
        g_ok.upgrade_pdl_edges(verify="invalid")  # type: ignore[arg-type]  # sleek: ignore[SLK-PY-015] -- invalid mode test


def test_eval_pdl_lint_dict_strict_fail_closed():
    # Valid: explicit entry-wait proof via pdl_wait_count >= 1 or pdl_entry_wait_ok=True
    assert _capture.eval_pdl_lint_dict({"pdl_lint": "pass", "pdl_wait_count": 1}) == (True, "")
    assert _capture.eval_pdl_lint_dict(
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "drain_violations": []}
    ) == (True, "")

    # Fail-closed: bare pass without entry-wait proof, zero waits, or bool True masquerading as int
    for bad_lint in (
        None,
        {},
        {"pdl_lint": "pass"},
        {"pdl_lint": "pass", "pdl_wait_count": 0},
        {"pdl_lint": "pass", "pdl_wait_count": True},
        {"pdl_lint": "inactive", "pdl_wait_count": 1},
        {"pdl_lint": "fail", "pdl_wait_count": 1},
        {"pdl_lint": "pass", "pdl_wait_count": 1, "entry_wait_ok": False},
        {"pdl_lint": "pass", "pdl_wait_count": 1, "pdl_entry_wait_ok": False},
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "pdl_drain_ok": False},
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "violations": ["v"]},
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "pdl_violations": ["v"]},
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "inactive_entries": ["k"]},
        # drain_violations MUST be checked BEFORE pdl_drain_ok=True
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "drain_violations": ["early"], "pdl_drain_ok": True},
        # contradictory pdl_wait_count=0 / bool rejected even when pdl_entry_wait_ok=True
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "pdl_wait_count": 0},
        {"pdl_lint": "pass", "pdl_entry_wait_ok": True, "pdl_wait_count": True},
    ):
        ok, reason = _capture.eval_pdl_lint_dict(bad_lint)
        assert not ok and reason, f"expected fail-closed for {bad_lint!r}"


def test_capture_audit_cross_stream_and_nested_routing_cpu(monkeypatch: pytest.MonkeyPatch):
    # Simulate stream 0x100 capturing under capture_id=77, stream 0x200 event-forked under capture_id=77,
    # stream 0x400 capturing under inner capture_id=88, and streams 0 / 0x300 executing eagerly (None).
    stream_to_cid = {0x100: 77, 0x200: 77, 0x400: 88, 0x300: None, 0: None}
    seen_handles: list[int | None] = []

    def _fake_scid(h=None):
        seen_handles.append(h)
        return stream_to_cid.get(h)

    monkeypatch.setattr(_native, "stream_capture_id", _fake_scid)

    _capture.begin_capture_audit(capture_id=77)
    try:
        _capture.record_kernel_launch("cap_main", pdl_safe=True, stream_handle=0x100)
        _capture.record_kernel_launch("eager_non_pdl", pdl_safe=False, reason="pdl=False", stream_handle=0x300)
        _capture.begin_capture_audit(capture_id=88)
        try:
            _capture.record_kernel_launch("inner_cap", pdl_safe=True, stream_handle=0x400)
            # Launch targeting outer capture's forked stream routes cleanly to outer frame, not inner!
            _capture.record_kernel_launch("outer_forked", pdl_safe=True, stream_handle=0x200)
            # Launch on legacy stream 0 is ignored by both frames
            _capture.record_kernel_launch("legacy_zero", pdl_safe=False, reason="zero", stream_handle=0)
            inner_log = _capture.end_capture_audit()
        except Exception:
            _capture.end_capture_audit()
            raise
        outer_log = _capture.end_capture_audit()
    except Exception:
        _capture.end_capture_audit()
        raise
    assert inner_log == (("inner_cap", True, ""),)
    assert outer_log == (("cap_main", True, ""), ("outer_forked", True, ""))

    # ScalarAotLauncher.launch(None, ...) executes on legacy stream 0 -> MUST pass stream_handle=0 (NOT None!)
    import ctypes

    class _FakeCobj:
        params = ["int32_t n", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    cobj = _FakeCobj()
    cobj._aot_artifact = types.SimpleNamespace(  # type: ignore[attr-defined]
        lint={"pdl_lint": "pass", "pdl_wait_count": 1}
    )
    launcher = ScalarAotLauncher(cobj, (ctypes.c_int32,), name="scalar_null_stream")
    monkeypatch.setattr(_capture, "keep", lambda *objs: None)
    monkeypatch.setattr(_capture, "depth", 1)
    seen_handles.clear()
    _capture.begin_capture_audit(capture_id=77)
    try:
        launcher.launch(None, 42, keep_tensors=())
        null_log = _capture.end_capture_audit()
    finally:
        monkeypatch.setattr(_capture, "depth", 0)
    assert null_log == ()
    assert seen_handles == [0]


def test_load_aot_cobject_fast_path_backfills_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sleek import _aot, _hosted_launch

    so_p = tmp_path / "demo.so"
    hdr_p = tmp_path / "demo.h"
    so_p.write_bytes(b"fake-so")
    hdr_p.write_text("/* fake hdr */", encoding="utf-8")

    class _StubCObject:
        def __init__(self, so, htxt):
            self.so = so
            self.htxt = htxt

    monkeypatch.setattr(_hosted_launch, "_CObject", _StubCObject)
    # 1. Cold load via raw Path populates cache without _aot_artifact
    obj1 = _aot.load_aot_cobject(so_p, header_path=hdr_p)
    assert getattr(obj1, "_aot_artifact", None) is None

    # 2. Fast-path cache hit via AotArtifact backfills _aot_artifact on the cached _CObject
    art = _aot.AotArtifact(
        name="demo",
        target="sm_120a",
        card="sm_120a",
        program_hash="p",
        plan_hash="pl",
        toolchain_sig="tc",
        cache_key="ck",
        so_path=so_p,
        header_path=hdr_p,
        manifest_path=tmp_path / "demo.manifest.json",
        ptx_norm="",
        ptx_bag="",
        lint={"pdl_lint": "pass", "pdl_wait_count": 1},
        max_glibc="GLIBC_2.39",
        compile_s=0.0,
        cached=True,
    )
    obj2 = _aot.load_aot_cobject(art)
    assert obj2 is obj1
    assert getattr(obj2, "_aot_artifact", None) is art
    # Clean up test entry from global cache
    st = so_p.stat()
    _aot._COBJECT_CACHE.pop((str(so_p.resolve()), st.st_mtime_ns, st.st_size), None)


def test_launcher_pdl_recording_hooks_cpu(monkeypatch: pytest.MonkeyPatch):
    import ctypes

    class _FakeCobj:
        params = ["int32_t n", "cudaStream_t stream"]
        structs: dict = {}

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    monkeypatch.setattr(_capture, "keep", lambda *objs: None)
    monkeypatch.setattr(_capture, "depth", 1)

    # 1. CuteAotLauncher: strict fail-closed artifact.lint check (never trusts bare pdl=True without lint)
    art_pass = types.SimpleNamespace(
        name="cute_pdl_pass",
        target="sm_120a",
        lint={"pdl_lint": "pass", "pdl_wait_count": 1, "pdl_launch_count": 1},
    )
    art_bare_pass = types.SimpleNamespace(name="cute_bare_pass", target="sm_120a", lint={"pdl_lint": "pass"})
    art_inact = types.SimpleNamespace(name="cute_pdl_inact", target="sm_120a", lint={"pdl_lint": "inactive"})
    art_none = types.SimpleNamespace(name="cute_no_lint", target="sm_120a", lint=None)

    r_pass_flag_false = CuteAotLauncher(art_pass, _FakeCobj(), pdl=False)
    r_bare_pass = CuteAotLauncher(art_bare_pass, _FakeCobj(), pdl=True)
    r_inact_flag_true = CuteAotLauncher(art_inact, _FakeCobj(), pdl=True)
    r_none_true = CuteAotLauncher(art_none, _FakeCobj(), pdl=True)
    r_none_false = CuteAotLauncher(art_none, _FakeCobj(), pdl=False)

    # 2. ScalarAotLauncher: reads _aot_artifact attached by load_aot_cobject
    cobj_pass = _FakeCobj()
    cobj_pass._aot_artifact = art_pass  # type: ignore[attr-defined]
    cobj_inact = _FakeCobj()
    cobj_inact._aot_artifact = art_inact  # type: ignore[attr-defined]
    s_pass = ScalarAotLauncher(cobj_pass, (ctypes.c_int32,), name="scalar_pass")
    s_inact = ScalarAotLauncher(cobj_inact, (ctypes.c_int32,), name="scalar_inact")
    s_unver = ScalarAotLauncher(_FakeCobj(), (ctypes.c_int32,), name="scalar_unver")

    # 3. Launch (hosted.Kernel vs CompiledKernel) through real Launch.__init__
    class _EmptyCobj:
        params: list[str] = []
        structs: dict = {}

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    def _make_real_launch(kernel_obj):
        monkeypatch.setattr(_native, "CEntry", None, raising=False)
        ln = Launch(kernel_obj, [], [])
        return ln

    hk = HostedKernel.__new__(HostedKernel)
    hk.name = "hosted_gemm"
    hk._obj = _EmptyCobj()
    ck_ok = types.SimpleNamespace(name="compiled_pdl", artifact=art_pass, _obj=_EmptyCobj())
    ck_no = types.SimpleNamespace(name="compiled_nopdl", artifact=art_inact, _obj=_EmptyCobj())
    ck_unv = types.SimpleNamespace(name="compiled_unver", artifact=art_none, manifest={}, _obj=_EmptyCobj())

    # 4. NativeKernel: PTX string PDL verification + raw cubin fail-closed
    class _FakeNk:
        def launch(self, *a, **kw):
            pass

    def _make_fake_nk(image, name):
        nk = NativeKernel.__new__(NativeKernel)
        nk._nk = _FakeNk()
        nk.name = name
        nk._ptx = image if isinstance(image, str) else None
        nk._pdl_ptx_cache = None
        return nk

    nk_pdl = _make_fake_nk(_PTX_PDL_ADD, "nk_pdl")
    nk_plain = _make_fake_nk(_PTX_NON_PDL_ADD, "nk_plain")
    nk_cubin = _make_fake_nk(b"\x7fELF", "nk_cubin")

    _capture.begin_capture_audit()
    try:
        r_pass_flag_false.launch(0, 1)
        r_bare_pass.launch(0, 1)
        r_inact_flag_true.launch(0, 1)
        r_none_true.launch(0, 1)
        r_none_false.launch(0, 1)
        s_pass.launch(0, 1)
        s_inact.launch(0, 1)
        s_unver.launch(0, 1)
        _make_real_launch(hk).launch(stream=0)
        _make_real_launch(ck_ok).launch(stream=0)
        _make_real_launch(ck_no).launch(stream=0)
        _make_real_launch(ck_unv).launch(stream=0)
        nk_pdl.launch((1, 1, 1), (32, 1, 1), [1], stream=0, pdl=True)
        nk_pdl.launch((1, 1, 1), (32, 1, 1), [1], stream=0, pdl=False)
        nk_plain.launch((1, 1, 1), (32, 1, 1), [1], stream=0, pdl=True)
        nk_cubin.launch((1, 1, 1), (32, 1, 1), [1], stream=0, pdl=True)
        log = _capture.end_capture_audit()
    finally:
        monkeypatch.setattr(_capture, "depth", 0)

    assert log == (
        ("cute_pdl_pass", True, ""),
        ("cute_bare_pass", False, "lint missing entry-wait proof (pdl_entry_wait_ok=True or pdl_wait_count>=1)"),
        ("cute_pdl_inact", False, "pdl_lint=inactive"),
        ("cute_no_lint", False, "no pdl_lint metadata"),
        ("cute_no_lint", False, "no pdl_lint metadata"),
        ("scalar_pass", True, ""),
        ("scalar_inact", False, "pdl_lint=inactive"),
        ("scalar_unver", False, "no pdl_lint metadata"),
        ("hosted_gemm", False, "hosted/unverified"),
        ("compiled_pdl", True, ""),
        ("compiled_nopdl", False, "pdl_lint=inactive"),
        ("compiled_unver", False, "compiled/unverified"),
        ("nk_pdl", True, ""),
        ("nk_pdl", True, ""),
        ("nk_plain", False, "pdl_lint=inactive (inactive entries: w3_non_pdl_add)"),
        ("nk_cubin", False, "cubin/unverified (no PTX or pdl_lint metadata)"),
    )


# ---------------------------------------------------------------------------
# 3. T2-4: sleek lint AST rules (SLK-PY-005, 015, 018, 019, 024)
# ---------------------------------------------------------------------------


def _rids(findings: list[dict]) -> set[str]:
    return {f["rule_id"] for f in findings}


def test_lint_slk_py_005_accepts_supports_l2_256b_hint():
    unguarded = 'HINT = ".L2::256B"\n'
    assert "SLK-PY-005" in _rids(check_source(unguarded, filename="a.py", profile="user"))

    with_v8 = 'if supports_v8_256b(tgt):\n    h = ".L2::256B"\n'
    assert "SLK-PY-005" not in _rids(check_source(with_v8, filename="b.py", profile="user"))

    with_l2 = 'if supports_l2_256b_hint(tgt):\n    h = ".L2::256B"\n'
    assert "SLK-PY-005" not in _rids(check_source(with_l2, filename="c.py", profile="user"))


def test_lint_slk_py_015_verified_upgrade_pdl_edges():
    assert "SLK-PY-015" in _rids(check_source("g.upgrade_pdl_edges()\n", filename="a.py", profile="user"))
    assert "SLK-PY-015" in _rids(check_source('g.upgrade_pdl_edges(verify="none")\n', filename="b.py", profile="user"))
    assert "SLK-PY-015" in _rids(check_source("g.upgrade_pdl_edges(verify=mode)\n", filename="c.py", profile="user"))

    assert "SLK-PY-015" not in _rids(check_source('g.upgrade_pdl_edges(verify="auto")\n', filename="d.py", profile="user"))
    assert "SLK-PY-015" not in _rids(check_source('g.upgrade_pdl_edges(verify="strict")\n', filename="e.py", profile="user"))


def test_lint_slk_py_018_persisting_l2_leak(tmp_path: Path):
    assert get_rule("SLK-PY-018").rule_id == "SLK-PY-018"

    # Positive: set_persisting_l2_cache_size(<nonzero>) without cleanup
    bad_set = "def f():\n    set_persisting_l2_cache_size(16 << 20)\n"
    assert "SLK-PY-018" in _rids(check_source(bad_set, filename="bad_set.py", profile="user"))

    # Positive: l2_persist_window(...) without restore_limit=True or reset in module
    bad_win = "def f(ptr):\n    with l2_persist_window(ptr, 1048576):\n        pass\n"
    assert "SLK-PY-018" in _rids(check_source(bad_win, filename="bad_win.py", profile="user"))

    # Also verified via run_lint() trigger pre-filter (no "sleek" string in file!)
    p_bad = tmp_path / "l2_leak.py"
    p_bad.write_text(bad_win, encoding="utf-8")
    rep = run_lint([p_bad], LintConfig(root_dir=tmp_path, profile="user", no_cache=True))
    assert "SLK-PY-018" in _rids(rep["findings"])

    # Negative: restore_limit=True
    ok_restore = "def f(ptr):\n    with l2_persist_window(ptr, 1048576, restore_limit=True):\n        pass\n"
    assert "SLK-PY-018" not in _rids(check_source(ok_restore, filename="ok1.py", profile="user"))

    # Negative: auto_limit=False
    ok_auto_off = "def f(ptr):\n    with l2_persist_window(ptr, 1048576, auto_limit=False):\n        pass\n"
    assert "SLK-PY-018" not in _rids(check_source(ok_auto_off, filename="ok2.py", profile="user"))

    # Negative: module calls reset_persisting_l2_cache_size()
    ok_reset = (
        "def run(ptr):\n"
        "    with l2_persist_window(ptr, 1048576):\n"
        "        pass\n"
        "def close():\n"
        "    reset_persisting_l2_cache_size()\n"
    )
    assert "SLK-PY-018" not in _rids(check_source(ok_reset, filename="ok3.py", profile="user"))

    # Negative: module calls set_persisting_l2_cache_size(0), negative validation test, or hit_ratio <= 0
    ok_zero = (
        "def run():\n"
        "    set_persisting_l2_cache_size(16 << 20)\n"
        "def close():\n"
        "    set_persisting_l2_cache_size(0)\n"
    )
    ok_neg_val = "def test_neg():\n    set_persisting_l2_cache_size(-1)\n"
    ok_zero_hr = "def f(ptr):\n    with l2_persist_window(ptr, 1048576, hit_ratio=0.0):\n        pass\n"
    ok_neg_hr = "def f(ptr):\n    with l2_persist_window(ptr, 1048576, hit_ratio=-0.5):\n        pass\n"
    for idx, src in enumerate((ok_zero, ok_neg_val, ok_zero_hr, ok_neg_hr)):
        assert "SLK-PY-018" not in _rids(check_source(src, filename=f"ok_neg{idx}.py", profile="user"))


def test_lint_slk_py_019_offload_blocks_allocator_in_loop(tmp_path: Path):
    assert get_rule("SLK-PY-019").rule_id == "SLK-PY-019"

    # Positive: for loop, while loop, comprehensions/generators, function call & method call
    bad_for = (
        "def offload(layers, pool, bids, slots, alloc):\n"
        "    for kv in layers:\n"
        "        offload_blocks(kv, pool, bids, slots, allocator=alloc)\n"
    )
    bad_while = (
        "def offload(kv, pool, bids, slots, alloc):\n"
        "    while True:\n"
        "        kv.offload_blocks(pool, bids, slots, allocator=alloc)\n"
        "        break\n"
    )
    bad_comp = (
        "def offload(layers, pool, bids, slots, alloc):\n"
        "    return [offload_blocks(kv, pool, bids, slots, allocator=alloc) for kv in layers]\n"
    )
    bad_gen = (
        "def offload(layers, pool, bids, slots, alloc):\n"
        "    return list(offload_blocks(kv, pool, bids, slots, allocator=alloc) for kv in layers)\n"
    )
    assert "SLK-PY-019" in _rids(check_source(bad_for, filename="f1.py", profile="user"))
    assert "SLK-PY-019" in _rids(check_source(bad_while, filename="f2.py", profile="user"))
    assert "SLK-PY-019" in _rids(check_source(bad_comp, filename="f3.py", profile="user"))
    assert "SLK-PY-019" in _rids(check_source(bad_gen, filename="f4.py", profile="user"))

    # Trigger pre-filter check via run_lint (no "sleek" string in file)
    p_bad = tmp_path / "loop_offload.py"
    p_bad.write_text(bad_for, encoding="utf-8")
    rep = run_lint([p_bad], LintConfig(root_dir=tmp_path, profile="user", no_cache=True))
    assert "SLK-PY-019" in _rids(rep["findings"])

    # Negative: allocator=None, omitted allocator, outside loop, or offload_layer_blocks
    ok_none = "for kv in layers:\n    offload_blocks(kv, pool, bids, slots, allocator=None)\n"
    ok_omit = "for kv in layers:\n    offload_blocks(kv, pool, bids, slots)\n"
    ok_outside = "offload_blocks(kv, pool, bids, slots, allocator=alloc)\n"
    ok_layer = "for batch in batches:\n    offload_layer_blocks(layers, pool, bids, slots, allocator=alloc)\n"
    for idx, src in enumerate((ok_none, ok_omit, ok_outside, ok_layer)):
        assert "SLK-PY-019" not in _rids(check_source(src, filename=f"ok{idx}.py", profile="user"))


def test_lint_slk_py_024_missing_n_splits_in_graph_cache_key(tmp_path: Path):
    assert get_rule("SLK-PY-024").rule_id == "SLK-PY-024"

    # Positive 1: capture_decode_graph caches into *_graph_cache without n_splits
    bad_decode = (
        "class Model:\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, ws.batch_size)\n"
        "        cached = ws._decode_graph_cache.get(key)\n"
        "        if cached is not None:\n"
        "            return cached\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" in _rids(check_source(bad_decode, filename="bad1.py", profile="user"))

    # Positive 2: capture_verify_graph reads ws.n_splits but omits it from cache key
    bad_verify = (
        "class Model:\n"
        "    def capture_verify_graph(self, ws):\n"
        "        ns = ws.n_splits\n"
        "        key = (ws.generation,)\n"
        "        ws._verify_graph_cache[key] = run(ns)\n"
    )
    assert "SLK-PY-024" in _rids(check_source(bad_verify, filename="bad2.py", profile="user"))

    # Positive 3: class defines dispatch_key() with n_splits, but capture_decode_graph forgets to call it!
    bad_unused_dk = (
        "class Model:\n"
        "    def dispatch_key(self):\n"
        "        return (self.paged_kv, int(self.n_splits))\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, ws.batch_size)\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" in _rids(check_source(bad_unused_dk, filename="bad3.py", profile="user"))

    # Positive 4: same-file dispatch_key() lacks n_splits -> flagged even when called
    bad_same_file_dk = (
        "class WS:\n"
        "    n_splits: int = 8\n"
        "    def dispatch_key(self):\n"
        "        return (self.paged_kv,)\n"
        "class Model:\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, ws.dispatch_key())\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" in _rids(check_source(bad_same_file_dk, filename="bad4.py", profile="user"))

    # Positive 5: multiple *_graph_cache accesses where one omits n_splits -> all() catches the uncovered one
    bad_multi_cache = (
        "class Model:\n"
        "    def capture_decode_graph(self, ws):\n"
        "        k_ok = (ws.generation, int(ws.n_splits))\n"
        "        k_bad = (ws.generation,)\n"
        "        ws._decode_graph_cache[k_ok] = g\n"
        "        ws._aux_graph_cache[k_bad] = g\n"
    )
    assert "SLK-PY-024" in _rids(check_source(bad_multi_cache, filename="bad5.py", profile="user"))

    # Trigger pre-filter check via run_lint (no "sleek" string in file)
    p_bad = tmp_path / "stale_ns.py"
    p_bad.write_text(bad_decode, encoding="utf-8")
    rep = run_lint([p_bad], LintConfig(root_dir=tmp_path, profile="user", no_cache=True))
    assert "SLK-PY-024" in _rids(rep["findings"])

    # Negative 1: n_splits explicitly in cache key
    ok_key = (
        "class Model:\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, int(ws.n_splits))\n"
        "        ws._graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" not in _rids(check_source(ok_key, filename="ok1.py", profile="user"))

    # Negative 2: dispatch_key() on same class includes n_splits
    ok_dk = (
        "class Model:\n"
        "    def dispatch_key(self):\n"
        "        return (self.paged_kv, int(self.n_splits))\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, self.dispatch_key())\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" not in _rids(check_source(ok_dk, filename="ok2.py", profile="user"))

    # Negative 3: workspace dispatch_key() called from helper key builder
    ok_ws_dk = (
        "class WS:\n"
        "    def dispatch_key(self):\n"
        "        return (self.paged_kv, int(self.n_splits))\n"
        "class Model:\n"
        "    def _decode_graph_key(self, ws):\n"
        "        return (ws.generation, ws.dispatch_key())\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = self._decode_graph_key(ws)\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" not in _rids(check_source(ok_ws_dk, filename="ok3.py", profile="user"))

    # Negative 4: cross-file imported ws.dispatch_key() (no def dispatch_key in this module) -> no false positive
    ok_cross_file_dk = (
        "class Model:\n"
        "    def capture_decode_graph(self, ws):\n"
        "        key = (ws.generation, ws.dispatch_key())\n"
        "        ws._decode_graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" not in _rids(check_source(ok_cross_file_dk, filename="ok_ext.py", profile="user"))

    # Negative 5: prefill graph (does not read n_splits) and encoder graph (no n_splits in file)
    ok_prefill = (
        "class WS:\n"
        "    n_splits: int = 8\n"
        "class Model:\n"
        "    def capture_prefill_graph(self, ws, t):\n"
        "        key = (ws.generation, t)\n"
        "        ws._prefill_graph_cache[key] = g\n"
    )
    ok_encoder = (
        "class Encoder:\n"
        "    def capture_bucket_graph(self, ws, t):\n"
        "        key = (ws.generation, t)\n"
        "        ws._graph_cache[key] = g\n"
    )
    assert "SLK-PY-024" not in _rids(check_source(ok_prefill, filename="ok4.py", profile="user"))
    assert "SLK-PY-024" not in _rids(check_source(ok_encoder, filename="ok5.py", profile="user"))


# ---------------------------------------------------------------------------
# 4. Live GPU Tests (RTX 5070 Ti): PDL Audit, ParameterizedGraph, L2 Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not scuda.is_available(), reason="CUDA required")
def test_gpu_pdl_audit_pure_vs_mixed_and_parameterized_graph():
    if not scuda.graph_capabilities().get("pdl_edges", False):
        pytest.skip("CUDA driver does not support PDL graph edges")

    k_pdl = NativeKernel(_PTX_PDL_ADD, "w3_pdl_add")
    k_non_pdl = NativeKernel(_PTX_NON_PDL_ADD, "w3_non_pdl_add")
    buf = sleek.zeros((256,), dtype=sleek.float32, device="cuda")

    # 1. Pure PDL graph (captured with standard edges via pdl=False, kernel PTX passes pdl_lint)
    #    -> pdl_audit() == (True, []), upgrade_pdl_edges(verify="auto") upgrades > 0 edges!
    g_pure = scuda.CUDAGraph()
    with scuda.graph(g_pure):
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 2.0, 256], pdl=False)
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 3.0, 256], pdl=False)
    assert g_pure.pdl_audit() == (True, [])
    assert not any(e["pdl"] for e in g_pure.edges())
    upgraded = g_pure.upgrade_pdl_edges(verify="auto")
    assert upgraded == 1
    assert any(e["pdl"] for e in g_pure.edges())
    g_pure.replay()
    scuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 5.0, dtype=np.float32))

    # 1b. sleek.graph.capture(...) attaches audit log and upgrade_pdl_edges(verify="strict") succeeds
    import sleek.graph as sgraph

    buf.fill_(0.0)
    g_cap = sgraph.capture(
        lambda: (
            k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 1.25, 256], pdl=False),
            k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 2.75, 256], pdl=False),
        ),
        warmup=1,
    )
    assert g_cap.pdl_audit() == (True, [])
    assert g_cap.upgrade_pdl_edges(verify="strict") == 1
    assert any(e["pdl"] for e in g_cap.edges())
    buf.fill_(0.0)
    g_cap.replay()
    scuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 4.0, dtype=np.float32))

    # 2. Mixed PDL + non-PDL graph -> pdl_audit() fails closed, verify="auto" -> 0, verify="strict" -> RuntimeError
    buf.fill_(0.0)
    g_mixed = scuda.CUDAGraph()
    with scuda.graph(g_mixed):
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 2.0, 256], pdl=True)
        k_non_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 3.0, 256], pdl=False)
    ok_mix, reasons_mix = g_mixed.pdl_audit()
    assert not ok_mix
    assert any("w3_non_pdl_add" in r for r in reasons_mix)
    assert g_mixed.upgrade_pdl_edges(verify="auto") == 0
    assert not any(e["pdl"] for e in g_mixed.edges())
    with pytest.raises(RuntimeError, match="w3_non_pdl_add"):
        g_mixed.upgrade_pdl_edges(verify="strict")
    g_mixed.replay()
    scuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 5.0, dtype=np.float32))

    # 2b. Untracked direct driver kernel launch -> pdl_audit() catches count mismatch!
    g_untracked = scuda.CUDAGraph()
    with scuda.graph(g_untracked):
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 1.0, 256], pdl=True)
        # Bypass Python launcher directly via _native to simulate an untracked external kernel
        k_pdl._nk.launch(
            (1, 1, 1),
            (256, 1, 1),
            [("u64", int(buf.data_ptr())), ("f32", 1.0), ("i32", 256)],
            0,
            None,
            True,
            None,
        )
    ok_ut, reasons_ut = g_untracked.pdl_audit()
    assert not ok_ut
    assert any("2 kernel node(s)" in r and "1 tracked launch(es)" in r for r in reasons_ut)
    assert g_untracked.upgrade_pdl_edges(verify="auto") == 0
    with pytest.raises(RuntimeError, match="kernel node count mismatch"):
        g_untracked.upgrade_pdl_edges(verify="strict")

    # 2c. Cross-stream eager launch during thread_local capture MUST NOT pollute pdl_audit()
    #     or hide an untracked kernel launch on the capturing stream!
    cap_s = scuda.Stream()
    eager_s = scuda.Stream()
    buf_eager = sleek.zeros((256,), dtype=sleek.float32, device="cuda")
    buf.fill_(0.0)
    g_cross = scuda.CUDAGraph()
    with scuda.graph(g_cross, stream=cap_s, capture_error_mode="thread_local"):
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 2.0, 256], stream=cap_s, pdl=False)
        # Non-PDL eager launch on a separate non-capturing stream: must NOT taint g_cross!
        k_non_pdl.launch((1, 1, 1), (256, 1, 1), [buf_eager, 7.0, 256], stream=eager_s, pdl=False)
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 3.0, 256], stream=cap_s, pdl=False)
    assert g_cross.pdl_audit() == (True, [])
    assert g_cross.upgrade_pdl_edges(verify="auto") == 1
    assert any(e["pdl"] for e in g_cross.edges())
    g_cross.replay(stream=cap_s)
    scuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 5.0, dtype=np.float32))
    np.testing.assert_array_equal(buf_eager.cpu().numpy(), np.full(256, 7.0, dtype=np.float32))

    # 2d. Eager PDL launch on non-capturing stream CANNOT pad count to spoof an untracked kernel!
    g_spoof = scuda.CUDAGraph()
    with scuda.graph(g_spoof, stream=cap_s, capture_error_mode="thread_local"):
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 1.0, 256], stream=cap_s, pdl=False)
        k_pdl._nk.launch(
            (1, 1, 1),
            (256, 1, 1),
            [("u64", int(buf.data_ptr())), ("f32", 1.0), ("i32", 256)],
            0,
            cap_s._s,
            False,
            None,
        )
        # Eager launch on eager_s must be ignored so tracked count stays 1 != 2 kernel nodes
        k_pdl.launch((1, 1, 1), (256, 1, 1), [buf_eager, 1.0, 256], stream=eager_s, pdl=False)
    ok_sp, reasons_sp = g_spoof.pdl_audit()
    assert not ok_sp
    assert any("2 kernel node(s)" in r and "1 tracked launch(es)" in r for r in reasons_sp)
    assert g_spoof.upgrade_pdl_edges(verify="auto") == 0
    with pytest.raises(RuntimeError, match="kernel node count mismatch"):
        g_spoof.upgrade_pdl_edges(verify="strict")

    # 3. ParameterizedGraph(upgrade_pdl="auto") upgrades pure PDL chain and fails closed on mixed chain
    def _pure_kernel_only(ctx, x):
        n = x.shape[0]
        h = ctx.alloc((n,), sleek.float32, name="h")
        g_dim = ((n + 255) // 256, 1, 1)
        ctx.launch(k_pdl, grid=g_dim, block=(256, 1, 1), args=[x, 1.5, n], pdl=True)
        ctx.launch(k_pdl, grid=g_dim, block=(256, 1, 1), args=[x, 2.5, n], pdl=True)
        ctx.launch(k_pdl, grid=g_dim, block=(256, 1, 1), args=[h, 0.0, n], pdl=True)
        return h

    def _mixed_kernel_only(ctx, x):
        n = x.shape[0]
        h = ctx.alloc((n,), sleek.float32, name="h")
        g_dim = ((n + 255) // 256, 1, 1)
        ctx.launch(k_pdl, grid=g_dim, block=(256, 1, 1), args=[x, 1.5, n], pdl=True)
        ctx.launch(k_non_pdl, grid=g_dim, block=(256, 1, 1), args=[h, 2.5, n], pdl=False)
        return h

    pg_pure = ParameterizedGraph(_pure_kernel_only, dynamic_dims={0: (0,)}, chunking="none", upgrade_pdl="auto")
    pg_mixed = ParameterizedGraph(_mixed_kernel_only, dynamic_dims={0: (0,)}, chunking="none", upgrade_pdl="auto")

    x_in = sleek.zeros((256,), dtype=sleek.float32, device="cuda")
    pg_pure(x_in)
    scuda.synchronize()
    assert pg_pure.to_dict()["variants"][0]["pdl_auto_upgraded"] is True
    assert pg_pure.to_dict()["variants"][0]["pdl_edges"] >= 1

    x_in2 = sleek.zeros((256,), dtype=sleek.float32, device="cuda")
    pg_mixed(x_in2)
    scuda.synchronize()
    assert pg_mixed.to_dict()["variants"][0]["pdl_auto_upgraded"] is False
    assert pg_mixed.to_dict()["variants"][0]["pdl_edges"] == 0


@pytest.mark.gpu
@pytest.mark.skipif(not scuda.is_available(), reason="CUDA required")
def test_gpu_reset_persisting_l2_cache_size_and_restore_limit():
    buf = sleek.zeros((1 << 20,), dtype=sleek.float32, device="cuda")  # 4 MiB
    prop = scuda.get_device_properties()
    max_persist = int(getattr(prop, "persisting_l2_cache_max_size", 0))
    if max_persist <= 0:
        pytest.skip("GPU reports persisting_l2_cache_max_size == 0")

    # Start clean at 0 B
    scuda.reset_persisting_l2_cache_size()
    assert scuda.get_persisting_l2_cache_size() == 0

    req = min(4 << 20, max_persist)
    # 1. l2_persist_window(..., restore_limit=True) raises then restores back to 0 automatically
    with scuda.l2_persist_window(buf.data_ptr(), req, auto_limit=True, restore_limit=True):
        assert scuda.get_persisting_l2_cache_size() >= req
    assert scuda.get_persisting_l2_cache_size() == 0

    # 2. l2_persist_window(..., restore_limit=False) leaves carve-out raised until reset_persisting_l2_cache_size()
    with scuda.l2_persist_window(buf.data_ptr(), req, auto_limit=True, restore_limit=False):
        assert scuda.get_persisting_l2_cache_size() >= req
    raised = scuda.get_persisting_l2_cache_size()
    assert raised >= req
    prev = scuda.reset_persisting_l2_cache_size()
    assert prev == raised
    assert scuda.get_persisting_l2_cache_size() == 0


def test_custom_aot_runners_record_pdl_launch_cpu(monkeypatch: pytest.MonkeyPatch):
    """All custom CuTe AOT launchers record capture launches and fail-closed on missing/inactive pdl_lint."""
    import ctypes
    from typing import Any

    from sleek.dsl._device.block_mask_gpu import _BlockMaskLauncher
    from sleek.mla import _ScalarAotRunner as _MlaRunner
    from sleek.models._attn_cute import _ScalarAotRunner as _AttnRunner
    from sleek.models._embed_cute import _ScalarAotRunner as _EmbedRunner
    from sleek.models.serve._sampler import _AotCObjectRunner as _SamplerRunner
    from sleek.paged_kv._kernels import _ScalarAotRunner as _PagedKvRunner
    from sleek.ssm._conv1d import _Conv1dAotLauncher
    from sleek.ssm._fwd import _SsdAotLauncher
    from sleek.tma_reduce import _AotRunner as _TmaReduceRunner

    good_lint = {
        "pdl_lint": "pass",
        "pdl_wait_count": 1,
        "pdl_launch_count": 1,
        "pdl_entry_wait_ok": True,
        "pdl_drain_ok": True,
    }
    bad_lint = {"pdl_lint": "inactive"}
    good_art = types.SimpleNamespace(name="good_k", target="sm_120a", lint=good_lint)
    bad_art = types.SimpleNamespace(name="bad_k", target="sm_120a", lint=bad_lint)

    def _make_fake_cobj(art: Any, params: list[str]):
        return types.SimpleNamespace(
            entry=lambda _addr, _n: None,
            params=params,
            structs={},
            _aot_artifact=art,
        )

    assert _capture.pdl_verdict_for_cobject(_make_fake_cobj(good_art, [])) == (True, "")
    ok_bad, why_bad = _capture.pdl_verdict_for_cobject(_make_fake_cobj(bad_art, []))
    assert ok_bad is False and "inactive" in why_bad

    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "keep", lambda *args: None)
    monkeypatch.setattr(_native, "current_stream_handle", lambda: 0)

    log = _capture.begin_capture_audit(capture_id=None)
    try:
        # 1. paged_kv _ScalarAotRunner (good)
        r_pk = _PagedKvRunner(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), "pk_good")
        r_pk.launch_scalar(None, (), 1)

        # 2. ssm _Conv1dAotLauncher (good)
        r_cv = _Conv1dAotLauncher(good_art, _make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]))
        r_cv.launch(0, 1)

        # 3. ssm _SsdAotLauncher (bad -> must record pdl_safe=False)
        r_ssd = _SsdAotLauncher(bad_art, _make_fake_cobj(bad_art, ["uint32_t x", "cudaStream_t s"]))
        r_ssd.launch(0, 1)

        # 4. models._embed_cute, models._attn_cute, mla, tma_reduce, block_mask_gpu
        _EmbedRunner(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), "emb_good").launch(None, (), 1)
        _AttnRunner(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), "attn_good").launch(None, (), 1)
        _MlaRunner(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), "mla_good").launch(None, (), 1)
        _TmaReduceRunner(_make_fake_cobj(bad_art, ["uint32_t x", "cudaStream_t s"]), "tma_bad").launch(None, (), 1)
        _BlockMaskLauncher(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), (ctypes.c_uint32,), name="bm_good").launch(0, 1)
        _SamplerRunner(_make_fake_cobj(good_art, ["uint32_t x", "cudaStream_t s"]), "samp_good").launch((1,), stream=0)
    finally:
        recorded = _capture.end_capture_audit()

    assert len(recorded) == len(log) == 9
    by_name = {nm: (safe, why) for nm, safe, why in recorded}
    assert by_name["pk_good"] == (True, "")
    assert by_name["good_k"] == (True, "")
    assert by_name["bad_k"][0] is False
    assert by_name["emb_good"] == (True, "")
    assert by_name["attn_good"] == (True, "")
    assert by_name["mla_good"] == (True, "")
    assert by_name["tma_bad"][0] is False
    assert by_name["bm_good"] == (True, "")
    assert by_name["samp_good"] == (True, "")


def test_remaining_custom_aot_launchers_pdl_and_stream_filter_cpu(monkeypatch: pytest.MonkeyPatch):
    """Cover the remaining 7 custom AOT launchers, object.__new__ fail-closed defaults, and capture_id filtering."""
    import ctypes
    from typing import Any

    from sleek._attn_fp8 import _TCGEN05_SCALAR_TYPES, _Tcgen05AttnLauncher
    from sleek._compile import CompiledAttention
    from sleek.autograd import _cute_norms_rt, _cute_optim, _cute_w1a_rt, _linear_xent
    from sleek.autograd._kernels import _moe as _moe_k
    from sleek.dsl._device.block_mask_gpu import _BlockMaskLauncher

    good_lint = {
        "pdl_lint": "pass",
        "pdl_wait_count": 1,
        "pdl_launch_count": 1,
        "pdl_entry_wait_ok": True,
        "pdl_drain_ok": True,
    }
    bad_lint = {"pdl_lint": "inactive"}
    good_art = types.SimpleNamespace(name="good_art", target="sm_120a", lint=good_lint)
    bad_art = types.SimpleNamespace(name="bad_art", target="sm_120a", lint=bad_lint)

    def _make_fake_cobj(art: Any, params: list[str], structs: dict[str, Any] | None = None):
        return types.SimpleNamespace(
            entry=lambda _addr, _n: None,
            params=params,
            structs={} if structs is None else structs,
            _aot_artifact=art,
        )

    # Stream 0x1000 belongs to capture_id=501; stream 0x2000 is an eager non-capturing stream (None).
    stream_map = {0x1000: 501, 0x2000: None, 0: None}
    monkeypatch.setattr(_native, "stream_capture_id", lambda h=None: stream_map.get(h))
    monkeypatch.setattr(_native, "current_stream_handle", lambda: 0x1000)
    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "keep", lambda *args: None)

    _capture.begin_capture_audit(capture_id=501)
    try:
        # 1. _Tcgen05AttnLauncher (good on capturing stream + bad on eager stream must be filtered out)
        tc_good = _Tcgen05AttnLauncher(_make_fake_cobj(good_art, []), name="tcgen05_good")
        tc_bad = _Tcgen05AttnLauncher(_make_fake_cobj(bad_art, []), name="tcgen05_eager_ignored")
        zero_scalars = tuple(0.0 if ct is ctypes.c_float else 0 for ct in _TCGEN05_SCALAR_TYPES)
        tc_kw = dict(
            q_ptr=0x100, q_shapes=(1, 1), q_strides=(1, 1),
            k_ptr=0x200, k_shapes=(1, 1), k_strides=(1, 1),
            v_ptr=0x300, v_shapes=(1, 1), v_strides=(1, 1),
            scalars=zero_scalars,
        )
        tc_good.launch(0x1000, **tc_kw)
        tc_bad.launch(0x2000, **tc_kw)

        # 1b. object.__new__ fail-closed default on _Tcgen05AttnLauncher and _BlockMaskLauncher
        tc_bare = object.__new__(_Tcgen05AttnLauncher)
        tc_bare._cobj = None
        tc_bare._entry = lambda _a, _n: None
        tc_bare._n_args = 3 + len(_TCGEN05_SCALAR_TYPES) + 2
        tc_bare._name = "tcgen05_bare"
        tc_bare._tls = threading.local()
        tc_bare.launch(0x1000, **tc_kw)

        bm_bare = object.__new__(_BlockMaskLauncher)
        bm_bare._cobj = None
        bm_bare._entry = lambda _a, _n: None
        bm_bare._arg_types = (ctypes.c_uint32,)
        bm_bare._n_args = 3
        bm_bare._name = "bm_bare"
        bm_bare._tls = threading.local()
        bm_bare.launch(0x1000, 1)

        # 2. CompiledAttention._fast_fwd_call cleanly bails out during capture so Launch.launch() records
        ca = object.__new__(CompiledAttention)
        ca.name = "compiled_attn_fast"
        ca.fwd_kernel = types.SimpleNamespace(
            _ensure_loaded=lambda: _make_fake_cobj(good_art, ["int32_t n", "cudaStream_t stream", "int32_t* ret"])
        )
        ca._fast_schema = None
        ca._fast_tls = threading.local()
        assert ca._fast_fwd_call({"n": 4}, stream=0x1000) is False

        # 3. _cute_norms_rt._CuteAotKernel
        kn = _cute_norms_rt._CuteAotKernel(
            types.SimpleNamespace(name="norms_good", target="sm_120a", lint=good_lint),
            _make_fake_cobj(good_art, ["int32_t n", "cudaStream_t stream"]),
        )
        kn.call(7, stream=0x1000)

        # 4. _cute_w1a_rt._CuteAotKernel (bad lint -> fail-closed)
        kw = _cute_w1a_rt._CuteAotKernel(
            types.SimpleNamespace(name="w1a_bad", target="sm_120a", lint=bad_lint),
            _make_fake_cobj(bad_art, ["int32_t n", "cudaStream_t stream"]),
        )
        kw.call(7, stream=0x1000)

        # 5. _linear_xent._LinearXentAotKernel
        kx = _linear_xent._LinearXentAotKernel(
            types.SimpleNamespace(name="xent_good", target="sm_120a", lint=good_lint),
            _make_fake_cobj(good_art, ["int32_t n", "cudaStream_t stream"]),
        )
        kx.call(7, stream=0x1000)

        # 6. _cute_optim.CuteScalarLaunch (both nc() fast path with stream=None and _entry path with explicit stream)
        nc_calls = [0]

        def _fake_nc():
            nc_calls[0] += 1
            return 0

        optim_art = types.SimpleNamespace(name="optim_good", target="sm_120a", lint=good_lint)
        optim_cobj = _make_fake_cobj(optim_art, ["int32_t n", "cudaStream_t stream"])
        with monkeypatch.context() as mc:
            mc.setattr(_cute_optim, "load_aot_cobject", lambda art: optim_cobj)
            mc.setattr(_native, "CEntry", None, raising=False)
            opt_l = _cute_optim.CuteScalarLaunch(optim_art, [("i32", 3)])
            opt_l._native_call = _fake_nc
            opt_l.launch(stream=None)  # hits nc() path on current_stream_handle=0x1000
            opt_l.launch(stream=0x1000)  # hits _entry path on explicit stream=0x1000
            opt_l.launch(stream=0x2000)  # hits _entry path on eager stream -> filtered out
        assert nc_calls[0] == 1

        # 7. autograd._kernels._moe.launch_moe_update_bias
        moe_art = types.SimpleNamespace(name="moe_bias_good", target="sm_120a", lint=good_lint)
        moe_cobj = _make_fake_cobj(moe_art, [])
        fake_bias = types.SimpleNamespace(
            is_cuda=True,
            ndim=1,
            shape=(8,),
            dtype=sleek.float32,
            device="cuda:0",
            is_contiguous=lambda: True,
            data_ptr=lambda: 0x30000,
            _ro=False,
            _base=types.SimpleNamespace(version=0),
        )
        fake_off = types.SimpleNamespace(
            is_cuda=True,
            ndim=1,
            shape=(9,),
            dtype=sleek.int32,
            device="cuda:0",
            is_contiguous=lambda: True,
            data_ptr=lambda: 0x40000,
            _ro=False,
            _base=types.SimpleNamespace(version=0),
        )
        with monkeypatch.context() as mc:
            mc.setitem(_moe_k._UPDATE_BIAS_COBJ_CACHE, ("sm_120a", True), moe_cobj)
            _moe_k.launch_moe_update_bias(fake_bias, fake_off, num_experts=8, gamma=1e-3, target="sm_120a", stream=0x1000, pdl=True)
            _moe_k.launch_moe_update_bias(fake_bias, fake_off, num_experts=8, gamma=1e-3, target="sm_120a", stream=0x2000, pdl=True)
    finally:
        recorded = _capture.end_capture_audit()

    assert recorded == (
        ("tcgen05_good", True, ""),
        ("tcgen05_bare", False, "no pdl_lint metadata"),
        ("bm_bare", False, "no pdl_lint metadata"),
        ("norms_good", True, ""),
        ("w1a_bad", False, "pdl_lint=inactive"),
        ("xent_good", True, ""),
        ("optim_good", True, ""),
        ("optim_good", True, ""),
        ("moe_update_bias_", True, ""),
    )
