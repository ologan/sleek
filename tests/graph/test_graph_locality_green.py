# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests: CUDA 13.4/13.5 Locality Domains, Green Contexts, Retained-Locality Fork/Join Graphs,
Unified In-Place Node Updates, PTX ISA 9.5 execution, and CompileIQ ACF provenance (100% PyTorch-free).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek._ptx_runtime import compile_ptx_to_cubin, resolve_acf_provenance as _resolve_acf_provenance
from sleek.arena import Arena, Layout
from sleek.dsl import arch as dsl_arch
from sleek.dsl._device import compile as dsl_compile
from sleek.graph import NativeKernel, ParameterizedGraph

# ------------------------------------------------------------------------------ PTX 9.5 test kernels

def _ptx_locality_probe(target: str) -> str:
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry r89_loc_probe(.param .u64 out, .param .u32 n_blocks) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<4>;
    .reg .u32 %r<8>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r4, [n_blocks];
    mov.u32 %r0, %ctaid.x;
    setp.ge.u32 %p0, %r0, %r4;
    @%p0 bra DONE;
    mov.u32 %r1, %smid;
    mov.u32 %r2, %locality_domain_id;
    mov.u32 %r3, %locality_domain_supplemental_sm;
    mul.wide.u32 %rd1, %r0, 16;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2+0], %r1;
    st.global.u32 [%rd2+4], %r2;
    st.global.u32 [%rd2+8], %r3;
    st.global.u32 [%rd2+12], %r0;
DONE:
    ret;
}}
"""


def _ptx_trig_2pi(target: str) -> str:
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry r89_sincos_2pi(.param .u64 x_ptr, .param .u64 sin_ptr, .param .u64 cos_ptr, .param .u32 n) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<8>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r1, [n];
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra DONE;
    ld.param.u64 %rd0, [x_ptr];
    ld.param.u64 %rd1, [sin_ptr];
    ld.param.u64 %rd2, [cos_ptr];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
    sin.approx.2pi.ftz.f32 %f1, %f0;
    cos.approx.2pi.ftz.f32 %f2, %f0;
    st.global.f32 [%rd5], %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}}
"""


def _ptx_atom_b16_b128(target: str) -> str:
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry r89_atom_b16_b128(.param .u64 p16, .param .u64 p128) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .b16 %h<4>;
    .reg .b128 %q<4>;
    ld.param.u64 %rd0, [p16];
    ld.param.u64 %rd1, [p128];
    mov.u32 %r0, %tid.x;
    // All threads contend on a b16 counter via atom.cas.relaxed.gpu.b16
RETRY16:
    ld.relaxed.gpu.b16 %h0, [%rd0];
    cvt.u32.u16 %r1, %h0;
    add.u32 %r1, %r1, 1;
    cvt.u16.u32 %h1, %r1;
    atom.cas.relaxed.gpu.b16 %h2, [%rd0], %h0, %h1;
    setp.ne.b16 %p0, %h2, %h0;
    @%p0 bra RETRY16;
    // Thread 0 executes an atomic 128-bit CAS from {{0, 0}} to {{0x1122334455667788, 0x99AABBCCDDEEFF00}}
    setp.ne.u32 %p1, %r0, 0;
    @%p1 bra DONE;
    mov.b128 %q0, {{0, 0}};
    mov.b128 %q1, {{0x1122334455667788, 0x99AABBCCDDEEFF00}};
    atom.cas.relaxed.gpu.b128 %q2, [%rd1], %q0, %q1;
DONE:
    ret;
}}
"""


def _active_sm_target() -> str:
    maj, min_ = sleek.cuda.get_device_capability()
    if maj == 12:
        return f"sm_12{min_}a"
    if maj == 10 and min_ == 3:
        return "sm_103f"
    return "sm_100f"


# ------------------------------------------------------------------------------ Pure CPU tests

def test_ptx95_capability_matrix_and_explain():
    mat = dsl_arch.capability_matrix()
    for tgt in ("sm_120a", "sm_121a", "sm_100f", "sm_100a", "sm_103f", "sm_103a"):
        row = mat[tgt]
        assert row["has_ptx95_trig_2pi"] is True
        assert row["has_ptx95_locality_sregs"] is True
        assert row["has_atom_b16"] is True
        assert row["has_atom_b128"] is True
        assert row["has_cp_wait_sync_restrict"] is True
    txt = sleek.explain(dsl_arch.TARGETS["sm_100f"])
    assert "trig.2pi" in txt
    assert "loc-sregs" in txt
    assert "atom.b16/b128" in txt


def test_meta_locality_domain_touches_zero_cuda():
    t = sleek.empty((16, 32), dtype=sleek.float32, device="meta", locality_domain=0)
    assert t.shape == (16, 32)
    assert t.locality_domain is None
    assert t.driver_locality_domain == -1
    lay = Layout([("w", [("a", (16, 16))])])
    ar = Arena(lay, {"w": sleek.bfloat16}, device="meta", locality_domain=0)
    assert ar.locality_domain == 0
    ar.validate()


def test_compileiq_acf_provenance_fail_loud_and_distinct_hash(tmp_path: Path, monkeypatch):
    missing = tmp_path / "does_not_exist.acf"
    with pytest.raises(FileNotFoundError, match="CompileIQ ACF"):
        _resolve_acf_provenance(missing)

    acf_a = tmp_path / "a.acf"
    acf_b = tmp_path / "b.acf"
    acf_a.write_text("# acf A\n", encoding="utf-8")
    acf_b.write_text("# acf B\n", encoding="utf-8")
    pa, sa = _resolve_acf_provenance(acf_a)
    pb, sb = _resolve_acf_provenance(acf_b)
    assert pa == str(acf_a) and pb == str(acf_b)
    assert sa != sb

    monkeypatch.setenv("SLEEK_PTXAS_ACF", str(acf_a))
    sig_a = dsl_compile.toolchain_signature()
    opts_a = dsl_compile._dsl_compile_options(nofma=True)
    monkeypatch.setenv("SLEEK_PTXAS_ACF", str(acf_b))
    sig_b = dsl_compile.toolchain_signature()
    assert f"acf={sa[:12]}" in sig_a
    assert f"acf={sb[:12]}" in sig_b
    assert sig_a != sig_b
    assert f"--apply-controls={acf_a}" in opts_a["options"]
    assert "--fmad=false" in opts_a["options"]


def test_audit_locality_pure_unit():
    class _FakeTarget:
        locality_domain = 0

    class _FakeTensor:
        def __init__(self, dom):
            self.locality_domain = dom

    assert sleek.cuda.audit_locality(_FakeTarget(), [_FakeTensor(0), _FakeTensor(None)], strict=True) == []
    issues = sleek.cuda.audit_locality(_FakeTarget(), [_FakeTensor(1)], strict=False)
    assert len(issues) == 1 and "cross-domain" in issues[0]
    with pytest.raises(sleek.LocalityMismatchError):
        sleek.cuda.audit_locality(_FakeTarget(), [_FakeTensor(1)], strict=True)


# ------------------------------------------------------------------------------ Live GPU tests (CUDA 13.5)

def _require_green_ctx():
    if not sleek.cuda.is_available():
        pytest.skip("no CUDA GPU")
    caps = sleek.cuda.graph_capabilities()
    if not caps.get("green_contexts"):
        pytest.skip(f"driver lacks CUDA green contexts: {caps}")


@pytest.mark.gpu
def test_locality_info_discovery_and_split_guardrails():
    _require_green_ctx()
    caps = sleek.cuda.graph_capabilities()
    for k in ("green_contexts", "locality_domains", "localized_mempool", "localized_vmm", "graph_node_enable"):
        assert caps[k] is True

    topo = sleek.cuda.locality_info()
    assert topo.total_sms > 0
    assert topo.locality_domain_count >= 1
    assert len(topo.per_domain_uniform_sms) == topo.locality_domain_count
    assert len(topo.per_domain_max_sms) == topo.locality_domain_count
    assert "LocalityTopology" in topo.explain()

    # Discovery mode with sm_count=0 returns maximum available SMs on domain 0
    disc = sleek.cuda.discover_sm_split([0], locality_domain=0, supplemental_sms=True)
    assert len(disc) == 1 and disc[0] >= topo.uniform_sms_per_domain

    # Uniform & max partition_by_locality one-liners
    gcs_u = sleek.cuda.partition_by_locality(mode="uniform")
    gcs_m = sleek.cuda.partition_by_locality(mode="max")
    assert len(gcs_u) == topo.locality_domain_count
    assert len(gcs_m) == topo.locality_domain_count
    assert gcs_m[0].sm_count >= gcs_u[0].sm_count
    assert gcs_u[0].locality_domain == 0
    assert "GreenContext" in gcs_u[0].explain()

    # Explicit invalid GPC split fails loud with actionable message
    if topo.total_sms == 70 and topo.coscheduled_alignment == 8:
        with pytest.raises(sleek.CudaError, match="coscheduled_sm_count=0|backfill=True"):
            sleek.cuda.split_sms([32, 32], coscheduled_sm_count=8, backfill=False)
        # Same split succeeds cleanly with backfill=True or coscheduled_sm_count=0
        gcs_bf, rem = sleek.cuda.split_sms([32, 32], coscheduled_sm_count=8, backfill=True, return_remainder=True)
        assert [g.sm_count for g in gcs_bf] == [32, 32]
        assert rem is not None and rem.sm_count == 6


@pytest.mark.gpu
def test_localized_mempool_tensor_arena_and_vmm():
    _require_green_ctx()
    pool = sleek.cuda.MemoryPool(locality_domain=0)
    assert pool.locality_domain == 0
    assert "MemoryPool" in pool.explain()

    t = sleek.zeros((256,), dtype=sleek.float32, device="cuda", locality_domain=0)
    assert t.locality_domain == 0
    # On 1-domain devices CUDA reports -1; on multi-domain devices it reports 0
    assert t.driver_locality_domain in (-1, 0)
    t2 = sleek.empty_like(t)
    assert t2.locality_domain == 0

    lay = Layout([("params", [("w", (64, 64)), ("b", (64,))])])
    ar = Arena(lay, {"w": sleek.bfloat16, "g": sleek.float32}, device="cuda", locality_domain=0)
    ar.validate()
    assert ar.locality_domain == 0
    assert ar.storage("w").locality_domain == 0

    vmm = sleek.cuda.VmmArena(1 << 20, locality_domain=0)
    assert vmm.locality_domain == 0
    vmm.remap_fresh()
    assert vmm.driver_locality_domain() in (-1, 0)
    vmm.unmap()


@pytest.mark.gpu
def test_fork_join_green_graph_retained_locality_and_perfetto_trace(tmp_path: Path):
    _require_green_ctx()
    topo = sleek.cuda.locality_info()
    # Split cleanly into two disjoint SM partitions (24+24 on 70-SM 5070 Ti; half/half on larger GPUs)
    half = min(24, (topo.total_sms // 2 // max(1, topo.coscheduled_alignment)) * max(1, topo.coscheduled_alignment))
    half = max(half, topo.min_sm_partition_size)
    gc0, gc1 = sleek.cuda.split_sms([half, half], locality_domain=0, coscheduled_sm_count=0, workqueue_balanced=True)
    s0 = gc0.stream()
    s1 = gc1.stream()
    assert s0.green_ctx_id == gc0.id and s0.sm_count == half and s0.locality_domain == 0
    assert s1.green_ctx_id == gc1.id and s1.sm_count == half and s1.locality_domain == 0

    target = _active_sm_target()
    cubin, stats = compile_ptx_to_cubin(_ptx_locality_probe(target), target=target)
    assert stats["stack_bytes"] == 0
    nk = NativeKernel(cubin, "r89_loc_probe")

    n_blocks = 256
    out0 = gc0.zeros((n_blocks, 4), dtype=sleek.uint32)
    out1 = gc1.zeros((n_blocks, 4), dtype=sleek.uint32)
    assert out0.locality_domain == 0 and out1.locality_domain == 0

    s_parent = sleek.cuda.Stream()
    s_replay = sleek.cuda.Stream()  # Completely separate non-green stream!
    assert s_replay.green_ctx_id is None

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=s_parent):
        sleek.cuda.fork_join(
            [
                ("branch_a", s0, lambda: nk.launch((n_blocks, 1, 1), (32, 1, 1), [out0, n_blocks]), [out0]),
                ("branch_b", s1, lambda: nk.launch((n_blocks, 1, 1), (32, 1, 1), [out1, n_blocks]), [out1]),
            ],
            parent_stream=s_parent,
            check_locality=True,
        )

    # Replay on regular non-green stream -> captured nodes MUST retain their disjoint Green Context SM partitions!
    with sleek.cuda.stream(s_replay):
        g.replay()
    s_replay.synchronize()

    a0 = out0.to("cpu").numpy()
    a1 = out1.to("cpu").numpy()
    sm0 = set(int(x) for x in a0[:, 0])
    sm1 = set(int(x) for x in a1[:, 0])
    assert sm0.isdisjoint(sm1), f"expected disjoint SM sets across GreenContexts, got overlap {sm0 & sm1}"
    assert 1 <= len(sm0) <= half and 1 <= len(sm1) <= half
    assert set(int(x) for x in a0[:, 1]) == {0}
    assert set(int(x) for x in a1[:, 1]) == {0}
    assert set(int(x) for x in a0[:, 2]) == {0}

    # Verify explain() and per-Green-Context multi-lane Perfetto JSON trace
    exp = g.explain()
    assert "green_contexts=2" in exp
    assert f"green_ctx={gc0.id}" in exp and f"green_ctx={gc1.id}" in exp

    trace_path = tmp_path / "r89_green_trace.json"
    g.export_chrome_trace(
        trace_path,
        region_timings_us={"fork_join/branch_a": 12.5, "fork_join/branch_b": 14.0},
    )
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    t_names = [e["args"]["name"] for e in payload["traceEvents"] if e.get("name") == "thread_name"]
    assert any(f"GreenCtx #{gc0.id}" in n for n in t_names)
    assert any(f"GreenCtx #{gc1.id}" in n for n in t_names)


@pytest.mark.gpu
def test_parameterized_graph_retains_green_ctx_across_dynamic_shapes():
    _require_green_ctx()
    topo = sleek.cuda.locality_info()
    half = max(topo.min_sm_partition_size, min(24, (topo.total_sms // 2 // 8) * 8))
    gc0, gc1 = sleek.cuda.split_sms([half, half], coscheduled_sm_count=0)
    target = _active_sm_target()
    cubin, _ = compile_ptx_to_cubin(_ptx_locality_probe(target), target=target)
    nk = NativeKernel(cubin, "r89_loc_probe")

    def run_probe(ctx, inp):
        n = inp.shape[0]
        out = ctx.alloc((n, 4), dtype=sleek.uint32)
        ctx.launch(nk, grid=(n, 1, 1), block=(32, 1, 1), args=[out, n])
        return out

    pg0 = ParameterizedGraph(run_probe, dynamic_dims={0: (0,)}, green_ctx=gc0, name="probe_gc0")
    pg1 = ParameterizedGraph(run_probe, dynamic_dims={0: (0,)}, green_ctx=gc1, name="probe_gc1")

    s_regular = sleek.cuda.Stream()
    sm0_all, sm1_all = set(), set()
    for n_blocks in (128, 256):
        x = sleek.zeros((n_blocks,), dtype=sleek.uint32, device="cuda")
        o0 = pg0(x, stream=s_regular)
        o1 = pg1(x, stream=s_regular)
        s_regular.synchronize()
        sm0_all |= set(int(v) for v in o0.to("cpu").numpy()[:, 0])
        sm1_all |= set(int(v) for v in o1.to("cpu").numpy()[:, 0])

    assert pg0.num_variants == 1 and pg1.num_variants == 1
    assert sm0_all.isdisjoint(sm1_all), f"ParameterizedGraph lost GreenContext SM isolation: overlap={sm0_all & sm1_all}"
    assert f"green_ctx={gc0.id}" in pg0.explain()


@pytest.mark.gpu
def test_built_graph_unified_in_place_updates_and_node_enable():
    _require_green_ctx()
    gc = sleek.cuda.partition_by_locality(mode="uniform")[0]

    a = sleek.from_numpy(np.arange(16, dtype=np.uint32)).to("cuda")
    b = sleek.from_numpy((np.arange(16, dtype=np.uint32) + 100)).to("cuda")
    dst_cpy = sleek.zeros((16,), dtype=sleek.uint32, device="cuda")
    dst_set = sleek.zeros((16,), dtype=sleek.uint32, device="cuda")
    dst_child = sleek.zeros((16,), dtype=sleek.uint32, device="cuda")

    # Capture two child graphs with identical topology (1-D memcpy a->dst_child vs b->dst_child)
    cg_a = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(cg_a):
        dst_child.copy_(a)
    cg_b = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(cg_b):
        dst_child.copy_(b)

    ev1 = sleek.cuda.Event()
    ev2 = sleek.cuda.Event()
    # Ensure underlying native events exist
    s_init = sleek.cuda.Stream()
    ev1.record(s_init)
    ev2.record(s_init)
    s_init.synchronize()

    gb = sleek.cuda.GraphBuilder()
    n_cpy = gb.add_memcpy_1d_node(dst_cpy.data_ptr(), a.data_ptr(), 64, green_ctx=gc._gc)
    n_set = gb.add_memset_1d_node(dst_set.data_ptr(), 7, 4, 16, deps=[n_cpy], green_ctx=gc._gc)
    n_child = gb.add_child_graph_node(cg_a, deps=[n_set])
    n_ev = gb.add_event_record_node(ev1._e, deps=[n_child], green_ctx=gc._gc)
    gb.keep_objects(a, b, dst_cpy, dst_set, dst_child, gc)
    bg = gb.instantiate()

    bg.launch()
    sleek.cuda.synchronize()
    assert np.array_equal(dst_cpy.to("cpu").numpy(), np.arange(16, dtype=np.uint32))
    assert np.all(dst_set.to("cpu").numpy() == 7)
    assert np.array_equal(dst_child.to("cpu").numpy(), np.arange(16, dtype=np.uint32))
    assert bg.is_node_enabled(n_set) is True

    # In-place updates across ALL node types (memcpy_1d, memset_1d, child_graph, event_record) + disable memset!
    bg.update_memcpy_1d(n_cpy, dst_cpy.data_ptr(), b.data_ptr(), 64)
    bg.update_memset_1d(n_set, dst_set.data_ptr(), 99, 4, 16)
    bg.set_node_enabled(n_set, False)
    assert bg.is_node_enabled(n_set) is False
    bg.update_child_graph(n_child, cg_b)
    bg.update_event_record(n_ev, ev2._e)

    bg.launch()
    sleek.cuda.synchronize()
    assert np.array_equal(dst_cpy.to("cpu").numpy(), np.arange(16, dtype=np.uint32) + 100)
    assert np.all(dst_set.to("cpu").numpy() == 7)  # disabled memset stayed at 7!
    assert np.array_equal(dst_child.to("cpu").numpy(), np.arange(16, dtype=np.uint32) + 100)

    # Re-enable memset node -> now writes 99
    bg.set_node_enabled(n_set, True)
    bg.launch()
    sleek.cuda.synchronize()
    assert np.all(dst_set.to("cpu").numpy() == 99)


@pytest.mark.gpu
def test_ptx95_live_trig_2pi_and_b16_b128_atomics():
    _require_green_ctx()
    target = _active_sm_target()

    # 1. sin.approx.2pi.ftz.f32 & cos.approx.2pi.ftz.f32 accuracy + 0 B spills
    cubin_trig, st_trig = compile_ptx_to_cubin(_ptx_trig_2pi(target), target=target)
    assert st_trig["stack_bytes"] == 0
    nk_trig = NativeKernel(cubin_trig, "r89_sincos_2pi")

    n = 4096
    phases = np.linspace(-3.5, 3.5, n, dtype=np.float32)
    x_gpu = sleek.from_numpy(phases).to("cuda")
    s_gpu = sleek.empty((n,), dtype=sleek.float32, device="cuda")
    c_gpu = sleek.empty((n,), dtype=sleek.float32, device="cuda")
    nk_trig.launch(((n + 255) // 256, 1, 1), (256, 1, 1), [x_gpu, s_gpu, c_gpu, n])
    sleek.cuda.synchronize()

    ref_s = np.sin(2.0 * math.pi * phases.astype(np.float64)).astype(np.float32)
    ref_c = np.cos(2.0 * math.pi * phases.astype(np.float64)).astype(np.float32)
    max_err_s = float(np.max(np.abs(s_gpu.to("cpu").numpy() - ref_s)))
    max_err_c = float(np.max(np.abs(c_gpu.to("cpu").numpy() - ref_c)))
    assert max_err_s < 1e-6, f"sin.approx.2pi.ftz.f32 max_err={max_err_s}"
    assert max_err_c < 1e-6, f"cos.approx.2pi.ftz.f32 max_err={max_err_c}"

    # 2. atom.cas.relaxed.gpu.b16 & atom.cas.relaxed.gpu.b128 live execution + 0 B spills
    cubin_at, st_at = compile_ptx_to_cubin(_ptx_atom_b16_b128(target), target=target)
    assert st_at["stack_bytes"] == 0
    nk_at = NativeKernel(cubin_at, "r89_atom_b16_b128")

    p16 = sleek.zeros((2,), dtype=sleek.uint16, device="cuda")
    p128 = sleek.zeros((2,), dtype=sleek.uint64, device="cuda")
    nk_at.launch((1, 1, 1), (128, 1, 1), [p16, p128])
    sleek.cuda.synchronize()
    assert int(p16.to("cpu").numpy()[0]) == 128
    got128 = p128.to("cpu").numpy()
    assert int(got128[0]) == 0x1122334455667788
    assert int(got128[1]) == 0x99AABBCCDDEEFF00


@pytest.mark.gpu
def test_doctor_json_reports_cuda135_locality():
    _require_green_ctx()
    proc = subprocess.run(
        [sys.executable, "-m", "sleek", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["locality"] is not None
    assert data["locality"]["locality_domain_count"] >= 1
    assert data["graph_capabilities"]["green_contexts"] is True
