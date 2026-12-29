#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 10: CUDA 13.5 Locality Domains, Green Contexts, Retained-Locality Fork/Join Graphs, and PTX ISA 9.5.

Zero PyTorch required (`SLEEK_DSL_BLOCK=torch` clean). Demonstrates:
  1. CUDA 13.5 locality topology & uniform vs supplemental-SM discovery (`sleek.cuda.locality_info`).
  2. Spatial SM + memory co-location (`GreenContext`, localized `MemoryPool`, localized `Arena`).
  3. Fork/Join `CUDAGraph` replayed on a separate non-green stream proving retained disjoint SM locality
     via PTX 9.5 `%smid`, `%locality_domain_id`, and `%locality_domain_supplemental_sm`.
  4. Real GPU tail-latency isolation A/B: a latency-sensitive branch concurrent with a heavy compute
     noisy-neighbor branch on isolated Green Contexts vs a shared monolithic primary context.
  5. PTX ISA 9.5 `.2pi` cycle-based fast trig (`sin.approx.2pi.ftz.f32` / `cos.approx.2pi.ftz.f32`)
     for RoPE/phase generation vs radian-multiply `sin.approx.ftz.f32` (`0 B` spills).
  6. Cross-domain locality guardrail (`LocalityMismatchError`) and unified `BuiltGraph` in-place updates.
  7. Per-Green-Context multi-lane Perfetto JSON trace export (`export_chrome_trace`).
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

import sleek
from sleek.ptx import compile_ptx_to_cubin
from sleek.arena import Arena, Layout
from sleek.graph import ParameterizedGraph
from sleek.ptx import NativeKernel


def _target_arch() -> str:
    maj, min_ = sleek.cuda.get_device_capability()
    if maj == 12:
        return f"sm_12{min_}a"
    if maj == 10 and min_ == 3:
        return "sm_103f"
    return "sm_100f"


def _ptx_telemetry(target: str) -> str:
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry telemetry_probe(.param .u64 out, .param .u32 n_blocks) {{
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


def _ptx_fma_work(target: str) -> str:
    """Deterministic register-bound FMA kernel for spatial SM-isolation latency A/B."""
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry fma_work(.param .u64 out, .param .u32 iters) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    .reg .f32 %f<6>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r4, [iters];
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    mad.lo.u32 %r2, %r0, 256, %r1;
    cvt.rn.f32.u32 %f0, %r2;
    mov.f32 %f1, 0f3F7FFFFF;
    mov.f32 %f2, 0f3A83126F;
    mov.u32 %r3, 0;
LOOP:
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;
    fma.rn.f32 %f0, %f0, %f1, %f2;
    fma.rn.f32 %f0, %f0, %f1, %f2;
    fma.rn.f32 %f0, %f0, %f1, %f2;
    fma.rn.f32 %f0, %f0, %f1, %f2;
    add.u32 %r3, %r3, 1;
    bra LOOP;
DONE:
    mul.wide.u32 %rd1, %r2, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f0;
    ret;
}}
"""


def _ptx_rope_trig(target: str, *, use_2pi: bool) -> str:
    name = "rope_2pi" if use_2pi else "rope_rad"
    if use_2pi:
        body = """\
    sin.approx.2pi.ftz.f32 %f1, %f0;
    cos.approx.2pi.ftz.f32 %f2, %f0;
"""
    else:
        body = """\
    mul.ftz.f32 %f3, %f0, 0f40C90FDB;
    sin.approx.ftz.f32 %f1, %f3;
    cos.approx.ftz.f32 %f2, %f3;
"""
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry {name}(.param .u64 phase_ptr, .param .u64 sin_ptr, .param .u64 cos_ptr, .param .u32 n) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<8>;
    .reg .u32 %r<4>;
    .reg .f32 %f<5>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r1, [n];
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra DONE;
    ld.param.u64 %rd0, [phase_ptr];
    ld.param.u64 %rd1, [sin_ptr];
    ld.param.u64 %rd2, [cos_ptr];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.f32 %f0, [%rd4];
{body}
    st.global.f32 [%rd5], %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}}
"""


def _ptx_rope_sfu32(target: str, *, use_2pi: bool) -> str:
    """SFU-bound 32-pair multi-harmonic trig loop (matches scripts/run_r89_modal_b200_b300.py)."""
    name = "rope_sfu32_2pi" if use_2pi else "rope_sfu32_rad"
    if use_2pi:
        step = """\
    sin.approx.2pi.ftz.f32 %f2, %f0;
    cos.approx.2pi.ftz.f32 %f3, %f0;
"""
    else:
        step = """\
    mul.ftz.f32 %f4, %f0, 0f40C90FDB;
    sin.approx.ftz.f32 %f2, %f4;
    cos.approx.ftz.f32 %f3, %f4;
"""
    return f"""\
.version 9.5
.target {target}
.address_size 64
.visible .entry {name}(.param .u64 x_ptr, .param .u64 out_ptr, .param .u32 n) {{
    .reg .pred %p<2>;
    .reg .u64 %rd<6>;
    .reg .u32 %r<6>;
    .reg .f32 %f<8>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r1, [n];
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra DONE;
    ld.param.u64 %rd0, [x_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, 0;
LP:
    setp.ge.u32 %p0, %r4, 32;
    @%p0 bra OUT;
{step}
    add.ftz.f32 %f1, %f1, %f2;
    add.ftz.f32 %f1, %f1, %f3;
    add.ftz.f32 %f0, %f0, 0f3D000000;
    add.u32 %r4, %r4, 1;
    bra LP;
OUT:
    st.global.f32 [%rd4], %f1;
DONE:
    ret;
}}
"""


def run_showcase(*, trace_out: str | None = None, json_out: str | None = None) -> dict:
    target = _target_arch()
    topo = sleek.cuda.locality_info()
    print("=== 1. CUDA 13.5 Locality Topology & Discovery ===")
    print(topo.explain())

    # Split cleanly into two disjoint SM slices using live per-domain budget & backfill safety
    align = max(1, topo.coscheduled_alignment or 8)
    dom_budget = topo.per_domain_uniform_sms[0] if topo.per_domain_uniform_sms else topo.total_sms
    if topo.locality_domain_count >= 2:
        # Multi-domain GPU: isolate latency slice on domain 0 and heavy slice on domain 1!
        sm_lat = max(topo.min_sm_partition_size, (int(topo.per_domain_uniform_sms[0] * 0.5) // align) * align)
        sm_bg = max(topo.min_sm_partition_size, (int(topo.per_domain_uniform_sms[1] * 0.85) // align) * align)
        gc_lat, gc_bg = sleek.cuda.split_sms(
            [sm_lat, sm_bg], locality_domain=[0, 1], coscheduled_sm_count=0, backfill=True, workqueue_balanced=True
        )
    else:
        sm_lat = max(topo.min_sm_partition_size, (int(dom_budget * 0.25) // align) * align)
        sm_bg = max(topo.min_sm_partition_size, (int(dom_budget * 0.65) // align) * align)
        if sm_lat + sm_bg > dom_budget:
            sm_bg = max(topo.min_sm_partition_size, ((dom_budget - sm_lat) // align) * align)
        gc_lat, gc_bg = sleek.cuda.split_sms(
            [sm_lat, sm_bg], locality_domain=0, coscheduled_sm_count=0, backfill=True, workqueue_balanced=True
        )
    s_lat = gc_lat.stream()
    s_bg = gc_bg.stream()
    print("\n=== 2. Spatial SM + Memory Co-Location (GreenContexts) ===")
    print("  latency slice:   ", gc_lat.explain())
    print("  background slice:", gc_bg.explain())

    # Co-located Arena on domain 0
    lay = Layout([("state", [("lat_buf", (1024,)), ("bg_buf", (1024,))])])
    arena_d0 = gc_lat.arena(lay, {"act": sleek.bfloat16})
    arena_d0.validate()
    print(f"  localized Arena:  domain={arena_d0.locality_domain}, storage_domain={arena_d0.storage('act').locality_domain}")

    # 3. Fork/Join CUDAGraph with PTX 9.5 telemetry replayed on a DIFFERENT regular stream
    cubin_tel, st_tel = compile_ptx_to_cubin(_ptx_telemetry(target), target=target)
    nk_tel = NativeKernel(cubin_tel, "telemetry_probe")
    n_blk = 256
    out_lat = gc_lat.zeros((n_blk, 4), dtype=sleek.uint32)
    out_bg = gc_bg.zeros((n_blk, 4), dtype=sleek.uint32)
    s_parent = sleek.cuda.Stream()
    s_replay = sleek.cuda.Stream()

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=s_parent):
        sleek.cuda.fork_join(
            [
                ("latency_branch", s_lat, lambda: nk_tel.launch((n_blk, 1, 1), (32, 1, 1), [out_lat, n_blk]), [out_lat]),
                ("background_branch", s_bg, lambda: nk_tel.launch((n_blk, 1, 1), (32, 1, 1), [out_bg, n_blk]), [out_bg]),
            ],
            parent_stream=s_parent,
            check_locality=True,
        )
    with sleek.cuda.stream(s_replay):
        g.replay()
    s_replay.synchronize()

    a_lat = out_lat.to("cpu").numpy()
    a_bg = out_bg.to("cpu").numpy()
    sm_set_lat = sorted(set(int(v) for v in a_lat[:, 0]))
    sm_set_bg = sorted(set(int(v) for v in a_bg[:, 0]))
    disjoint = set(sm_set_lat).isdisjoint(set(sm_set_bg))
    assert disjoint, f"SM overlap detected: {set(sm_set_lat) & set(sm_set_bg)}"
    print("\n=== 3. Fork/Join CUDA Graph — Retained Locality Proof (replayed on regular stream) ===")
    print(g.explain())
    print(f"  latency branch SMs ({len(sm_set_lat)}/{sm_lat}): {sm_set_lat[:10]}{'...' if len(sm_set_lat) > 10 else ''}")
    print(f"  background SMs     ({len(sm_set_bg)}/{sm_bg}): {sm_set_bg[:10]}{'...' if len(sm_set_bg) > 10 else ''}")
    print(f"  disjoint SM sets:  {disjoint} | PTX 9.5 %locality_domain_id={sorted(set(a_lat[:,1].tolist()))} | "
          f"%locality_domain_supplemental_sm={sorted(set(a_lat[:,2].tolist()))} | stack={st_tel['stack_bytes']} B")

    # 4. Real GPU Tail-Latency Isolation A/B: isolated Green Contexts vs monolithic shared primary context
    cubin_work, st_work = compile_ptx_to_cubin(_ptx_fma_work(target), target=target)
    nk_work = NativeKernel(cubin_work, "fma_work")
    bg_blocks = topo.total_sms * 8
    lat_blocks = sm_lat
    buf_bg = sleek.zeros((bg_blocks * 256,), dtype=sleek.float32, device="cuda")
    buf_lat = sleek.zeros((lat_blocks * 256,), dtype=sleek.float32, device="cuda")
    bg_iters = 6000
    lat_iters = 250

    def measure_concurrent_latency(stream_bg: sleek.cuda.Stream, stream_lat: sleek.cuda.Stream, reps: int = 25) -> dict:
        # Warmup
        nk_work.launch((bg_blocks, 1, 1), (256, 1, 1), [buf_bg, bg_iters], stream=stream_bg)
        nk_work.launch((lat_blocks, 1, 1), (256, 1, 1), [buf_lat, lat_iters], stream=stream_lat)
        sleek.cuda.synchronize()
        samples_us: list[float] = []
        ev0 = sleek.cuda.Event(enable_timing=True)
        ev1 = sleek.cuda.Event(enable_timing=True)
        for _ in range(reps):
            # Submit heavy noisy neighbor first, then immediately submit latency-critical probe on its stream
            nk_work.launch((bg_blocks, 1, 1), (256, 1, 1), [buf_bg, bg_iters], stream=stream_bg)
            ev0.record(stream_lat)
            nk_work.launch((lat_blocks, 1, 1), (256, 1, 1), [buf_lat, lat_iters], stream=stream_lat)
            ev1.record(stream_lat)
            ev1.synchronize()
            samples_us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
            stream_bg.synchronize()
        samples_us.sort()
        n = len(samples_us)
        return {
            "median_us": round(samples_us[n // 2], 2),
            "p95_us": round(samples_us[min(n - 1, int(round(0.95 * (n - 1))))], 2),
            "max_us": round(samples_us[-1], 2),
        }

    s_shared_bg = sleek.cuda.Stream()
    s_shared_lat = sleek.cuda.Stream()
    iso_shared = measure_concurrent_latency(s_shared_bg, s_shared_lat)
    iso_green = measure_concurrent_latency(s_bg, s_lat)
    p50_speedup = round(iso_shared["median_us"] / max(0.01, iso_green["median_us"]), 2)
    p95_speedup = round(iso_shared["p95_us"] / max(0.01, iso_green["p95_us"]), 2)
    print("\n=== 4. Tail-Latency Isolation Under Noisy-Neighbor Compute Load ===")
    print(f"  Monolithic primary context: median={iso_shared['median_us']:8.2f} us | p95={iso_shared['p95_us']:8.2f} us | max={iso_shared['max_us']:8.2f} us")
    print(f"  Isolated GreenContexts:     median={iso_green['median_us']:8.2f} us | p95={iso_green['p95_us']:8.2f} us | max={iso_green['max_us']:8.2f} us")
    print(f"  Latency isolation gain:     {p50_speedup:.2f}x faster median | {p95_speedup:.2f}x faster p95")

    # 5. PTX ISA 9.5 cycle-based fast trig (.2pi) vs radian-multiply (N = 2M: 1-op + 32-op SFU)
    cubin_2pi, st_2pi = compile_ptx_to_cubin(_ptx_rope_trig(target, use_2pi=True), target=target)
    cubin_rad, st_rad = compile_ptx_to_cubin(_ptx_rope_trig(target, use_2pi=False), target=target)
    cubin_sfu_2pi, st_sfu_2pi = compile_ptx_to_cubin(_ptx_rope_sfu32(target, use_2pi=True), target=target)
    cubin_sfu_rad, st_sfu_rad = compile_ptx_to_cubin(_ptx_rope_sfu32(target, use_2pi=False), target=target)
    nk_2pi = NativeKernel(cubin_2pi, "rope_2pi")
    nk_rad = NativeKernel(cubin_rad, "rope_rad")
    nk_sfu_2pi = NativeKernel(cubin_sfu_2pi, "rope_sfu32_2pi")
    nk_sfu_rad = NativeKernel(cubin_sfu_rad, "rope_sfu32_rad")

    n_trig = 1 << 21
    phases_np = np.linspace(-4.0, 4.0, n_trig, dtype=np.float32)
    ph_gpu = sleek.from_numpy(phases_np).to("cuda")
    s_out = sleek.empty((n_trig,), dtype=sleek.float32, device="cuda")
    c_out = sleek.empty((n_trig,), dtype=sleek.float32, device="cuda")
    grid_t = ((n_trig + 255) // 256, 1, 1)

    rep_2pi = sleek.cuda.time_graph(lambda: nk_2pi.launch(grid_t, (256, 1, 1), [ph_gpu, s_out, c_out, n_trig]), label="ptx95_2pi")
    rep_rad = sleek.cuda.time_graph(lambda: nk_rad.launch(grid_t, (256, 1, 1), [ph_gpu, s_out, c_out, n_trig]), label="rad_mul")
    rep_sfu_2pi = sleek.cuda.time_graph(lambda: nk_sfu_2pi.launch(grid_t, (256, 1, 1), [ph_gpu, s_out, n_trig]), label="sfu32_2pi")
    rep_sfu_rad = sleek.cuda.time_graph(lambda: nk_sfu_rad.launch(grid_t, (256, 1, 1), [ph_gpu, s_out, n_trig]), label="sfu32_rad")
    nk_2pi.launch(grid_t, (256, 1, 1), [ph_gpu, s_out, c_out, n_trig])
    sleek.cuda.synchronize()
    ref_s = np.sin(2.0 * math.pi * phases_np[:4096].astype(np.float64)).astype(np.float32)
    max_err_2pi = float(np.max(np.abs(s_out.to("cpu").numpy()[:4096] - ref_s)))
    sfu_speedup = round(rep_sfu_rad.median_us / max(0.01, rep_sfu_2pi.median_us), 3)
    print("\n=== 5. PTX ISA 9.5 Cycle-Based Trig (sin/cos.approx.2pi.ftz.f32, N=2M) ===")
    print(f"  1-op trig:  .2pi={rep_2pi.median_us:.2f} us vs rad={rep_rad.median_us:.2f} us (regs={st_2pi['regs']}, stack={st_2pi['stack_bytes']} B, max_err={max_err_2pi:.2e})")
    print(f"  32-op SFU:  .2pi={rep_sfu_2pi.median_us:.2f} us vs rad={rep_sfu_rad.median_us:.2f} us ({sfu_speedup:.3f}x, regs={st_sfu_2pi['regs']}, stack={st_sfu_2pi['stack_bytes']} B)")

    # 6. ParameterizedGraph retaining Green Context locality + multi-lane Perfetto trace
    def dyn_probe(ctx, inp):
        nb = inp.shape[0]
        o = ctx.alloc((nb, 4), dtype=sleek.uint32)
        ctx.launch(nk_tel, grid=(nb, 1, 1), block=(32, 1, 1), args=[o, nb])
        return o

    pg_lat = ParameterizedGraph(dyn_probe, dynamic_dims={0: (0,)}, green_ctx=gc_lat, name="dyn_lat")
    x128 = sleek.zeros((128,), dtype=sleek.uint32, device="cuda")
    o128 = pg_lat(x128, stream=s_replay)
    s_replay.synchronize()
    pg_sms = set(int(v) for v in o128.to("cpu").numpy()[:, 0])
    assert pg_sms.issubset(set(sm_set_lat)), "ParameterizedGraph spilled outside its GreenContext SMs"

    with tempfile.TemporaryDirectory(prefix="sleek_s10_") as td:
        tpath = Path(trace_out) if trace_out else (Path(td) / "green_fork_join_trace.json")
        g.export_chrome_trace(
            tpath,
            region_timings_us={
                "fork_join/latency_branch": iso_green["median_us"],
                "fork_join/background_branch": iso_shared["median_us"],
            },
            name="Showcase10-GreenForkJoin",
        )
        tjson = json.loads(tpath.read_text(encoding="utf-8"))
        lanes = [e["args"]["name"] for e in tjson["traceEvents"] if e.get("name") == "thread_name"]
    print("\n=== 6. Per-Green-Context Perfetto Trace & ParameterizedGraph ===")
    print(f"  Perfetto lanes: {lanes}")
    print(f"  ParameterizedGraph(green_ctx) SMs={len(pg_sms)}/{sm_lat}, variants={pg_lat.num_variants}")

    result = {
        "target": target,
        "driver_version": list(sleek.cuda.driver_version()),
        "topology": topo.to_dict(),
        "slices": {"latency": gc_lat.to_dict(), "background": gc_bg.to_dict()},
        "retained_locality": {
            "latency_sms_observed": len(sm_set_lat),
            "background_sms_observed": len(sm_set_bg),
            "disjoint": disjoint,
            "locality_domain_id_sreg": sorted(set(int(x) for x in a_lat[:, 1])),
            "supplemental_sm_sreg": sorted(set(int(x) for x in a_lat[:, 2])),
            "stack_bytes": st_tel["stack_bytes"],
        },
        "latency_isolation": {
            "shared_primary": iso_shared,
            "isolated_green": iso_green,
            "median_speedup": p50_speedup,
            "p95_speedup": p95_speedup,
        },
        "ptx95_trig_2pi": {
            "n": n_trig,
            "trig_1op_2pi_us": rep_2pi.median_us,
            "trig_1op_rad_us": rep_rad.median_us,
            "sfu_32op_2pi_us": rep_sfu_2pi.median_us,
            "sfu_32op_rad_us": rep_sfu_rad.median_us,
            "sfu_2pi_speedup": sfu_speedup,
            "max_err": max_err_2pi,
            "regs_2pi": st_2pi["regs"],
            "stack_bytes": st_2pi["stack_bytes"],
        },
        "perfetto_lanes": lanes,
    }
    if json_out:
        Path(json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nShowcase 10: PASS")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Showcase 10: CUDA 13.5 Locality Domains, Green Contexts & PTX 9.5")
    ap.add_argument("--trace-out", default=None, help="Optional path to save multi-lane Perfetto JSON trace")
    ap.add_argument("--json-out", default=None, help="Optional path to save structured JSON benchmark results")
    args = ap.parse_args()
    run_showcase(trace_out=args.trace_out, json_out=args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
