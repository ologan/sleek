# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Chrome Trace / Perfetto JSON export tests (CPU & GPU)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from _helpers import has_cuda, to_bf16_cuda

import sleek
import sleek.autograd as ag
from sleek._ptx_runtime import compile_ptx_to_cubin, resolve_target
from sleek.graph import NativeKernel, ParameterizedGraph


def _assert_valid_perfetto_json(path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and "traceEvents" in data
    assert data.get("displayTimeUnit") == "ms"
    evs = data["traceEvents"]
    assert isinstance(evs, list) and len(evs) >= 3
    phases = {e["ph"] for e in evs}
    assert "M" in phases and "X" in phases
    for e in evs:
        if e["ph"] == "X":
            assert math.isfinite(e["ts"]) and e["ts"] >= 0.0
            assert math.isfinite(e["dur"]) and e["dur"] > 0.0
        if e["ph"] == "C":
            assert math.isfinite(e["ts"]) and e["ts"] >= 0.0
            assert isinstance(e.get("args"), dict)
    return data


def test_r87_cpu_trainer_export_chrome_trace(tmp_path):
    # Keep simple: 2-layer MLP
    def mlp_loss(x, w1, w2):
        h = ag.silu(ag.matmul(x, w1))
        y = ag.matmul(h, w2)
        return ag.mean_all(y * y)

    rng = np.random.default_rng(87)
    tr = ag.Trainer(
        mlp_loss,
        params={
            "w1": (rng.standard_normal((16, 32)) * 0.1).astype(np.float32),
            "w2": (rng.standard_normal((32, 8)) * 0.1).astype(np.float32),
        },
        batch_specs={"x": ((4, 16), "float32")},
    )
    out_p = tr.export_chrome_trace(tmp_path / "cpu_trainer.json")
    data = _assert_valid_perfetto_json(out_p)
    assert any(e["ph"] == "C" and "VRAM" in e["name"] for e in data["traceEvents"])


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r87_gpu_cudagraph_parameterized_and_trainer_chrome_traces(tmp_path):
    # A. CUDAGraph.export_chrome_trace
    a = sleek.zeros((256,), dtype=sleek.float32, device="cuda")
    b = sleek.zeros((256,), dtype=sleek.float32, device="cuda")
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        with sleek.cuda.graph_region("stage/copy_ab"):
            b.copy_(a)
        with sleek.cuda.graph_region("stage/zero_b"):
            b.fill_(1.0)
    p_g = g.export_chrome_trace(tmp_path / "graph.json", region_timings_us={"stage/copy_ab": 4.2, "stage/zero_b": 2.1})
    dg = _assert_valid_perfetto_json(p_g)
    x_names = [e["name"] for e in dg["traceEvents"] if e["ph"] == "X"]
    assert x_names == ["stage/copy_ab", "stage/zero_b"]

    # B. ParameterizedGraph.export_chrome_trace
    tgt = resolve_target(None)
    ptx = f"""
.version 8.8
.target {tgt}
.address_size 64
.visible .entry r87_id(.param .u64 pa, .param .u64 pb, .param .u32 pn) {{
    .reg .pred %p; .reg .u32 %i, %n; .reg .u64 %a, %b, %o; .reg .f32 %v;
    mov.u32 %i, %tid.x; ld.param.u32 %n, [pn]; setp.ge.u32 %p, %i, %n; @%p bra E;
    ld.param.u64 %a, [pa]; ld.param.u64 %b, [pb]; mul.wide.u32 %o, %i, 4;
    add.u64 %a, %a, %o; add.u64 %b, %b, %o; ld.global.f32 %v, [%a]; st.global.f32 [%b], %v;
E:  ret;
}}"""
    cubin, _ = compile_ptx_to_cubin(ptx, target=tgt, allow_spill=False)
    nk = NativeKernel(cubin, "r87_id")

    def pg_fn(ctx, x):
        n = x.shape[0]
        h = ctx.alloc((n,), sleek.float32, name="h")
        y = ctx.alloc((n,), sleek.float32, name="y")
        ctx.launch(nk, grid=(1, 1, 1), block=(256, 1, 1), args=[x, h, n])
        ctx.launch(nk, grid=(1, 1, 1), block=(256, 1, 1), args=[h, y, n])
        return y

    pg = ParameterizedGraph(pg_fn, dynamic_dims={0: (0,)}, chunking="none", name="r87_trace_pg")
    _ = pg(sleek.zeros((128,), dtype=sleek.float32, device="cuda"))
    sleek.cuda.synchronize()
    p_pg = pg.export_chrome_trace(tmp_path / "pg.json")
    dpg = _assert_valid_perfetto_json(p_pg)
    assert any(e["ph"] == "C" and "Arena" in e["name"] for e in dpg["traceEvents"])

    # C. CUDA Trainer.export_chrome_trace (real GPU CUDA-event region timings + slab counter track!)
    def loss_fn(x, w1, w2):
        with ag.region("block/mlp"):
            h = ag.silu(ag.matmul(x, w1))
            y = ag.matmul(h, w2)
        return ag.mean_all(y * y)

    rng = np.random.default_rng(879)
    tr = ag.Trainer(
        loss_fn,
        params={
            "w1": to_bf16_cuda((rng.standard_normal((64, 64)) * 0.1).astype(np.float32)),
            "w2": to_bf16_cuda((rng.standard_normal((64, 64)) * 0.1).astype(np.float32)),
        },
        batch_specs={"x": ((16, 64), "bfloat16")},
    )
    p_tr = tr.export_chrome_trace(tmp_path / "gpu_trainer.json", profile=True, warmup=1, iters=3)
    dtr = _assert_valid_perfetto_json(p_tr)
    assert any(e["ph"] == "C" and "VRAM" in e["name"] for e in dtr["traceEvents"])
    assert dtr["otherData"]["profile"]["graph_nodes"] > 0
