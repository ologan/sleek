# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Live RTX 5070 Ti (CUDA 13.5) GPU tests for CUDA 13.5 upgrade checks + Phases 1–3 Parameterized Graphs."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import sleek
from sleek import cuda
from sleek.graph import (
    NativeKernel,
    ParameterizationError,
    ParameterizedGraph,
    SymGuard,
    ceil_div,
)
from sleek.graph.sym import GUARD_DIVISIBLE

pytestmark = pytest.mark.gpu

# Minimal clean-room PTX kernels (PTX ISA 8.0, sm_80+ portable across Hopper/Blackwell)
PTX_VEC_AFFINE = r"""
.version 8.0
.target sm_80
.address_size 64

.visible .entry vec_affine(
    .param .u64 p_out,
    .param .u64 p_in,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .s32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<6>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.s32 %r4, [p_n];
    setp.ge.s32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.f32 %f0, [p_alpha];
    ld.param.f32 %f1, [p_beta];

    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd0, %rd2;
    add.s64 %rd4, %rd1, %rd2;
    ld.global.f32 %f2, [%rd3];
    fma.rn.f32 %f3, %f2, %f0, %f1;
    st.global.f32 [%rd4], %f3;
DONE:
    ret;
}

.visible .entry vec_affine_vec4_tag(
    .param .u64 p_out,
    .param .u64 p_in,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .s32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<6>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.s32 %r4, [p_n];
    setp.ge.s32 %p0, %r3, %r4;
    @%p0 bra DONE2;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.f32 %f0, [p_alpha];
    ld.param.f32 %f1, [p_beta];

    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd0, %rd2;
    add.s64 %rd4, %rd1, %rd2;
    ld.global.f32 %f2, [%rd3];
    // Identical math + tiny +1000.0 marker so tests prove local dispatch selected this function
    fma.rn.f32 %f3, %f2, %f0, %f1;
    add.f32 %f4, %f3, 0f447A0000;
    st.global.f32 [%rd4], %f4;
DONE2:
    ret;
}

.visible .entry vec_add_const(
    .param .u64 p_buf,
    .param .f32 p_delta,
    .param .s32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<6>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.s32 %r4, [p_n];
    setp.ge.s32 %p0, %r3, %r4;
    @%p0 bra DONE3;

    ld.param.u64 %rd0, [p_buf];
    ld.param.f32 %f0, [p_delta];
    mul.wide.s32 %rd1, %r3, 4;
    add.s64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    add.f32 %f2, %f1, %f0;
    st.global.f32 [%rd2], %f2;
DONE3:
    ret;
}
"""

# Hopper/Blackwell (sm_90+) PDL-safe in-place kernel with explicit griddepcontrol.wait / launch_dependents
PTX_PDL_ADD_CONST = r"""
.version 8.6
.target sm_90
.address_size 64

.visible .entry vec_add_const_pdl(
    .param .u64 p_buf,
    .param .f32 p_delta,
    .param .s32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<6>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.s32 %r4, [p_n];
    setp.ge.s32 %p0, %r3, %r4;
    @%p0 bra DONE_PDL;

    ld.param.u64 %rd0, [p_buf];
    ld.param.f32 %f0, [p_delta];
    mul.wide.s32 %rd1, %r3, 4;
    add.s64 %rd2, %rd0, %rd1;
    griddepcontrol.wait;
    ld.global.f32 %f1, [%rd2];
    add.f32 %f2, %f1, %f0;
    st.global.f32 [%rd2], %f2;
DONE_PDL:
    griddepcontrol.launch_dependents;
    ret;
}
"""


# ------------------------------------------------------------------------------------------- Section: CUDA 13.5 Upgrade Checks

def test_cuda_135_upgrade_driver_caps_and_doctor():
    assert cuda.is_available()
    ver = cuda.driver_version()
    assert ver >= (13, 5), f"expected CUDA driver >= (13, 5), got {ver}"

    caps = cuda.graph_capabilities()
    expected = (
        "flexible_node_params",
        "kernel_node_params",
        "memcpy_batch",
        "conditional_nodes",
        "pdl_edges",
        "device_updatable_nodes",
        "param_info",
        "tma_replace_addr",
        "exec_update",
        "vmm",
    )
    for key in expected:
        assert caps.get(key) is True, f"CUDA 13.5 capability {key!r} unexpectedly False: {caps}"

    # Run `sleek doctor --json` end-to-end on GPU
    res = subprocess.run(
        [sys.executable, "-m", "sleek", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    assert payload["cuda_driver_api"] == f"{ver[0]}.{ver[1]}"
    assert "13.5" in payload["ptxas"]
    assert "13.5" in payload["cuobjdump"]
    assert "13.5" in payload["nvdisasm"]
    assert payload["graph_capabilities"]["memcpy_batch"] is True
    assert payload["gpu_check"].startswith("PASS")


# ------------------------------------------------------------------------------------------- Phase 1: Dynamic Memory & StaticAddress

def test_phase1_dynamic_pointers_liveness_arena_vs_caching_and_static_address():
    k_aff = NativeKernel(PTX_VEC_AFFINE, "vec_affine")

    def chain4(ctx, x, pinned_bias):
        # 4 chained intermediate ops -> liveness arena packs 3 intermediates into 2 colors (33%+ saved)
        n = x.shape[0]
        g = (ceil_div(n, 256), 1, 1)
        t0 = ctx.alloc((n,), sleek.float32, name="t0")
        t1 = ctx.alloc((n,), sleek.float32, name="t1")
        t2 = ctx.alloc((n,), sleek.float32, name="t2")
        out = ctx.alloc((n,), sleek.float32, name="out")
        ctx.launch(k_aff, grid=g, block=(256, 1, 1), args=[t0, x, 2.0, 1.0, n])
        ctx.launch(k_aff, grid=g, block=(256, 1, 1), args=[t1, t0, 0.5, 3.0, n])
        ctx.launch(k_aff, grid=g, block=(256, 1, 1), args=[t2, t1, 3.0, -2.0, n])
        ctx.launch(k_aff, grid=g, block=(256, 1, 1), args=[out, t2, 1.0, 0.25, n])
        # Touch pinned StaticAddress buffer via copy so pinned guard is exercised
        p_out = ctx.alloc((pinned_bias.shape[0],), sleek.float32, name="p_copy")
        ctx.copy(p_out, pinned_bias)
        return out, p_out

    for mode in ("liveness_arena", "caching_allocator"):
        pg = ParameterizedGraph(chain4, memory_mode=mode, chunking="none", name=f"p1_{mode}")
        pinned = sleek.from_numpy(np.arange(64, dtype=np.float32)).to("cuda").pin_address()
        assert pinned.address_pinned is True

        # Call 3 times with COMPLETELY DIFFERENT input buffer allocations (0 input copies!)
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed)
            x_np = rng.standard_normal(2048).astype(np.float32)
            x_gpu = sleek.from_numpy(x_np).to("cuda")
            out_g, p_g = pg(x_gpu, pinned)
            cuda.synchronize()
            expected = (((x_np * 2.0 + 1.0) * 0.5 + 3.0) * 3.0 - 2.0) * 1.0 + 0.25
            np.testing.assert_allclose(out_g.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(p_g.cpu().numpy(), np.arange(64, dtype=np.float32))

        # Only 1 variant captured across 3 distinct input addresses!
        assert pg.num_variants == 1
        info = pg.to_dict()["variants"][0]
        assert info["pinned_inputs"] == [1]
        if mode == "liveness_arena":
            assert info["arena_colors"] == 2
            assert info["arena_saved_pct"] > 30.0

        # Passing a DIFFERENT buffer for the pinned StaticAddress slot triggers guard miss (never rewrites pinned!)
        other_pinned = sleek.empty((64,), dtype=sleek.float32, device="cuda", address_pinned=True)
        other_pinned.fill_(7.0)
        x_gpu = sleek.from_numpy(np.ones(2048, dtype=np.float32)).to("cuda")
        _, p_g2 = pg(x_gpu, other_pinned)
        cuda.synchronize()
        assert pg.num_variants == 2
        np.testing.assert_array_equal(p_g2.cpu().numpy(), np.full(64, 7.0, dtype=np.float32))


# ------------------------------------------------------------------------------------------- Phase 2: Dynamic Shapes, Grids, Chunking & Local Dispatch

def test_phase2_dynamic_shapes_chunking_tuple_order_and_local_dispatch():
    k_scalar = NativeKernel(PTX_VEC_AFFINE, "vec_affine")
    k_vec4 = NativeKernel(PTX_VEC_AFFINE, "vec_affine_vec4_tag")

    def dyn_pipeline(ctx, x, alpha):
        n = x.shape[0]
        g = (ceil_div(n, 256), 1, 1)
        cur = x
        # 14 ops triggers progressive chunking (4 -> 8 -> 2)
        for i in range(13):
            nxt = ctx.alloc((n,), sleek.float32, name=f"h_{i}")
            ctx.launch(k_scalar, grid=g, block=(256, 1, 1), args=[nxt, cur, 1.0, 1.0, n])
            cur = nxt
        # Final op uses node-local dispatch guard (N % 16 == 0 -> k_vec4 else k_scalar)
        # without invalidating the whole graph!
        out_a = ctx.alloc((n,), sleek.float32, name="out_a")
        out_b = ctx.alloc((n,), sleek.float32, name="out_b")
        local_g = [SymGuard(kind=GUARD_DIVISIBLE, lhs=n, imm=16, reason="vec16")]
        ctx.launch(
            k_scalar,
            grid=g,
            block=(256, 1, 1),
            args=[out_a, cur, alpha, 0.0, n],
            local_dispatch=[(local_g, k_vec4)],
        )
        ctx.copy(out_b, cur)
        # Return out of allocation order to test exact output tuple order mapping!
        return out_b, out_a

    pg = ParameterizedGraph(
        dyn_pipeline,
        dynamic_dims={0: (0,)},
        memory_mode="liveness_arena",
        chunking="auto",
        name="dyn_chunked",
    )

    # Test wildly varying unbucketed lengths (divisible & non-divisible by 16) + varying float alpha!
    for n, alpha in [(37, 2.0), (128, 3.0), (333, 0.5), (1024, 1.5), (4097, -1.0)]:
        x_np = np.arange(n, dtype=np.float32) * 0.01
        x_gpu = sleek.from_numpy(x_np).to("cuda")
        out_b, out_a = pg(x_gpu, alpha)
        cuda.synchronize()

        ref_cur = x_np + 13.0
        ref_a = ref_cur * alpha + (1000.0 if (n % 16 == 0) else 0.0)
        np.testing.assert_allclose(out_b.cpu().numpy(), ref_cur, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out_a.cpu().numpy(), ref_a, rtol=1e-4, atol=1e-4)

    # ONE single graph variant handled ALL 5 unbucketed lengths AND both local-dispatch paths!
    assert pg.num_variants == 1
    info = pg.to_dict()["variants"][0]
    assert len(info["chunks"]) == 3  # 15 ops -> [4, 8, 3]
    assert info["local_dispatch_sites"] == 1
    assert info["arena_colors"] == 2
    assert "ParameterizedGraph('dyn_chunked'" in sleek.explain(pg)


def test_phase2_tier2_sleek_compiled_kernel_and_tma_replace_address():
    # Build a real Sleek @kernel TMA BF16 GEMM (uses 128-byte CUtensorMap on sm_120a!)
    from sleek.dsl import BF16, dims, kernel

    M_d, N_d, K_d = dims(M=None, N=None, K=None)

    @kernel(name="r79_tma_gemm")
    def gemm_bf16(A: BF16[M_d, K_d], B: BF16[N_d, K_d]):
        return {"C": BF16(A @ B.T)}

    compiled_gemm = sleek.compile(gemm_bf16)

    def run_gemm(ctx, a, b):
        c = ctx.alloc((a.shape[0], b.shape[0]), sleek.bfloat16, name="C")
        ctx.call_kernel(compiled_gemm, A=a, B=b, C=c)
        return c

    pg = ParameterizedGraph(run_gemm, memory_mode="liveness_arena", chunking="none", name="tma_gemm")

    M, N, K = 128, 128, 128
    for seed in (10, 20):
        rng = np.random.default_rng(seed)
        a_f32 = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
        b_f32 = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
        a_g = sleek.from_numpy(a_f32).to(dtype=sleek.bfloat16).to("cuda")
        b_g = sleek.from_numpy(b_f32).to(dtype=sleek.bfloat16).to("cuda")

        c_pg = pg(a_g, b_g)
        c_ref = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        compiled_gemm(A=a_g, B=b_g, C=c_ref)
        cuda.synchronize()
        # Bit-exact match across fresh device pointers!
        np.testing.assert_array_equal(c_pg.cpu().numpy(), c_ref.cpu().numpy())

    assert pg.num_variants == 1
    v_info = pg.to_dict()["variants"][0]
    assert v_info["tma_sites"] >= 1, f"expected TMA CUtensorMap patch sites via cuTensorMapReplaceAddress: {v_info}"


# ------------------------------------------------------------------------------------------- Phase 3: CUDA 13.5 Graph APIs & Tier 3 Opaque

def test_phase3_cuda135_memcpy_batch_node_and_zero_size_disable():
    # 1. Explicit GraphBuilder MEMCPY_BATCH (node type 14) with dynamic update + size=0 disable
    s0 = sleek.from_numpy(np.arange(16, dtype=np.float32) + 1.0).to("cuda")
    s1 = sleek.from_numpy(np.arange(16, dtype=np.float32) + 100.0).to("cuda")
    s2 = sleek.from_numpy(np.arange(16, dtype=np.float32) + 200.0).to("cuda")
    d0 = sleek.zeros((16,), dtype=sleek.float32, device="cuda")
    d1 = sleek.zeros((16,), dtype=sleek.float32, device="cuda")
    d2 = sleek.zeros((16,), dtype=sleek.float32, device="cuda")

    gb = cuda.GraphBuilder()
    nid = gb.add_memcpy_batch_node(
        [d0.data_ptr(), d1.data_ptr(), d2.data_ptr()],
        [s0.data_ptr(), s1.data_ptr(), s2.data_ptr()],
        [64, 64, 64],
    )
    bg = gb.instantiate()
    assert bg.node_summary().get("memcpy_batch") == 1
    bg.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(d0.cpu().numpy(), s0.cpu().numpy())
    np.testing.assert_array_equal(d1.cpu().numpy(), s1.cpu().numpy())
    np.testing.assert_array_equal(d2.cpu().numpy(), s2.cpu().numpy())

    # Update dynamically: swap s0<->s2, set size[1]=0 (disables copy 1 without altering topology!)
    d0.fill_(0.0)
    d1.fill_(999.0)
    d2.fill_(0.0)
    bg.update_memcpy_batch(
        nid,
        [d0.data_ptr(), d1.data_ptr(), d2.data_ptr()],
        [s2.data_ptr(), s1.data_ptr(), s0.data_ptr()],
        [64, 0, 32],
    )
    bg.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(d0.cpu().numpy(), s2.cpu().numpy())
    np.testing.assert_array_equal(d1.cpu().numpy(), np.full(16, 999.0, dtype=np.float32))  # disabled!
    np.testing.assert_array_equal(d2.cpu().numpy()[:8], s0.cpu().numpy()[:8])
    np.testing.assert_array_equal(d2.cpu().numpy()[8:], np.zeros(8, dtype=np.float32))

    # 2. ParameterizedGraph with ctx.memcpy_batch(...) and dynamic sizes (including 0)
    def batch_fn(ctx, a, b, copy_bytes_a, copy_bytes_b):
        oa = ctx.alloc((a.shape[0],), sleek.float32, name="oa")
        ob = ctx.alloc((b.shape[0],), sleek.float32, name="ob")
        ctx.fill(oa, 0.0)
        ctx.fill(ob, 0.0)
        ctx.memcpy_batch([oa, ob], [a, b], [copy_bytes_a, copy_bytes_b])
        return oa, ob

    pg = ParameterizedGraph(batch_fn, chunking="none", name="batch_copy_pg")
    oa, ob = pg(s0, s1, 64, 64)
    cuda.synchronize()
    np.testing.assert_array_equal(oa.cpu().numpy(), s0.cpu().numpy())
    np.testing.assert_array_equal(ob.cpu().numpy(), s1.cpu().numpy())

    # Disable copy 1 dynamically via size=0!
    oa2, ob2 = pg(s2, s1, 32, 0)
    cuda.synchronize()
    assert pg.num_variants == 1
    np.testing.assert_array_equal(oa2.cpu().numpy()[:8], s2.cpu().numpy()[:8])
    np.testing.assert_array_equal(ob2.cpu().numpy(), np.zeros(16, dtype=np.float32))


def test_phase3_cuda135_pdl_edges_conditional_nodes_and_device_updatable():
    # 1. PDL edges via GraphBuilder & CUDAGraph.upgrade_pdl_edges() using a PDL-safe griddepcontrol kernel
    k_add = NativeKernel(PTX_VEC_AFFINE, "vec_add_const")
    k_add_pdl = NativeKernel(PTX_PDL_ADD_CONST, "vec_add_const_pdl")
    buf = sleek.zeros((256,), dtype=sleek.float32, device="cuda")

    gb = cuda.GraphBuilder()
    n0, _ = gb.add_kernel_node(k_add_pdl.func, (1, 1, 1), (256, 1, 1), [("u64", buf.data_ptr()), ("f32", 2.0), ("i32", 256)])
    gb.add_kernel_node(
        k_add_pdl.func,
        (1, 1, 1),
        (256, 1, 1),
        [("u64", buf.data_ptr()), ("f32", 3.0), ("i32", 256)],
        deps=[n0],
        pdl_deps=True,
    )
    bg = gb.instantiate()
    edges = bg.edges()
    assert len(edges) == 1 and edges[0][4] == 1 and edges[0][2] == 1  # PROGRAMMATIC
    bg.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 5.0, dtype=np.float32))

    # Also test CUDAGraph.upgrade_pdl_edges()
    buf.fill_(0.0)
    g = cuda.CUDAGraph()
    with cuda.graph(g):
        k_add_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 4.0, 256], pdl=True)
        k_add_pdl.launch((1, 1, 1), (256, 1, 1), [buf, 6.0, 256], pdl=True)
    g.upgrade_pdl_edges()
    assert any(e["pdl"] for e in g.edges())
    g.replay()
    cuda.synchronize()
    np.testing.assert_array_equal(buf.cpu().numpy(), np.full(256, 10.0, dtype=np.float32))

    # 2. CUDA 13.5 Conditional Nodes (IF/ELSE + SWITCH + WHILE) + Device-Updatable Kernel Node
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not found on PATH for CUDA 13.5 device conditional/update test")

    cu_src = r"""
    #include <cuda_runtime.h>
    #include <stdint.h>

    extern "C" __global__ void set_cond_from_ptr(cudaGraphConditionalHandle h, const int* flag_ptr) {
        cudaGraphSetConditional(h, (unsigned int)(*flag_ptr));
    }

    extern "C" __global__ void dec_while_cond(cudaGraphConditionalHandle h, int* counter_ptr) {
        int c = *counter_ptr;
        if (c > 0) {
            *counter_ptr = c - 1;
            cudaGraphSetConditional(h, (unsigned int)(c - 1 > 0 ? 1 : 0));
        } else {
            cudaGraphSetConditional(h, 0);
        }
    }

    extern "C" __global__ void device_patch_node(
        cudaGraphDeviceNode_t target_node,
        const int* dyn_n_ptr,
        size_t n_param_offset
    ) {
        int n = *dyn_n_ptr;
        unsigned int gx = (unsigned int)((n + 255) / 256);
        cudaGraphKernelNodeUpdate updates[2] = {
            { target_node, cudaGraphKernelNodeFieldGridDim, { .gridDim = dim3(gx, 1, 1) } },
            { target_node, cudaGraphKernelNodeFieldParam, { .param = { &n, n_param_offset, sizeof(int) } } }
        };
        cudaGraphKernelNodeUpdatesApply(updates, 2);
    }

    extern "C" __global__ void target_fill_kernel(float* out, float val, int n) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) out[idx] = val;
    }
    """
    with tempfile.TemporaryDirectory() as td:
        cu_p = Path(td) / "cond_dev_upd.cu"
        cubin_p = Path(td) / "cond_dev_upd.cubin"
        cu_p.write_text(cu_src, encoding="utf-8")
        cap = cuda.get_device_capability()
        arch = f"sm_{cap[0]}{cap[1]}"
        subprocess.run(
            [nvcc, "-std=c++20", f"-arch={arch}", "-cubin", str(cu_p), "-o", str(cubin_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        cubin = cubin_p.read_bytes()

    k_set_cond = NativeKernel(cubin, "set_cond_from_ptr")
    k_dec_while = NativeKernel(cubin, "dec_while_cond")
    k_dev_patch = NativeKernel(cubin, "device_patch_node")
    k_target = NativeKernel(cubin, "target_fill_kernel")

    # 2a. IF / ELSE conditional node (GPU-side dispatch with 0 host re-dispatch!)
    flag_g = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out_g = sleek.zeros((64,), dtype=sleek.float32, device="cuda")
    gb_if = cuda.GraphBuilder()
    _, h_if, bodies_if = gb_if.add_conditional_node("if", num_bodies=2, default_value=0)
    # Set conditional handle BEFORE conditional node executes
    gb_if2 = cuda.GraphBuilder()
    # Root graph: setter -> conditional(if/else)
    n_set, _ = gb_if2.add_kernel_node(
        k_set_cond.func, (1, 1, 1), (1, 1, 1), [("u64", 0), ("u64", flag_g.data_ptr())]
    )
    del gb_if, h_if, bodies_if
    _, h_if, bodies = gb_if2.add_conditional_node("if", num_bodies=2, default_value=0, deps=[n_set])
    bodies[0].add_kernel_node(k_add.func, (1, 1, 1), (64, 1, 1), [("u64", out_g.data_ptr()), ("f32", 11.0), ("i32", 64)])
    bodies[1].add_kernel_node(k_add.func, (1, 1, 1), (64, 1, 1), [("u64", out_g.data_ptr()), ("f32", 22.0), ("i32", 64)])
    bg_if = gb_if2.instantiate()
    # Patch setter's handle param (now that h_if exists)
    bg_if.update_kernel_node(n_set, k_set_cond.func, (1, 1, 1), (1, 1, 1), [("u64", h_if), ("u64", flag_g.data_ptr())])

    # Run with flag=1 -> IF branch (+11.0)
    flag_g.fill_(1)
    out_g.fill_(0.0)
    bg_if.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(out_g.cpu().numpy(), np.full(64, 11.0, dtype=np.float32))

    # Run with flag=0 -> ELSE branch (+22.0), ZERO host graph update!
    flag_g.fill_(0)
    out_g.fill_(0.0)
    bg_if.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(out_g.cpu().numpy(), np.full(64, 22.0, dtype=np.float32))

    # 2a-ii. SWITCH conditional node (3 bodies: 0 -> +10, 1 -> +20, 2 -> +30; out-of-range 99 -> no-op)
    gb_sw = cuda.GraphBuilder()
    n_sw_set, _ = gb_sw.add_kernel_node(
        k_set_cond.func, (1, 1, 1), (1, 1, 1), [("u64", 0), ("u64", flag_g.data_ptr())]
    )
    _, h_sw, sw_bodies = gb_sw.add_conditional_node("switch", num_bodies=3, default_value=0, deps=[n_sw_set])
    for idx_b, val_b in enumerate((10.0, 20.0, 30.0)):
        sw_bodies[idx_b].add_kernel_node(
            k_add.func, (1, 1, 1), (64, 1, 1), [("u64", out_g.data_ptr()), ("f32", val_b), ("i32", 64)]
        )
    bg_sw = gb_sw.instantiate()
    bg_sw.update_kernel_node(n_sw_set, k_set_cond.func, (1, 1, 1), (1, 1, 1), [("u64", h_sw), ("u64", flag_g.data_ptr())])
    for sel, exp_v in ((0, 10.0), (1, 20.0), (2, 30.0), (99, 0.0)):
        flag_g.fill_(sel)
        out_g.fill_(0.0)
        bg_sw.launch()
        cuda.synchronize()
        np.testing.assert_array_equal(out_g.cpu().numpy(), np.full(64, exp_v, dtype=np.float32))

    # 2b. WHILE conditional node: loops exactly 5 times on GPU
    ctr_g = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out_w = sleek.zeros((32,), dtype=sleek.float32, device="cuda")
    gb_w = cuda.GraphBuilder()
    _, h_w, bodies_w = gb_w.add_conditional_node("while", num_bodies=1, default_value=1, assign_default=True)
    n_body, _ = bodies_w[0].add_kernel_node(
        k_add.func, (1, 1, 1), (32, 1, 1), [("u64", out_w.data_ptr()), ("f32", 2.0), ("i32", 32)]
    )
    bodies_w[0].add_kernel_node(
        k_dec_while.func, (1, 1, 1), (1, 1, 1), [("u64", h_w), ("u64", ctr_g.data_ptr())], deps=[n_body]
    )
    bg_w = gb_w.instantiate()
    ctr_g.fill_(5)
    bg_w.launch()
    cuda.synchronize()
    np.testing.assert_array_equal(out_w.cpu().numpy(), np.full(32, 10.0, dtype=np.float32))

    # 2c. Device-Side Batch Parameter Updates (`cudaGraphKernelNodeUpdatesApply`)
    dyn_n_g = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    out_d = sleek.zeros((1024,), dtype=sleek.float32, device="cuda")
    layout = k_target.param_layout()
    n_offset = layout[2][0]  # byte offset of `int n` param via cuFuncGetParamInfo!

    gb_dev = cuda.GraphBuilder()
    n_patch, _ = gb_dev.add_kernel_node(
        k_dev_patch.func,
        (1, 1, 1),
        (1, 1, 1),
        [("u64", 0), ("u64", dyn_n_g.data_ptr()), ("u64", n_offset)],
    )
    _, dev_node = gb_dev.add_kernel_node(
        k_target.func,
        (1, 1, 1),
        (256, 1, 1),
        [("u64", out_d.data_ptr()), ("f32", 42.0), ("i32", 1)],
        deps=[n_patch],
        device_updatable=True,
    )
    assert dev_node != 0
    bg_dev = gb_dev.instantiate()
    bg_dev.update_kernel_node(
        n_patch,
        k_dev_patch.func,
        (1, 1, 1),
        (1, 1, 1),
        [("u64", dev_node), ("u64", dyn_n_g.data_ptr()), ("u64", n_offset)],
    )
    bg_dev.upload()

    # Dynamically update gridDim & `n` ENTIRELY ON THE GPU (no host patching!)
    for dyn_n in (300, 777):
        dyn_n_g.fill_(dyn_n)
        out_d.fill_(0.0)
        bg_dev.launch()
        cuda.synchronize()
        got = out_d.cpu().numpy()
        np.testing.assert_array_equal(got[:dyn_n], np.full(dyn_n, 42.0, dtype=np.float32))
        np.testing.assert_array_equal(got[dyn_n:], np.zeros(1024 - dyn_n, dtype=np.float32))


def test_phase3_tier3_opaque_dual_capture_and_loud_refusal():
    k_aff = NativeKernel(PTX_VEC_AFFINE, "vec_affine")

    # 1. Valid opaque library call (pointer-only variation) -> dual-capture succeeds & patches dynamically
    def good_opaque(ins, outs):
        x, = ins
        y, = outs
        n = x.shape[0]
        k_aff.launch(((n + 255) // 256, 1, 1), (256, 1, 1), [y, x, 5.0, -1.0, n])

    def fn_good(ctx, x):
        y = ctx.alloc((x.shape[0],), sleek.float32, name="y")
        ctx.opaque_call(good_opaque, inputs=[x], outputs=[y], name="good_lib")
        return y

    pg = ParameterizedGraph(fn_good, chunking="none", name="opaque_ok")
    for seed in (1, 2):
        x_np = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
        y_g = pg(sleek.from_numpy(x_np).to("cuda"))
        cuda.synchronize()
        np.testing.assert_allclose(y_g.cpu().numpy(), x_np * 5.0 - 1.0, rtol=1e-5, atol=1e-5)
    assert pg.num_variants == 1

    # 2. Adversarial opaque call with hidden varying scalar -> dual-capture MUST refuse loudly!
    counter = [0]

    def bad_opaque(ins, outs):
        x, = ins
        y, = outs
        counter[0] += 1
        n = x.shape[0]
        k_aff.launch(((n + 255) // 256, 1, 1), (256, 1, 1), [y, x, float(counter[0]), 0.0, n])

    def fn_bad(ctx, x):
        y = ctx.alloc((x.shape[0],), sleek.float32, name="y")
        ctx.opaque_call(bad_opaque, inputs=[x], outputs=[y], name="bad_lib")
        return y

    pg_bad = ParameterizedGraph(fn_bad, chunking="none", name="opaque_bad")
    with pytest.raises(ParameterizationError, match="unexplained parameter byte diff"):
        pg_bad(sleek.zeros((512,), dtype=sleek.float32, device="cuda"))

from _helpers import has_cuda  # noqa: E402

import sleek_ptx  # noqa: E402
from sleek._ptx_runtime import compile_ptx_to_cubin, resolve_target  # noqa: E402

# ---------------------------------------------------------------------------
# 4. Live GPU End-to-End PDL ParameterizedGraph Parity & Edge Upgrade
# ---------------------------------------------------------------------------


def _make_pdl_chain_kernel(target: str, op_name: str, scale: float, bias: float) -> NativeKernel:
    import struct

    def _hx(v: float) -> str:
        return f"0f{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08X}"

    ptx = f"""
.version 8.8
.target {target}
.address_size 64
.visible .entry {op_name}(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_n
) {{
    .reg .pred %p_ok;
    .reg .u32 %r_tid, %r_cta, %r_ntid, %idx, %n;
    .reg .u64 %rd_in, %rd_out, %off;
    .reg .f32 %v;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %idx, %r_cta, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    ld.param.u64 %rd_in, [p_in];
    ld.param.u64 %rd_out, [p_out];
    griddepcontrol.wait;
    setp.ge.u32 %p_ok, %idx, %n;
    @%p_ok bra DONE;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %rd_in, %rd_in, %off;
    ld.global.f32 %v, [%rd_in];
    fma.rn.f32 %v, %v, {_hx(scale)}, {_hx(bias)};
    add.u64 %rd_out, %rd_out, %off;
    st.global.f32 [%rd_out], %v;
DONE:
    griddepcontrol.launch_dependents;
    ret;
}}
"""
    assert sleek_ptx.pdl_lint_text(ptx)["verdict"] == "pass"
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
    assert stats["stack_bytes"] == 0
    return NativeKernel(cubin, op_name)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_r86_parameterized_graph_upgrade_pdl_live_gpu():
    tgt = resolve_target(None)
    k1 = _make_pdl_chain_kernel(tgt, "r86_pdl_s1", 1.5, 0.25)
    k2 = _make_pdl_chain_kernel(tgt, "r86_pdl_s2", 0.5, -0.1)
    k3 = _make_pdl_chain_kernel(tgt, "r86_pdl_s3", 2.0, 0.75)

    def chain(ctx, x):
        n = x.shape[0]
        h1 = ctx.alloc((n,), sleek.float32, name="h1")
        h2 = ctx.alloc((n,), sleek.float32, name="h2")
        out = ctx.alloc((n,), sleek.float32, name="out")
        g = ((n + 255) // 256, 1, 1)
        ctx.launch(k1, grid=g, block=(256, 1, 1), args=[x, h1, n])
        ctx.launch(k2, grid=g, block=(256, 1, 1), args=[h1, h2, n])
        ctx.launch(k3, grid=g, block=(256, 1, 1), args=[h2, out, n])
        return out

    pg_std = ParameterizedGraph(chain, dynamic_dims={0: (0,)}, chunking="none", upgrade_pdl=False, name="std_chain")
    pg_pdl = ParameterizedGraph(chain, dynamic_dims={0: (0,)}, chunking="none", upgrade_pdl=True, name="pdl_chain")

    rng = np.random.default_rng(8601)
    for n_val in (4096, 16384, 65536):
        x_np = rng.standard_normal((n_val,)).astype(np.float32)
        x_g = sleek.from_numpy(x_np).to("cuda")
        y_std = pg_std(x_g)
        y_pdl = pg_pdl(x_g)
        sleek.cuda.synchronize()
        # Exact 0-bit parity between standard graph and PDL-upgraded graph across dynamic shapes!
        assert np.array_equal(y_std.view(sleek.uint32).cpu().numpy(), y_pdl.view(sleek.uint32).cpu().numpy())
        y_ref = ((x_np * 1.5 + 0.25) * 0.5 - 0.1) * 2.0 + 0.75
        np.testing.assert_allclose(y_pdl.cpu().numpy(), y_ref, rtol=1e-5, atol=1e-5)

    d_std = pg_std.to_dict()
    d_pdl = pg_pdl.to_dict()
    assert d_std["variants"][0]["pdl_edges"] == 0, d_std
    assert d_pdl["variants"][0]["pdl_edges"] == 2, d_pdl
    assert "pdl_edges=2" in pg_pdl.explain()
    assert pg_pdl.num_variants == 1  # single graph served 3 dynamic sizes!
