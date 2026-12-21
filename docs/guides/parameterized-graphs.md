<!-- SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->
# Parameterized Dynamic-Shape CUDA Graphs & CUDA 13.5 Features

Traditional CUDA graphs require static shapes, static buffer addresses, host/device input copies into pinned slots, and isolated private memory pools that fragment VRAM and slow cold-start bucket capture.

`sleek.graph.ParameterizedGraph` solves **both dynamic pointers and dynamic shapes** natively across Sleek's Rust driver core (`crates/sleek-native`) and pure-Python symbolic tracer (`python/sleek/graph/`), accelerated by **CUDA 13.5** graph APIs (with graceful optional `dlsym` fallback on CUDA 12.x / 13.0–13.4 drivers).

---

## Core Architecture

1. **Symbolic Host-Side Tracing (`SymInt`, `SymPtr`, `SymTensor`, `SymFloat`):**
   - Captures a single symbolic graph with concrete hints while emitting two outputs:
     - **Guards** (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `DivisibleBy`, `PtrAligned`, `Int32Bounds`, `PinnedPtrEq`), and
     - **Symbolic Update DAGs** compiled to flat two-phase bytecode (`SymExprProgram`) in Rust.
   - **Strict Unsafe-Concretization Detector (`strict_trace=True`):** silently reading `int(sym)`, `range(sym)`, or `sym_tensor.data_ptr()` raises `UnsafeConcretizationError` unless explicitly guarded (`ctx.guard_int(x)`) or pinned (`address_pinned=True`).
   - **Meta-Function Isolation (`LocalDispatchScope` / `local_dispatch`):** kernel-local dispatch checks (e.g., vectorized 16-byte vs scalar fallback) switch a single node's `CUfunction` in Rust without invalidating the top-level graph variant, preventing $2^K$ graph cache explosion.
2. **Three-Tier Multi-Backend Kernel Integration:**
   - **Tier 1 (`NativeKernel`, `ctx.copy`, `ctx.fill`, `ctx.memcpy_batch`):** direct PTX/cubin kernels loaded via `cuModuleLoadData` + `cuFuncGetParamInfo` record symbolic grid/block/smem/args with zero reverse-engineering.
   - **Tier 2 (`ctx.call_kernel` — Sleek `@kernel` / CuTe-DSL & Triton hooks):** automatically extracts alignment (`align`) and divisibility (`extents.multiple`) guards from `kernel.manifest`, verifies parameter offsets via `cuFuncGetParamInfo`/`cuKernelGetParamInfo`, and patches **128-byte Blackwell/Hopper TMA `CUtensorMap`** descriptors safely via NVIDIA's official `cuTensorMapReplaceAddress`. External JITs plug in via `sleek.graph.register_kernel_parameterizer(...)`.
   - **Tier 3 (`ctx.opaque_call` — cuBLAS / cuDNN / FlashInfer):** opt-in specialization on `(sizes, strides, alignment)` using Rust `dual_capture_diff` byte-diffing across disjoint probe allocations. Any unexplained differing byte raises `ParameterizationError` loudly.
3. **Rust Fast Path (`NativePatchExecutor`) & Latency Hiding:**
   - Evaluates guards in nanoseconds in Rust.
   - Allocates pure intermediates in **one** liveness-planned contiguous arena (`memory_mode="liveness_arena"`, 512-byte aligned interval coloring; zero intermediate Python `Tensor` objects!) or Sleek's stream-ordered caching pool (`memory_mode="caching_allocator"`), freeing pure intermediates asynchronously on the stream after `cuGraphLaunch`.
   - Releases all capture probe tensors immediately after tracing so graphs never pin dead probe VRAM.
   - **Progressive Runtime Graph Chunking (`chunking="auto"`):** splits graphs with `>= 12` ops into geometric chunks (`4 -> 8 -> 16 -> ...`) so early GPU execution hides CPU patching of later chunks on cold streams.
   - **Post-Launch `Tensor` Wrapping:** output `sleek.Tensor` wrappers are constructed *after* `cuGraphLaunch` returns.
4. **Alignment & Distributed `StaticAddress` Invariants:**
   - Every Sleek device allocation guarantees `>= 256 B` base alignment (exceeding 16 B TMA and 32 B Blackwell/Rubin vector types).
   - Mark NCCL/NVSHMEM/RDMA-registered buffers with `sleek.empty(..., address_pinned=True)` or `t.pin_address()` so `ParameterizedGraph` emits a `PinnedPtrEq` guard and never rewrites their device address.

---

## Quick Example

```python title="Needs a GPU"
import sleek
from sleek.graph import ParameterizedGraph

def pipeline(ctx, x):
    n = x.shape[0]
    h = ctx.alloc((n,), sleek.float32, name="hidden")
    out = ctx.alloc((n,), sleek.float32, name="out")
    ctx.copy(h, x)
    ctx.copy(out, h)
    return out

pg = ParameterizedGraph(
    pipeline,
    dynamic_dims={0: (0,)},
    memory_mode="liveness_arena",
    chunking="auto",
)

# One symbolic capture handles arbitrary unbucketed lengths & fresh input addresses
for n in (37, 128, 333, 1024, 4097):
    y = pg(sleek.zeros((n,), dtype=sleek.float32, device="cuda"))

print(sleek.explain(pg))
```

---

## CUDA 13.5 Native Graph APIs (`sleek.cuda`)

Inspect driver and graph feature availability anytime via `sleek doctor` or Python:

```python title="Needs a GPU"
import sleek.cuda as sc

print(sc.driver_version())       # e.g. (13, 5)
print(sc.graph_capabilities())   # memcpy_batch, conditional_nodes, pdl_edges, device_updatable_nodes, ...
```

- **Batched 1D Copy Nodes (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`):** `sc.memcpy_batch(dsts, srcs, sizes)` captures natively (and routes legacy-NULL stream `0` calls through a lazily created `CU_STREAM_DEFAULT` blocking stream to satisfy CUDA 13.5's non-NULL stream requirement while preserving stream-0 ordering), or construct/update explicitly with `GraphBuilder.add_memcpy_batch_node(...)` / `BuiltGraph.update_memcpy_batch(...)` (setting `sizes[i] = 0` disables copy `i` without altering topology). Used automatically by `sleek.autograd.Trainer._load_batch_gpu()` when loading `>= 2` contiguous CUDA batch tensors.
- **Conditional Nodes (`IF`/`ELSE`, `SWITCH`, `WHILE`) & Zero-`nvcc` Helpers:** `GraphBuilder.add_conditional_node(kind, num_bodies, default_value)` + `GraphBuilder.add_child_graph_node(child)` compose arbitrary captured `CUDAGraph`s inside GPU-driven conditional loops. High-level pure-PTX helpers (`sleek.graph.build_while_graph`, `sleek.graph.build_decode_while_graph`) bind `.extern .func cudaGraphSetConditional` directly via `cuModuleLoadData` with zero `nvcc`, powering single-launch zero-overshoot EOS decode in `sleek.models.CausalLM.generate(..., use_while_graph=True)`. Note: legacy `CU_GRAPH_NODE_TYPE_MEMCPY` nodes inside a `WHILE` child graph trigger a driver segfault in `cuGraphInstantiateWithFlags` on CUDA 13.5 `620.x`; `WhileGraphRunner` refuses them loudly before instantiation (use `sc.memcpy_batch(...)` or `graph.replay_n(count)` instead).
- **Programmatic Dependent Launch (PDL) Edge Data:** `GraphBuilder.add_kernel_node(..., pdl_deps=True)`, `GraphBuilder.add_edge(u, v, pdl=True)`, `CUDAGraph.edges()`, and `CUDAGraph.upgrade_pdl_edges()` (opt-in; consumer kernels must execute `griddepcontrol.wait` before reading producer global writes — enforced automatically in `CausalLM.capture_decode_graph()`).
- **Device-Updatable Kernel Nodes:** `GraphBuilder.add_kernel_node(..., device_updatable=True)` returns the `cudaGraphDeviceNode_t` handle for GPU-side `cudaGraphKernelNodeUpdatesApply`.
- **Tier-2 `CompiledAttention` & `Trainer(post_step_fn=...)`:** `GraphTrace.call_attention(compiled_attn, q, k, v, score_bias=..., key_mask=...)` parameterizes multi-block zero-copy attention stacks (including Triangle Attention) inside `liveness_arena`. `sleek.autograd.Trainer(..., post_step_fn=...)` folds custom post-optimizer ops (such as `nGPT` hyperspherical weight retractions) into the single training `CUDAGraph` under a named `post_step` region.
- **Capture-Safe Deferred Teardown:** Synchronising Rust `Drop` paths (`CUDAGraph`, `BuiltGraph`, `NativeKernel`, `NativePatchExecutor`, `GraphBuilder`, `VmmArena`) defer `cuModuleUnload` / `cuCtxSynchronize` / `cuGraphExecDestroy` while any stream capture is active so Python cyclic GC never triggers `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`.

---

## Measured RTX 5070 Ti (CUDA 13.5, Driver `620.85.02`) Summary

Reproduce with `python scripts/bench_r79_cuda135_graphs.py` and `python scripts/bench_r80_cuda135_integration.py`:

| Benchmark | Result |
|---|---|
| **Rotating-pool BF16 TMA SwiGLU MLP (`512×1024×2048`, L2 flushed)** | Sleek eager `500.7 µs` \| PyTorch eager `150.8 µs` \| `torch.compile` `221.9 µs` (`2.37 s` cold) \| `reduce-overhead` `233.5 µs` (`1.53 s` cold) → **Sleek `ParameterizedGraph`: `116.9 µs` (`4.28×` vs eager, `2.00×` vs `reduce-overhead`, `7.4 ms` capture, `6.7 µs` for 9 TMA patches, `0`-bit diff)** |
| **SmolLM2-135M / MobileLLM-R1-140M 1-launch `WHILE` decode** | `1,309 tok/s` (`+3.9%` PDL, `212` PDL edges) & `1,546 tok/s` (`+2.4%` PDL, `107` PDL edges); **early-EOS `1.55×` & `1.61×` faster** than `k_replay=8` (`0` overshoot); **`2.13×`–`2.19×` faster** than eager 64-tok |
| **`nGPT` 2-layer training step (`post_step_fn` + `MEMCPY_BATCH`)** | 16 eager retracts `7.220 ms` (`369` nodes) → **single-graph `post_step_fn` `5.753 ms` (`385` nodes, `1.25×`, `712k tok/s`)**; 5-tensor batch load `33.04 µs` → **`26.30 µs` (`1.26×`)** |
| **6-block zero-copy Triangle Attention (`ParameterizedGraph`)** | `41.50 MiB` → **`16.25 MiB` arena (`-60.8%`, `3` colours)**; `1.258 ms` → **`1.124 ms` (`1.12×`, `7.51 µs` patch, `0`-bit diff)** |
| **Mixed graph + eager peak VRAM (12 × 4 MiB chain)** | Static graph `68.0 MiB` → `caching_allocator` `56.0 MiB` → **`liveness_arena` `24.0 MiB` (`-64.7%` peak; arena `8.0` vs `44.0 MiB`, `-81.8%`)** |
| **Host patching vs VMM remap** | `cuGraphExecKernelNodeSetParams_v2`: `1.47–1.60 µs/node` (`15.95 µs` @ 10, `149.2 µs` @ 100) vs VMM 4 MiB remap `148.1 µs` |
| **9-length cold-stream sweep (24 ops, `T=64..2048`)** | Bucketed static (5 buckets, `14.2%` padding waste): `1,070.5 µs` → PG monolithic: `1,151.5 µs` → **PG progressive chunks `[4,8,12]`: `1,013.6 µs` (`1` variant, `0%` padding, `24.8 µs` Rust patch)** |
| **CUDA 13.5 `MEMCPY_BATCH` (32 copies, 16 disabled via `size=0`)** | Single-call update `20.64 µs` (`0.65 µs/copy`), GPU exec `14.58 µs` |
| **Dynamic `N=4096` launch+sync** | Device-resident (0 updates) `7.44 µs` \| GPU `cudaGraphKernelNodeUpdatesApply` `9.45 µs` \| Host Rust `SetParams` `10.04 µs` |
| **PDL Graph Edges (15 upgraded)** | Default edges `12.62 µs` → **PDL edges `10.41 µs` (`1.21×` faster)** |
| **Tier 3 cuBLAS (`torch.matmul`) dual-capture** | PASS (`1` variant, `10.55 µs` patch, zero unexplained bytes) |
