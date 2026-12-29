<!-- SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->
# CUDA 13.4 & 13.5 in Sleek: Locality Domains, Green Contexts, Unified Graphs, and PTX ISA 9.5

Modern NVIDIA GPUs — dual-die Blackwell (B200/B300) and multi-partition Vera Rubin — are no longer flat uniform SM arrays. Compute (SMs) and memory (HBM/DRAM partitions) live in numbered **locality domains** (`0..N-1`). CUDA 13.4 and 13.5 tie spatial locality directly into Green Contexts, stream-ordered memory pools, VMM allocations, CUDA Graphs, and PTX ISA 9.5.

Rather than bolting on parallel APIs, Sleek integrates these capabilities into its existing runtime primitives around **one cohesive abstraction**: a `sleek.cuda.GreenContext` represents a spatial execution slice of the GPU (isolated SMs + balanced workqueues + matching localized memory pool) that composes directly with `Stream`, `Tensor`, `Arena`, `VmmArena`, `CUDAGraph`, `ParameterizedGraph`, `GraphBuilder`, and Perfetto traces.

---

## 1. Unified Spatial Architecture

| Concept | Raw CUDA 13.5 Driver API | Sleek Unified API |
|---|---|---|
| Topology & uniform vs supplemental-SM discovery | `cuDeviceGetAttribute(149, 157)` + `cuDeviceGetDevResource` + `cuDevSmResourceSplit(NULL, ...)` | `sleek.cuda.locality_info()` (with `.explain()`) & `sleek doctor` |
| Spatial SM slicing + balanced workqueues | `cuDevSmResourceSplit` + `cuDevResourceGenerateDesc` + `cuGreenCtxCreate` | `sleek.cuda.partition_by_locality(mode="uniform"\|"max")` & `sleek.cuda.split_sms(...)` |
| Localized stream | `cuGreenCtxStreamCreate` | `gc.stream()` (standard `sleek.cuda.Stream` retaining `Arc<GreenCtxOwner>`) |
| Localized memory pool & tensors | `cuMemPoolCreate(DEVICE_LOCALITY_DOMAIN)` + `cuMemAllocFromPoolAsync` | `sleek.cuda.MemoryPool(locality_domain=d)`, `gc.empty(...)`, `sleek.empty(..., locality_domain=d)` |
| Localized parameter / VMM arenas | `cuMemCreate(DEVICE_LOCALITY_DOMAIN)` | `sleek.Arena(..., locality_domain=d)`, `gc.arena(...)`, `sleek.cuda.VmmArena(..., locality_domain=d)` |
| Fork/join localized CUDA Graph | Manual fork/join events across green streams inside capture | `sleek.cuda.fork_join(...)` inside `with sleek.cuda.graph(g):` |
| Dynamic-shape localized graph | — | `ParameterizedGraph(fn, green_ctx=gc, check_locality=True)` |
| Cross-domain mismatch check | `cuPointerGetAttribute(22)` | `sleek.cuda.audit_locality(stream, tensors, strict=True)` -> `LocalityMismatchError` |
| Unified in-place graph updates | `cuGraphExecNodeSetParams` + `cuGraphNodeSetEnabled` | `BuiltGraph.update_{kernel_node,memcpy_batch,memcpy_1d,memset_1d,child_graph,event_record,event_wait}` + `set_node_enabled` |
| Multi-lane profiling | Nsight Perf / NVTX + Perfetto | `CUDAGraph.export_chrome_trace(...)` (per-Green-Context `tid` swimlanes) + enriched `nvtx_range` |

### Uniform vs. Maximum (Supplemental SMs) Partitioning

- `partition_by_locality(mode="uniform")` pins every locality domain to its guaranteed uniform SM count (`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT`) for predictable latency and uniform grid sizing.
- `partition_by_locality(mode="max")` adds `CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS` so every domain claims 100% of its available SMs, including supplemental SMs, even if resulting partitions have unequal SM counts.

### Single-Domain Desk GPUs vs. Multi-Domain Server GPUs

Per `cuda.h` (`CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID`), on single-locality-domain GPUs (e.g., RTX 5070 Ti, `LOCALITY_DOMAIN_COUNT = 1`), pools and allocations targeting `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` with `localityDomainId = 0` succeed and behave as full-device allocations, while `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL)` returns `-1`. Sleek tracks **both**:
- `tensor.locality_domain`: the requested domain ID (enabling cross-domain bug detection via `audit_locality` even on single-domain workstation GPUs before cloud deployment), and
- `tensor.driver_locality_domain`: the live hardware ordinal reported by the CUDA driver (`-1` on single-domain/unlocalized allocations, `0..N-1` on multi-domain GPUs).

### GPC Co-Scheduled Alignment Guardrail

On GPUs whose GPC SM counts are not evenly divisible by `smCoscheduledAlignment` (for example, RTX 5070 Ti has 70 SMs across 6 GPCs with `smCoscheduledAlignment = 8`, so strict co-scheduled grouping fits `6 × 8 = 48` SMs without backfill), requesting `[32, 32]` with `coscheduled_sm_count=8, backfill=False` returns `CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION (915)`. Sleek defaults `coscheduled_sm_count=0`, surfaces `discover_sm_split(...)`, and emits an actionable error pointing directly to `coscheduled_sm_count=0` or `backfill=True`.

### CUDA 13.5 `cuCtxFromGreenCtx` Guardrail for Dynamic Graph Updates

Live testing on CUDA 13.5 silicon revealed two subtle driver rules when updating instantiated graph nodes captured inside a Green Context:
1. Legacy `cuGraphExecKernelNodeSetParams_v2` rejects Green-Context-captured kernel nodes (`CUDA_ERROR_INVALID_VALUE`).
2. Even unified `cuGraphExecNodeSetParams` returns `CUDA_ERROR_INVALID_CONTEXT (201)` unless `cuCtxFromGreenCtx` has materialized the `CUcontext` view of that `CUgreenCtx` handle, and rejects memcpy/memset/event updates if the node's original Green Context handle is overwritten with the primary context.

Sleek eliminates both traps automatically inside `crates/sleek-native/src/driver/` (`locality.rs`, `graph_nodes.rs`) by calling `cuCtxFromGreenCtx` once inside `green_ctx_create(...)`, migrating kernel/memcpy/memset/child-graph/event updates to unified `cuGraphExecNodeSetParams`, and preserving each node's original `CUcontext` / `CUgreenCtx` via `preserve_node_ctx(...)`.

### Live Verified Three-GPU Results (RTX 5070 Ti, B200, B300)

Measured via `showcases/10-locality-green-graphs/run.py` (RTX 5070 Ti) and `scripts/run_r89_modal_b200_b300.py` (`results/modal/r89_cuda135_{b200,b300}.json`, portable `sm_100f` cubins running zero-recompile on both B200 and B300):

| Metric | RTX 5070 Ti (`sm_120a`) | NVIDIA B200 (`sm_100a`) | NVIDIA B300 (`sm_103a`) |
|---|---|---|---|
| CUDA driver / capabilities active | `13.5` (`17/17`) | `13.5` (`17/17`) | `13.5` (`17/17`) |
| Hardware locality domains (`LOCALITY_DOMAIN_COUNT`) | `1` | **`2`** | **`2`** |
| `partition_by_locality(mode="uniform")` | `[70]` SMs | **`[70, 70]`** SMs | **`[70, 70]`** SMs |
| `partition_by_locality(mode="max")` (`SUPPLEMENTAL_SMS`) | `[70]` SMs | **`[76, 72]`** SMs (148/148) | **`[74, 74]`** SMs (148/148) |
| `gpudirect_rdma_localized` (attr 161) | `False` | **`True`** | **`True`** |
| Hardware `driver_locality_domain` (pool/tensor/VMM) | `-1` (1-domain) | **`0` / `1`** | **`0` / `1`** |
| Fork/join graph retained locality on regular stream | `16` vs `48` SMs (disjoint) | **`32` (dom 0) vs `56` (dom 1)** | **`32` (dom 0) vs `56` (dom 1)** |
| Noisy-neighbor latency: monolithic vs GreenContext (median) | `144.42 → 11.81 µs` (**12.23×**) | `209.15 → 8.58 µs` (**24.38×**) | `202.69 → 8.96 µs` (**22.62×**) |
| Noisy-neighbor latency: monolithic vs GreenContext (p95) | `146.56 → 13.47 µs` (**10.88×**) | `210.91 → 9.73 µs` (**21.68×**) | `203.68 → 9.73 µs` (**20.93×**) |
| `ParameterizedGraph(green_ctx)` retained SMs (1 variant) | `16/16` SMs | `32/32` SMs (die 0) | `32/32` SMs (die 0) |
| PTX 9.5 1-op `.2pi` vs `rad` (`N=2M`, `0 B` spills) | `11.74` vs `11.74 µs` (`max_err=3.28e-7`) | `6.78` vs `6.86 µs` (`max_err=3.28e-7`) | `6.21` vs `6.26 µs` (`max_err=3.28e-7`) |
| PTX 9.5 32-op SFU `.2pi` vs `rad` (`N=2M`, `0 B` spills) | `44.29` vs `44.89 µs` (`1.014×`) | `31.45` vs `31.90 µs` (`1.014×`) | `30.37` vs `30.81 µs` (`1.014×`) |
| PTX 9.5 `atom.cas.relaxed.gpu.{b16,b128}` | PASS (`0 B` spills) | PASS (`0 B` spills) | PASS (`0 B` spills) |

---

## 2. Empirical PTX ISA 9.5 Capability Matrix (`ptxas 13.5.79`)

Verified directly against `ptxas V13.5.79` (CUDA 13.5.0) across Blackwell and next-generation targets:

| PTX ISA 9.5 Feature | Exact PTX Syntax | `sm_120a` | `sm_100f` / `sm_100a` | `sm_103f` / `sm_103a` | `sm_107a` | Notes |
|---|---|---|---|---|---|---|
| Locality domain special registers | `%locality_domain_id`, `%locality_domain_supplemental_sm` | Yes | Yes | Yes | Yes | Exposed in `sleek.dsl.arch` (`has_ptx95_locality_sregs`) and tracked by `sleek-ptx` |
| Cycle-based fast trig (`.2pi`) | `sin.approx.2pi.ftz.f32`, `cos.approx.2pi.ftz.f32` | Yes | Yes | Yes | Yes | `.ftz` modifier is mandatory; avoids `2*pi` scale in RoPE/phase kernels |
| 16-bit atomic CAS with scope/order | `atom.cas.<sem>.<scope>.b16` | Yes | Yes | Yes | Yes | `has_atom_b16` |
| 128-bit atomic CAS/EXCH with scope/order | `atom.{cas,exch}.<sem>.<scope>.b128` (`.reg .b128`) | Yes | Yes | Yes | Yes | `has_atom_b128`; uses `.reg .b128`, not paired `.u64` vectors |
| Restricted bulk wait | `cp.async.bulk.wait_group.sync_restrict::proxy::async` | Yes | Yes | Yes | Yes | Recognized by `sleek-ptx` `fence_lint` |
| Trace mark | `trace.mark <imm>` | No | No | No | Yes | Next-gen (`sm_107a+`); fingerprinted by `sleek-ptx` |
| 1-byte atomics & FP32/FP64 atomic min/max | C++ / CCCL / NVCC compiler lowerings | Lowered | Lowered | Lowered | Lowered | Not raw PTX 9.5 `atom.{b8,min.f32}` opcodes; lowered by CUDA C++ / CCCL |

---

## 3. `sleek-ptx`, CompileIQ ACFs, and Cluster/MPS Boundaries

- **Human-readable ELF symbols (`cuobjdump --dump-elf-symbols`):** `sleek_ptx.inspect_symbols(path)` and `sleek-ptx symbols FILE` parse CUDA 13.5's human-readable symbol tables (`FUNC GLOBAL DEFAULT ENTRY ...`, reserved SMEM symbols) alongside `sleek-ptx sass --symbols`.
- **CompileIQ Advanced Controls Files (`--apply-controls`):** Both `compile_ptx_to_cubin(..., acf_path=...)` and `sleek.dsl` (`SLEEK_PTXAS_ACF=/path/to/controls.acf`) pass `--apply-controls=<path>` to `ptxas`. In accordance with Sleek Law #5 (no silent plan drift), missing ACF files fail loudly (`FileNotFoundError`), and the ACF file's SHA-256 digest is folded into both the cubin cache key and `toolchain_signature()`.
- **MPS Weighted Timeslicing, cgroup-v2 Routing, Confidential Computing, and PCIe P2P:** These are cluster/host-administrator controls configured outside a single Python process. `sleek.cuda.locality_info()` and `sleek doctor` inspect and report active MPS (`CUDA_MPS_PIPE_DIRECTORY`, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), `CUDA_VISIBLE_DEVICES`, hardware locality domains, and `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_LOCALIZED_MEMORY_SUPPORTED` so users can immediately verify their process's partition state.
- **Vera Rubin Forward-Readiness:** Sleek's driver constants already track `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 6` (`crates/sleek-native/src/driver/ffi.rs`; a Rubin DSMEM-locality cluster scheduling policy is not wired yet), and `sleek-ptx` fingerprints `trace.mark`, `fabric.*`, and `tensormap.query` so multi-die Rubin GPUs drop straight into the exact same `GreenContext` + `fork_join` + `ParameterizedGraph` model.
