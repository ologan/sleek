<!-- SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->
# PCIe NUMA Locality & Host Affinity (`sleek.numa`)

On multi-socket and multi-die Linux servers (dual-socket Xeon/EPYC hosts, NPS2/NPS4 chiplets, and 8-GPU Blackwell HGX baseboards), each GPU attaches through a PCIe root complex (or NVLink-C2C bridge) to one specific host NUMA domain. When Python threads, pinned staging buffers, or CUDA driver worker threads land on a **remote** NUMA node, every host-to-device (H2D) batch copy, device-to-host (D2H) telemetry read, and checkpoint flush must traverse the inter-socket interconnect (UPI / Infinity Fabric) — cutting effective PCIe bandwidth and adding tail-latency jitter to `CUDAGraph` replay.

`sleek.numa` (Layer 1, stdlib-only on Linux) discovers GPU-to-NUMA topology, probes broken BIOS risers empirically when needed, and binds CPU affinity and memory allocation policy cleanly **before** CUDA initializes.

---

## 1. Why PCIe NUMA Locality Matters

Real multi-GPU and multi-die systems expose four subtle failure modes that naive `numactl --cpunodebind=0` scripts miss:

1. **Transfer-station vs. CPU-offload split (`gpu_feeder` vs. `cpu_offload`):**
   - *`gpu_feeder` ("quiet transfer station", alias `gpu`):* Pins CPUs and pinned-host/RAM allocations to the GPU's closest RAM-bearing NUMA node (and partitions local cores across sibling GPUs sharing one node) so every H2D/D2H DMA transfer stays on the local PCIe root complex without crossing inter-socket links.
   - *`cpu_offload` ("keep GPU node quiet", alias `cpu`):* Runs host-heavy background work (data preprocessing, compilation, evaluation, or host offloading) on **remote** NUMA nodes, excluding GPU transfer-station nodes from both CPUs and RAM whenever remote CPU and RAM-bearing nodes exist so GPU DMA nodes remain uncontended.
2. **Asymmetric & memoryless dies:**
   - Modern chiplet CPUs, CXL expanders, and coherent GPU-memory systems can expose **CPU-only (memoryless) NUMA nodes** (cores with `0 B` local DRAM) or **memory-only NUMA nodes** (DRAM/CXL with zero CPUs).
   - Binding `set_mempolicy` strictly to a memoryless node causes immediate allocation failures. `sleek.numa` separates the target **CPU affinity set** from the target **memory-bearing node set**, selecting the closest RAM-bearing node by ACPI SLIT distance (`/sys/devices/system/node/node<N>/distance`) for `gpu_feeder` and isolating offload CPUs cleanly even when remote compute dies are memoryless.
3. **Multi-GPU rank mapping & sibling core partitioning:**
   - In multi-GPU DDP or tensor-parallel (`TP`) jobs, launching every rank with the same NUMA mask piles all ranks onto socket 0 and starves half the PCIe root complexes.
   - `sleek.numa` resolves each worker's target GPU ordinal (matching `CUDA_VISIBLE_DEVICES` / `SLEEK_CUDA_DEVICE` / explicit `--device` or `device=...`), maps each GPU to its own PCIe-local NUMA domain, and partitions local cores across sibling GPUs that share the same NUMA node (`share_gpu_siblings=True`).
4. **BIOS `-1` risers & missing ACPI `_PXM`:**
   - Workstation motherboards, PCIe switch risers, and virtualized hypervisors frequently report `/sys/bus/pci/devices/<bdf>/numa_node == -1`.
   - Rather than silently guessing node `0` (which can be the wrong socket half the time), `sleek.numa` detects `-1` explicitly, measures real pinned H2D/D2H bandwidth and small-packet latency across every RAM-bearing NUMA node (`sleek numa probe`), and persists the verified host profile to `~/.config/sleek/numa.json` (or `$SLEEK_NUMA_CONFIG`) via `sleek numa init`.

---

## 2. CLI Quickstart (`sleek numa`)

Inspect your host's GPU-to-NUMA topology first without mutating process state (no `numactl` binary required — `sleek numa` invokes `sched_setaffinity` and Linux `set_mempolicy(2)` directly):

```bash
# 1. Inspect detected NUMA nodes, memoryless dies, GPUs, current affinity, and recommended placements
sleek numa show

# 2. Measure pinned HtoD/DtoH bandwidth & latency across RAM-bearing NUMA nodes (essential when sysfs reports -1)
sleek numa probe --size-mb 32 --reps 16

# 3. Generate and persist ~/.config/sleek/numa.json (probes GPUs unless --no-probe is passed)
sleek numa init

# 4. Apply CPU + memory policy directly and exec a command BEFORE Python/CUDA start
sleek numa exec --role gpu --device 0 -- python train.py
sleek numa exec --role gpu --device 1 -- sleek serve /path/to/model --port 8000
sleek numa exec --role cpu -- python preprocess_shards.py
```

Running via `sleek numa exec --role gpu|cpu -- ...` is the cleanest option for multi-threaded workloads because CPU and memory affinity are inherited by the Python interpreter, OpenBLAS/NumPy thread pools, and the CUDA driver's internal background threads from process entry.

---

## 3. Python API & Environment Activation

### Zero-Code Activation (`SLEEK_NUMA_AUTO`)

Export `SLEEK_NUMA_AUTO` in your job environment (`1`/`true`/`on`, `gpu`/`gpu_feeder`, `cpu`/`cpu_offload`, or `0`/`off` to disable) so Sleek's `auto_configure()` applies your saved `~/.config/sleek/numa.json` (or live topology plan) before CUDA initializes:

```bash
SLEEK_NUMA_AUTO=1 python train.py
SLEEK_NUMA_AUTO=cpu python preprocess_shards.py
```

### Explicit Startup Binding (`sleek.numa.apply`) & `ag.Trainer(..., numa_bind=...)`

Call `sleek.numa.apply(device=0, role="gpu_feeder")` early in process startup — **before** initializing CUDA or allocating pinned staging buffers — or pass `numa_bind=True` to `sleek.autograd.Trainer(...)`:

```python title="Needs a GPU"
import numpy as np
import sleek
import sleek.numa
import sleek.autograd as ag

# Bind CPU + Linux set_mempolicy to GPU 0's PCIe-local transfer-station NUMA node before CUDA init
binding = sleek.numa.apply(device=0, role="gpu_feeder")

rng = np.random.default_rng(0)
M, D = 32, 32
w = sleek.from_numpy((rng.standard_normal((D, D)) * 0.1).astype(np.float32)).to("cuda")

trainer = ag.Trainer(
    lambda x, w: ag.mean_all(ag.linear(x, w)),
    params={"w": w},
    batch_specs={"x": ((M, D), "float32")},
    lr=1e-2,
    numa_bind=True,
)
loss = trainer.step({"x": (rng.standard_normal((M, D)) * 0.5).astype(np.float32)})
assert np.isfinite(loss) and binding.placement.role == "gpu_feeder"
```

| Entry Point | When to Use |
| --- | --- |
| `sleek numa exec --role gpu\|cpu -- <cmd>` | Preferred for CLI launches, distributed launchers, and `sleek serve` so all threads inherit affinity before `libcuda` loads (zero `numactl` dependency). |
| `SLEEK_NUMA_AUTO=1\|gpu\|cpu` | Zero-code opt-in for existing training or preprocessing scripts without modifying Python source (`SLEEK_NUMA_CONFIG` overrides `~/.config/sleek/numa.json`). |
| `sleek.numa.apply(device=..., role=..., memory_policy=..., strict=...)` | Explicit programmatic control inside custom Python drivers (`memory_policy` in `{"bind", "preferred", "interleave", "default"}`; returns `AppliedNumaBinding`). |
| `sleek.numa.detect_topology()` / `plan_for_device(...)` / `benchmark_transfers(...)` | Read-only inspection, placement planning, and empirical HtoD/DtoH bandwidth probing. |
| `ag.Trainer(..., numa_bind=...)` | Opt-in binding wired directly into `sleek.autograd.Trainer` (compatible with `locality_domain` and `green_ctx`). |

---

## 4. Containers, cgroups, & Non-Linux Behavior

`sleek.numa` is designed to fail loudly on invalid user arguments (and when `strict=True`) while degrading predictably in restricted container and non-Linux environments:

- **cgroup CPU & memory masks (Docker, Kubernetes, Slurm, Modal):** Before applying affinity, Sleek intersects its target NUMA CPU mask with the process's current allowed affinity (`os.sched_getaffinity(0)`) and intersects target memory nodes with `current_mems_allowed()` (`/proc/self/status` `Mems_allowed`). If a container confines a worker to a subset of cores or memory nodes, Sleek never attempts to bind outside the allowed mask and records any intersection or disjoint-set warning on `AppliedNumaBinding.warnings`.
- **Seccomp-restricted `set_mempolicy(2)`:** Default Docker/Kubernetes seccomp profiles frequently deny `set_mempolicy` with `EPERM`. By default (`strict=False`), CPU affinity still applies where permitted and Sleek records the exact `errno` warning in `AppliedNumaBinding.warnings` rather than crashing training jobs; pass `strict=True` (or `--strict` to `sleek numa exec`) to roll back CPU affinity and raise `OSError` instead.
- **Single-NUMA-node workstations:** On consumer/workstation Blackwell hosts with a single NUMA node (`node0`), `sleek.numa.apply()` completes in microseconds and reports single-node locality cleanly.
- **Non-Linux platforms (macOS, Windows, BSD):** Linux sysfs and `set_mempolicy(2)` syscalls are skipped cleanly; `sleek.numa` remains safe to import on all platforms (`detect_topology()` and `apply(strict=False)` record platform warnings without failing) so CPU-only cross-compilation workflows (`sleek build`, `sleek explain`, `sleek audit`) stay portable.
