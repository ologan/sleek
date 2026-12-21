# Showcase 10 — CUDA 13.5 Locality Domains, Green Contexts, Fork/Join Graphs, and PTX ISA 9.5

Zero-PyTorch (`SLEEK_DSL_BLOCK=torch`) end-to-end demonstration of Sleek's unified spatial partitioning stack on CUDA 13.5:

1. **Locality & SM Discovery (`sleek.cuda.locality_info`)**: queries `LOCALITY_DOMAIN_COUNT`, `LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT`, GPC co-scheduled alignment, and uniform vs supplemental SMs via `cuDevSmResourceSplit(NULL, ...)`.
2. **Cohesive `GreenContext` Slices**: pairs isolated SM partitions with balanced hardware workqueues (`CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED`) and localized `MemoryPool` / `Arena` allocations (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`).
3. **Retained-Locality Fork/Join `CUDAGraph`**: captures parallel branches across localized green-context streams, replays the instantiated graph on a **separate non-green stream**, and proves disjoint `%smid` execution using PTX ISA 9.5 `%locality_domain_id` and `%locality_domain_supplemental_sm`.
4. **Tail-Latency Isolation A/B**: measures a latency-sensitive branch running concurrently with a compute-heavy noisy neighbor on isolated Green Contexts vs a shared monolithic primary context.
5. **PTX ISA 9.5 Cycle-Based Trig (`.2pi`)**: benchmarks `sin.approx.2pi.ftz.f32` / `cos.approx.2pi.ftz.f32` against radian-multiply trig with `0 B` spills.
6. **Multi-Lane Perfetto Trace**: exports per-Green-Context swimlanes via `CUDAGraph.export_chrome_trace`.

## Run

```bash
SLEEK_DSL_BLOCK=torch python showcases/10-locality-green-graphs/run.py
```
