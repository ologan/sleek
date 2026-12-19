# Showcase 3: Single-CUDA-Graph Dynamic Top-k MoE

**One command, from an installed Sleek wheel (zero PyTorch):**

```bash
python3 showcases/03-dynamic-moe/run.py
```

For CPU-only planning and `sm_100f` readiness checks (Steps 1 and 3 without a GPU):

```bash
python3 showcases/03-dynamic-moe/run.py --cpu-only
```

## What It Demonstrates

1. **Declarative 5-Block MoE `StepGraph` & Static Slab Packing (`sleek.graph`):**
   Declares a 5-block dynamic Top-k MoE forward+backward step (`router`, `topk_route`, `permute_in`, `expert_ffn`, `unpermute_combine`) at `T=4096, C=768, F=1536, E=64, K=2`, runs `plan.verify_no_overlap()` and `check_step_graph_budget(...)`, and prints exact transient slab memory savings in MiB and percent.
2. **Single-CUDA-Graph Dynamic Top-k MoE FFN — BF16 and MXFP8 (`sleek.algorithms` + `sleek.hosted`):**
   Captures the full dynamic-capacity Top-k MoE forward+backward pass (`T=256, C=128, F=256, E=16, K=2`) into one `sleek.cuda.CUDAGraph` with zero PyTorch ops, zero host synchronizations inside the graph, and zero atomics:
   - Device routing via `sleek.algorithms`: `batched_topk(..., index_dtype=sleek.int32)` → `radix_sort` → inverse permutation `radix_sort` → `histogram` → exclusive `scan`.
   - Grouped expert GEMMs via `sleek.hosted.kernel`: `grouped_bf16_{gemm,relu2,dgrad,wgrad}` (BF16) and `grouped_mx8_{gemm,relu2}` + `moe_quantize_rows_flat` (MXFP8).
   - Replays 3 distinct dynamic routing seeds (`101`, `202`, `303`), asserts that expert token counts mutate on every replay and that all 5 output/gradient tensors (`y`, `dx`, `dw_router`, `dw_up`, `dw_down`) have `0` differing bytes vs eager execution, measures median replay latency (`ms`), and prints deterministic SHA-256 digests (`SHOWCASE_03_BF16_DIGEST=...` and `SHOWCASE_03_MX8_DIGEST=...`).
3. **Datacenter Blackwell (`sm_100f`) `tcgen05` Readiness Table (CPU):**
   Plans and emits all 7 shipped `grouped_*` catalog kernels (`grouped_bf16_{dgrad,gemm,relu2,wgrad}`, `grouped_mx8_{gemm,relu2,wgrad}`) for `target="sm_100f"`, verifying `tcgen05.MmaF16BF16Op` / `tcgen05.MmaMXF8Op` emission with `0` `warp_mma` occurrences alongside desk (`sm_120a`) tile shapes.

## Expected Output Lines

```text
Step 1 (sleek.graph 5-block MoE StepGraph): naive=... MiB -> planned=... MiB (saved ... MiB / ...%, overlap=0)
Step 2a (BF16 single-CUDAGraph MoE, 3 dynamic seeds): diff_bytes=0, median=... ms
Step 2b (MXFP8 single-CUDAGraph MoE, 3 dynamic seeds): diff_bytes=0, median=... ms
Step 3 (CPU sm_100f tcgen05 readiness vs desk sm_120a):
...
SHOWCASE_03_BF16_DIGEST=<64-hex-sha256>
SHOWCASE_03_MX8_DIGEST=<64-hex-sha256>
```
