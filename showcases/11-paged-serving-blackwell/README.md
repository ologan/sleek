# Showcase 11 — Zero-PyTorch Continuous-Batching Paged-KV, W4A16 Decode, & Dual-GreenContext Serving

Zero-PyTorch (`SLEEK_DSL_BLOCK=torch`) end-to-end Blackwell serving showcase uniting `PagedKVCache`, `BlockAllocator`, pure-PTX W4A16 weight-only decode, `GpuSampler`, `CUDAGraph`, and CUDA 13.5 `GreenContext` spatial isolation:

1. **Batched `ContinuousBatchEngine` bit-exact parity & `CausalLM` parity**: verifies 100% bit-exact parity between batched prefix-sharing single-`CUDAGraph` `ContinuousBatchEngine` and single-request eager paged decode across 8 concurrent requests running chunked paged prefill (`paged_kv_prefill`), fused RoPE + paged KV scatter (`rope_and_write_paged_kv`), single-`CUDAGraph` batched paged decode (`0` dynamic allocations), and pure-PTX GPU token sampling (`GpuSampler` with pinned host readback), plus logit & free-running parity against `CausalLM`.
2. **Copy-on-Write Prefix-Block Sharing**: serves 8 requests sharing a 128-token system prompt (`block_size=16`) via content-hashed, reference-counted `BlockAllocator` prefix sharing and reports exact physical KV block reduction and skipped prefill tokens.
3. **W4A16 (`NVFP4` & `NF4`) Decode Linear**: benchmarks warp-cooperative pure-PTX 8.8 `w4a16_linear` (`0 B` spills across `sm_120a`/`sm_100f`/`sm_103f`) against BF16 linear on both `[B=1, 4, 8, K=2048] @ [2048, 2048]` and the DRAM-bound Llama-8B MLP projection `[B=1, 4, 8, K=4096] @ [8192, 4096]`, reporting effective DRAM bandwidth (GB/s), speedup, and `~3.8x` weight VRAM compression.
4. **Dual-`GreenContext` Prefill vs Decode Tail-Latency Isolation**: compares decode p50/p95 latency under concurrent heavy prefill load on shared monolithic streams vs spatially isolated `GreenContext` partitions (Locality Domain 0 vs Locality Domain 1 on dual-die B200/B300; disjoint SM splits on single-domain Blackwell GPUs).

## Run

```bash
SLEEK_DSL_BLOCK=torch python showcases/11-paged-serving-blackwell/run.py
```

Export structured JSON metrics (for local or Modal B200/B300 verification):

```bash
SLEEK_DSL_BLOCK=torch python showcases/11-paged-serving-blackwell/run.py --json-out showcase11.json
```
