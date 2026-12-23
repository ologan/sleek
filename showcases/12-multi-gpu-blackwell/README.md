# Showcase 12 — Zero-PyTorch Multi-GPU Blackwell (`TP=2` Serving + Static-Slab DDP `ag.Trainer`)

100% torch-free (`SLEEK_DSL_BLOCK=torch` clean) multi-GPU Blackwell showcase uniting:

1. **Tensor-Parallel Continuous-Batching Serving (`TP=2`)**:
   - Megatron-LM sharded `sleek.arena.Arena` weights (`Weights.shard_from` / `Weights.from_safetensors(..., tp_rank, tp_world_size)`).
   - `TPGroup` supporting **NVLink 5 / NVSwitch `multimem`** 1-shot fused `AllReduce + Residual + RMSNorm` (`TPGroup.from_multicast_rank` over `sleek.dist.MulticastRank` with `graph_barrier=True`), dynamic `dlopen(libnccl)` (`TPGroup.from_process_group`), and single-machine verification (`SimulatedTPTeam` / `TPGroup.simulated_single_rank_graph`).
   - Zero-allocation single-`CUDAGraph` batched paged-KV decode via `ContinuousBatchEngine(..., tp_group=..., use_graph=True)`.
2. **Static-Slab Data-Parallel Training (`ag.Trainer(..., dist_group=...)`)**:
   - Pre-allocates **one** static, 16-byte-aligned, `address_pinned=True` FP32 gradient bucket (`StaticDDPBucket`) — bound directly inside `MulticastRank.local_tensor(...)` on NVSwitch `multimem` or an address-pinned `sleek.arena.Arena` on dynamic NCCL (`ProcessGroup`).
   - Pure-PTX 8.8 `pack_grad_to_f32` and `unpack_f32_scale_to_grad` kernels (`0 B` local-memory spills across `sm_120a`, `sm_100f`, and `sm_103f`, supporting arbitrary tensor shapes and FP32/BF16 gradients).
   - Captures the full `[fwd_bwd -> ddp_pack -> ddp_all_reduce -> ddp_unpack_avg -> adamw_step]` step into **one** `CUDAGraph` per rank (`cuda_graph_private_pool_bytes = 0`, `0` dynamic loop allocations, `0` host syncs); with `micro_steps > 1`, communicates gradients **once** per optimizer step inside `apply_graph` with combined `1 / (micro_steps * world_size)` scaling.
   - Pure-CPU `$0.00` VRAM accounting via `Trainer.plan_memory(..., world_size=W)` including exact `ddp_bucket_bytes`.

## Architecture

```text
Serving (TP=2 per layer):
  QKV / Gate+Up (col-parallel) -> Attention / SwiGLU -> O / Down (row-parallel)
  -> 1-shot NVSwitch multimem AllReduce+Residual+RMSNorm (or NCCL AllReduce)
  -> single CUDAGraph batched paged-KV decode (0 loop allocs)

Training (DDP per rank):
  fwd_bwd -> ddp_pack (PTX 8.8, 0 B spills) -> ddp_all_reduce (multimem graph_barrier=True or NCCL)
  -> ddp_unpack_avg (1 / (micro_steps * world_size)) -> AdamW / AdamW-SR
  -> single CUDAGraph per rank (0 B private pool, 0 loop allocs)
```

## Run

### Local 1-GPU / CPU Parity & Graph-Capture Mode (Default)

Runs 2-rank simulated `TP=2` serving parity + single-rank decode `CUDAGraph` check, 2-thread CPU & GPU DDP `ag.Trainer` 10-step parity vs. a single-rank `2x`-batch baseline, and single-GPU `NoOpDDPGroup` `CUDAGraph` region + zero-allocation verification:

```bash
SLEEK_DSL_BLOCK=torch python showcases/12-multi-gpu-blackwell/run.py --mode local
```

### Live Multi-GPU Mode (`>= 2` Blackwell GPUs)

Spawns one worker process per GPU (`SLEEK_CUDA_DEVICE=0/1`) and runs live `TP=2` serving (`multimem` + dynamic `libnccl`) and live `2x` GPU static-slab DDP `ag.Trainer` (single `CUDAGraph` per rank):

```bash
SLEEK_DSL_BLOCK=torch python showcases/12-multi-gpu-blackwell/run.py --mode multi-gpu --world-size 2 --steps 10
```

Export structured JSON metrics in either mode:

```bash
SLEEK_DSL_BLOCK=torch python showcases/12-multi-gpu-blackwell/run.py --mode local --json-out showcase12.json
```

## Live `2× NVIDIA B200` NVLink 5 Receipt (`results/modal/r94_2xb200_tp_ddp.json`)

Verified air-gapped (`SLEEK_DSL_BLOCK=torch`, `SLEEK_PTX_OFFLINE=1`, `SLEEK_AOT_OFFLINE=1`, `SLEEK_PRECOMPILED_ONLY=1`, zero static `libcuda`/`libnccl` link, CUDA 13.5, NCCL 2.32.7 via `dlopen`) in `11.82 s` worker wall time (`$0.1546` Modal):

| Workload (`2× NVIDIA B200`, NVLink 5) | Backend | Parity & Determinism | Latency / Graph | Dynamic Allocs |
|---|---|---|---|---:|
| Cross-process `MulticastRank` 1-shot fused `AllReduce+Residual+RMSNorm` (`[16, 4096]` BF16, `50×` `CUDAGraph` replays) | NVSwitch `multimem` (`graph_barrier=True`) | `rank 0 == rank 1` **bit-exact** (`err_out=2.55e-2`, `err_res=9.77e-3` vs FP64) | **`30.04 µs/replay`** | `0` |
| `TP=2` `ContinuousBatchEngine` (`4L, h=1024, inter=2048, Hq=16, Hkv=4, D=64`, `4 × 16` tokens) | NVSwitch `multimem` (fused) | `rank 0 == rank 1 == TP=1` (**100% exact tokens**) | `435.72 µs/step` (`1` capture, `15` replays, `32` fused calls) | `0` |
| `TP=2` `ContinuousBatchEngine` (`4L, h=1024, inter=2048, Hq=16, Hkv=4, D=64`, `4 × 16` tokens) | Dynamic `dlopen(libnccl)` | `rank 0 == rank 1 == TP=1` (**100% exact tokens**) | `419.66 µs/step` (`1` capture, `15` replays; `TP=1` ref `348.77 µs`) | `0` |
| `2× B200` Static-Slab DDP `ag.Trainer` (10 steps, `mb=64/rank`, global `128`, `broadcast_init=True`) | Dynamic `dlopen(libnccl)` | `rank 0 == rank 1` **bit-exact**, `max_diff vs 1-GPU 2×batch = 9.77e-4` | **`0.1522 ms/step`** (`38` nodes, `328 KiB` bucket) | `0` |
| `2× B200` Static-Slab DDP `ag.Trainer` (10 steps, `mb=64/rank`, global `128`) | NVSwitch `multimem` (`graph_barrier=True`) | `rank 0 == rank 1` **bit-exact**, `max_diff vs 1-GPU 2×batch = 9.77e-4` | **`0.1522 ms/step`** (`36` nodes, `328 KiB` bucket) | `0` |
