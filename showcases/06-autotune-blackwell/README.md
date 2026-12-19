# Showcase 6: Blackwell Schedule Synthesis & Single-Container Autotuning

Researchers shouldn't have to hand-tune Blackwell schedule knobs (`cta_group`, `mma_tiler_mn`, `tile_k`, `ab_stages`, `l2_group_size`, `kv_stages`, `attn_p_release_cols`, `grouped_gemm.swizzle`, `pdl`, or register budgets).

This showcase demonstrates Sleek's **intent-driven schedule synthesis + CPU-pruned, single-container interleaved CUDA-graphed autotuner (with 95% CIs) + persistent `TuneCache` + mixed-target B300 portable vs native comparison** across four Blackwell workloads:

1. **Custom `@kernel` BF16 GEMM + Fused GELU + Residual** (`4` lines of Python): prunes register-spilling candidates (`STACK > 0`) on CPU for `$0.00`, finds the fastest legal schedule in ONE container, saves it to `$SLEEK_HOME/cache/tune/`, and immediately reuses it via `ex.bench(..., use_tuned=True)`.
2. **MoE Grouped GEMM (`grouped_bf16_gemm`):** sweeps `acc_stages`, `swizzle`, `pdl`, and `stages` interleaved in ONE container (dropping duplicate-PTX schedules on CPU for `$0.00`).
3. **Custom Attention Variant (`gemma_softcap_sink`):** sweeps `cta_group`, `kv_stages`, `attn_clc_late_claim`, `attn_p_release_cols`, `attn_l2_group`, and `attn_split_qk` interleaved in ONE container.
4. **RMSNorm (`rms_norm_bf16`, `--workload norm`):** prunes identical-PTX candidates on CPU for `$0.00` and benchmarks with CUDA Graph replay.
5. **B300 Portable vs Native (`--compare-native`):** benchmarks `sm_100f` portable vs `sm_103f` native side-by-side inside **ONE** Modal B300 container via interleaved CUDA graphs.

## Measured Live Results (B200 & Local `sm_120a`)

### NVIDIA B200 (`sm_100f`, Single-Container Autotuning, 0 B LMEM, 100% Bit-Exact Within Each Family)

| Workload | Shape | Winning Schedule | Winner vs Default | `REG / LMEM` | All Candidates Bit-Exact |
|---|---|---|---:|---:|---|
| **`bf16_gelu_res`** (4-line `@kernel` GEMM+GELU+res) | `4096×4096×4096` | **`cta2_256x128`** (`cta_group=2, tiler=(256,128)`) | **`102.16 us`** vs `103.95 us` (**`1.018x`**, `1,345 TFLOP/s`; `1.24x` over `tile_k128`) | `110 / 0 B` | 6/6 (`b16a5b0b85590e8b`) |
| **`grouped_bf16_gemm`** (MoE Grouped GEMM) | `R=4096, C=2048, N=2048, E=8` | **`swz8`** (`grouped_gemm.swizzle=8`) | **`37.79 us`** vs `38.98 us` (**`1.031x`**; `1.14x` over `st3`) | `54 / 0 B` | 6/6 (`199a9bd6692aa487`) |
| **`gemma_softcap_sink`** (`AttentionVariant`) | `seq=4096, H=8, H_kv=2, D=128` | **`p_rel64`** (`attn_p_release_cols=64`) | **`102.43 us`** vs `105.02 us` (**`1.025x`**; `1.11x` over `split_qk`) | `128 / 0 B` | 5/5 (`0 B` LMEM) |

### Local Workstation Blackwell (`sm_120a`, `$0.00`)

- **`bf16_gelu_res` (`1024³`):** CPU preflight pruned `pingpong` (`STACK=8 B` spill) for `$0.00`; 4/4 survivors `oracle=True`; winner `tile_128x64` (`36.13 us`, saved to `TuneCache`, reused by `bench --use-tuned` at `35.26 us`).
- **`grouped_bf16_gemm` (`R=1024, C=512, N=512, E=8`):** CPU preflight pruned `st3` (identical PTX to `default`) for `$0.00`; 4/4 bit-exact; winner **`swz2` (`26.85 us`, `1.052x` vs default `28.26 us`)**.
- **`gemma_softcap_sink` (`seq=512`):** `27.87 us` (`REG=254, STACK=0 B, oracle=True`).

## Running the Showcase

CPU dry-run (Peled POR synthesis, parallel compile, spill/fence/PTX-dedup preflight, and cost estimate — `$0.00`):

```bash
python showcases/06-autotune-blackwell/run.py --backend modal:B200 --dry-run --show-stats
```

Run all three workloads on a local desk Blackwell GPU (`sm_120a`, `$0.00`, pass `--show-stats` for copy-pasteable wall-time breakdown):

```bash
python showcases/06-autotune-blackwell/run.py --backend local --show-stats
```

Run any workload in **ONE** batched Modal B200 container (`~$0.02–$0.04` per workload), or compare `sm_100f` portable vs `sm_103f` native inside ONE Modal B300 container:

```bash
python showcases/06-autotune-blackwell/run.py --backend modal:B200 --workload gemm --max-usd 0.50
python showcases/06-autotune-blackwell/run.py --backend modal:B200 --workload moe --max-usd 0.50
python showcases/06-autotune-blackwell/run.py --backend modal:B200 --workload attention --max-usd 0.50
python showcases/06-autotune-blackwell/run.py --backend modal:B200 --workload norm --max-usd 0.50
python showcases/06-autotune-blackwell/run.py --backend modal:B300 --compare-native --max-usd 0.50
```

Or use the one-liner CLI directly on any scaffolded kernel (`sleek init {gemm|fused|attention|external}`) or catalog program:

```bash
sleek init gemm my_gemm.py
sleek inspect my_gemm.py --target sm_100f
sleek tune my_gemm.py --backend modal:B200 --max-usd 0.50
sleek bench my_gemm.py --backend modal:B200 --use-tuned --max-usd 0.50
```
