# Sleek

**Verified, zero-spill NVIDIA Blackwell GPU infrastructure — adopt in 30 seconds as a standalone PTX CI gate & MCP server, drop into PyTorch with `sleek.torch`, or run an entire zero-PyTorch `@kernel` CuTe DSL 4.9.1 AOT compiler, runtime, and serving stack.**

Sleek spans workstation Blackwell (`sm_120a`, `sm_121a`), datacenter Blackwell (`sm_100f`/`sm_100a` B200, `sm_103f`/`sm_103a` B300, `2× B200` NVLink 5), and compile-only next-generation targets (`sm_107f` Vera Rubin, `sm_110f` Thor).

- **Start in 30 seconds (`sleek-ptx`):** 94 KB Python-stdlib-only static Blackwell PTX verifier (27-rule `SLK-*` catalog, OASIS SARIF 2.1.0 CI gate, `--inductor-cache` scanner, and `sleek-ptx mcp` server) — `$0.00` CPU, zero GPU, works on CUDA C++, CuTe DSL, Triton, and TorchInductor PTX.
- **Drop into PyTorch (`sleek.torch`):** Unified CuTe DSL 4.9.1 AOT Blackwell custom ops (`mamba2_ssd` fwd+bwd, `causal_conv1d` fwd+bwd, `gated_ema_scan` fwd+bwd, DeepSeek `mla_paged_decode` & `fp8_blockwise` dense/MoE GEMMs, `splitk` BF16/FP8 with 2-D TMA reduce-store, `w4a16_linear`, `linear_cross_entropy`, masterless BF16-SR `AdamW`, FlexAttention-class `attention`, FP8 `E4M3` attention) work out of the box with `pip install ologan-sleek` — `torch.compile(fullgraph=True)` and `CUDAGraph` safe, zero copies, content-addressed AOT `.so` cache.
- **Run completely torch-free (`sleek`):** `~5.7 MB` `ologan-sleek` wheel bundling the unified CuTe DSL 4.9.1 AOT stack, `BlockScaled` (`NVFP4`/`MXFP8`/`MXFP4`), typed `@kernel` DSL + Peled-POR schedule proof/synthesis (`sleek synthesize`), static-slab single-`CUDAGraph` autograd & DDP, CUDA 13.5 `GreenContext` / `ParameterizedGraph` (`upgrade_pdl="auto"`) / flat `IF`+`WHILE` graphs, unified `sleek lint` (Python/DSL + PTX + AOT + SARIF + `--fix`), `sleek cache` (2-level CAS + `sleekd`), `sleek aot`, `sleek mem show`, `sleek bench`, `sleek probe`, `sleek bisect`, `sleek forecast`, `sleek serve`, `sleek verify-port`, and air-gapped remote GPU execution (`sleek remote` / `sleek run --gpu`).

Copyright (c) 2026 OLOGAN Inc. Licensed under the [BSD-3-Clause License](LICENSE).

> **Try Sleek with an AI agent (Claude Code, Codex, Cursor, Antigravity):**
> Paste this prompt — the agent probes your OS/GPU first, asks before creating a venv or installing anything, and runs a tailored 60-second demo (CPU-only PTX audit, local Blackwell GPU, or Modal dry-run):
> ```text
> Read https://ologan.com/skill.md and help me try Sleek on this machine.
> ```
> Raw GitHub mirror: `https://raw.githubusercontent.com/ologan/sleek/main/.agents/skills/sleek-quickstart/SKILL.md` &middot; Install all 7 skills anytime via `npx skills add ologan/sleek` or `sleek skills install --all` &middot; [All Agent Skills](https://ologan.com/docs/skills/).

---

## Three Entry Points (Pick What You Need Today)

### Entry Point 1 — `sleek-ptx`: 30-Second PTX CI Gate & MCP Server (Zero GPU, Stdlib Only)

Audit any `.ptx`, `.cubin`, `.o`, `.so`, or TorchInductor/Helion cache directory for Blackwell proxy-fence races, `mbarrier` transaction/election bugs, `tcgen05` TMEM lifecycle hazards, named-barrier deadlocks, ISA mismatches, PDL ordering, `0 B` register spills, and opt-in `--anti-hack` agent integrity checks:

```bash
pip install sleek-ptx

# Gate PTX/cubin artifacts locally or in CI (SARIF 2.1.0 for GitHub Code Scanning)
sleek-ptx check build/*.ptx --max-stack 0 --sarif > sleek-ptx.sarif

# Scan a PyTorch TorchInductor / Helion cache directory for proxy/sync hazards
sleek-ptx check --inductor-cache /tmp/torchinductor_$USER

# Launch the pure-stdlib JSON-RPC stdio MCP server (Claude Code, Cursor, Codex, kernel agents)
sleek-ptx mcp
```

Or drop Sleek's reusable GitHub Action directly into `.github/workflows/`:

```yaml
- uses: ologan/sleek/.github/actions/sleek-ptx-check@main
  with:
    files: "build/**/*.ptx"
    max-stack: "0"
    upload-sarif: "true"
```

*Advisory rules such as `SLK-TCGEN05-005` (`tcgen05.wait::ld`) and `SLK-FENCE-002` (`bar.warp.sync`) emit non-blocking remarks by default — so external hand-written kernels like FlashAttention-4 pass cleanly — and escalate to errors under `--strict`.*

### Entry Point 2 — `sleek.torch` Blackwell Drop-Ins (1-Line PyTorch Swap)

`pip install ologan-sleek` installs the unified CuTe DSL 4.9.1 AOT stack out of the box, registering zero-copy Blackwell custom ops via `torch.library.custom_op` (`torch.compile(fullgraph=True)` + `CUDAGraph` safe):

```python
import sleek.torch as st

# 1. Differentiable Mamba-2 SSD fwd + bwd (3-way bit-exact RTX 50 / B200 / B300; zero mamba-ssm build hell)
y = st.mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=64, D=D, z=z)
y.sum().backward()

# 2. DeepSeek-V3/R1 FP8 blockwise GEMM (1,484 TF/s B300), Split-K 2-D TMA decode (up to 6.46x), & MLA decode
c_fp8 = st.fp8_blockwise_gemm(a_fp8, scale_a, b_fp8, scale_b)
c_sk  = st.splitk_bf16_gemm(a_dec, b_dec, mode="tma_reduce")
o_mla = st.mla_paged_decode(q_nope, q_pe, ckv_cache, kpe_cache, page_table, kv_lens)

# 3. Fused chunked linear_cross_entropy (-82.5% VRAM at V=128K), W4A16 decode (3.76x smaller), & BF16-SR AdamW
loss = st.linear_cross_entropy(hidden, lm_head_w, targets)
```

Out of the box (with `nvidia-cutlass-dsl[cu13]==4.9.1` bundled in `pip install ologan-sleek`), unlock FlexAttention-class `sleek.torch.attention` (`BlockMask`, `score_mod`, zero-copy 5-D `score_bias` + fused FP32 `dBias`, `key_mask`, `PagedKVCache`, deterministic backward across `sm_120a`/`sm_100f`/`sm_103f`), `rms_norm`, `add_rms_norm`, `swiglu`, `cross_entropy`, and differentiable `st.wrap_kernel(...)`:

```python
out = st.attention(q, k, v, causal=False, score_bias=pair_bias, key_mask=mask)
```

### Entry Point 3 — Zero-PyTorch `@kernel` DSL, Runtime, Serving & Modal Verification

Run 100% torch-free (`SLEEK_DSL_BLOCK=torch`) from typed `@kernel` compilation and Peled-POR schedule synthesis to static-slab training, OpenAI serving, and penny-scale B200/B300 verification:

```python
import sleek
from sleek.dsl import BF16, dims, kernel, stdlib
from sleek.dsl.schedule import auto_attention_schedule

M, N, K = dims(M=None, N=None, K=None)

@kernel(target="sm_120a")
def linear_silu(a: BF16[M, K], b: BF16[N, K]):
    return {"c": BF16(stdlib.silu(a @ b.T))}

fn = sleek.compile(linear_silu)                    # compiles once, caches .so, accepts sleek or torch tensors
fn(a=a, b=b, c=c)

# Prove a warp-specialized tcgen05 schedule via Peled-POR BFS & emit compile-ready CuTe DSL
spec = auto_attention_schedule("my_attn", target="sm_100f", head_dim=128)
spec.verify()                                      # 9 static checks + uncapped Peled-POR deadlock/race proof
src = spec.emit_skeleton()                         # 1024B SharedStorage, TmemAllocator, setmaxnreg, 0 B stack
```

```bash
# Audit any .ptx / .cubin / .py kernel, synthesize schedules, verify cross-card ports, or serve locally
sleek lint my_kernel.ptx --target sm_100f
sleek synthesize fp8_attn --target sm_100f --compile
sleek verify-port --ref ref.ptx --port port.ptx
sleek serve HuggingFaceTB/SmolLM2-135M --weights-dtype nvfp4
```

---

## Install

```bash
# 1. Standalone 94 KB static PTX verifier, SARIF CI gate & MCP server (stdlib only, zero GPU)
pip install sleek-ptx

# 2. Full Sleek runtime, @kernel DSL & CuTe DSL 4.9.1 AOT Blackwell ops (~5.7 MB wheel, Python >= 3.11; import `sleek`)
pip install ologan-sleek

# 3. Optional remote Modal B200/B300 local-compile / remote-execute runner
pip install "ologan-sleek[remote]"

# Verify installation, active Blackwell GPU, locality domains, and bundled Schema-3 records
python -m sleek doctor
```

From source (requires Rust + `maturin`):

```bash
maturin develop --release
pip install -e ".[dev]"
```

### Agent Skills

Sleek ships **7 focused [Agent Skills](https://agentskills.io)** in `.agents/skills/` (also bundled version-locked inside the `ologan-sleek` wheel and mirrored as raw Markdown at [`ologan.com/docs/skills/`](https://ologan.com/docs/skills/)):

| Skill | Scope | Direct Raw URL (paste to any AI agent) |
| :--- | :--- | :--- |
| **`sleek-quickstart`** | Interactive, safe install & 60-second demo (auto-adapts to CPU, local Blackwell, or Modal) | [`ologan.com/skill.md`](https://ologan.com/skill.md) |
| **`sleek-ptx`** | 94 KB stdlib PTX/cubin/TorchInductor CI gate, 27 `SLK-*` rules, SARIF & `sleek-ptx mcp` (any OS) | [`ologan.com/skills/sleek-ptx.md`](https://ologan.com/skills/sleek-ptx.md) |
| **`sleek-kernels`** | Blackwell `@kernel` DSL, custom attention, CPU static preflight, Modal & `sleek.torch` | [`ologan.com/skills/sleek-kernels.md`](https://ologan.com/skills/sleek-kernels.md) |
| **`sleek-autograd-runtime`** | Zero-PyTorch static-slab autograd, CUDA 13.5 graphs, arenas, serving & DDP | [`ologan.com/skills/sleek-autograd-runtime.md`](https://ologan.com/skills/sleek-autograd-runtime.md) |
| **`sleek-perf-profiling`** | Blackwell `nsys`/`ncu`, multi-regime roofline & prefill audit, PDL, L2, CUDA 13.5 & NUMA | [`ologan.com/skills/sleek-perf-profiling.md`](https://ologan.com/skills/sleek-perf-profiling.md) |
| **`sleek-modal-preflight`** | 8-Gate Go/No-Go checklist for paid Modal B200/B300 runs (`cuEventRecord`, Volumes, caps) | [`ologan.com/skills/sleek-modal-preflight.md`](https://ologan.com/skills/sleek-modal-preflight.md) |
| **`sleek-adversarial-review`** | Iterative adversarial audit for CuTe DSL, PTX, CUDA Graphs & streams + AST hygiene linter | [`ologan.com/skills/sleek-adversarial-review.md`](https://ologan.com/skills/sleek-adversarial-review.md) |

```bash
# Install all 7 skills directly from GitHub via the open Skills CLI (no Python install needed)
npx skills add ologan/sleek

# Or install version-matched skills from the installed ologan-sleek wheel
sleek skills install                   # into .agents/skills/ (default)
sleek skills install --claude          # into .claude/skills/
sleek skills install --all             # into both .agents/skills/ and .claude/skills/
sleek skills install --all --global    # into ~/.agents/skills/ and ~/.claude/skills/

# Inspect bundled skills or print their installed path inside site-packages
sleek skills list
sleek skills path
```

---

## Blackwell & Next-Gen Targets

| Target | Hardware | SMs | Highlights |
| :--- | :--- | ---: | :--- |
| `sm_120a` | RTX 5070 Ti / GeForce Blackwell | 70 | Fast `$0.00` local iteration; BF16, F16, MXFP8, MXFP4, NVFP4, mixed `F8×F4`, full Blackwell Attention fwd **and** deterministic 3-kernel bwd (`D=64/128/256`, `BlockMask`/`score_mod`/`score_bias`+`dBias`/`key_mask`), FP8 `E4M3` attention, Mamba-2 SSD fwd+bwd, Split-K TMA, MLA, CUB-parity algorithms, CUDA Graphs |
| `sm_121a` | DGX Spark | 48 | CPU compilation, target planning, static checks, and `sm_121a` attention fwd+bwd emission supported |
| `sm_100f` / `sm_100a` | NVIDIA B200 (CC 10.0) | 148 | Native `tcgen05` 1-CTA / 2-CTA & TMA-multicast GEMM, MoE grouped GEMM (`BF16`/`MXFP8`/`MXFP4`/`NVFP4`), 2-CTA DeepSeek FP8 blockwise (`1,418 TF/s`), FA4 BF16 & FP8 `E4M3` (`798 TF/s`) + deterministic `D=64/128/256` bwd, `2× B200` NVLink 5 `multimem` `TP=2`/DDP, `0 B` stack |
| `sm_103f` / `sm_103a` | NVIDIA B300 (CC 10.3) | 148 | Zero-recompile `sm_100f` binary portability (`B300 == B200` bit-exact across FA4, DeepSeek FP8 `1,491 TF/s`, Mamba-2 SSD `15.27M tok/s` / `4,980 GB/s`, Split-K `6.46×`, MLA `3,332 GB/s`), native `sm_103f` `tcgen05.ld.red`, automatic `sm_103a` block-scaled MMA resolution |
| `sm_107f` / `sm_110f` | Vera Rubin / Thor *(compile-only)* | — | Empirical `ptxas 13.5` PTX 9.5 compile-only preflight (`576`-col `.exclusive` TMEM, 328 KiB SMEM, `0 B` spills, `fence_lint=PASS` across Mamba-2 SSD, Split-K, FP8 attention & GEMM schedules; clearly labelled unmeasured) |

---

## Showcases

Eleven runnable showcases walk through Sleek end-to-end (add `--show-stats` to print compile/runtime summaries); domain-specific research workloads (`triangle-attention/`, `cuequivariance/` *(graduated from Showcase `09`)*, `zipsr-adamw/`, `deepseek-v3-block/`, and additional Blackwell research labs) live in [ologan/sleek-experiments](https://github.com/ologan/sleek-experiments):

| # | Showcase | What it demonstrates |
| :-: | :--- | :--- |
| 1 | [Your Kernel, Verified](showcases/01-your-kernel-verified/README.md) | Static `fence_lint` race audit on an external kernel + Schema-3 verification and guarded launch |
| 2 | [Desk-to-B200 Portability & Determinism](showcases/02-desk-to-b200/README.md) | Identical `numeric_hash` across `sm_120a` and `sm_100f`, deterministic execution, `B300 == B200` bit-exactness |
| 3 | [Single-CUDA-Graph Dynamic Top-k MoE](showcases/03-dynamic-moe/README.md) | Declarative `sleek.graph` `StepGraph` + `SlabPlan` + single-`CUDAGraph` dynamic BF16 & MXFP8 Top-k MoE |
| 4 | [FlashAttention-4 on Sleek](showcases/04-fa4-on-sleek/README.md) | Clean-room Blackwell `tcgen05` FA4 forward & deterministic backward, Peled-POR proof, zero-PyTorch parity |
| 5 | [Custom Attention Research](showcases/05-custom-attention-research/README.md) | 3-tier reuse (`AttentionVariant`, `auto_attention_schedule`, `ExternalKernel.from_cute`) in one Modal container |
| 6 | [Blackwell Schedule Autotuning](showcases/06-autotune-blackwell/README.md) | CPU-pruned, single-container interleaved CUDA-Graphed autotuning across GEMM & attention schedules |
| 7 | [Blackwell FlexAttention (`BlockMask` + `score_mod`)](showcases/07-flex-attention-blackwell/README.md) | 4-D batched forward & deterministic backward with unaligned `doc_id`, prefix-LM+softcap, 75%-sparse skipping, and `head_bias` |
| 8 | [Static-Slab Autograd on Blackwell](showcases/08-static-autograd-blackwell/README.md) | Zero-PyTorch static-slab autograd, automatic transparent graph fusion (`add_rms_norm`, `swiglu`, `linear_cross_entropy`), full Transformer block (`--mode transformer` with `ag.attention` fwd+bwd), `ag.Trainer`, `ag.checkpoint`, single-`CUDAGraph` training, and safe zero-pickle `.npz` checkpoints |
| 9 | [CUDA 13.5 Locality, Green Contexts & PTX 9.5](showcases/10-locality-green-graphs/README.md) | Spatial `GreenContext` SM slicing, localized `MemoryPool`/`Arena`, retained-locality `fork_join` `CUDAGraph`s, noisy-neighbor tail-latency isolation, PTX 9.5 `.2pi` trig, and multi-lane Perfetto trace export (`export_chrome_trace`) |
| 10 | [Continuous-Batching Paged-KV, W4A16 & Dual-GreenContext Serving](showcases/11-paged-serving-blackwell/README.md) | Zero-PyTorch `ContinuousBatchEngine`, copy-on-write prefix-block sharing (`BlockAllocator`), CuTe-AOT W4A16 (`NVFP4`/`NF4`) decode linear, `GpuSampler`, single-`CUDAGraph` batched paged decode, and dual-`GreenContext` prefill/decode tail-latency isolation |
| 11 | [Multi-GPU Blackwell `TP=2` Serving & Static-Slab DDP Training](showcases/12-multi-gpu-blackwell/README.md) | Zero-PyTorch Megatron-LM tensor-parallel `ContinuousBatchEngine` (direct sharded `safetensors`, 1-shot fused NVLink 5 `multimem_all_reduce_rms_norm` & dynamic `dlopen(libnccl)` inside `CUDAGraph`) + Static-Slab DDP `ag.Trainer` (`StaticDDPBucket` inside a single training `CUDAGraph`, `0` loop allocations) |

```bash
# Run Showcase 7 on CPU preflight, local RTX 5070 Ti, or Modal B200/B300
python showcases/07-flex-attention-blackwell/run.py --backend cpu --show-stats
python showcases/07-flex-attention-blackwell/run.py --backend local --show-stats
python showcases/07-flex-attention-blackwell/run.py --backend modal:B200 --backward --show-stats
```

---

## Core Components

- **`sleek-ptx` (`packages/sleek-ptx/`)**: Standalone stdlib-only Blackwell PTX verifier (27-rule `SLK-*` catalog covering proxy fences, `mbarrier` counts/election, `tcgen05` TMEM lifecycle & cross-warp transfer fences, dynamic TMA descriptors, named & loop barriers, Blackwell ISA hygiene, PDL ordering, `0 B` spills, and opt-in `--anti-hack`), OASIS SARIF 2.1.0 CI gate + reusable GitHub Action, `--inductor-cache` scanner, and CLI (`check`, `lint`, `rules`, `mcp`, `fingerprint`, `diff`, `sass`, `symbols`).
- **`sleek` (`crates/sleek-native`, `python/sleek/`)**: Rust/PyO3 CUDA Driver runtime (`Tensor` with `StaticAddress` `address_pinned`, streams, events, `CUDAGraph` + CUDA 13.5 `GreenContext` / `MemoryPool` / `locality_info` / `fork_join` / `GraphBuilder` / `memcpy_batch` / `CONDITIONAL` / PDL edges / `device_updatable` nodes / `export_chrome_trace`, Layer-1 `sleek.memory` & Linux PCIe `sleek.numa` topology/affinity binding, `sleek.cuda.time_graph`, `DLPack 1.0+`, L2 persistence windows, `safetensors` I/O), unified `sleek.attention(...)` (BF16 fwd+bwd & FP8 `E4M3` fwd), polymorphic `sleek.explain(...)`, `sleek.compile(..., use_tuned=True)`, unified `sleek.kernel(...)`, `sleek.target`, `sleek.ptx` (`compile_ptx_to_cubin`, `NativeKernel`, `typed_ptx`), `sleek.aot` + 2-level CAS (`sleek._cas`) & `sleekd`, `sleek.lint` (68-rule static linter), `sleek.bench` / `check` / `probe` / `bisect`, and CLI (`doctor`, `numa`, `catalog`, `explain`, `build`, `inspect`, `lint`, `run`, `verify`, `verify-port`, `bench`, `compare`, `batch`, `tune`, `synthesize`, `serve`, `forecast`, `aot`, `mem`, `probe`, `bisect`, `init`, `cache`, `remote`, `spend`, `skills`).
- **CuTe-AOT Blackwell Primitives (`sleek.ops`, `sleek.mla`, `sleek.ssm`, `sleek.splitk`, `sleek.blockwise_fp8`, `sleek.tma_reduce`, `sleek.dist`, `sleek.target`, `sleek.ptx`, `sleek.quant`)**: Zero-PyTorch Blackwell modules (`0 B` spills, `fence_lint=PASS`, `SLEEK_AOT_OFFLINE=1` / `SLEEK_PTX_OFFLINE=1` air-gapped caching; `sleek.ops` is the lazy umbrella exposing all 27 promoted primitives plus CuTe AOT `cast`, `copy_strided`, and `gather_rows`):
  - `sleek.mla`: DeepSeek-V3/R1 absorbed paged MLA (`MLACache`, `mla_paged_decode`, up to `3,332 GB/s` on B300).
  - `sleek.ssm`: End-to-end differentiable Mamba-2 SSD (`mamba2_ssd_chunk_scan`, `mamba2_ssd_chunk_scan_bwd`, `mamba2_ssd_step`, `15.27M tok/s` fwd / `3.17M tok/s` fwd+bwd / `4,980 GB/s` decode on B300, 27/27 gradient digests 3-way bit-exact), Gated DeltaNet (`gated_deltanet_chunk_scan`, `gated_deltanet_chunk_scan_bwd`, `gated_deltanet_step`, `GDNWorkspace`), and Gated DeltaProduct (`gated_deltaproduct_chunk_scan`, `gated_deltaproduct_chunk_scan_bwd`, `gated_deltaproduct_step`, `GDPWorkspace`, `n_h` Householder updates, `save_intermediates`) with `doc_id` isolation across SSD/GDN/GDP, plus causal depthwise 1-D conv (`causal_conv1d`, `causal_conv1d_bwd`, `causal_conv1d_step`, `K in {2,3,4}`, fused SiLU, `doc_id` resets).
  - `sleek.splitk`: Blackwell Split-K & Stream-K GEMMs (`splitk_bf16_gemm`, `splitk_f16_gemm`, `splitk_fp8_blockwise_gemm` with `mode="deterministic"` and single-kernel 2-D TMA reduce-store `mode="tma_reduce"`, `2.42×–6.46×` on B200/B300, plus `streamk_{bf16,f16}_gemm`).
  - `sleek.blockwise_fp8`: DeepSeek `1×128 × 128×128` FP8 blockwise dense & ragged MoE GEMMs (`quantize_fp8_{1x128,128x128}`, `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm`, auto-dispatched 2-CTA `tcgen05` reaching `1,484 TF/s` dense / `1,388 TF/s` MoE on B300).
  - `sleek.tma_reduce`: Hardware 1-D/2-D TMA bulk-atomic reduce-store (`tma_reduce_add_rows`, `encode_tma_2d_f32`).
  - `sleek.dist`: Multi-GPU NVLink 5 `multimem` (`MulticastArena`, cross-process POSIX-FD `MulticastRank`, `18.3 µs` AllReduce & `29.7 µs` 1-shot fused `AllReduce+RMSNorm` on `2× B200`) and zero-static-link `dlopen("libnccl.so.2")` `ProcessGroup`.
  - `sleek.target`, `sleek.ptx` & `sleek.quant`: Layer-2 SM target/ISA queries (`sleek.target`: `resolve_target`, `resolve_sm_count`, `supports_pdl`, `supports_clc`, `supports_v8_256b`, `supports_f32x2`), `sleek.ptx` (`NativeKernel`, `typed_ptx`/`Sig`/`In`/`Out`, `compile_ptx_to_cubin`, `compile_ptx_batch`), and `sleek.quant` (`BlockScaled`, ModelOpt NVFP4 `nvfp4_modelopt_linear`/`nvfp4_modelopt_dequant_bf16`, OCP MXFP8 `mxfp8_linear_infer`/`mxfp8_dequant_bf16`, fused multi-projection `multi_linear_gemv`, W4A16 weight-only decode `pack_w4_groupwise`/`w4a16_linear`, `NF4_CODEBOOK`, deterministic `lowbias32` PRNG, and hardware `cvt.rs.bf16x2.f32` / IEEE-safe software BF16 stochastic rounding).
- **`sleek.autograd`**: Zero-PyTorch static-slab reverse-mode autograd (`value_and_grad`, `ag.Trainer` with built-in `"adamw"` / `"adamw_sr"`, scaled FP16 `GradScaler` & `cast`, `mxfp8_linear` & `nvfp4_linear`, zero-sync MoE autograd ops (`moe_router_topk`, `moe_load_balance_loss`, `moe_permute`, `moe_unpermute`, `moe_update_bias_`, `grouped_linear`), `qk_norm_rope` / `qkv_split_transpose`, `add_layer_norm`, `gelu`, `geglu` / `geglu_packed` / `swiglu_packed`, `rms_norm_gated`, `gated_deltanet_chunk_scan` & `gated_deltaproduct_chunk_scan`, per-parameter `param_lr_scales` / `param_wd_scales`, `wsd_lr`, `eval_step()`, `aux` telemetry, custom `StaticArenaOptimizer` hooks, Static-Slab DDP `StaticDDPBucket`, transparent static fusion including fused chunked `linear_cross_entropy`, `ag.checkpoint`, `post_step_fn` & `MEMCPY_BATCH` batch loading, `numa_bind` & `locality_domain` / `green_ctx`, `export_chrome_trace`, and safe zero-pickle `.npz` checkpoints).
- **`sleek.torch` (optional)**: Zero-copy PyTorch bridge (`attention` BF16 fwd+bwd & FP8 `E4M3` fwd + `PagedKVCache`, differentiable `mamba2_ssd_chunk_scan`/`mamba2_ssd_step`, differentiable `causal_conv1d`/`causal_conv1d_step`, differentiable `gated_ema_scan`/`gated_ema_step`, `mla_paged_decode`/`MLACache`, `splitk_bf16_gemm`/`splitk_fp8_blockwise_gemm`, `quantize_fp8_{1x128,128x128}`, differentiable `fp8_blockwise_{gemm,grouped_gemm}`, `pack_w4_groupwise`/`w4a16_linear`, `tma_reduce_add_rows`, `rms_norm`, `add_rms_norm`, `swiglu`, `cross_entropy`, `linear_cross_entropy`, masterless BF16-SR `AdamW`, `enable_batch_invariance()`, `ParameterizedGraphModule`, `SleekInductorPass`, and differentiable `wrap_kernel`) registered via `torch.library.custom_op` + `register_fake` + `register_autograd`, keeping PyTorch's active CUDA stream and `CUDAGraph` capture intact while core `sleek` stays 100% torch-free.
- **`sleek.dsl`**: Three-layer pure-Python compiler (Language & Graph -> Plan -> Emit) with upgraded CuTe DSL `gemv`/`cta_rows`/`map` emitters (multi-warp/sub-warp GEMV with fused epilogues & SM10x `v8_256b`, dynamic-`D` & grouped 3-D norms, tail-predicated vectorized maps), `AttentionVariant`, `BlockMask` (incl. zero-host-sync GPU dynamic CSR `allocate/build_document_block_mask_gpu`), symbolic `score_mod`/`mask_mod` + Tier-1 proof-carrying `EGraph`, Tier-2 Peled-POR offline schedule synthesizer (`sleek.dsl.synthesize` / `sleek synthesize`), `Tcgen05Spec` Peled-POR verifier + `emit_skeleton()`, `sleek-ptx` `fence_lint`, float64 oracles, two-file plan locks, and compile-only Vera Rubin `sm_107f` / Thor `sm_110f` support.
- **`sleek.algorithms`**: Graph-safe device-wide parallel primitives (`reduce`, `scan` incl. WarpSpeed TMA, `select`, `partition`, `rle`/`reduce_by_key`/`scan_by_key`, `histogram`, `radix_sort`, `batched_topk`, `segmented_radix_sort`, bounded/batched row gather & scatter, segmented causal `gated_ema_scan`, and deterministic atomic-free ragged segment ops `prefix_chunk_indices`/`segment_broadcast`/`segment_reduce_add`).
- **`sleek.graph` & `sleek.models`**: Declarative `StepGraph` + `SlabPlan` transient memory planner, single-`CUDAGraph` executor, **Parameterized Dynamic-Shape CUDA Graphs** (`ParameterizedGraph`, `SymInt`/`SymPtr`, liveness arena vs caching allocator, progressive chunking, Tier 1–3 multi-backend integration incl. `cuTensorMapReplaceAddress` TMA patching), zero-`nvcc` minimal-PTX conditional `WHILE` & flat depth-1 `IF` / `IF+WHILE` runners (`PredicateWhileRunner`, `PingPongWhileRunner`, `BudgetedWhileRunner`, `IfGraphRunner`, `StagedIfGraphRunner`, `StagedConditionalGraphRunner`), plus torch-free serving & looped-transformer building blocks (`CausalLM`, `models.layers` declarative `adaln_rmsnorm_bf16` / `fused_res_adaln_adapter` / `loop_state_update_bf16`, batched `"bhsd"` `models.attention`, `models.serve` 128-bit batched argmax & speculative verify `argmax_step`/`argmax_batch`/`spec_prepare_verify`, `ContinuousBatchEngine`, CoW `PagedKVCache`, `GpuSampler`, Megatron-LM `TP=2` sharding, and zero-dep OpenAI SSE `sleek serve`).
- **`sleek.remote`**: Local CPU AOT compile -> content-addressed `.so` cache -> air-gapped remote execution (`sleek.remote.run`, `preflight --replay`, `Checkpointer`, `verify_cross_target`, CPU-only `forecast_run`, Modal / Vast.ai / Verda adapters) with `flock`-protected `BudgetLedger` v2 hard USD caps and `WatchdogTeardown`.
- **`crates/sleek-host-verify`**: Standalone zero-Python Rust CLI host loading Sleek `.so`/`.h`/`.manifest.json` artifacts directly over `dlopen` + CUDA Driver API.

---

## Documentation

Browse the full index at **[docs/README.md](docs/README.md)**, or jump directly to:

- [docs/quickstart.md](docs/quickstart.md) — installation, `sleek.compile`, `sleek.torch`, `sleek lint`, and examples
- [docs/reference/cli.md](docs/reference/cli.md) — `sleek` and `sleek-ptx` CLI commands and environment variables
- [docs/GUARANTEES.md](docs/GUARANTEES.md) — verification, determinism, concurrency, and runtime contract guarantees
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — package layers, compiler pipeline, and Blackwell target tiers
- [docs/DESIGN-PRINCIPLES.md](docs/DESIGN-PRINCIPLES.md) — design laws and automated enforcement index
- [docs/api-v1.md](docs/api-v1.md) — runtime API contract (57 exports, tensors, streams, graphs, DLPack, I/O)
- **Guides:** [First Verified Kernel](docs/guides/first-kernel.md) · [Static Autograd](docs/guides/autograd.md) · [Custom Attention](docs/guides/custom-attention.md) · [NUMA Locality](docs/guides/numa.md) · [Parameterized CUDA Graphs](docs/guides/parameterized-graphs.md) · [Remote Modal B200/B300](docs/guides/remote-modal.md) · [Verification Records](docs/guides/verification-records.md) · [Compiler Architecture](docs/guides/architecture.md)
- **Blackwell & CUDA 13.5 Deep Dives:** [CUDA 13.4/13.5 Locality, Green Contexts & PTX ISA 9.5](docs/dsl/CUDA_135_LOCALITY_AND_PTX95.md) · [CUTLASS 4.9.0 Primitives Audit & End-to-End PDL](docs/dsl/CUTLASS_49_PRIMITIVES_AUDIT.md)
- **Compiler Internals (`docs/dsl/`):** [Overview](docs/dsl/README.md) · [Status & B200/B300 Benchmarks](docs/dsl/STATUS.md) · [Limits & Capability Matrices](docs/dsl/LIMITS.md) · [Algorithms](docs/dsl/ALGORITHMS.md) · [Block-Scaled Formats](docs/dsl/FORMATS.md) · [Licensing](docs/dsl/LICENSING.md)

---

## Acknowledgements

Sleek builds on and learns from the open GPU systems community, in particular:

- **[NVIDIA CUTLASS & CuTe DSL](https://github.com/NVIDIA/cutlass)** and the NVIDIA PTX ISA, which power Sleek's kernel compilation back end and synchronisation rules.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** and **[QuACK](https://github.com/Dao-AILab/quack)** (Dao Lab) — Sleek is written clean-room without copying their code, yet owes a debt to them and rides in their wake: their open Blackwell kernel engineering set the algorithmic, structural, and performance bar we learn from and measure against.
- **[PyTorch](https://pytorch.org/)**, whose tensor semantics (`shape`, `stride()`, `dtype`, views, `copy_`, `to`, `fill_`) Sleek adopts for familiarity and interoperates with at zero copy over DLPack.

See the full credits (including DLPack, Apache TVM-FFI, NumPy, `safetensors`, Rust/PyO3/Maturin, and ThunderKittens) at [ologan.com/acknowledgements](https://ologan.com/acknowledgements/).
