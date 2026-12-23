---
name: sleek-kernels
description: >-
  Write, port, audit, verify, and benchmark NVIDIA Blackwell GPU kernels with
  Sleek (`ologan-sleek` / `sleek-ptx`): `@kernel` DSL authoring, implementing new
  attention architectures (3-tier reuse ladder: `AttentionVariant`, Peled-POR
  schedule synthesis, `ExternalKernel.from_cute`), CPU static preflight (`explain`,
  `inspect`, `audit`, `0 B` spills, `fence_lint`), portable `sm_120a` / `sm_100f` /
  `sm_103f` targeting, single-container Modal B200/B300 verification & autotuning,
  and zero-copy PyTorch interop.
---

# Developing & Verifying Blackwell Kernels with Sleek

Use this skill when writing a new GPU kernel, porting a PyTorch or CuTe DSL op
to Sleek, implementing a custom attention architecture, auditing PTX/SASS, or
verifying and benchmarking kernels on local Blackwell GPUs or Modal B200/B300.

## Core Design Laws (Read First)

1. **No hidden device math:** Core Sleek has only `numpy` and `sleek-ptx` as dependencies. Unbacked tensor ops raise `sleek.NoKernelError`.
2. **Explicit types & rounding:** Casts, accumulators, and dtypes (`BF16`, `FP16`, `FP32`, `FP8`, `MXFP8`, `NVFP4`) are explicit in the kernel specification.
3. **CPU preflight before spending GPU time:** Always run `sleek explain` and `sleek inspect` (and `--dry-run` before Modal) so spills (`STACK > 0`), missing proxy fences, or GLIBC mismatches fail on CPU for `$0.00`.
4. **Never launch single-kernel cloud sweeps:** Batch variants, shapes, or A/B comparisons into **one** Modal container via `sleek compare`, `sleek tune`, `sleek batch`, or `Executor.session()`.

## Choose Your Tier on the 3-Tier Reuse Ladder

| Need | Tier | Entry point |
|---|---|---|
| Standard GEMM + epilogue, norm, elementwise, SwiGLU, reduction | **Tier 1 (`@kernel`)** | `@sleek.dsl.kernel(target=...)` + `sleek.compile(...)` |
| Attention with custom logits/mask/softmax (Softcap, ALiBi, Sinks, Sliding Window, `BlockMask`, `doc_id`, zero-copy `score_bias` + fused `dBias`, `key_mask`, custom `score_mod`/`mask_mod`) | **Tier 1 (`sleek.attention` / `AttentionVariant`)** | `sleek.attention(q, k, v, ...)` (or `sleek.dsl.attention.AttentionVariant` + `sleek.explain(...)`; inherits `sm_120a`/`sm_121a` warp-MMA **and** `sm_100f`/`sm_103f` `tcgen05` fwd+deterministic 3-kernel bwd, simplified joint-CSE `diff_score()`, float64 oracle) |
| Structurally new attention/pipeline (Sigmoid Attention, Differential, MLA, custom TMEM/warp roles) | **Tier 2 (Budgets & POR)** | `sleek.dsl.arch.hardware_budget` + `sleek.dsl.schedule.auto_attention_schedule` / `verify_schedule` (Peled POR deadlock/race proof on CPU) |
| Completely hand-written CuTe DSL kernel | **Tier 3 (`ExternalKernel`)** | `ExternalKernel.from_cute(...)` (derives `Contract`, runs CPU preflight, runs identically on local/B200/B300) |

For target details (`sm_120a` vs `sm_100f` vs `sm_103f`), attention backward flags, and schedule synthesis snippets, see [references/attention-and-targets.md](./references/attention-and-targets.md).

## Standard Kernel Workflow (Zero-Cost CPU -> Local GPU -> Cloud)

### 1. Scaffold & Author
```bash
sleek doctor --no-gpu                    # sanity check environment without a GPU
sleek init attention my_attn.py          # Tier 1 custom attention starter
sleek init external my_kernel.py         # Tier 3 custom CuTe DSL starter
```

Minimal `@kernel` example:
```python
import sleek
from sleek.dsl import BF16, dims, kernel, stdlib

M, N, K = dims(M=None, N=None, K=None)

@kernel(target="sm_120a")
def linear_silu(a: BF16[M, K], b: BF16[N, K]):
    return {"c": BF16(stdlib.silu(a @ b.T))}

fn = sleek.compile(linear_silu, use_tuned=True)    # optional TuneCache lookup (exact or nearest-shape)
fn(a=a, b=b, c=c)                                  # accepts sleek.Tensor or zero-copy CUDA torch.Tensor
print(sleek.explain(linear_silu))                  # polymorphic across Program, AttentionVariant, ExternalKernel, BlockMask, Trainer, ...
```

### 2. Explain & Static CPU Preflight (`$0.00`)
```bash
sleek explain my_attn.py --target sm_100f
sleek inspect my_attn.py --target sm_100f   # checks REG, STACK == 0, sleek-ptx fence_lint, GLIBC <= 2.39, SASS mix
```
You can also audit any third-party `.ptx`, `.cubin`, `.o`, `.so`, or `.py` kernel on CPU, enforce the 15-rule `sleek-ptx` CI gate, or verify cross-card kernel ports without PyTorch:
```bash
sleek audit path/to/kernel.ptx --target sm_100f
sleek-ptx rules                              # 15 stable SLK-* rules (14 error + SLK-FENCE-002 advice)
sleek-ptx check kernel.cubin --max-stack 0 --strict --sarif   # SARIF 2.1.0 CI gate (--strict escalates advice)
sleek verify-port --ref ref.ptx --port port.ptx --live --shape 1024 --dtype bfloat16 --record-out port_record.json
```
- `sleek verify-port` runs static PTX lint/fingerprint diffing plus deterministic adversarial probes (normal, signed zeros, subnormals, wide range, optional non-finite) with NaN-safe byte-exact SHA-256 digests and ULP bounds, writing Markdown reports and Schema-3 external port records (`same_bytes_as_ref` / `within_bound_of_ref`).

### 3. Verify & Benchmark Locally (`$0.00`)
```bash
sleek verify my_attn.py --backend local --write-record
sleek bench my_attn.py --backend local --reps 40
```
- Confirm torch-free behavior with `SLEEK_DSL_BLOCK=torch` when developing core kernels.
- Set `SLEEK_LINEINFO=1` during compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) SASS/PTX line correlation.
- Use `sleek verify` / `np.testing.assert_allclose(...)` (comparing against Sleek's pure-NumPy oracle or a reference tensor), `sleek.cuda.time_graph(fn, flush_l2_mb=64)` (1-line CUDA-Graphed CUDA-Event timing with optional L2 flush and `sleek.explain(report)`), and `sleek.timing.compare(...)` for controlled local timings.

### 4. Verify, Compare & Autotune on Modal B200 / B300 (Pennies, Batched)
Always preview cost first (`--dry-run`) and pass a hard `--max-usd` cap:
```bash
sleek verify my_attn.py --backend modal:B200 --dry-run
sleek verify my_attn.py --fwd-bwd --backend modal:B300 --bench-dims T=2048 --max-usd 0.50
sleek compare my_attn.py --targets sm_100f,sm_103f --backend modal:B300 --max-usd 0.50
sleek tune my_attn.py --backend modal:B200 --max-usd 0.50
```
- `sleek tune` compiles candidate schedules in parallel on CPU, prunes spills and duplicate PTX for `$0.00`, and packs every survivor into **one** Modal container with interleaved `A/B/C/C/B/A` CUDA-graph timing and 95% CIs.
- `VerdictCache` skips redundant remote launches when `.so`, PTX, inputs, and oracle are unchanged (`--fresh` to override).
- Check cumulative remote spend anytime with `sleek spend`.

## Specialized Blackwell Modules, E-Graph Rewrites & Next-Gen Targets

- **MLA, Blockwise FP8 & Hardware TMA Reduce (pure PTX, `0 B` spills, `CUDAGraph`-safe):**
  - `sleek.mla`: `MLACache` and `mla_paged_decode` for DeepSeek-style compressed Multi-Head Latent Attention decode.
  - `sleek.blockwise_fp8`: `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, and `fp8_blockwise_grouped_gemm` for DeepSeek-V3 1×128 / 128×128 block-scaled FP8 GEMM & MoE.
  - `sleek.tma_reduce`: `tma_reduce_add_rows` and `encode_tma_2d_f32` for hardware 1-D/2-D TMA `cp.reduce.async.bulk.*.add` reductions.
- **Proof-Carrying E-Graph & Compile-Only Next-Gen Targets:**
  - `sleek.dsl._core.egraph` provides the proof-carrying equality-saturation optimizer used to simplify symbolic `score_mod` expressions and emit rewrite proofs in `sleek.explain(...)`.
  - Inspect empirical compile-only Vera Rubin (`sm_107a`/`sm_107f`) and Thor (`sm_110a`/`sm_110f`) capabilities via `sleek.dsl.arch.capability_matrix(include_nextgen=True)`.

## Optional Zero-Copy PyTorch Interop (`sleek.torch`)

When integrating a Sleek kernel inside an existing PyTorch model without copying tensors:
- Pass CUDA `torch.Tensor`s directly into any `sleek.compile(...)` callable (stream-aware via `torch.cuda.current_stream()`), or convert explicitly with `sleek.from_dlpack(t)`.
- `sleek.from_dlpack(t)` automatically marks PyTorch tensors with `requires_grad=True` read-only so in-place writes cannot silently bypass PyTorch's autograd version counter (pass `readonly=False` only when intentionally mutating a writable buffer; producer-read-only buffers still refuse).
- Use `sleek.torch.attention(...)` (full `loss.backward()` across **both** local `sm_120a`/`sm_121a` and datacenter `sm_100f`/`sm_103f`, including fused FP32 L2 `dBias` when `score_bias.requires_grad=True`, plus unified Paged-KV decode via `page_table=`/`kv_lens=` & `PagedKVCache`), drop-in fused `sleek.torch.{rms_norm, add_rms_norm, swiglu, cross_entropy, linear_cross_entropy, AdamW}`, or differentiable `sleek.torch.wrap_kernel(..., outputs=..., backward=...)` for `torch.compile(fullgraph=True)` + `torch.autograd` + `CUDAGraph`-compatible drop-in use.
- For pure-PTX Blackwell kernels and quantization experiments outside core Sleek, build on public `sleek.compile_ptx_to_cubin`, `sleek.NativeKernel`, and `sleek.quant` (`NF4_CODEBOOK`, `supports_hw_bf16_sr`, `lowbias32_np`, `sr_f32_to_bf16_u16_np`, `emit_ptx_*`).

## Further Reading

- Online docs: `https://ologan.com/docs/`
- Repository guides (when checked out): `docs/guides/first-kernel.md`, `docs/guides/architecture.md`, `docs/guides/custom-attention.md`, `docs/guides/remote-modal.md`, `docs/reference/cli.md`
- Runnable showcases: `showcases/05-custom-attention-research/`, `showcases/06-autotune-blackwell/`, `showcases/07-flex-attention-blackwell/`
