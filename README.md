# Sleek

**Sleek tells you what a GPU kernel computes, bit for bit, and keeps telling you after the kernel, the compiler, or
the card changes.** It is built for engineers writing or shipping NVIDIA Blackwell kernels with CuTe DSL across
workstation cards (`sm_120a`), B200 (`sm_100f` / `sm_100a`), and B300 (`sm_100f` zero-recompile or native `sm_103f`).

Core Sleek is 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch`), with an optional zero-copy `sleek.torch` bridge (`torch.compile(fullgraph=True)` + autograd). Only single-GPU & NVIDIA Blackwell — for now. BSD-3-Clause.

- **Website & Docs:** [ologan.com/sleek](https://ologan.com/sleek/) · [Documentation](https://ologan.com/docs/) · [Changelog](https://github.com/ologan/sleek/blob/main/CHANGELOG.md)

## Three Parts, Usable Together or Standalone

| Part | You give it | You get |
|---|---|---|
| **PTX checks** (`sleek-ptx`) | the PTX of any kernel | static synchronization verification (`fence.proxy.async`, `cp.async`, 1-D bulk TMA, `tcgen05` TMEM lifecycle, barrier counts, PDL) and a structural fingerprint (`raw`, `norm`, `bag`) |
| **Records & Host** (`sleek`) | a kernel, a NumPy oracle, a probe | a content-keyed Schema-3 verification record, a lean Rust/PyO3 CUDA runtime (tensors, DLPack, streams, CUDA graphs), and a guarded host that refuses unverified kernels |
| **Generator, Autograd, FlexAttention & Remote `.so`** (`sleek.dsl`, `sleek.autograd`, `sleek.remote`, `sleek.torch`) | a short typed Python program, `AttentionVariant`, `ag.Trainer` / `value_and_grad(...)` step, or CuTe DSL schedule | fused Blackwell kernels (`tcgen05` GEMM, 2-CTA FP4/MXFP8 MoE Grouped GEMM up to `3.68 PF/s`, FlashAttention-4-class & FlexAttention 4-D sparse fwd/bwd, CODA, CUB-class algorithms), zero-PyTorch static-slab autograd (`sleek.autograd`, `ag.Trainer`, single-`CUDAGraph` `AdamW`, static-arena `micro_steps` grad accum, zero-pickle `.npz` checkpoints), `sleek.compile(..., use_tuned=True)`, POR-verified CuTe DSL skeletons (`emit_skeleton()`), `sleek audit` triage, and cheap cached `.so` execution (`SLEEK_AOT_OFFLINE=1` or Modal `B200`/`B300`) |

## 60-Second Quickstart

### 1. Zero-GPU exploration (works on any Linux laptop — no Rust, no PyTorch)

Install prebuilt `manylinux_2_28` wheels from PyPI (distribution `ologan-sleek`, Python import `sleek`):

```bash
pip install ologan-sleek
sleek doctor --no-gpu
sleek explain bf16_gemm --target sm_100f
sleek-ptx lint path/to/kernel.ptx
```

### 2. Scaffold, CPU preflight, autotune & run anywhere (Local GPU or Modal B200/B300)

```bash
pip install "ologan-sleek[all]"
sleek init gemm my_gemm.py                                 # or: fused | attention | external | autograd
sleek audit my_gemm.py --target sm_100f                    # CPU REG / STACK / SASS / fence_lint
sleek verify my_gemm.py --backend local --write-record     # local GPU
sleek tune my_gemm.py --backend modal:B200 --max-usd 0.50  # 1 container, saves winner to TuneCache
sleek bench my_gemm.py --backend modal:B200 --use-tuned    # reuses winning pins
```

Or compile and call any Sleek kernel directly from Python (accepting `sleek.Tensor` or zero-copy CUDA `torch.Tensor`):

```python
import sleek
from sleek.dsl.attention import AttentionVariant
from sleek.dsl.block_mask import causal_block_mask

fn = sleek.compile(AttentionVariant(name="flex", head_dim=128, softcap=50.0, batched=True, block_mask=True))
bm = causal_block_mask(4096, batch=2, heads=8, q_block_size=256, kv_block_size=128)
out, lse = fn(q, k, v, block_mask=bm, return_lse=True)
```

Or use the optional zero-copy PyTorch bridge (`torch.compile(fullgraph=True)` + autograd ready):

```python
import sleek.torch as st
from sleek.dsl.block_mask import document_block_mask

bm = document_block_mask(cu_seqlens=[0, 317, 1024, 1500, 4096], seq_len=4096)
out = st.flex_attention(
    q, k, v,
    block_mask=bm,
    doc_id=doc_id,
    score_mod=lambda s, q, k, h, h_q: s - 0.05 * abs(q - k),
)
```

### 3. Agent Skills

Sleek ships two focused Agent Skills (`sleek-kernels` and `sleek-autograd-runtime`) both in `.agents/skills/` and bundled version-locked inside the `ologan-sleek` wheel:

```bash
sleek skills install                  # installs into .agents/skills/ (default)
sleek skills install --claude         # installs into .claude/skills/
sleek skills install --all            # installs into both .agents/skills/ and .claude/skills/
sleek skills install --global         # installs into user home (~/.agents/skills/ or ~/.claude/skills/)
sleek skills list                     # inspect bundled skills
sleek skills path                     # print bundled skills directory

# Or directly from GitHub via skills.sh:
npx skills add ologan/sleek
```

Compilation runs **once locally on CPU** (`CUDA_VISIBLE_DEVICES=""`) into a content-addressed `.so` cache
(`$SLEEK_HOME/cache/aot/`). Only the compact `.so` bundle (~10–350 KiB) is shipped to Modal — zero remote compilation,
zero PyTorch, and hard `BudgetLedger` spend caps. A single `sm_100f` `.so` runs zero-recompile on both B200 and B300.

## Blackwell Target Matrix

| Target | Cards | Highlights |
|---|---|---|
| `sm_120a` / `sm_121a` | RTX 50xx / DGX Spark | Fast local iteration, 375 verified Schema-3 catalog baselines, CUB-class primitives, CUDA Graph capture |
| `sm_100f` | B200 & B300 (portable) | 100% catalog coverage (376/376), native `tcgen05` GEMM / 2-CTA FP4 & MXFP8 MoE Grouped GEMM / FlashAttention fwd+bwd, 0 B stack spills, `SLEEK_AOT_OFFLINE=1` bare-container deployment, zero-recompile B200 → B300 bit-exact determinism (`24/24` bit-exact 2-layer causal Transformer weights, `1.11M tok/s` 1-layer B200) |
| `sm_103f` | B300 (native) | Hardware `tcgen05.ld.red` row-max, 2-CTA FlashAttention-4-class forward & deterministic backward, `3.68 PF/s` MXFP4 / `3.44 PF/s` NVFP4 MoE Grouped GEMM |

## Showcases

Eight self-contained showcases live under `showcases/`:

- [`showcases/01-your-kernel-verified`](https://github.com/ologan/sleek/blob/main/showcases/01-your-kernel-verified/README.md) — static PTX fence-lint audit + external kernel Schema-3 verification
- [`showcases/02-desk-to-b200`](https://github.com/ologan/sleek/blob/main/showcases/02-desk-to-b200/README.md) — one program, identical `numeric_hash` across `sm_120a` and `sm_100f`
- [`showcases/03-dynamic-moe`](https://github.com/ologan/sleek/blob/main/showcases/03-dynamic-moe/README.md) — dynamic MoE Grouped GEMM in a single CUDA Graph
- [`showcases/04-fa4-on-sleek`](https://github.com/ologan/sleek/blob/main/showcases/04-fa4-on-sleek/README.md) — FlashAttention-4-class forward & backward on Sleek (`sm_100f` / `sm_103f`)
- [`showcases/05-custom-attention-research`](https://github.com/ologan/sleek/blob/main/showcases/05-custom-attention-research/README.md) — 3-tier attention reuse ladder (`AttentionVariant`, `auto_attention_schedule`, `ExternalKernel.from_cute`) verified bit-exact across B200 & B300
- [`showcases/06-autotune-blackwell`](https://github.com/ologan/sleek/blob/main/showcases/06-autotune-blackwell/README.md) — Peled-POR schedule synthesis, CPU spill/PTX pruning, single-container B200/desk autotuning (`gemm`, `moe`, `attention`), and `TuneCache` reuse
- [`showcases/07-flex-attention-blackwell`](https://github.com/ologan/sleek/blob/main/showcases/07-flex-attention-blackwell/README.md) — 4-D Blackwell FlexAttention parity (`BlockMask`, unaligned `doc_id`, prefix-LM + softcap, captured `head_bias`, deterministic sparse backward) bit-exact across B200 & B300
- [`showcases/08-static-autograd-blackwell`](https://github.com/ologan/sleek/blob/main/showcases/08-static-autograd-blackwell/README.md) — zero-PyTorch static-slab autograd & single-`CUDAGraph` LM training (`ag.Trainer`, `ag.checkpoint`, `embedding`, `rope`, `layer_norm`, `SwiGLU`, `softmax`, `cross_entropy`, clipped `AdamW`, `cosine_lr`, `micro_steps` grad accum, zero-pickle `.npz` checkpoints with `0`-bit resume, `51–81%` transient slab VRAM saved, `0` loop allocs)

## Building from Source

You need Linux, Python 3.11+, [uv](https://docs.astral.sh/uv/), and a Rust toolchain (pinned in `rust-toolchain.toml`).
No CUDA toolkit is required to build: `crates/sleek-native` loads `libcuda.so.1` dynamically at run time.

```bash
make sync        # editable environment for sleek and sleek-ptx
make test        # CPU tests (no compiler, no GPU)
make docs        # documentation site (strict warnings)
make wheels      # portable manylinux_2_28 abi3 wheels (x86_64 & aarch64)
```

See [CONTRIBUTING.md](https://github.com/ologan/sleek/blob/main/CONTRIBUTING.md), [Install](https://ologan.com/docs/install/),
[Architecture](https://github.com/ologan/sleek/blob/main/docs/guides/architecture.md), [Static-Slab Autograd](https://ologan.com/docs/guides/autograd/),
[Custom Attention](https://github.com/ologan/sleek/blob/main/docs/guides/custom-attention.md),
[Remote Modal](https://ologan.com/docs/guides/remote-modal/), [CLI Reference](https://ologan.com/docs/reference/cli/), and
[CHANGELOG.md](https://github.com/ologan/sleek/blob/main/CHANGELOG.md).

## Acknowledgements

Sleek builds on and learns from the open GPU systems community, in particular:

- **[NVIDIA CUTLASS & CuTe DSL](https://github.com/NVIDIA/cutlass)** and the NVIDIA PTX ISA, which power Sleek's kernel compilation back end and synchronisation rules.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** and **[QuACK](https://github.com/Dao-AILab/quack)** (Dao Lab) — Sleek is written clean-room without copying their code, yet owes a debt to them and rides in their wake: their open Blackwell kernel engineering set the algorithmic, structural, and performance bar we learn from and measure against.
- **[PyTorch](https://pytorch.org/)**, whose tensor semantics (`shape`, `stride()`, `dtype`, views, `copy_`, `to`, `fill_`) Sleek adopts for familiarity and interoperates with at zero copy over DLPack.

See the full credits (including DLPack, Apache TVM-FFI, NumPy, `safetensors`, Rust/PyO3/Maturin, and ThunderKittens) at [ologan.com/acknowledgements](https://ologan.com/acknowledgements/).

## Licence

BSD-3-Clause, see [LICENSE](https://github.com/ologan/sleek/blob/main/LICENSE).
